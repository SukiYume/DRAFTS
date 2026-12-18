# fmt: off

# Binary burst 分类器训练：支持单卡、单机多卡 DDP 与 CPU，未经 torchrun 启动时自动走单卡路径。
#   1. 初始化随机种子、分布式进程组与设备，--batch-size <= 0 时按是否 DDP 与固定尺寸自动选值。
#   2. 按 label 分层切分 train / val；DDP 下 train/val 各自切分，rank 0 另建完整验证集 loader 评估 EMA 模型。
#   3. 构建 ConvNeXt/SPPConvNeXt、ModelEMA、AdamW 与按步更新的 cosine + warmup 调度；支持 --finetune 与 --resume。
#   4. 逐轮训练与验证，按 EMA 的 --best-metric（默认 F1）保存最优原模型与 EMA 权重。
# 输出：log_dir 下的 logs.json、每轮原模型与 EMA 权重、best_model.pth、best_model_ema.pth、last_checkpoint.pth。
# 运行：python binary_train.py；多卡使用 torchrun --nproc_per_node=N binary_train.py 或 ./train.sh "<gpus>" <model>。

import os, json, argparse
from datetime import timedelta

import numpy as np
from tqdm import tqdm

import torch
import torch.distributed as dist
from timm.scheduler import CosineLRScheduler
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from ultralytics.utils.torch_utils import ModelEMA

from binary_data import BurstDataset, get_train_val
from binary_model import build_binary_model, random_resize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 6 维指标累加张量的槽位索引（label 1 为正类），结束时一次 AllReduce 得到全局指标
LOSS, CORRECT, TP, FP, FN, TOTAL = range(6)

# --best-metric -> (指标字典键名, 是否越大越好)
BEST_METRICS = {
    'f1'       : ('f1', True),
    'recall'   : ('recall', True),
    'acc'      : ('acc', True),
    'val_loss' : ('loss', False),
}


# 解析命令行布尔值字符串
def parse_bool(value):

    if isinstance(value, bool): return value
    v = str(value).strip().lower()
    if v in {'1', 'true', 't', 'yes', 'y'}: return True
    if v in {'0', 'false', 'f', 'no', 'n'}: return False

    raise argparse.ArgumentTypeError(f'无法解析布尔值：{value}')


# 跨 rank 屏障同步；单进程直接返回
def sync_barrier(local_rank):

    if not dist.is_initialized(): return
    if torch.cuda.is_available():
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()


# 取出可能被 DDP 包装的底层模型 state_dict
def model_state(model):

    return (model.module if hasattr(model, 'module') else model).state_dict()


# 将一个 batch 的加权 loss、正确数、TP、FP、FN 与样本数累加到 stats
def accumulate_stats(stats, loss, outputs, labels):

    pred             = outputs.argmax(dim=1)
    pos_pred, pos_gt = pred == 1, labels == 1
    bs               = labels.size(0)
    stats[LOSS]     += loss.detach().double() * bs
    stats[CORRECT]  += (pred == labels).sum()
    stats[TP]       += (pos_pred & pos_gt).sum()
    stats[FP]       += (pos_pred & ~pos_gt).sum()
    stats[FN]       += (~pos_pred & pos_gt).sum()
    stats[TOTAL]    += bs


# AllReduce 汇总各 rank 统计量并计算 loss / acc / precision / recall / f1
def finalize_stats(stats, world_size):

    if world_size > 1: dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    total      = max(stats[TOTAL].item(), 1.0)
    tp, fp, fn = stats[TP].item(), stats[FP].item(), stats[FN].item()
    precision  = tp / (tp + fp + 1e-8)
    recall     = tp / (tp + fn + 1e-8)

    return {
        'loss'      : stats[LOSS].item() / total,
        'acc'       : 100.0 * stats[CORRECT].item() / total,
        'precision' : precision,
        'recall'    : recall,
        'f1'        : 2 * precision * recall / (precision + recall + 1e-8),
    }


# 格式化单行指标输出
def fmt_metrics(m):

    return f"loss={m['loss']:.4f}  acc={m['acc']:.2f}%  P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}"


# 执行单轮训练或验证，返回 (指标字典, 更新后的 global_step)
def run_epoch(model, loader, criterion, optimizer, scaler, device, amp_enabled, train_mode, rank, world_size, args, scheduler=None, global_step=0, ema=None):

    model.train() if train_mode else model.eval()
    tag   = 'Train' if train_mode else 'Val'
    stats = torch.zeros(6, dtype=torch.float64, device=device)
    pbar  = tqdm(loader, dynamic_ncols=True, ascii=True, disable=rank != 0, desc=tag)
    for inputs, labels in pbar:
        if train_mode and not args.fix_size: inputs = random_resize(inputs)
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if train_mode: optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train_mode):
            with autocast('cuda', enabled=amp_enabled):
                outputs = model(inputs)
                loss    = criterion(outputs, labels)
            if train_mode:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                if ema is not None: ema.update(model)
                if scheduler is not None:
                    global_step += 1
                    scheduler.step_update(global_step)

        accumulate_stats(stats, loss, outputs, labels)
        if rank == 0: pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    return finalize_stats(stats, world_size), global_step


# 完整训练流程
def train(args):

    # 1. 初始化随机种子、分布式环境与设备
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)

    rank, local_rank, world_size = 0, 0, 1
    if 'RANK' in os.environ:
        rank, local_rank, world_size = int(os.environ['RANK']), int(os.environ['LOCAL_RANK']), int(os.environ['WORLD_SIZE'])
        backend                      = ('nccl' if torch.cuda.is_available() else 'gloo') if args.backend == 'auto' else args.backend
        if torch.cuda.is_available(): torch.cuda.set_device(local_rank)
        kwargs = {'backend': backend, 'timeout': timedelta(minutes=30)}
        if backend == 'nccl' and torch.cuda.is_available(): kwargs['device_id'] = local_rank
        dist.init_process_group(**kwargs)

    if args.device == 'cpu' or not torch.cuda.is_available():
        device = torch.device('cpu')
    elif world_size > 1:
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device(f'cuda:{args.device}' if args.device else 'cuda')

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32       = True

    if args.batch_size <= 0: args.batch_size = 16 if world_size > 1 else (64 if args.fix_size else 32)
    default_log_name = f"{'logs_spp' if args.model_type == 'SPPConvNeXt' else 'logs_convnext'}_{args.model_name}_{'fix' if args.fix_size else 'ran'}"
    log_dir          = args.log_dir or os.path.join(BASE_DIR, default_log_name)
    if rank == 0:
        os.makedirs(log_dir, exist_ok=True)
        print(f'Log dir: {log_dir}  |  batch_size={args.batch_size}')
    if world_size > 1: sync_barrier(local_rank)

    # 2. 构建数据集与 DataLoader
    train_df, val_df = get_train_val(args.data_path, train_ratio=args.train_ratio, seed=args.seed)
    train_dataset    = BurstDataset(train_df, val=False)
    val_dataset      = BurstDataset(val_df, val=True)
    train_sampler    = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler      = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None
    loader_kw        = dict(num_workers=args.num_workers, pin_memory=torch.cuda.is_available(), persistent_workers=args.num_workers > 0)
    train_loader     = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=train_sampler is None, sampler=train_sampler, drop_last=True, **loader_kw)
    val_loader       = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, sampler=val_sampler, **loader_kw)
    val_eval_loader  = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
    ) if rank == 0 else None

    # 3. 构建模型、EMA、优化器与按步余弦调度器
    model = build_binary_model(
        model_type=args.model_type, model_name=args.model_name, num_classes=args.num_classes,
        pretrained=args.pretrained, dropout=args.dropout,
    ).to(device)
    if world_size > 1: model = DDP(model, device_ids=[local_rank] if device.type == 'cuda' else None)
    if args.finetune:
        state = torch.load(args.finetune, map_location=device)
        (model.module if hasattr(model, 'module') else model).load_state_dict(state['model_state_dict'] if 'model_state_dict' in state else state, strict=True)
        if rank == 0: print(f'Finetune init from {args.finetune}')
    ema = ModelEMA(model, decay=args.ema_decay, tau=args.ema_tau)

    criterion       = torch.nn.CrossEntropyLoss()
    optimizer       = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=args.eps)
    steps_per_epoch = max(len(train_loader), 1)
    scheduler       = CosineLRScheduler(
        optimizer, t_initial=args.epochs * steps_per_epoch, lr_min=args.lr_min,
        warmup_t=args.warmup_epochs * steps_per_epoch, warmup_lr_init=args.warmup_lr,
        t_in_epochs=False, cycle_limit=1,
    )
    scheduler.step_update(0)
    amp_enabled     = args.amp and device.type == 'cuda'
    scaler          = GradScaler('cuda', enabled=amp_enabled)

    # 4. 可选断点续训
    start_epoch, global_step, best = 0, 0, {}
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        (model.module if hasattr(model, 'module') else model).load_state_dict(ckpt['model_state_dict'], strict=True)
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        scaler.load_state_dict(ckpt['scaler_state_dict'])
        if 'ema_state_dict' in ckpt:
            ema.ema.load_state_dict(ckpt['ema_state_dict'])
            ema.updates = int(ckpt.get('ema_updates', 0))
        start_epoch, global_step, best = int(ckpt.get('epoch', 0)), int(ckpt.get('global_step', 0)), ckpt.get('best', {})
        if rank == 0: print(f'Resumed from {args.resume} at epoch {start_epoch}')
    best_key, best_higher = BEST_METRICS[args.best_metric]
    best_value            = best.get(args.best_metric, -float('inf') if best_higher else float('inf'))

    # 5. 逐轮训练、验证与 EMA 评估
    logs = []
    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None: train_sampler.set_epoch(epoch)
        epoch_lr = optimizer.param_groups[0]['lr']
        if rank == 0: print(f"\n{'=' * 80}\n  Epoch {epoch + 1}/{args.epochs}  |  LR {epoch_lr:.6e}\n{'=' * 80}")

        # 5.1 训练与原模型验证
        train_m, global_step = run_epoch(
            model, train_loader, criterion,
            optimizer, scaler, device, amp_enabled,
            True, rank, world_size,
            args, scheduler=scheduler, global_step=global_step, ema=ema,
        )
        val_m, global_step   = run_epoch(
            model, val_loader, criterion,
            optimizer, scaler, device, amp_enabled,
            False, rank, world_size,
            args, global_step=global_step,
        )
        if rank != 0:
            sync_barrier(local_rank)
            continue

        # 5.2 rank 0 在完整验证集上评估 EMA 模型
        ema.ema.eval()
        stats = torch.zeros(6, dtype=torch.float64, device=device)
        with torch.no_grad():
            for inputs, labels in tqdm(val_eval_loader, dynamic_ncols=True, ascii=True, desc='EMA eval'):
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with autocast('cuda', enabled=amp_enabled):
                    outputs = ema.ema(inputs)
                    loss    = criterion(outputs, labels)
                accumulate_stats(stats, loss, outputs, labels)
        ema_m = finalize_stats(stats, world_size=1)
        print(f"\n  {'-' * 76}")
        print(f'  Train       {fmt_metrics(train_m)}')
        print(f'  Val  [RAW]  {fmt_metrics(val_m)}')
        print(f'  Val  [EMA]  {fmt_metrics(ema_m)}')

        # 5.3 记录日志与保存每轮、最优及断点权重
        row = {'epoch': epoch + 1, 'lr': epoch_lr}
        row.update({f'{k}_train': train_m[k] for k in train_m})
        row.update({f'{k}_val': val_m[k] for k in val_m})
        row.update({f'{k}_ema': ema_m[k] for k in ema_m})
        logs.append(row)
        with open(os.path.join(log_dir, 'logs.json'), 'w', encoding='utf-8') as f:
            json.dump(logs, f, indent=4)

        epoch_name = f"Epoch{epoch + 1:03d}_Tloss{train_m['loss']:.3f}_Vloss{val_m['loss']:.3f}_VF1{val_m['f1']:.3f}.pth"
        torch.save(model_state(model), os.path.join(log_dir, epoch_name))
        torch.save(ema.ema.state_dict(), os.path.join(log_dir, epoch_name.replace('.pth', '_ema.pth')))

        if (ema_m[best_key] > best_value) if best_higher else (ema_m[best_key] < best_value):
            best_value             = ema_m[best_key]
            best[args.best_metric] = best_value
            torch.save(model_state(model), os.path.join(log_dir, 'best_model.pth'))
            torch.save(ema.ema.state_dict(), os.path.join(log_dir, 'best_model_ema.pth'))
            print(f'  * New best (EMA {args.best_metric}={best_value:.4f}), saved best_model.pth / best_model_ema.pth')

        torch.save({
            'epoch'                : epoch + 1,
            'global_step'          : global_step,
            'model_state_dict'     : model_state(model),
            'ema_state_dict'       : ema.ema.state_dict(),
            'ema_updates'          : ema.updates,
            'optimizer_state_dict' : optimizer.state_dict(),
            'scheduler_state_dict' : scheduler.state_dict(),
            'scaler_state_dict'    : scaler.state_dict(),
            'best'                 : best,
        }, os.path.join(log_dir, 'last_checkpoint.pth'))
        sync_barrier(local_rank)

    if dist.is_initialized(): dist.destroy_process_group()


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='训练 DRAFTS ConvNeXt/SPPConvNeXt 二分类器')
    parser.add_argument('--data-path', type=str, default=os.path.join(BASE_DIR, 'Data'))
    parser.add_argument('--log-dir', type=str, default='')
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--finetune', type=str, default='', help='仅加载权重做初始化，优化器与调度从头开始')
    parser.add_argument('--model-type', type=str, default='ConvNeXtNet', choices=['ConvNeXtNet', 'SPPConvNeXt'])
    parser.add_argument('--model-name', type=str, default='convnext_tiny', choices=['convnext_tiny', 'convnext_small', 'convnext_base', 'convnext_large'])
    parser.add_argument('--num-classes', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.5, help='仅 SPPConvNeXt 使用')
    parser.add_argument('--fix-size', type=parse_bool, default=True, help='True 为固定 512x512，False 为 128~512 随机多尺度')
    parser.add_argument('--pretrained', action=argparse.BooleanOptionalAction, default=True, help='加载 ImageNet 预训练 backbone')
    parser.add_argument('--device', type=str, default='')
    parser.add_argument('--backend', type=str, default='auto', choices=['auto', 'nccl', 'gloo'])
    parser.add_argument('--num-workers', type=int, default=16)
    parser.add_argument('--amp', action='store_true', default=True)
    parser.add_argument('--no-amp', dest='amp', action='store_false')
    parser.add_argument('--batch-size', type=int, default=0, help='<=0 时按 fix_size 与是否 DDP 自动选值')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr-min', type=float, default=1e-6)
    parser.add_argument('--warmup-epochs', type=int, default=5)
    parser.add_argument('--warmup-lr', type=float, default=1e-5)
    parser.add_argument('--weight-decay', type=float, default=0.05)
    parser.add_argument('--eps', type=float, default=1e-8)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--ema-decay', type=float, default=0.999)
    parser.add_argument('--ema-tau', type=int, default=1000, help='EMA decay 爬升步数')
    parser.add_argument('--best-metric', type=str, default='f1', choices=list(BEST_METRICS))
    train(parser.parse_args())

# fmt: on
