# fmt: off

# CenterNet 检测器训练：支持单卡、单机多卡 DDP 与 CPU，内置 NCCL 通信预检、ForeachModelEMA、分片验证与 SWA 权重平均。
#   1. 配置校验与分布式初始化，将临时目录固定在项目内以避免 NFS 清理异常。
#   2. 按文件和物理场景 切分 train / val；DDP 下训练用 DistributedSampler，验证用不补齐的 ShardSampler 分片并汇总到 rank 0。
#   3. 支持 --init-weights 纯权重初始化与 --resume 完整续训，末 close_mosaic_epochs 关闭 mosaic 对齐单图分布。
#   4. 按 EMA 召回优先总分挑 best，并在训练末尾对最后 swa_last_n 个 EMA 权重求均值输出 swa_model_ema.pth。
# 输出：log_dir 下的 args.json、logs_centernet.json、每轮原模型与 EMA 权重、best_model(_ema).pth、last_checkpoint.pth、swa_model_ema.pth。
# 运行：python centernet_train.py；多卡使用 ./train.sh "<gpus>" centernet-conv-tiny 或 --launch-distributed N。

import os, sys, json, random, signal, argparse, tempfile, subprocess
from collections import deque
from datetime import timedelta
from functools import partial
from multiprocessing import resource_sharer, util as multiprocessing_util

import cv2
import numpy as np
from tqdm import tqdm

cv2.setNumThreads(0)

import torch
import torch.distributed as dist
from timm.scheduler import CosineLRScheduler
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from ultralytics.utils.torch_utils import ModelEMA

from centernet_data import H5CenterNetDataset, centernet_collate_fn, get_train_val
from centernet_eval import decode_centernet_outputs, match_batch, summarize_metrics
from centernet_model import build_centernet_model, compute_loss

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# 跨 rank 屏障同步；单进程直接返回
def sync_barrier(local_rank):

    if not dist.is_initialized(): return
    if torch.cuda.is_available():
        dist.barrier(device_ids=[local_rank])
    else:
        dist.barrier()


# DataLoader worker 初始化：退出时先关闭资源共享线程防 NFS .nfs 占用，关闭 OpenCV/PyTorch 子线程池防高核机线程耗尽，再按 (seed, rank, worker) 分散随机流
def init_worker(worker_id, rank, base_seed):

    multiprocessing_util.Finalize(None, resource_sharer.stop, exitpriority=10)
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    seed = (int(base_seed) * 10007 + int(rank) * 1009 + int(worker_id)) % (2 ** 31 - 1)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


# 剥除 DDP 包装返回原始模型
def unwrap(model):

    return model.module if hasattr(model, 'module') else model


# 使用 foreach 批量原地更新的 ModelEMA：每步仅发射 3 个 kernel，数值与逐张量更新一致
class ForeachModelEMA(ModelEMA):

    def __init__(self, model, **kwargs):

        super().__init__(model, **kwargs)
        self.tensor_lists = None

    def update(self, model):

        if not self.enabled: return
        self.updates += 1
        d             = self.decay(self.updates)
        if self.tensor_lists is None:
            ema_state, model_state = self.ema.state_dict(), unwrap(model).state_dict()
            keys                   = [k for k, v in ema_state.items() if v.dtype.is_floating_point]
            self.tensor_lists      = ([ema_state[k] for k in keys], [model_state[k] for k in keys])
        ema_tensors, model_tensors = self.tensor_lists
        torch._foreach_mul_(ema_tensors, d)
        torch._foreach_add_(ema_tensors, torch._foreach_mul(model_tensors, 1 - d))


# 构造非有限数值异常
def non_finite_error(stage, rank, global_step):

    return FloatingPointError(f'Non-finite {stage}; rank={rank}, global_step={global_step}. Training stopped before optimizer update.')


# 跨 rank 一次 all_reduce + 一次 H2D 检查全部张量有限性，并同步取回日志标量
def require_finite(checks, values, rank, global_step):

    flags = torch.stack([torch.isfinite(value).all() for _, value in checks]).to(torch.int32)
    if dist.is_initialized(): dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    host = torch.cat([flags.double(), torch.stack(values).double()]).tolist()
    for (stage, _), ok in zip(checks, host):
        if not ok: raise non_finite_error(stage, rank, global_step)

    return host[len(checks):]


# 将 batch 中的张量异步搬到目标设备，列表字段留在 CPU
def to_device(batch, device):

    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


# AMP 前向计算输出与 CenterNet 损失
def forward_loss(model, batch, amp_enabled, args):

    with autocast('cuda', enabled=amp_enabled, dtype=getattr(torch, args.amp_dtype)):
        outputs     = model(batch['img'])
        loss, parts = compute_loss(outputs, batch, args.hm_weight, args.offset_weight, args.hm_pos_weight, args.hm_neg_weight)

    return outputs, loss, parts


# 按样本数累加 [loss, hm, offset, count] 并刷新 rank 0 进度条
def accumulate(sums, values, bs, pbar, tag, rank):

    for i, value in enumerate(values): sums[i] += value * bs
    sums[3] += bs
    if rank == 0: pbar.set_description(f'{tag} [loss={sums[0] / sums[3]:.4f}][hm={sums[1] / sums[3]:.4f}][off={sums[2] / sums[3]:.4f}]', refresh=False)


# 训练单个 epoch，返回本 rank 的 [loss, hm, offset, count] 与更新后的 global_step
def train_one_epoch(model, loader, optimizer, device, scaler, amp_enabled, rank, args, scheduler, global_step, ema):

    model.train()
    pbar = tqdm(loader, dynamic_ncols=True, ascii=True, disable=(rank != 0), desc='Train')
    sums = [0.0] * 4
    for batch in pbar:
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss, parts = forward_loss(model, batch, amp_enabled, args)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        checks    = [('Train loss', loss)] + ([] if scaler.is_enabled() else [('gradient norm', grad_norm)])
        values    = require_finite(checks, (loss.detach(), parts['hm'], parts['offset']), rank, global_step)
        scaler.step(optimizer)
        scaler.update()
        if scaler.is_enabled() and scaler.get_scale() < 1.0:
            raise FloatingPointError(
                f'AMP loss scale collapsed to {scaler.get_scale():g}; rank={rank}, global_step={global_step}. '
                'Gradients keep overflowing in FP16.'
            )
        ema.update(model)
        global_step += 1
        scheduler.step_update(global_step)
        accumulate(sums, values, batch['img'].shape[0], pbar, 'Train', rank)

    return sums, global_step


# 跨 rank 对浮点累加列表做 AllReduce 求和
def all_reduce_sum(values, device, world_size):

    totals = torch.tensor(values, dtype=torch.float64, device=device)
    if world_size > 1: dist.all_reduce(totals, op=dist.ReduceOp.SUM)

    return totals.tolist()


# 将 [loss, hm, offset, count] 换算为样本均值
def average_losses(totals):

    n = max(totals[3], 1.0)

    return {'loss': totals[0] / n, 'hm': totals[1] / n, 'offset': totals[2] / n}


# 无重复补齐的验证集分片采样器：各 rank 覆盖互不相交的下标并集等于全集
class ShardSampler(torch.utils.data.Sampler):

    def __init__(self, length, rank, world_size):

        self.indices = range(rank, length, world_size)

    def __iter__(self):

        return iter(self.indices)

    def __len__(self):

        return len(self.indices)


# 分片验证：单遍遍历同时计算验证损失与 EMA / 原模型检测指标，汇总到 rank 0
@torch.no_grad()
def validate(model, ema_model, loader, device, amp_enabled, rank, world_size, args, global_step):

    raw = unwrap(model)
    if world_size > 1:
        for buffer in (*raw.buffers(), *ema_model.buffers()): dist.broadcast(buffer, src=0)
    model.eval()
    decode_kw = dict(conf_thr=args.eval_conf, topk=args.topk, down_ratio=args.down_ratio)
    sums      = [0.0] * 4
    matches   = {'ema': [], 'raw': []}
    n_gt      = 0
    indices   = iter(loader.sampler)
    pbar      = tqdm(loader, dynamic_ncols=True, ascii=True, disable=(rank != 0), desc='Valid')

    for batch in pbar:
        batch                = to_device(batch, device)
        batch_indices        = [next(indices) for _ in batch['meta']]
        n_gt                += sum(len(gt_centers) for gt_centers in batch['gt_centers'])
        outputs, loss, parts = forward_loss(raw, batch, amp_enabled, args)
        for tag, net in (('raw', raw), ('ema', ema_model)):
            decoded = decode_centernet_outputs(outputs if tag == 'raw' and not amp_enabled else net(batch['img']), **decode_kw)
            for index, match in zip(batch_indices, match_batch(decoded, batch['gt_centers'], args.dist_thr)):
                if match is not None: matches[tag].append((index, match))
        accumulate(sums, torch.stack([loss.detach(), parts['hm'], parts['offset']]).double().tolist(), len(batch_indices), pbar, 'Valid', rank)

    totals = all_reduce_sum(sums, device, world_size)
    if not np.isfinite(totals[0]): raise non_finite_error('Valid loss', rank, global_step)
    val_avg = average_losses(totals)

    if world_size == 1:
        gathered = [(matches, n_gt)]
    else:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object((matches, n_gt), gathered, dst=0)
    if rank != 0: return val_avg, None, None

    total_gt, metrics = sum(part_gt for _, part_gt in gathered), {}
    for tag in ('ema', 'raw'):
        ordered      = sorted((item for part, _ in gathered for item in part[tag]), key=lambda item: item[0])
        metrics[tag] = summarize_metrics([match for _, match in ordered], total_gt, args.dist_thr)

    return val_avg, metrics['ema'], metrics['raw']


# 将 state_dict 张量转为默认连续布局后再保存（消除 channels_last 步长差异）
def plain_state(module):

    state = module.state_dict()
    for key, value in state.items(): state[key] = value.contiguous()

    return state


# 单机多卡启动前验证 NCCL 通信；首次失败或超时后自动禁用 P2P/IB 重试
def launch_distributed():

    launch = argparse.ArgumentParser(add_help=False)
    launch.add_argument('--launch-distributed', type=int, required=True)
    launch.add_argument('--comm-timeout', type=int, default=180)
    config, training_args = launch.parse_known_args()
    if config.launch_distributed < 1 or config.comm_timeout < 1: launch.error('进程数与通信预检超时必须为正整数')
    if config.launch_distributed == 1:
        sys.argv[1:] = training_args

        return

    torchrun = [
        sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
        '--nproc-per-node', str(config.launch_distributed),
        os.path.abspath(__file__),
    ]
    env      = os.environ.copy()
    for attempt in range(2):
        print(f'[通信预检] {"默认配置" if attempt == 0 else "兼容配置：关闭 NCCL P2P 和 IB"}', flush=True)
        process = subprocess.Popen(torchrun + ['--probe-distributed'], env=env, start_new_session=True)
        try:
            status = process.wait(timeout=config.comm_timeout)
        except subprocess.TimeoutExpired:
            print('[通信预检] 超时，结束预检进程组', flush=True)
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            status = 1
        if status == 0: break
        if attempt == 1: raise SystemExit(f'兼容配置的通信预检失败，退出码 {status}')
        env.update(NCCL_P2P_DISABLE='1', NCCL_IB_DISABLE='1')
    print('[通信预检] 通过，启动训练', flush=True)
    os.execvpe(sys.executable, torchrun + training_args, env)


# 完整训练与验证流程
def train(args):

    # 1. 配置校验、工作目录与分布式初始化
    errors = []
    if not 0 <= args.start_epoch < args.epochs: errors.append(f'start_epoch 须位于 [0, {args.epochs}) 内，当前 {args.start_epoch}')
    if args.start_epoch and not args.init_weights: errors.append('--start-epoch 需要同时指定 --init-weights')
    if not 0 <= args.warmup_epochs < args.epochs - args.start_epoch: errors.append(f'warmup_epochs 须小于本次训练轮数，当前 {args.warmup_epochs}')
    if errors: raise ValueError('；'.join(errors))

    work_dir             = os.path.abspath(args.work_dir)
    os.makedirs(work_dir, exist_ok=True)
    os.environ['TMPDIR'] = work_dir
    tempfile.tempdir     = work_dir

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)

    rank, local_rank, world_size = 0, 0, 1
    if 'RANK' in os.environ:
        rank, local_rank, world_size = int(os.environ['RANK']), int(os.environ['LOCAL_RANK']), int(os.environ['WORLD_SIZE'])
        kwargs                       = {'backend': 'nccl' if torch.cuda.is_available() else 'gloo', 'timeout': timedelta(minutes=30)}
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            kwargs['device_id'] = torch.device('cuda', local_rank)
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
        torch.backends.cudnn.benchmark        = True

    log_dir = args.log_dir or os.path.join(BASE_DIR, 'logs', f"logs_centernet_{args.backbone.replace('convnext_', 'conv_')}")
    if rank == 0: os.makedirs(log_dir, exist_ok=True)
    if world_size > 1: sync_barrier(local_rank)

    # 2. 构建数据集与 DataLoader
    train_df, val_df = get_train_val(
        args.data_path, train_ratio=args.train_ratio, seed=args.seed,
        dataset_weights=args.dataset_weights, epoch_samples=args.epoch_samples,
    )
    common           = dict(imgsz=args.imgsz, down_ratio=args.down_ratio, max_objs=args.max_objs, center_radius=args.center_radius)
    train_data       = H5CenterNetDataset(train_df, val=False, **common)
    val_data         = H5CenterNetDataset(val_df, val=True, **common)
    train_sampler    = DistributedSampler(train_data, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    val_sampler      = ShardSampler(len(val_data), rank, world_size)
    loader_kw        = dict(
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
        collate_fn=centernet_collate_fn, persistent_workers=args.num_workers > 0,
        worker_init_fn=partial(init_worker, rank=rank, base_seed=args.seed) if args.num_workers > 0 else None,
    )
    train_loader     = DataLoader(train_data, batch_size=args.batch_size, shuffle=train_sampler is None, sampler=train_sampler, drop_last=True, **loader_kw)
    val_loader       = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, sampler=val_sampler, **loader_kw)

    # 3. 构建模型、EMA、优化器与按步余弦调度器
    model = build_centernet_model(
        backbone=args.backbone, pretrained=args.pretrained and not (args.init_weights or args.resume),
        down_ratio=args.down_ratio, head_ch=args.head_ch,
    ).to(device)
    if args.channels_last and device.type == 'cuda': model = model.to(memory_format=torch.channels_last)
    if args.init_weights:
        state = torch.load(args.init_weights, map_location=device, weights_only=True)
        if 'model_state_dict' in state: raise ValueError('--init-weights 仅接受纯模型权重，完整 checkpoint 请用 --resume')
        bad = [key for key, value in state.items() if not torch.isfinite(value).all().item()]
        if bad: raise ValueError(f'初始权重含非有限值：{bad[:8]}')
        model.load_state_dict(state, strict=True)
    if world_size > 1: model = DDP(model, device_ids=[local_rank] if device.type == 'cuda' else None)
    ema = ForeachModelEMA(model, decay=args.ema_decay, tau=args.ema_tau)

    optimizer       = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    scheduler       = CosineLRScheduler(
        optimizer, t_initial=(args.epochs - args.start_epoch - args.warmup_epochs) * steps_per_epoch, lr_min=args.lr_min,
        warmup_t=args.warmup_epochs * steps_per_epoch, warmup_lr_init=args.warmup_lr,
        t_in_epochs=False, warmup_prefix=True,
    )
    amp_enabled     = args.amp and device.type == 'cuda'
    if amp_enabled and args.amp_dtype == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise ValueError('当前 GPU 不支持 BF16，请改用 --amp-dtype float16 或关闭 --amp')
    scaler = GradScaler('cuda', enabled=amp_enabled and args.amp_dtype == 'float16')

    if rank == 0:
        run_info = {
            **vars(args), 'world_size': world_size, 'effective_batch_size': args.batch_size * world_size,
            'steps_per_epoch': steps_per_epoch, 'total_steps': steps_per_epoch * (args.epochs - args.start_epoch),
        }
        with open(os.path.join(log_dir, 'args.json'), 'w', encoding='utf-8') as f:
            json.dump(run_info, f, indent=4, ensure_ascii=False, default=str)

    # 4. 可选断点续训
    start_epoch, global_step, best_score, logs = args.start_epoch, 0, -float('inf'), []
    if args.init_weights and rank == 0:
        print(
            f'Initialized model and EMA from {args.init_weights}; optimizer reset; '
            f'training epochs {start_epoch + 1}..{args.epochs}; '
            f'fresh schedule with {args.warmup_epochs} warmup epochs',
            flush=True,
        )
    if args.resume:
        ckpt   = torch.load(args.resume, map_location=device)
        full   = 'model_state_dict' in ckpt
        states = {
            'model': ckpt['model_state_dict'], 'ema': ckpt.get('ema_state_dict', {}),
            'optimizer': {f'{p}.{n}': v for p, s in ckpt['optimizer_state_dict']['state'].items() for n, v in s.items()},
        } if full else {'model': ckpt}
        for name, state in states.items():
            bad = [key for key, value in state.items() if torch.is_tensor(value) and not torch.isfinite(value).all().item()]
            if bad: raise ValueError(f'checkpoint {name} 含非有限张量：{bad[:8]}')
        if scaler.is_enabled() and 'scaler_state_dict' in ckpt:
            scale = ckpt['scaler_state_dict'].get('scale', 1.0)
            if not np.isfinite(scale) or scale <= 0: raise ValueError(f'checkpoint AMP scale 无效：{scale}')
        unwrap(model).load_state_dict(ckpt['model_state_dict'] if full else ckpt, strict=True)
        if full:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            scaler.load_state_dict(ckpt['scaler_state_dict'])
            start_epoch = int(ckpt.get('epoch', 0))
            global_step = int(ckpt.get('global_step', start_epoch * steps_per_epoch))
            best_score  = float(ckpt.get('best_score', -float('inf')))
            logs        = ckpt.get('logs', [])
            if 'ema_state_dict' in ckpt:
                ema.ema.load_state_dict(ckpt['ema_state_dict'])
                ema.updates = int(ckpt.get('ema_updates', 0))

    # 5. 逐轮训练、验证与保存
    close_mosaic_epoch = args.epochs - args.close_mosaic_epochs
    swa_window         = deque(maxlen=args.swa_last_n) if rank == 0 and args.swa_last_n > 0 else None
    metric_keys        = (
        'score', 'f1', 'f1_conf', 'precision', 'recall',
        'center_quality', 'mean_center_dist', 'p50_center_dist', 'p90_center_dist', 'p95_center_dist',
    )
    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None: train_sampler.set_epoch(epoch)
        if epoch == close_mosaic_epoch and train_data.mosaic_prob > 0:
            train_data.mosaic_prob = 0.0
            train_loader           = DataLoader(
                train_data, batch_size=args.batch_size,
                shuffle=train_sampler is None, sampler=train_sampler, drop_last=True, **loader_kw,
            )
            if rank == 0: print(f'Mosaic disabled for last {args.close_mosaic_epochs} epochs')
        if rank == 0: print(f"\n{'=' * 80}\n  Epoch {epoch + 1}/{args.epochs}  |  LR {optimizer.param_groups[0]['lr']:.6e}\n{'=' * 80}")

        # 5.1 训练与分片验证
        train_sums, global_step       = train_one_epoch(model, train_loader, optimizer, device, scaler, amp_enabled, rank, args, scheduler, global_step, ema)
        train_avg                     = average_losses(all_reduce_sum(train_sums, device, world_size))
        val_avg, metrics, metrics_raw = validate(model, ema.ema, val_loader, device, amp_enabled, rank, world_size, args, global_step)
        if rank != 0:
            sync_barrier(local_rank)
            continue

        print(f"\n  {'-' * 76}")
        print(f"  Train Loss: {train_avg['loss']:.6f}  |  hm={train_avg['hm']:.4f}  off={train_avg['offset']:.4f}")
        print(f"  Valid Loss: {val_avg['loss']:.6f}  |  hm={val_avg['hm']:.4f}  off={val_avg['offset']:.4f}")
        print(f"  {'-' * 76}")
        for tag, m in (('EMA', metrics), ('RAW', metrics_raw)):
            print(
                f"  [{tag}] score={m['score']:.4f}  |  F1={m['f1']:.4f} @ conf={m['f1_conf']:.3f}  |  "
                f"P={m['precision']:.4f}  R={m['recall']:.4f}  |  "
                f"p90_dist={m['p90_center_dist']:.3f}px  CQ={m['center_quality']:.4f}  (thr={m['dist_thr']:g})"
            )

        # 5.2 记录日志并保存权重与断点
        row = {'epoch': epoch + 1, 'lr': optimizer.param_groups[0]['lr'], 'dist_thr': metrics['dist_thr']}
        row.update({f'{k}_train': train_avg[k] for k in ('loss', 'hm', 'offset')})
        row.update({f'{k}_val': val_avg[k] for k in ('loss', 'hm', 'offset')})
        row.update({k: metrics[k] for k in metric_keys})
        row.update({f'{k}_raw': metrics_raw[k] for k in metric_keys})
        logs.append(row)
        with open(os.path.join(log_dir, 'logs_centernet.json'), 'w', encoding='utf-8') as f:
            json.dump(logs, f, indent=4)

        epoch_name             = f"Epoch{epoch + 1:03d}_TLoss{train_avg['loss']:.4f}_VLoss{val_avg['loss']:.4f}.pth"
        model_state, ema_state = plain_state(unwrap(model)), plain_state(ema.ema)
        torch.save(model_state, os.path.join(log_dir, epoch_name))
        torch.save(ema_state, os.path.join(log_dir, epoch_name.replace('.pth', '_ema.pth')))
        if metrics['score'] > best_score:
            best_score = metrics['score']
            print(f'  * New best (EMA score={best_score:.4f}), saving best_model.pth / best_model_ema.pth')
            torch.save(model_state, os.path.join(log_dir, 'best_model.pth'))
            torch.save(ema_state, os.path.join(log_dir, 'best_model_ema.pth'))
        torch.save({
            'epoch'                : epoch + 1,
            'global_step'          : global_step,
            'best_score'           : best_score,
            'model_state_dict'     : model_state,
            'ema_state_dict'       : ema_state,
            'ema_updates'          : ema.updates,
            'optimizer_state_dict' : optimizer.state_dict(),
            'scheduler_state_dict' : scheduler.state_dict(),
            'scaler_state_dict'    : scaler.state_dict(),
            'logs'                 : logs,
        }, os.path.join(log_dir, 'last_checkpoint.pth'))
        if swa_window is not None: swa_window.append({k: v.detach().clone().cpu() for k, v in ema_state.items()})
        sync_barrier(local_rank)

    # 6. SWA 权重平均：浮点权重取末 swa_last_n 轮均值，BN 统计量与整数 buffer 取最后一轮
    if swa_window:
        swa_state = {}
        for k in swa_window[0]:
            tensors      = [sd[k] for sd in swa_window]
            swa_state[k] = (
                swa_window[-1][k]
                if k.endswith(('.running_mean', '.running_var', '.num_batches_tracked')) or not tensors[0].is_floating_point()
                else torch.stack([t.float() for t in tensors]).mean(dim=0).to(tensors[0].dtype)
            )
        torch.save(swa_state, os.path.join(log_dir, 'swa_model_ema.pth'))
        print(f'SWA: averaged last {len(swa_window)} EMA snapshots (weights mean, BN stats from last) -> swa_model_ema.pth')

    if dist.is_initialized(): dist.destroy_process_group()


if __name__ == '__main__':

    if '--launch-distributed' in sys.argv: launch_distributed()

    if '--probe-distributed' in sys.argv:
        local_rank = int(os.environ['LOCAL_RANK'])
        if not torch.cuda.is_available(): raise SystemExit('多卡通信预检需要 CUDA')
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', device_id=torch.device('cuda', local_rank), timeout=timedelta(minutes=2))
        value = torch.ones(1, device=torch.device('cuda', local_rank))
        dist.all_reduce(value)
        if value.item() != dist.get_world_size(): raise RuntimeError('通信预检结果不符')
        dist.destroy_process_group()
        raise SystemExit(0)

    parser = argparse.ArgumentParser(description='单卡或 DDP 训练 DRAFTS CenterNet 中心点检测器')
    parser.add_argument('--data-path', type=str, default=os.path.join(BASE_DIR, 'Data'))
    parser.add_argument('--log-dir', type=str, default='')
    checkpoint_args = parser.add_mutually_exclusive_group()
    checkpoint_args.add_argument('--resume', type=str, default='')
    checkpoint_args.add_argument('--init-weights', type=str, default='', help='用纯权重初始化模型和 EMA，重置优化器与调度')
    parser.add_argument('--start-epoch', type=int, default=0, help='初始权重已完成轮数')
    parser.add_argument('--work-dir', type=str, default=os.path.join(BASE_DIR, 'work', 'runtime'))
    parser.add_argument('--device', type=str, default='')
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--amp', action='store_true', help='CUDA 下启用混合精度')
    parser.add_argument('--amp-dtype', choices=['bfloat16', 'float16'], default='bfloat16')
    parser.add_argument('--channels-last', action=argparse.BooleanOptionalAction, default=True, help='CUDA 上启用 channels_last 布局')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--imgsz', type=int, default=512)
    parser.add_argument('--down-ratio', type=int, default=4)
    parser.add_argument('--max-objs', type=int, default=128)
    parser.add_argument('--center-radius', type=int, default=3, help='heatmap 圆形高斯最小半径（heatmap 像素）')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--dataset-weights', type=str, default='', help='按文件名子串指定配比，逗号分隔 name=weight')
    parser.add_argument('--epoch-samples', type=int, default=0, help='单轮训练集总抽样数；0 表示按最大整遍覆盖自动推导或用默认过采样')
    parser.add_argument('--backbone', type=str, default='resnet18', choices=['resnet18', 'convnext_tiny', 'convnext_small'])
    parser.add_argument('--pretrained', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--head-ch', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight-decay', type=float, default=2e-3)
    parser.add_argument('--lr-min', type=float, default=1e-6)
    parser.add_argument('--warmup-epochs', type=int, default=5)
    parser.add_argument('--warmup-lr', type=float, default=1e-5)
    parser.add_argument('--ema-decay', type=float, default=0.999)
    parser.add_argument('--ema-tau', type=int, default=1000)
    parser.add_argument('--close-mosaic-epochs', type=int, default=10)
    parser.add_argument('--swa-last-n', type=int, default=10, help='训练末尾平均最后 N 个 EMA 快照；<=0 关闭')
    parser.add_argument('--hm-weight', type=float, default=1.0)
    parser.add_argument('--hm-pos-weight', type=float, default=1.0)
    parser.add_argument('--hm-neg-weight', type=float, default=1.0)
    parser.add_argument('--offset-weight', type=float, default=1.0)
    parser.add_argument('--eval-conf', type=float, default=0.01)
    parser.add_argument('--topk', type=int, default=100)
    parser.add_argument('--dist-thr', type=float, default=8.0, help='中心匹配距离阈值（像素）')
    train(parser.parse_args())

# fmt: on
