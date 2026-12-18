# fmt: off

# Binary burst 分类器全量推理：加载权重 -> 按验证预处理读取 catalog 全部样本 -> 输出逐样本预测表与准确率。
#   1. 兼容纯 state_dict（best_model.pth / best_model_ema.pth）与完整 checkpoint。
#   2. 样本顺序与 build_catalog 一致，单图预处理不做随机增强，输出 label / pred / prob_false / prob_true。
# 输出：--output 指定的 CSV（默认 binary_predictions.csv；置空时仅打印准确率）。
# 运行：python binary_infer.py --weights best_model_ema.pth --model-name convnext_small

import os, argparse

import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from binary_data import BurstDataset, build_catalog
from binary_model import build_binary_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# 加载纯权重或完整 checkpoint 的 model_state_dict；visual_data.ipynb 也复用本函数
def load_weights(model, weights, device):

    state = torch.load(weights, map_location=device)
    model.load_state_dict(state['model_state_dict'] if 'model_state_dict' in state else state, strict=True)


# 执行全量推理并导出 CSV
def infer(args):

    # 1. 初始化设备并加载模型权重
    device = torch.device('cpu') if args.device == 'cpu' or not torch.cuda.is_available() else torch.device(f'cuda:{args.device}' if args.device else 'cuda')
    model  = build_binary_model(model_type=args.model_type, model_name=args.model_name, num_classes=2, pretrained=False, dropout=args.dropout).to(device)
    load_weights(model, args.weights, device)
    model.eval()

    # 2. 按验证预处理逐批推理
    catalog = build_catalog(args.data_path)
    loader  = DataLoader(
        BurstDataset(catalog, val=True), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(), persistent_workers=args.num_workers > 0,
    )
    rows    = []
    with torch.no_grad():
        for inputs, labels in tqdm(loader, dynamic_ncols=True, ascii=True, desc='Infer'):
            prob = torch.softmax(model(inputs.to(device, non_blocking=True)), dim=1)
            for label, p, pr in zip(labels.cpu().numpy(), torch.argmax(prob, dim=1).cpu().numpy(), prob.cpu().numpy()):
                rows.append({'label': int(label), 'pred': int(p), 'prob_false': float(pr[0]), 'prob_true': float(pr[1])})

    # 3. 合并元数据、打印准确率并写出 CSV
    out     = pd.concat([catalog[['h5_file', 'local_idx', 'name', 'source', 'sample_key']].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    correct = int((out['label'] == out['pred']).sum())
    print(f'Accuracy: {correct / len(out):.4f} ({correct}/{len(out)})')
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        out.to_csv(args.output, index=False)
        print(f'Saved predictions: {args.output}')


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='在全量 H5 catalog 上运行二分类推理并导出 CSV')
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--data-path', type=str, default=os.path.join(BASE_DIR, 'Data'))
    parser.add_argument('--output', type=str, default='binary_predictions.csv', help='预测结果 CSV 路径；置空则只打印准确率')
    parser.add_argument('--model-type', type=str, default='ConvNeXtNet', choices=['ConvNeXtNet', 'SPPConvNeXt'])
    parser.add_argument('--model-name', type=str, default='convnext_tiny', choices=['convnext_tiny', 'convnext_small', 'convnext_base', 'convnext_large'])
    parser.add_argument('--dropout', type=float, default=0.5, help='仅 SPPConvNeXt 使用')
    parser.add_argument('--device', type=str, default='')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--num-workers', type=int, default=8)
    infer(parser.parse_args())

# fmt: on
