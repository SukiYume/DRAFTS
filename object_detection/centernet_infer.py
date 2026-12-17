# fmt: off

# CenterNet 验证集可视化抽查：复现训练划分 -> 逐帧预测并解码中心 -> 绘制真值中心（绿）与预测中心（红）。
# 运行：python centernet_infer.py --backbone convnext_tiny --weights best_model_ema.pth

import os, argparse

import h5py
import numpy as np

import cv2
import matplotlib.pyplot as plt

import torch

from centernet_data import get_train_val, normalize_image
from centernet_eval import decode_centernet_outputs
from centernet_model import build_centernet_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# 绘制中心留空的十字与小圆圈，标记点状目标中心
def draw_hollow_cross(vis, center, color, arm=9, gap=3, thickness=1):

    x, y = int(round(center[0])), int(round(center[1]))
    cv2.line(vis, (x - arm, y), (x - gap, y), color, thickness)
    cv2.line(vis, (x + gap, y), (x + arm, y), color, thickness)
    cv2.line(vis, (x, y - arm), (x, y - gap), color, thickness)
    cv2.line(vis, (x, y + gap), (x, y + arm), color, thickness)
    cv2.circle(vis, (x, y), gap, color, thickness)


# 运行验证集抽查与可视化
def infer(args):

    # 1. 加载设备与模型权重
    device  = torch.device('cpu') if args.device == 'cpu' or not torch.cuda.is_available() else torch.device(f'cuda:{args.device}' if args.device else 'cuda')
    weights = args.weights or os.path.join('./logs', f"logs_centernet_{args.backbone.replace('convnext_', 'conv_')}", 'best_model_ema.pth')
    model   = build_centernet_model(backbone=args.backbone, pretrained=False, down_ratio=args.down_ratio, head_ch=args.head_ch)
    state   = torch.load(weights, map_location=device)
    model.load_state_dict(state['model_state_dict'] if 'model_state_dict' in state else state, strict=True)
    model   = model.to(device).eval()

    # 2. 复现验证集并逐张可视化 [start, end)
    _, val_df = get_train_val(args.data_path, train_ratio=args.train_ratio, seed=args.seed)
    h5_cache  = {}
    for sample_idx in range(args.start, min(args.end, len(val_df))):
        row = val_df.iloc[sample_idx]
        if row['h5_path'] not in h5_cache: h5_cache[row['h5_path']] = h5py.File(row['h5_path'], 'r')
        img = h5_cache[row['h5_path']]['images'][row['img_idx']].copy()
        img = normalize_image(img)
        with torch.no_grad(): outputs = model(torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(device))
        scores, centers = decode_centernet_outputs(outputs, conf_thr=args.conf, topk=args.topk, down_ratio=args.down_ratio)[0]

        vis = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for x, y, w, h in row['bboxes']:
            draw_hollow_cross(vis, (x + w / 2.0, y + h / 2.0), (0, 255, 0))
        if centers is None: print(f'sample={sample_idx} pred=0')
        for ci, center in enumerate(centers if centers is not None else []):
            draw_hollow_cross(vis, center, (0, 0, 255))
            print(f'sample={sample_idx} pred={ci} score={scores[ci]:.4f} center=({center[0]:.1f},{center[1]:.1f})')

        plt.figure(figsize=(5, 5))
        plt.title(f'CenterNet Validation Sample {sample_idx}')
        plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()

    for f in h5_cache.values(): f.close()


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='在验证集上抽查可视化 CenterNet 预测中心')
    parser.add_argument('--weights', type=str, default='')
    parser.add_argument('--data-path', type=str, default=os.path.join(BASE_DIR, 'Data'))
    parser.add_argument('--device', type=str, default='')
    parser.add_argument('--backbone', type=str, default='resnet18', choices=['resnet18', 'convnext_tiny', 'convnext_small'])
    parser.add_argument('--head-ch', type=int, default=128)
    parser.add_argument('--down-ratio', type=int, default=4)
    parser.add_argument('--train-ratio', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--conf', type=float, default=0.3)
    parser.add_argument('--topk', type=int, default=100)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=30)
    infer(parser.parse_args())

# fmt: on
