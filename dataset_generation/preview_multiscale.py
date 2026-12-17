# fmt: off

# 预览训练图和正框中心，标题给出帧号和场景编号。
# 输出：H5 同目录下的 previews/。
# 运行：python preview_multiscale.py --input output/centernet_dataset_sim.h5

import argparse
from pathlib import Path

import h5py
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if __name__ == '__main__':

    # 1. 解析参数并准备输出目录
    parser = argparse.ArgumentParser(description='预览 CenterNet H5 训练图')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261205)
    parser.add_argument('--count', type=int, default=24)
    args        = parser.parse_args()
    destination = args.input.parent / 'previews'
    destination.mkdir(parents=True, exist_ok=True)

    # 2. 按帧号匹配正框，每页最多 12 张
    with h5py.File(args.input, 'r') as data:
        boxes    = data['annotations'][:]
        selected = np.sort(np.random.default_rng(args.seed).choice(len(data['images']), min(args.count, len(data['images'])), replace=False))
        for begin in range(0, len(selected), 12):
            ids       = selected[begin:begin + 12]
            fig, axes = plt.subplots(-(-len(ids) // 3), 3, figsize=(15, 4 * -(-len(ids) // 3)), squeeze=False, constrained_layout=True)
            for ax in axes.ravel()[len(ids):]: ax.set_visible(False)
            for index, ax in zip(ids, axes.ravel()):
                ax.imshow(data['images'][index].astype(np.float32), origin='lower', extent=(0, 512, 0, 512), aspect='auto', vmin=0, vmax=1, cmap='viridis')
                for x, y, w, h in boxes[boxes[:, 0] == index, 1:]:
                    if w <= 0 or h <= 0: continue
                    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor='white', linewidth=1.1))
                    ax.plot(x + w / 2, y + h / 2, '+', color='coral', ms=9)
                title = f"#{index} | Scene {data['original_slice'][index]}"
                ax.set(xlim=(0, 512), ylim=(0, 512), xlabel='Time pixel', ylabel='DM pixel', title=title)
            fig.savefig(destination / f'preview_{begin // 12 + 1:02d}.png', dpi=140)
            plt.close(fig)
    print(destination)

# fmt: on
