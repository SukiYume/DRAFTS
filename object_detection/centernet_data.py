# fmt: off

# CenterNet 训练数据加载与监督目标构造：H5 扫描 -> 按物理场景 分组切分 -> 多数据源配比与过采样 -> mosaic/几何/像素增强 -> heatmap 与 offset 监督。
#   1. get_train_val 按 (h5_path, original_slice) 分组切分，按正框数过采样或按文件名设置训练配比。
#   2. H5CenterNetDataset：训练集采用不破坏细脉冲的 2x2 / 1x2 / 2x1 mosaic、5 关键点几何增强与温和像素增强，所有样本统一做 1% / 99.5% 分位归一化。
#   3. build_targets 在正框中心绘制自适应高斯并记录中心偏移。
# 使用：centernet_train.py 与 centernet_infer.py 调用本模块。

import os, math, random
from contextlib import suppress

import h5py
import numpy as np
import pandas as pd
import albumentations as A

import torch

EMPTY_BOXES            = np.empty((0, 4), dtype=np.float64)  # [left, top, w, h]
SMALL_BOX_SIZE_THR     = 32.0                                                                    # sqrt(w*h) 小于该值的正框视为小目标
SMALL_BOX_EXTRA_REPEAT = 2                                                                       # 含小目标帧的额外过采样倍数
MOSAIC_PROB            = 0.5                                                                     # 训练集 mosaic 触发概率
BOX_COUNT_BUCKETS      = (('0', 0, 0, 1), ('1', 1, 1, 3), ('2-3', 2, 3, 5), ('4+', 4, np.inf, 8))  # (桶名, 正框下限, 上限, 复制倍数)


# 按 1% / 99.5% 分位截断并线性归一化到 [0, 1]（float32），原地减下界与裁剪减少中间数组分配
def normalize_image(img):

    img        = np.asarray(img, dtype=np.float32)
    vmin, vmax = np.percentile(img, (1, 99.5))
    dtype      = np.result_type(img, vmin, vmax)
    lo, hi     = dtype.type(vmin), dtype.type(vmax)
    out        = np.subtract(img, lo, dtype=dtype)
    np.clip(out, 0, hi - lo, out=out)

    return np.divide(out, hi - lo + np.float32(1e-8), out=np.empty(np.shape(img), dtype=np.float32), casting='unsafe')


# 过滤负样本占位行和无效框，允许边缘目标的外框跨出图像
def filter_valid_boxes(bboxes):

    if not (isinstance(bboxes, np.ndarray) and bboxes.ndim == 2 and len(bboxes) > 0): return EMPTY_BOXES.copy()
    bboxes = bboxes.astype(np.float64, copy=False)

    return bboxes[np.isfinite(bboxes).all(axis=1) & (bboxes[:, 2] >= 1) & (bboxes[:, 3] >= 1)]


# 计算 CenterNet 自适应高斯半径（heatmap 像素），保证半径内偏移框与真值框 IoU 不低于 min_overlap
def gaussian_radius(h, w, min_overlap=0.7):

    a1, b1, c1 = 1.0, h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1         = (b1 - np.sqrt(max(b1 * b1 - 4 * a1 * c1, 0.0))) / (2 * a1)
    a2, b2, c2 = 4.0, 2 * (h + w), (1 - min_overlap) * w * h
    r2         = (b2 - np.sqrt(max(b2 * b2 - 4 * a2 * c2, 0.0))) / (2 * a2)
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3         = (b3 + np.sqrt(max(b3 * b3 - 4 * a3 * c3, 0.0))) / (2 * a3)

    return max(0.0, min(r1, r2, r3))


# 统计各正框数量桶的帧数，供日志输出
def box_count_summary(df):

    return ', '.join(f"{name}={int(df['box_count'].between(lo, hi).sum())}" for name, lo, hi, _ in BOX_COUNT_BUCKETS)


# 解析逗号分隔的文件名子串与正权重 name=weight
def parse_dataset_weights(spec):

    if not spec or not str(spec).strip(): return {}
    weights = {}
    for item in str(spec).split(','):
        if '=' not in item: raise ValueError(f'dataset_weights 项格式应为 name=weight，收到 {item!r}')
        key, val = item.split('=', 1)
        key      = key.strip()
        weight   = float(val.strip())
        if not key or not np.isfinite(weight) or weight <= 0.0: raise ValueError(f'dataset_weights 权重必须为正有限数：{item!r}')
        weights[key] = weight

    return weights


# 按输入顺序返回文件名命中的第一个分组
def match_source_group(h5_path, group_weights):

    name = os.path.basename(h5_path).lower()
    for key in group_weights:
        if key.lower() in name: return key

    raise ValueError(f'H5 文件 {name} 未匹配到任何 --dataset-weights 分组 {list(group_weights)}')


# 按数据源目标配比与帧内目标权重构建训练集：每个分组先做整遍覆盖，余量按帧权重无偏抽样
def balance_train_sources(train_base, groups, group_weights, base_weights, epoch_samples, seed):

    rng          = np.random.default_rng(seed)
    present      = [key for key in group_weights if (groups == key).any()]
    if not present: raise ValueError(f'没有任何训练样本命中分组 {list(group_weights)}')
    weight_total = sum(group_weights[key] for key in present)
    shares       = {key: group_weights[key] / weight_total for key in present}
    total_target = int(epoch_samples) if int(epoch_samples) > 0 else max(int(math.ceil(int((groups == key).sum()) / shares[key])) for key in present)


    parts, summary = [], []
    for key in present:
        idx    = np.flatnonzero((groups == key).to_numpy())
        quota  = max(1, int(round(total_target * shares[key])))
        w      = base_weights[idx]
        probs  = w / w.sum()
        full   = quota // len(idx)
        rem    = quota - full * len(idx)
        chosen = []
        if full > 0: chosen.append(np.tile(idx, full))
        if rem > 0: chosen.append(rng.choice(idx, size=rem, replace=full > 0, p=probs))
        picked = np.concatenate(chosen)
        parts.append(picked)
        pos_cnt = int(train_base.iloc[picked]['has_annotation'].sum())
        summary.append(f'{key}={len(picked)} ({len(picked) / total_target * 100:.1f}%, pos={pos_cnt}, neg={len(picked) - pos_cnt})')

    merged = np.concatenate(parts)
    rng.shuffle(merged)
    print(f"[Data] Balanced sources (target={total_target}): {' | '.join(summary)}")

    return train_base.iloc[merged].reset_index(drop=True)


# 扫描 data_folder 下全部 .h5，切分 train / val 并对训练集执行过采样或多源配比，返回 (train_df, val_df)
def get_train_val(data_folder, train_ratio=0.8, seed=42, dataset_weights='', epoch_samples=0):

    # 1. 解析数据源配比，逐文件构建帧索引
    h5_files = sorted(os.path.join(data_folder, f) for f in os.listdir(data_folder) if f.endswith('.h5'))
    if not h5_files: raise FileNotFoundError(f'目录下未找到 .h5 文件：{data_folder}')

    parsed_weights = parse_dataset_weights(dataset_weights)
    if parsed_weights: sources = {path: match_source_group(path, parsed_weights) for path in h5_files}
    records = []
    for h5_path in h5_files:
        with h5py.File(h5_path, 'r') as f:
            total_images = int(f['images'].shape[0])
            all_ann      = f['annotations'][:, :5]
            if 'original_slice' not in f: raise KeyError(f'{h5_path} 缺少 original_slice，无法安全分组切分')
            original_slices = np.asarray(f['original_slice'][:]).reshape(-1)
            if len(original_slices) != total_images: raise ValueError(f'{h5_path} original_slice 长度 {len(original_slices)} 与 images 长度 {total_images} 不一致')

        all_ann = all_ann[np.argsort(all_ann[:, 0], kind='stable')]
        offsets = np.searchsorted(all_ann[:, 0], np.arange(total_images + 1))
        for img_idx in range(total_images):
            bboxes = filter_valid_boxes(all_ann[offsets[img_idx]:offsets[img_idx + 1], 1:])
            records.append({
                'h5_path'              : h5_path,
                'img_idx'              : int(img_idx),
                'bboxes'               : bboxes,
                'box_count'            : int(len(bboxes)),
                'has_annotation'       : len(bboxes) > 0,
                'min_box_size'         : float(np.sqrt(bboxes[:, 2] * bboxes[:, 3]).min()) if len(bboxes) else float('inf'),
                'original_slice'       : int(original_slices[img_idx]),
                'split_group'          : (h5_path, int(original_slices[img_idx])),
            })
    df = pd.DataFrame(records)

    # 2. 随机排列物理场景，选择最接近目标图像比例的分组边界
    if not 0.0 < train_ratio < 1.0: raise ValueError(f'train_ratio 须在 (0, 1) 内，当前 {train_ratio}')
    groups = df['split_group'].drop_duplicates().tolist()
    if len(groups) < 2: raise ValueError('至少需要两个物理 scene 分组以划分 train/val，请检查 original_slice')
    group_sizes      = df.groupby('split_group', sort=False).size().to_dict()
    groups           = [groups[index] for index in np.random.default_rng(seed).permutation(len(groups))]
    cumulative_sizes = np.cumsum([group_sizes[group] for group in groups])
    split_idx        = min(range(1, len(groups)), key=lambda index: abs(cumulative_sizes[index - 1] - len(df) * train_ratio))
    train_groups     = set(groups[:split_idx])
    train_base       = df[df['split_group'].isin(train_groups)].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_df           = df[~df['split_group'].isin(train_groups)].sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # 3. 仅对训练集执行多源配比抽样或默认正框/小目标过采样
    has_small = (train_base['min_box_size'] < SMALL_BOX_SIZE_THR).to_numpy()
    repeats   = np.ones(len(train_base), dtype=np.int64)
    for _, lo, hi, repeat in BOX_COUNT_BUCKETS:
        repeats[train_base['box_count'].between(lo, hi).to_numpy()] = repeat
    repeats *= np.where(has_small, SMALL_BOX_EXTRA_REPEAT, 1)
    if parsed_weights:
        groups   = train_base['h5_path'].map(sources)
        train_df = balance_train_sources(train_base, groups, parsed_weights, repeats, epoch_samples, seed)
    else:
        train_df = train_base.loc[train_base.index.repeat(repeats)]
        if int(epoch_samples) > 0 and len(train_df) != int(epoch_samples):
            train_df = train_df.sample(n=int(epoch_samples), replace=len(train_df) < int(epoch_samples), random_state=seed).reset_index(drop=True)
        else:
            train_df = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    train_pos = int(train_df['has_annotation'].sum())
    val_pos   = int(val_df['has_annotation'].sum())
    print(f'[Data] Repeat: box-count 0:1, 1:3, 2-3:5, 4+:8  |  small-box (<{SMALL_BOX_SIZE_THR:g}px) extra x{SMALL_BOX_EXTRA_REPEAT}')
    print(f'[Data] Train box-count before->after: [{box_count_summary(train_base)}] -> [{box_count_summary(train_df)}]')
    print(f"[Data] Train small-box frames before->after: {int(has_small.sum())} -> {int((train_df['min_box_size'] < SMALL_BOX_SIZE_THR).sum())}")
    print(f"[Data] Scene groups: train={train_base['split_group'].nunique()} | val={val_df['split_group'].nunique()}")
    print(
        f'[Data] Train: {len(train_df)} ({train_pos} pos / {len(train_df) - train_pos} neg) | '
        f'Val: {len(val_df)} ({val_pos} pos / {len(val_df) - val_pos} neg)'
    )

    return train_df, val_df


# CenterNet H5 数据集：产出 img / hm / reg_mask / ind / offset / gt_centers / meta，按 worker 缓存 H5 句柄
class H5CenterNetDataset(torch.utils.data.Dataset):

    KP_PER_BOX = 5  # 每个框跟踪 5 个关键点：中心 + 4 个角点

    def __init__(self, dataframe, imgsz=512, down_ratio=4, max_objs=128, center_radius=3, val=False):

        self.dataframe   = dataframe.reset_index(drop=True)
        self.imgsz       = int(imgsz)
        self.down_ratio  = int(down_ratio)
        self.output_size = self.imgsz // self.down_ratio
        self.max_objs    = int(max_objs)
        self.min_radius  = max(int(center_radius), 1)
        self.val         = bool(val)
        self.mosaic_prob = 0.0 if self.val else MOSAIC_PROB
        self.h5_files    = {}
        self.h5_paths    = self.dataframe['h5_path'].tolist()
        self.img_indices = self.dataframe['img_idx'].tolist()
        self.boxes       = self.dataframe['bboxes'].tolist()

        geometric = [
            A.Affine(
                scale={'x': (0.55, 1.8), 'y': (0.55, 1.8)},
                translate_percent={'x': (-0.06, 0.06), 'y': (-0.06, 0.06)},
                rotate=(-12, 12), keep_ratio=False, p=0.7,
            ),
            A.HorizontalFlip(p=0.25),
            A.VerticalFlip(p=0.25),
            A.Resize(height=self.imgsz, width=self.imgsz, p=1.0),
        ]
        pixel = [
            A.Downscale(scale_range=(0.6, 0.9), p=0.15),
            A.OneOf([A.GaussNoise(std_range=(0, 0.10), p=1), A.GaussianBlur(blur_limit=3, p=1), A.MotionBlur(blur_limit=3, p=1)], p=0.25),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.35),
            A.CoarseDropout(num_holes_range=(1, 6), hole_height_range=(8, 32), hole_width_range=(8, 32), fill=0, p=0.25),
        ]
        self.geometric_aug = A.Compose(geometric, keypoint_params=A.KeypointParams('xy', remove_invisible=False))
        self.pixel_aug     = A.Compose(pixel)

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, idx):

        img, bboxes = self.load_mosaic(idx) if not self.val and random.random() < self.mosaic_prob else self.load_single(idx)
        bboxes      = filter_valid_boxes(bboxes)
        img         = normalize_image(img)
        if not self.val: img, bboxes = self.augment(img, bboxes)
        img = normalize_image(img)

        hm, reg_mask, ind, offset = self.build_targets(bboxes)
        centers                   = np.stack([bboxes[:, 0] + bboxes[:, 2] / 2.0, bboxes[:, 1] + bboxes[:, 3] / 2.0], axis=1)
        inside                    = (centers[:, 0] >= 0) & (centers[:, 0] < self.imgsz) & (centers[:, 1] >= 0) & (centers[:, 1] < self.imgsz)

        return {
            'img'          : torch.from_numpy(img).float().unsqueeze(0).contiguous(),
            'hm'           : torch.from_numpy(hm).float(),
            'reg_mask'     : torch.from_numpy(reg_mask).float(),
            'ind'          : torch.from_numpy(ind).long(),
            'offset'       : torch.from_numpy(offset).float(),
            'gt_centers'   : torch.from_numpy(centers[inside].astype(np.float32)).float(),
            'meta'         : {'h5_path': self.h5_paths[idx], 'img_idx': int(self.img_indices[idx])},
        }

    # 读取单帧原图及其标注框，按 worker 缓存 H5 文件句柄
    def load_single(self, idx):

        bboxes = self.boxes[idx].copy()
        path   = self.h5_paths[idx]
        if path not in self.h5_files: self.h5_files[path] = h5py.File(path, 'r')

        return self.h5_files[path]['images'][self.img_indices[idx]].astype(np.float32, copy=False), bboxes

    # mosaic 拼图：采用单轴最多压缩 2 倍的 2x2（70%）或 1x2 / 2x1（30%）布局，避免 1x5 极端单轴挤压抹掉 1 像素细脉冲
    def load_mosaic(self, idx):

        r_mode = np.random.rand()
        if r_mode < 0.70:
            rows, cols = 2, 2
        elif r_mode < 0.85:
            rows, cols = 1, 2
        else:
            rows, cols = 2, 1
        comb_num = rows * cols

        n = len(self.dataframe)
        while True:
            other = np.random.randint(0, n, comb_num - 1)
            if n < comb_num or len(np.unique(other)) == len(other): break
        imgs, boxes_list = zip(*(self.load_single(i) for i in np.append([idx], other)))

        imgsz, canvas, bbox_data = self.imgsz, np.zeros((self.imgsz * rows, self.imgsz * cols), dtype=np.float32), []
        for i in range(comb_num):
            r, c = divmod(i, cols)
            canvas[imgsz * r:imgsz * (r + 1), imgsz * c:imgsz * (c + 1)] = normalize_image(imgs[i])
            if len(boxes_list[i]):
                b        = boxes_list[i]
                b[:, 0] += imgsz * c
                b[:, 1] += imgsz * r
                bbox_data.append(b)
        boxes             = np.vstack(bbox_data) if bbox_data else EMPTY_BOXES.copy()
        boxes[:, [0, 2]] /= cols
        boxes[:, [1, 3]] /= rows

        blocks, out = canvas.reshape(imgsz, rows, imgsz, cols), None
        for r in range(rows):
            row_sum = blocks[:, r, :, 0].copy()
            for c in range(1, cols): row_sum += blocks[:, r, :, c]
            out = row_sum if out is None else np.add(out, row_sum, out=out)

        return np.divide(out, np.float32(rows * cols), out=out), boxes

    # 用 5 个关键点跟踪每个框通过几何增强（防越界裁剪带偏真值中心），再执行像素增强
    def augment(self, img, bboxes):

        # 保留不可见关键点，按输入顺序每五点重建一个框
        keypoints = []
        for x, y, w, h in bboxes:
            keypoints.extend([(x + w / 2.0, y + h / 2.0), (x, y), (x + w, y), (x + w, y + h), (x, y + h)])
        augmented = self.geometric_aug(image=img, keypoints=keypoints)
        img_out   = self.pixel_aug(image=augmented['image'])['image']
        boxes     = []
        for points in np.asarray(augmented['keypoints']).reshape(-1, self.KP_PER_BOX, 2):
            cx, cy = points[0]
            if not (0.0 <= cx < self.imgsz and 0.0 <= cy < self.imgsz): continue
            w, h = np.maximum(np.ptp(points[1:], axis=0), 1.0)
            boxes.append([cx - w / 2.0, cy - h / 2.0, w, h])

        return img_out, np.array(boxes, dtype=np.float64) if boxes else EMPTY_BOXES.copy()

    # 将 4 列框转换为 CenterNet 监督目标 (hm, reg_mask, ind, offset)
    def build_targets(self, bboxes):

        out      = self.output_size
        hm       = np.zeros((1, out, out), dtype=np.float32)
        reg_mask = np.zeros((self.max_objs,), dtype=np.float32)
        ind      = np.zeros((self.max_objs,), dtype=np.int64)
        offset   = np.zeros((self.max_objs, 2), dtype=np.float32)
        n        = 0
        for x, y, w, h in bboxes / self.down_ratio:
            cx, cy = x + w / 2.0, y + h / 2.0
            if not (0 <= cx < out and 0 <= cy < out): continue
            radius                   = max(int(round(gaussian_radius(max(h, 1.0), max(w, 1.0)))), self.min_radius)
            gx, gy                   = int(cx), int(cy)
            yy, xx                   = np.ogrid[-radius:radius + 1, -radius:radius + 1]
            gaussian                 = np.exp(-(xx * xx + yy * yy) / (2 * ((2 * radius + 1) / 6.0) ** 2))
            gaussian[gaussian < np.finfo(gaussian.dtype).eps] = 0
            left, right, top, bottom = min(gx, radius), min(out - gx, radius + 1), min(gy, radius), min(out - gy, radius + 1)
            window                   = hm[0, gy - top:gy + bottom, gx - left:gx + right]
            np.maximum(window, gaussian[radius - top:radius + bottom, radius - left:radius + right], out=window)

            ind[n]      = gy * out + gx
            offset[n]   = (cx - gx, cy - gy)
            reg_mask[n] = 1.0
            n          += 1
            if n >= self.max_objs: break

        return hm, reg_mask, ind, offset

    def close(self):

        for h5f in self.h5_files.values():
            with suppress(Exception):
                h5f.close()
        self.h5_files.clear()

    def __del__(self):

        self.close()


# 将样本字典列表组装为 batch 字典；变长字段 gt_centers / meta 保持为列表
def centernet_collate_fn(batch):

    return {
        'img'          : torch.stack([b['img'] for b in batch]),
        'hm'           : torch.stack([b['hm'] for b in batch]),
        'reg_mask'     : torch.stack([b['reg_mask'] for b in batch]),
        'ind'          : torch.stack([b['ind'] for b in batch]),
        'offset'       : torch.stack([b['offset'] for b in batch]),
        'gt_centers'   : [b['gt_centers'] for b in batch],
        'meta'         : [b['meta'] for b in batch],
    }

# fmt: on
