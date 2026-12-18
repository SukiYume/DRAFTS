# fmt: off

# Binary burst 分类器的 H5 数据集与数据增强。
#   1. build_catalog：读取 True_*.h5 / False_*.h5，每个文件含 images / labels / idx / names 与可选 sources；label 1 为正样本，0 为负样本，同一 (文件, idx) 去重。
#   2. get_train_val：先按 label 分层切分 train / val，再仅对训练集过采样（新 True_LPT x6，负样本 x2，其余 x1），验证集不重复。
#   3. BurstDataset：训练时一半概率 max-mixup、一半概率随机拼图，预处理阶段按概率叠加 9 种合成干扰，随后随机旋转与翻转。
#   4. 预处理：+1 后按频率列除以时间均值去基线，再按对称分位截断（验证 5%，训练 0~20% 随机）并归一化到 [0, 1]。
# 使用：binary_train.py、binary_infer.py 与 visual_data.ipynb 调用本模块。

import os, re
from contextlib import suppress

import h5py
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from skimage.transform import resize
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset
from torchvision import transforms

POSITIVE_H5_FILES = ('True_FRB.h5', 'True_LPT.h5')
NEGATIVE_H5_FILES = ('False_FRB.h5', 'False_LPT.h5', 'False_FRB20240114A.h5')


# 将 H5 中的字符串字段统一解码为 Python str 数组
def decode_array(values):

    return np.asarray([value.decode('utf-8', errors='ignore') if isinstance(value, bytes) else str(value) for value in values])


# 扫描 root_path 下约定的 H5 文件，合并并按 sample_key 去重；repeat 列记录训练集过采样倍数
def build_catalog(root_path='./Data/'):

    root_path = os.path.normpath(root_path)
    records   = []
    for filename in POSITIVE_H5_FILES + NEGATIVE_H5_FILES:
        h5_path = os.path.join(root_path, filename)
        if not os.path.exists(h5_path):
            print(f'[Data] Skip missing file: {h5_path}')
            continue
        with h5py.File(h5_path, 'r') as f:
            names   = decode_array(f['names'][...])
            labels  = f['labels'][...].astype(np.int64)
            idxs    = f['idx'][...].astype(np.int64)
            sources = decode_array(f['sources'][...]) if 'sources' in f else np.array([''] * len(names))
        for i, name in enumerate(names):
            # True_LPT 中以 YYYYMMDD-(02|05|10) 开头且 source 非 True_LPT_Old 的样本为新 LPT，按 6 倍过采样
            if filename == 'True_LPT.h5':
                repeat = 6 if re.match(r'^\d{8}-(02|05|10)', name) and sources[i] != 'True_LPT_Old' else 1
            else:
                repeat = 2 if filename in NEGATIVE_H5_FILES else 1
            records.append({
                'h5_file'    : h5_path,
                'local_idx'  : int(idxs[i]),
                'name'       : name,
                'label'      : int(labels[i]),
                'source'     : sources[i],
                'repeat'     : int(repeat),
                'sample_key' : f'{filename}:{int(idxs[i])}',  # 去重键
            })

    if not records: raise FileNotFoundError(f'目录中未找到约定的二分类 H5 文件：{root_path}')

    catalog = pd.DataFrame(records).drop_duplicates(subset=['sample_key']).reset_index(drop=True)
    print(f"[Data] Unique samples: {len(catalog)} | Positive: {int((catalog['label'] == 1).sum())}, Negative: {int((catalog['label'] == 0).sum())}")

    return catalog


# 按 label 分层切分 train / val，切分后再按 repeat 过采样训练集以避免跨集泄漏
def get_train_val(root_path='./Data/', train_ratio=0.8, seed=42):

    catalog          = build_catalog(root_path)
    train_df, val_df = train_test_split(catalog, train_size=train_ratio, shuffle=True, stratify=catalog['label'], random_state=seed)
    train_df         = train_df.reset_index(drop=True)

    parts = []
    for repeat, group in train_df.groupby('repeat', sort=True):
        parts.extend([group] * int(repeat))
    repeated = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_df   = val_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    print(f"[Data] Train label count before repeat: {train_df['label'].value_counts().to_dict()}")
    print(f"[Data] Train label count after  repeat: {repeated['label'].value_counts().to_dict()}")
    print('[Data] Repeat schedule: new True_LPT x6, negatives x2, others x1; validation not repeated')
    print(f'[Data] Train rows: {len(repeated)} | Val rows: {len(val_df)}')

    return repeated, val_df


# H5 二分类数据集：训练模式做 mixup/拼图、合成干扰与几何增强，验证模式只加载单图并按 worker 缓存 H5 句柄
class BurstDataset(Dataset):

    def __init__(self, data, val=False):

        self.cat      = data.reset_index(drop=True)
        self.val      = bool(val)
        self.h5_files = {}
        self.trans    = transforms.Compose([transforms.RandomRotation(25), transforms.RandomVerticalFlip(p=0.5), transforms.RandomHorizontalFlip(p=0.5)])

    def __len__(self):

        return len(self.cat)

    def __getitem__(self, idx):

        if self.val:
            x, y = self.load_single(idx)
        else:
            x, y = self.mixup(idx) if np.random.rand() > 0.5 else self.random_comb(idx)
        x = torch.from_numpy(x[None, :, :].astype(np.float32))  # (1, H, W)
        if not self.val: x = self.trans(x)

        return x, torch.tensor(y, dtype=torch.long)

    # 读取单帧并去基线归一化，返回 (图像, label)
    def load_single(self, row_id):

        row = self.cat.loc[int(row_id)]
        if row['h5_file'] not in self.h5_files: self.h5_files[row['h5_file']] = h5py.File(row['h5_file'], 'r')
        data    = self.h5_files[row['h5_file']]['images'][int(row['local_idx'])].copy()
        exp_cut = 5 if self.val else np.random.rand() * 20
        if not self.val and np.random.rand() > 0.5: data = self.add_noise(data)
        data        = data + 1.0
        data       /= np.mean(data, axis=0)
        vmin, vmax  = np.nanpercentile(data, [exp_cut, 100 - exp_cut])
        data        = np.clip(data, vmin, vmax)

        return (data - data.min()) / (data.max() - data.min() + 1e-8), int(row['label'])

    # max-mixup：当前帧与随机另一帧逐像素取最大值，标签取按位或
    def mixup(self, idx):

        if len(self.cat) < 2: return self.load_single(idx)
        x1, y1 = self.load_single(idx)
        x2, y2 = self.load_single(np.random.choice(np.delete(np.arange(len(self.cat)), idx)))

        return np.max([x1, x2], axis=0), y1 | y2

    # 随机拼图：选 2~5 帧按 2x2 / 1xn / nx1 拼接后块平均回 512x512，任一为正则标签为 1
    def random_comb(self, idx):

        comb_num = min(np.random.randint(1, 6), len(self.cat))
        if comb_num == 1: return self.load_single(idx)

        other        = np.random.choice(np.delete(np.arange(len(self.cat)), idx), comb_num - 1, replace=False)
        imgs, labels = zip(*(self.load_single(int(i)) for i in np.append([idx], other)))
        if comb_num == 4 and np.random.rand() > 0.5:
            rows, cols = 2, 2
        elif np.random.rand() > 0.5:
            rows, cols = 1, comb_num
        else:
            rows, cols = comb_num, 1

        canvas = np.zeros((512 * rows, 512 * cols), dtype=np.float32)
        for i in range(rows * cols):
            r, c = divmod(i, cols)
            canvas[512 * r:512 * (r + 1), 512 * c:512 * (c + 1)] = imgs[i]

        return canvas.reshape(512, rows, 512, cols).mean(axis=(1, 3)), 1 if any(label == 1 for label in labels) else 0

    # 合成假信号（仅训练）：9 种干扰按各自概率叠加，幅度均相对原图最值 dmax / dmin
    def add_noise(self, data):

        dmax, dmin = data.max(), data.min()

        # 1. 70%：插入纵向零带后缩回 512x512，模拟通道缺失
        if np.random.rand() > 0.3:
            start  = np.random.randint(0, 512)
            length = np.random.randint(10, 200)
            data   = resize(np.insert(data, start, np.zeros((length, 512)), axis=1), (512, 512))

        # 2. 20%：向左下方画若干斜线，模拟斜条纹 RFI
        if np.random.rand() > 0.8:
            for _ in range(np.random.randint(1, 5)):
                start = np.random.randint(0, 512)
                slope = np.random.rand() * 5 + 0.5
                for j in range(start):
                    data[start - j:start + np.random.randint(1, 10) - j, int(511 - j / slope)] = np.random.rand() * dmax / 2 + np.random.rand() + dmax / 100

        # 3. 60%：按 DM 50~1050 延迟曲线写入色散轨迹，构造类真信号干扰
        if np.random.rand() > 0.4:
            dm    = np.random.rand() * 1000 + 50
            freq  = np.linspace(1000, 1500, 512)
            delay = (4.15 * dm * (freq ** -2 - freq.max() ** -2) * 1e3 / (49.152 * 1e-6) / 8).astype(np.int64)
            for _ in range(np.random.randint(1, 8)):
                insert_start = np.random.randint(0, int(np.max(delay)))
                length       = np.random.randint(2, 20)
                single_delay = -delay[::-1] + insert_start
                for j in range(512):
                    if 0 <= single_delay[j] <= 511:
                        data[single_delay[j]:single_delay[j] + length, 511 - j] = np.random.rand() * dmax / 2 + np.random.rand() + dmax / 100

        # 4. 60%：在局部频段按等距时间块写入亮斑，模拟周期脉冲
        if np.random.rand() > 0.4:
            for _ in range(np.random.randint(1, 5)):
                period       = np.random.randint(1, 10)
                insert_start = np.random.randint(0, 512)
                length       = np.random.randint(1, 10)
                for j in range(period):
                    xs = np.random.randint(512 // period * j, 512 // period * (j + 1))
                    xl = np.random.randint(512 // period // 5, 512 // period // 3 * 2)
                    data[xs:xs + xl, insert_start:insert_start + length] = np.random.rand(
                        np.min([512 - xs, xl]),
                        np.min([512 - insert_start, length]),
                    ) * 0.5 + dmax

        # 5. 40%：在梯形区域内密集画斜线，模拟连续斜纹干扰
        if np.random.rand() > 0.6:
            start  = np.random.randint(0, 512)
            length = np.random.randint(10, 100)
            slope  = np.random.rand() * 5 + 0.5
            for _ in range(np.random.randint(1, 512)):
                xs = np.random.randint(1, 512)
                xl = np.random.randint(1, length)
                for k in range(xl):
                    if xs + k <= 511 and int(start + k / slope) <= 511: data[xs + k, int(start + k / slope)] = np.random.rand() * dmax * 2

        # 6. 30%：若干列乘以线性渐变，模拟通道增益漂移
        if np.random.rand() > 0.7:
            for _ in range(np.random.randint(1, 5)):
                start  = np.random.randint(0, 512)
                length = np.random.randint(1, 10)
                y      = interp1d([0, 511], [(np.random.rand() * 5 + 0.5) * dmax, (np.random.rand() * 5 + 0.5) * dmin])(np.arange(0, 512))
                if np.random.rand() < 0.5: y = y[::-1]
                data[:, start:start + length] = data[:, start:start + length] * y[:, np.newaxis]

        # 7. 80%：在窄频段随机时刻写入孤立亮像素，模拟尖刺 RFI
        if np.random.rand() > 0.2:
            num    = np.random.randint(10, 200)
            start  = np.random.randint(0, 512)
            length = np.random.randint(1, 10)
            for _ in range(num):
                xs = np.random.randint(0, 512)
                data[xs, min(511, start + np.random.randint(0, length))] = (np.random.rand() * 10 + 1) * dmax

        # 8. 70%：全图随机撒孤立亮点，模拟脉冲式椒盐噪声
        if np.random.rand() > 0.3:
            for _ in range(np.random.randint(10, 200)):
                data[np.random.randint(0, 512), np.random.randint(0, 512)] = (np.random.rand() * 10 + 1) * dmax

        # 9. 60%：整图乘 |N(1, 0.2)| 乘法噪声，模拟整体增益抖动
        if np.random.rand() > 0.4: data = data * np.abs(np.random.normal(loc=1, scale=0.2, size=(512, 512)))

        return data

    def close(self):

        for h5f in self.h5_files.values():
            with suppress(Exception):
                h5f.close()
        self.h5_files.clear()

    def __del__(self):

        self.close()

# fmt: on
