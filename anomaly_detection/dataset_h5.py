# fmt: off

# 异常检测 HDF5 数据集与数据增强：读取归一化后的 (512, 512) 时频图切片及连续相邻切片对。
#   1. decode_names / validate_h5：统一校验 HDF5 字段完整性并解码 UTF-8 源路径。
#   2. DataAugmentation：对二维 (时间, 频率) 切片做翻转、加噪、时间循环平移与频率掩膜增强。
#   3. H5RadioDataset：按索引读取单个切片，可选返回源文件路径、下采样倍率与切片序号。
#   4. H5PairDataset：按同一文件、同一倍率且 slice_idx 严格递增 1 配对连续切片 (x[t-1], x[t])。
# 使用：train_ddp.py、run_inference.py、extract_latents.py 调用本模块的数据集、增强与解码函数。

import os
from contextlib import suppress

import h5py
import numpy as np

import torch
from torch.utils.data import Dataset

REQUIRED_DATASETS = {'images', 'names', 'down_time', 'slice_idx'}


# 将 HDF5 中读取的原始路径数组统一解码为 Python 字符串数组
def decode_names(names_raw):

    return np.asarray([value.decode('utf-8') if isinstance(value, bytes) else str(value) for value in names_raw])


# 校验 HDF5 文件是否包含必需数据集且形状一致，返回总样本数
def validate_h5(h5):

    missing = REQUIRED_DATASETS.difference(h5.keys())
    if missing: raise ValueError(f'HDF5 缺少必需数据集：{sorted(missing)}')

    n_total = h5['images'].shape[0]
    if h5['images'].shape[1:] != (512, 512): raise ValueError(f'images 形状应为 (N, 512, 512)，当前 {h5["images"].shape}')
    if any(h5[key].shape[0] != n_total for key in REQUIRED_DATASETS): raise ValueError('HDF5 各数据集样本数不一致')

    return n_total


# 二维 (时间, 频率) 时频图数据增强，支持通过重置 numpy 随机状态在相邻切片对上同步应用
class DataAugmentation:

    def __init__(self, flip_time=True, flip_freq=False, noise_std=0.02, time_shift=0.1, freq_mask_prob=0.03):

        self.flip_time      = flip_time
        self.flip_freq      = flip_freq
        self.noise_std      = noise_std
        self.time_shift     = time_shift
        self.freq_mask_prob = freq_mask_prob

    def __call__(self, data):

        data = np.asarray(data, dtype=np.float32)
        if data.ndim != 2: raise ValueError(f'期望二维 (时间, 频率) 数组，当前形状 {data.shape}')

        if self.flip_time and np.random.random() > 0.5: data = np.flip(data, axis=0).copy()
        if self.flip_freq and np.random.random() > 0.5: data = np.flip(data, axis=1).copy()

        if self.noise_std > 0:
            noise = np.random.randn(*data.shape).astype(np.float32)
            data  = data + noise * self.noise_std

        if self.time_shift > 0:
            max_shift = int(self.time_shift * data.shape[0])
            if max_shift > 0:
                shift = np.random.randint(-max_shift, max_shift + 1)
                if shift: data = np.roll(data, shift, axis=0)

        if self.freq_mask_prob > 0:
            mask = np.random.random(data.shape[1]) < self.freq_mask_prob
            if mask.any():
                data          = data.copy()
                data[:, mask] = 0.0

        return np.clip(data, 0.0, 1.0).astype(np.float32, copy=False)


# 单切片 HDF5 数据集：延迟打开文件句柄以兼容多进程 DataLoader
class H5RadioDataset(Dataset):

    def __init__(self, h5_path, indices=None, transform=None, return_meta=False):

        if not os.path.isfile(h5_path): raise FileNotFoundError(f'HDF5 不存在：{h5_path}')

        self.h5_path     = h5_path
        self.transform   = transform
        self.return_meta = return_meta
        self.h5          = None

        with h5py.File(h5_path, 'r') as h5:
            n_total = validate_h5(h5)

        self.indices = np.arange(n_total, dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64).reshape(-1)
        if self.indices.size == 0: raise ValueError('数据集中没有样本')
        if self.indices.min() < 0 or self.indices.max() >= n_total: raise IndexError('样本索引超出 HDF5 范围')

    def get_h5(self):

        if self.h5 is None: self.h5 = h5py.File(self.h5_path, 'r')

        return self.h5

    def __del__(self):

        if self.h5 is not None:
            with suppress(Exception):
                self.h5.close()

    def __len__(self):

        return self.indices.size

    def __getitem__(self, idx):

        h5         = self.get_h5()
        source_idx = int(self.indices[idx])
        data       = h5['images'][source_idx].astype(np.float32)
        data       = self.transform(data) if self.transform is not None else np.clip(data, 0.0, 1.0).astype(np.float32, copy=False)
        tensor     = torch.from_numpy(data).unsqueeze(0)

        if not self.return_meta: return tensor

        name_raw = np.asarray(h5['names'][source_idx]).reshape(-1)[0]
        name     = name_raw.decode('utf-8') if isinstance(name_raw, bytes) else str(name_raw)
        meta     = {
            'name'      : name,
            'down_time' : int(np.asarray(h5['down_time'][source_idx]).reshape(-1)[0]),
            'slice_idx' : int(np.asarray(h5['slice_idx'][source_idx]).reshape(-1)[0]),
        }

        return tensor, meta


# 连续切片对 HDF5 数据集：返回同一 FITS、同一倍率下 slice_idx 严格相差 1 的 (x[t-1], x[t])
class H5PairDataset(Dataset):

    def __init__(self, h5_path, down_time_list=None, transform=None):

        if not os.path.isfile(h5_path): raise FileNotFoundError(f'HDF5 不存在：{h5_path}')

        self.h5_path   = h5_path
        self.transform = transform
        self.h5        = None

        with h5py.File(h5_path, 'r') as h5:
            n_total   = validate_h5(h5)
            names_raw = np.asarray(h5['names'][:]).reshape(-1)
            down_time = np.asarray(h5['down_time'][:], dtype=np.int32).reshape(-1)
            slice_idx = np.asarray(h5['slice_idx'][:], dtype=np.int32).reshape(-1)

        names      = decode_names(names_raw)
        valid_idx  = np.arange(n_total, dtype=np.int64) if down_time_list is None else np.flatnonzero(np.isin(down_time, down_time_list))
        order      = np.lexsort((slice_idx[valid_idx], down_time[valid_idx], names[valid_idx]))
        sorted_idx = valid_idx[order]

        self.pairs = []
        for previous, current in zip(sorted_idx[:-1], sorted_idx[1:], strict=True):
            if names[previous] == names[current] and down_time[previous] == down_time[current] and slice_idx[current] == slice_idx[previous] + 1:
                self.pairs.append((int(previous), int(current)))

        if not self.pairs: raise ValueError('过滤后没有可用的连续切片对')
        self.source_names = np.asarray([names[current] for _, current in self.pairs])

    def get_h5(self):

        if self.h5 is None: self.h5 = h5py.File(self.h5_path, 'r')

        return self.h5

    def __del__(self):

        if self.h5 is not None:
            with suppress(Exception):
                self.h5.close()

    def __len__(self):

        return len(self.pairs)

    def __getitem__(self, idx):

        h5                = self.get_h5()
        previous, current = self.pairs[idx]
        x_previous        = h5['images'][previous].astype(np.float32)
        x_current         = h5['images'][current].astype(np.float32)

        if self.transform is not None:
            random_state = np.random.get_state()
            x_previous   = self.transform(x_previous)
            np.random.set_state(random_state)  # 复用同一随机状态，确保相邻两帧接受相同的空间/掩膜变换
            x_current    = self.transform(x_current)
        else:
            x_previous = np.clip(x_previous, 0.0, 1.0).astype(np.float32, copy=False)
            x_current  = np.clip(x_current, 0.0, 1.0).astype(np.float32, copy=False)

        return torch.from_numpy(x_previous).unsqueeze(0), torch.from_numpy(x_current).unsqueeze(0)

# fmt: on
