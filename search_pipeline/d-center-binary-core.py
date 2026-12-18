# fmt: off

# 本文件与 injection_benchmark/search_runtime/d-center-binary-core.py 逐字同步。
# 两阶段单脉冲搜索核心：原始时间 / 频率分辨率 GPU 消色散 + CenterNet 检测 + binary 分类，由 d-center-binary-gate*.py 加载。
# 每个搜索 block 的流程（process_fits_list）：
#   1. 读盘：输入窗口 = 负 DM 余量 + 搜索 block + 正 DM 余量；后台线程把原始整数读入页锁定内存（2-bit 保持打包），重叠文件只读一次盘。
#   2. 上传：GPU 上解包成 uint16 总强度；与上一窗口重叠的文件在显存内前移复用（upload_window）。
#   3. RFI：带通归一化后用双尺度有界方差屏蔽整道，用多子带同步性检测屏蔽整格（rfi_mask_gpu）。
#   4. 消色散：坏通道取 0，坏时间格换成同一细通道随机干净时刻的真实采样，输出全带 / 低半带 / 高半带三幅 DM-time（d_dm_time_g）。
#   5. 检测：DM 方向每 2 个 trial 平均，每 1024 个 trial 一张 512×512 检测图，分位数归一化后送 CenterNet。
#   6. 分类：候选生成原始与 RFI 掩码两张消色散 cutout，binary 分类器两次都通过才提交后台保存 JPG / NPY / manifest（classify_dual_batch、save_output）。
# 性能：原始数据只上传一次；窗口和按 (freq, r, q) 存放，消色散直接累加窗口和，没有前缀和相减的 float32 抵消误差；
# 时移预先拆成 (s // R, s % R)，hot loop 内没有整数除法；CuPy <-> PyTorch 经 DLPack 零拷贝。

import os, json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import cupy as cp
from astropy.io import fits

import cv2
import seaborn  # noqa: F401  导入时注册 mako 色表
import matplotlib.pyplot as plt
plt.style.use('default')
cv2.setNumThreads(4)

import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # gate 通过 core.device 选择模型设备

# 常量
DM_TRIALS_PER_CHUNK    = 1024                                                    # 每张检测图的 DM trial 数：DM 轴 512 像素，每像素平均 2 个 trial
SEARCH_TIME_UNIT_US    = 49.152                                                  # 搜索时间分辨率 = 49.152 us × time_factor
RFI_TIME_RESOLUTION_US = 393.216                                                 # RFI 统计时间格，与 time_factor 无关
DISPERSION_CONSTANT    = 4.15e3                                                  # 色散延迟 Δt (s) = 4.15e3 × DM × (f_lo^-2 - f_hi^-2)，频率以 MHz 计
FITS_ERRORS            = (OSError, ValueError, KeyError, IndexError, TypeError)  # 读取失败时整个文件按补齐段处理


# 搜索配置：gate 及其 wrapper 用关键字构造。DM 单位 pc cm^-3，搜索区间 [dm_min, dm_min + dm_range)，trial 数
# dm_range / dm_step 必须是 1024 的整数倍；RFI 的 *_sigma 均为稳健标准差 1.4826 × MAD 的倍数
@dataclass
class ProcessConfig:

    # DM 网格与检测
    dm_min                    : float = 0.0
    dm_range                  : float = 4096.0
    dm_step                   : float = 1.0
    dm_threshold              : float = 50.0   # 只保留 DM 高于该值的候选
    block_size                : int   = 8192   # 每张检测图的搜索采样数（512 的整数倍）
    det_prob                  : float = 0.45   # CenterNet 置信度阈值
    section_num               : int   = 5      # gate 切分任务用，core 不读取
    time_factor               : float = 8.0    # 搜索时间分辨率 = 49.152 us × time_factor
    # binary 分类
    class_block_size          : int   = 512    # cutout 的搜索采样数
    class_threshold           : float = 0.5    # 原始与掩码切片的正类概率都须严格大于该值
    classifier_batch_size     : int   = 64
    # 性能
    prefix_channel_chunk      : int   = 512    # 每轮窗口和覆盖的细通道数
    fits_prefetch_workers     : int   = 2      # FITS 读取线程数兼窗口外预读深度
    # RFI
    rfi_filter                 : bool  = True
    rfi_channel_sigma          : float = 10.0   # 双尺度有界方差相对两遍局域平滑带通的稳健偏离阈值（上侧 + 死通道）
    rfi_channel_max_time_bins  : int   = 4096   # 慢变尺度有界方差时间方向压缩到的最多点数；另在不压缩的统计分辨率上再判一次
    rfi_zero_dm_filter         : bool  = False  # 多子带零 DM 检测，确认干扰后替换全频带
    rfi_zero_dm_sigma          : float = 5.5    # 子带两端滑动箱的联合触发阈值
    # 输出
    save_npy                  : bool  = True
    save_plot                 : bool  = True
    save_manifest             : bool  = True
    manifest_name             : str   = 'candidate_manifest.jsonl'
    verbose                   : bool  = False


# 观测参数（模块级全局量）由 read_obs_params 按首个 FITS 头写入，后续步骤直接使用：
#   freq               (NCHAN,) float32 升序频率 (MHz)；reverse_freq 为 True 时解码翻转频率轴
#   nchan              细通道数 NCHAN；down_freq_rate = NCHAN / 512，即每个 coarse channel 的细通道数
#   time_reso          采样时间 TBIN (s)；file_leng 为单个 FITS 的采样数
#   down_time_rate     搜索时间分辨率（49.152 us × time_factor）对应的原始采样数
#   rfi_down_time_rate RFI 统计时间分辨率（393.216 us）对应的原始采样数
#   nbits / pol_count  采样位数；合成总强度时相加的偏振数（1 或 2）


# 目标时间分辨率对应的原始采样数，必须是 TBIN 的正整数倍
def raw_sample_count(target_us, label):

    ratio = target_us / 1e6 / time_reso
    count = round(ratio)
    if count < 1 or not np.isclose(ratio, count, rtol=0.0, atol=1e-6):
        raise ValueError(f'{label} {target_us:g} us 必须是 TBIN={time_reso:g} s 的正整数倍；当前比值为 {ratio:g}')

    return count


# 读取 FITS 头并写入观测参数全局量；pol_count 与 read_fits_data 的偏振合成规则相同
def read_obs_params(file_name, time_factor):

    global freq, nchan, time_reso, file_leng, down_freq_rate, down_time_rate
    global rfi_down_time_rate, nbits, pol_count, reverse_freq
    with fits.open(file_name) as f:
        primary, subint  = f[0].header, f[1].header
        obs_freq, obs_bw = primary['OBSFREQ'], primary['OBSBW']
        time_reso, nchan = subint['TBIN'], subint['NCHAN']
        nbits, npol      = subint['NBITS'], subint['NPOL']
        file_leng        = subint['NAXIS2'] * subint['NSBLK']
        pol_type         = str(subint.get('POL_TYPE', '')).strip().upper()
    if nbits not in (2, 8):
        raise ValueError(f'NBITS={nbits} 不受支持，只支持 2 或 8')
    if nchan < 512 or nchan % 512:
        raise ValueError(f'NCHAN={nchan} 必须是 512 的正整数倍')

    pol_count          = 1 if npol == 1 or pol_type.startswith('IQUV') else 2
    reverse_freq       = obs_bw < 0
    freq               = obs_freq - abs(obs_bw) / 2 + np.arange(nchan, dtype=np.float32) * abs(obs_bw) / nchan
    down_freq_rate     = nchan // 512
    down_time_rate     = raw_sample_count(SEARCH_TIME_UNIT_US * time_factor, f'搜索时间分辨率（time_factor={time_factor:g}）')
    rfi_down_time_rate = raw_sample_count(RFI_TIME_RESOLUTION_US, 'RFI 统计时间分辨率')


# 以下 read_fits_data、UNPACK_KERNEL、load_fits_file 在 d-center-binary-core.py 与 d-dm-time.py 中逐字相同，修改时两边同步。
# 后台线程只读原始整数、不解码，返回 (raw, layout) 交给 load_fits_file 上传。raw 为按 FITS 行排列的 uint8：8-bit 只保留
# 合成总强度要用的前 pol_count 路偏振，2-bit 保持整行打包。总强度按 NPOL / POL_TYPE 合成：单偏振或 Stokes（IQUV，I 在
# 第 0 路）取第 0 路，其余（AABB、AABBCRCI 等）取前两路自相关之和。pin_memory 为 True 时拷贝到页锁定内存，上传时复用
def read_fits_data(file_name, pin_memory=False):

    with fits.open(file_name, memmap=True, lazy_load_hdus=True) as f:
        h                  = f[1].header
        nrows, nsblk       = h['NAXIS2'], h['NSBLK']
        npol, nchan, nbits = h['NPOL'], h['NCHAN'], h['NBITS']
        pol_type           = str(h.get('POL_TYPE', '')).strip().upper()
        pol_count          = 1 if npol == 1 or pol_type.startswith('IQUV') else 2
        if nbits == 8:
            # 先选偏振再拷贝，省掉其余偏振的主机副本与上传
            raw  = f[1].data['DATA'].reshape(nrows, nsblk, npol, nchan)[:, :, :pol_count]
            npol = pol_count
        elif nbits == 2:
            raw  = f[1].data['DATA'].reshape(nrows, -1)
        else:
            raise ValueError(f'NBITS={nbits} 不受支持，只支持 2 或 8')
        # 文件关闭前把 memmap 数据拷贝成连续数组
        if pin_memory:
            pinned = np.ndarray(raw.shape, dtype=raw.dtype, buffer=cp.cuda.alloc_pinned_memory(raw.nbytes))
            np.copyto(pinned, raw)
            raw    = pinned
        else:
            raw    = np.ascontiguousarray(raw)
    layout = dict(samples=nrows * nsblk, nsblk=nsblk, npol=npol, nchan=nchan, nbits=nbits, pol_count=pol_count)

    return raw.reshape(nrows, -1), layout


# 每个线程输出一个 (时间, 频率) 的 uint16 总强度：前 pol_count 路偏振相加，频率翻转同时完成。8-bit 每字节一个采样；
# 2-bit 每字节 4 个采样、高位在前。按 FITS 行定位，行尾的字节对齐填充不会被读到。
UNPACK_KERNEL = cp.RawKernel(r"""
extern "C" __global__
void unpack_fits(const unsigned char* raw, unsigned short* out, long long count, long long row_bytes,
                 int nsblk, int npol, int nchan, int nbits, int pol_count, int reverse) {
    long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    long long t = index / nchan;
    int f = index % nchan;
    if (reverse) f = nchan - 1 - f;
    const unsigned char* row = raw + (t / nsblk) * row_bytes;
    long long k = (t % nsblk) * npol * nchan + f;
    unsigned int value = 0;
    for (int p = 0; p < pol_count; ++p, k += nchan)
        value += nbits == 8 ? row[k] : (row[k >> 2] >> (6 - 2 * (k & 3))) & 3;
    out[index] = (unsigned short)value;
}
""", 'unpack_fits')


# 上传 read_fits_data 读出的原始整数，在 GPU 上解码成 (采样数, NCHAN) uint16 总强度；reverse 为 True 时翻转频率轴。
# 结果写入 out（连续的 uint16 显存，None 时新分配）并返回
def load_fits_file(host_data, reverse, out=None):

    raw, layout = host_data
    out         = cp.empty((layout['samples'], layout['nchan']), dtype=cp.uint16) if out is None else out
    UNPACK_KERNEL(
        ((out.size + 255) // 256,), (256,),
        (
            cp.asarray(raw), out, np.int64(out.size), np.int64(raw.shape[1]),
            np.int32(layout['nsblk']), np.int32(layout['npol']), np.int32(layout['nchan']), np.int32(layout['nbits']),
            np.int32(layout['pol_count']), np.int32(reverse),
        ),
    )

    return out


# 由 PSRFITS 主头的 STT_IMJD / STT_SMJD / STT_OFFS 计算文件起始 MJD
def get_fits_start_mjd(file_name):

    with fits.open(file_name, memmap=True, lazy_load_hdus=True) as f:
        h = f[0].header

    return h['STT_IMJD'] + (h['STT_SMJD'] + h['STT_OFFS']) / 86400.0


# 观测参数读入后检查配置：先查直接用于除法、数组尺寸和线程数的参数，再汇总检查 DM 网格与采样整除关系。
# 返回 (dm_trials, 末 trial DM, 前向余量文件数, 后向余量文件数)：负 / 正 DM 分别需要向前 / 向后补读的 FITS 文件数，
# 由最低频相对最高频的最大色散延迟换算。gate 切分任务时也调用本函数计算余量
def validate_config(cfg):

    for name in ('dm_range', 'dm_step'):
        value = getattr(cfg, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name}={value} 必须是有限正数')
    if not np.isfinite(cfg.dm_min):
        raise ValueError(f'dm_min={cfg.dm_min} 必须是有限数')
    sizes = ('block_size', 'class_block_size', 'classifier_batch_size', 'prefix_channel_chunk', 'fits_prefetch_workers')
    if cfg.rfi_filter: sizes += ('rfi_channel_max_time_bins',)
    for name in sizes:
        value = getattr(cfg, name)
        if not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f'{name}={value} 必须是正整数')

    errors    = []
    dm_trials = round(cfg.dm_range / cfg.dm_step)
    if not np.isclose(cfg.dm_range / cfg.dm_step, dm_trials, rtol=0.0, atol=1e-6):
        errors.append(f'dm_range / dm_step = {cfg.dm_range / cfg.dm_step:g} 必须是整数')
    elif dm_trials % DM_TRIALS_PER_CHUNK:
        chunks      = dm_trials // DM_TRIALS_PER_CHUNK
        suggestions = ' 或 '.join(f'{n * DM_TRIALS_PER_CHUNK * cfg.dm_step:g}' for n in (chunks, chunks + 1) if n > 0)
        errors.append(f'DM trial 总数 {dm_trials} 必须是 {DM_TRIALS_PER_CHUNK} 的整数倍；保持 dm_step 不变时，可将 dm_range 改为 {suggestions}')
    if cfg.block_size % 512:
        errors.append(f'block_size {cfg.block_size} 必须是 512 的整数倍')
    if file_leng % down_time_rate:
        errors.append(f'file_leng {file_leng} 必须能被 down_time_rate {down_time_rate} 整除')
    if cfg.rfi_filter and file_leng % rfi_down_time_rate:
        errors.append(f'file_leng {file_leng} 必须能被固定 RFI 下采样率 rfi_down_time_rate {rfi_down_time_rate} 整除')
    if errors:
        raise ValueError('ProcessConfig 参数自检失败:\n  - ' + '\n  - '.join(errors))

    dm_last_trial  = float(cfg.dm_min + (dm_trials - 1) * cfg.dm_step)
    samples_per_dm = DISPERSION_CONSTANT * (freq.min() ** -2 - freq.max() ** -2) / time_reso
    pre_files      = -(-int(max(0.0, -cfg.dm_min) * samples_per_dm) // file_leng)
    post_files     = -(-int(max(0.0, dm_last_trial) * samples_per_dm) // file_leng)

    return dm_trials, dm_last_trial, pre_files, post_files


# 输入窗口为 [(文件路径或 None, FITS 数据或 None, 采样数), ...]，None 表示补齐段。上一窗口末尾与本窗口开头重合的文件
# 直接在显存内前移复用，其余文件解码写入 raw_data_gpu。返回补齐区间（内容由 rfi_mask_gpu 写入）与本窗口布局
def upload_window(window, raw_data_gpu, resident):

    layout = [(path, length) for path, _, length in window]

    # 最长的可复用分段：resident[start:] 全是真实文件，且与本窗口开头一致
    reuse, shift = 0, 0
    for start in range(len(resident)):
        tail = resident[start:]
        if tail == layout[:len(tail)] and all(path is not None for path, _ in tail):
            reuse, shift = len(tail), sum(length for _, length in resident[:start])
            break

    # 前移复用：目标区间在源区间之前，每次最多复制 shift 个采样，保证源与目标不重叠
    if shift:
        reuse_len = sum(length for _, length in layout[:reuse])
        for begin in range(0, reuse_len, shift):
            end                     = min(begin + shift, reuse_len)
            raw_data_gpu[begin:end] = raw_data_gpu[shift + begin:shift + end]

    # 上传其余文件分段，记录补齐段位置
    offset, padding = 0, []
    for index, (path, host_data, length) in enumerate(window):
        if path is None:
            padding.append((offset, offset + length))
        elif index >= reuse:
            load_fits_file(host_data, reverse_freq, raw_data_gpu[offset:offset + length])
        offset += length

    return padding, layout


# 以下 RANDOM_U32_SOURCE、COARSE_TIME_KERNEL 在 d-center-binary-core.py 与 d-dm-time.py 中逐字相同，修改时两边同步。
# Kernel 源码只用 ASCII：部分 NVRTC 版本不接受非 ASCII 注释。
# 噪声填充的随机数：splitmix64(seed, 行, 通道) 的高 32 位。补齐段与零 DM 坏时间格都用它为每个采样独立地选同一通道
# 随机一个源行；同一 (seed, 行, 通道) 结果固定，窗口和两遍与 binary cutout 读到的填充值一致。
RANDOM_U32_SOURCE = r"""
__device__ __forceinline__ unsigned long long random_u32(unsigned long long seed, long long t, int f, int freq_size) {
    unsigned long long z = seed + ((unsigned long long)t * freq_size + f + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (z ^ (z >> 31)) >> 32;
}
"""

# 393.216 us × 512 coarse channel 统计矩阵：每个线程对一个 (时间格, coarse channel) 求原始采样均值。
COARSE_TIME_KERNEL = cp.RawKernel(r"""
extern "C" __global__
void make_coarse_time(const unsigned short* raw_data, float* coarse_time,
                      int output_time_size, int input_time_size, int freq_size,
                      int rfi_down_time_rate, int down_freq_rate) {
    int coarse_freq_size = freq_size / down_freq_rate;
    int pos              = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= output_time_size * coarse_freq_size) return;

    int y        = pos / coarse_freq_size;
    int coarse_f = pos - y * coarse_freq_size;
    int t0       = y * rfi_down_time_rate;
    int count    = min(rfi_down_time_rate, input_time_size - t0);
    float value  = 0.0f;
    for (int dt = 0; dt < count; dt++) {
        const unsigned short* row = raw_data + (size_t)(t0 + dt) * (size_t)freq_size + (size_t)(coarse_f * down_freq_rate);
        for (int df = 0; df < down_freq_rate; df++) value += (float)row[df];
    }
    coarse_time[pos] = value / (float)(count * down_freq_rate);
}
""", 'make_coarse_time')

# 以下 RFI 掩码在 d-center-binary-core.py、d-dm-time.py、dataset_generation/d-center-binary-core.py 中逐字相同，修改时三处同步。
# 逐通道累加 d² / (1 + d²)，d 为归一化强度与 1 的差，单点贡献上限固定为 1
BOUNDED_VAR_SUM = cp.ReductionKernel(
    'T x', 'float64 out',
    '(((double)x - 1.0) * ((double)x - 1.0)) / (1.0 + ((double)x - 1.0) * ((double)x - 1.0))',
    'a + b', 'out = a', '0', 'bounded_var_sum',
)


# 掩码滑动中位数：在半宽 half_win 的反射窗口内求有效元素中位数，用 +inf 占位排序避免 nanmedian 逐行循环；有效点数不足 5 时回退到全局干净中位数
def masked_sliding_median(values, half_win, bad=None):

    win  = 2 * half_win + 1
    arr  = np.where(bad, np.inf, values) if bad is not None else values
    wins = np.sort(np.lib.stride_tricks.sliding_window_view(np.pad(arr, half_win, mode='reflect'), win), axis=1)
    if bad is None: return wins[:, half_win]
    cnt  = np.sum(np.isfinite(wins), axis=1)
    rows = np.arange(values.size)
    med  = 0.5 * (wins[rows, np.clip((cnt - 1) // 2, 0, win - 1)] + wins[rows, np.clip(cnt // 2, 0, win - 1)])
    good = ~bad
    gmed = float(np.median(values[good])) if np.any(good) else float(np.median(values))

    return np.where(cnt >= 5, med, gmed)


# 双尺度有界方差坏通道掩码：在原始 393.216 us 与慢变压缩（<= max_time_bins 点）两个尺度上求逐通道有界方差，
# 先剔除死通道与初筛强干扰，再以两遍局域滑动中位数扣除平滑带通起伏，上侧偏离超过 nsigma 倍稳健标准差即屏蔽
def bad_channel_mask_gpu(norm_valid_gpu, coarse_mean_gpu, nsigma, max_time_bins):

    n_valid, n_chans = norm_valid_gpu.shape
    half_win         = max(4, min(24, n_chans // 16))
    bv_fast          = cp.asnumpy(BOUNDED_VAR_SUM(norm_valid_gpu, axis=0)) / n_valid
    dead             = (cp.asnumpy(coarse_mean_gpu) <= 1.0e-3) | (bv_fast < 1.0e-8)
    metrics          = [bv_fast]
    factor           = -(-n_valid // max_time_bins)
    if factor > 1:
        count = n_valid // factor
        slow  = norm_valid_gpu[:count * factor].reshape(count, factor, n_chans).mean(axis=1)
        # 慢尺度按时间均分八段，各通道独立去掉方差最大的段，其余七段等权平均
        if count >= 8:
            segments  = cp.array_split(slow, 8)
            variances = cp.stack([BOUNDED_VAR_SUM(seg, axis=0) / len(seg) for seg in segments])
            metrics.append(cp.asnumpy((variances.sum(axis=0) - variances.max(axis=0)) / 7))
        else:
            metrics.append(cp.asnumpy(BOUNDED_VAR_SUM(slow, axis=0)) / count)

    bad = dead.copy()
    for metric in metrics:
        gmed = float(np.median(metric))
        gsig = max(1.4826 * float(np.median(np.abs(metric - gmed))), 1.0e-7)
        b1   = masked_sliding_median(metric, half_win)
        r1   = metric - b1
        s1   = max(1.4826 * float(np.median(np.abs(r1 - np.median(r1)))), 1.0e-7)
        bad1 = dead | ((metric - gmed) / gsig > nsigma) | (r1 / s1 > nsigma)
        b2   = masked_sliding_median(metric, half_win, bad1) if np.any(bad1) else b1
        good = ~bad1
        r2   = metric - b2
        s2   = max(1.4826 * float(np.median(np.abs(r2[good] - np.median(r2[good])))) if np.any(good) else s1, 1.0e-7)
        bad |= r2 / s2 > nsigma

    return cp.asarray(bad)


# 两端同号超阈的子带触发时间段，用互相关检验是否同步；任一局部干扰判实后标记全频带
# 输入为带通归一化的有效行，输出为完整时间轴的一维布尔掩码；只比较格间延迟，不依赖频率顺序和采样间隔
def zero_dm_time_mask_gpu(norm_valid_gpu, bad_channel_gpu, coarse_freq, dt, nsigma, valid_gpu=None):

    n_valid, n_chans = norm_valid_gpu.shape
    n_time           = valid_gpu.size if valid_gpu is not None else n_valid
    mask             = np.zeros(n_time, dtype=bool)
    if n_valid < 64: return cp.asarray(mask)

    # 1. 半重叠子带各取两端的四分之一，避免窄带信号同时落入两个统计区
    bands        = [(i, w) for w in (128, 256, 512) for i in range(0, n_chans - w + 1, w // 2)]
    start, width = np.asarray(bands).T
    left         = np.stack([start, start + 3 * width // 4])
    channels     = np.arange(n_chans)
    sides        = (channels >= left[..., None]) & (channels < (left + width // 4)[..., None]) & ~cp.asnumpy(bad_channel_gpu)
    sides        = sides[:, (sides.sum(axis=2) >= 8).all(axis=0)]
    if not sides.size: return cp.asarray(mask)

    # 2. 一次投影得到所有频带的时间序列，逐带用全窗中位数与 MAD 标准化
    series  = cp.asarray(sides.reshape(-1, n_chans), dtype=cp.float32) @ (norm_valid_gpu - 1).T
    stride  = max(1, n_valid // 4096)
    series -= cp.median(series[:, ::stride], axis=1, keepdims=True)
    series /= cp.maximum(1.4826 * cp.median(cp.abs(series[:, ::stride]), axis=1, keepdims=True), 1e-6)
    if n_valid < n_time:
        full               = cp.zeros((len(series), n_time), dtype=cp.float32)
        full[:, valid_gpu] = series
        series             = full
        counts             = cp.concatenate([cp.zeros(1, dtype=cp.int32), cp.cumsum(valid_gpu, dtype=cp.int32)])

    # 3. 滑动箱必须完全有效，两端各按独立噪声的合并阈值 nsigma / √2 触发，差分累计覆盖的时间格
    prefix = cp.zeros((len(series), n_time + 1), dtype=cp.float32)
    edges  = cp.zeros((len(series) // 2, n_time + 1), dtype=cp.int32)
    cp.cumsum(series, axis=1, out=prefix[:, 1:])
    for width in (1, 2, 4, 8, 16, 32):
        sums   = prefix[:, width:] - prefix[:, :-width]
        valid  = counts[width:] - counts[:-width] == width if n_valid < n_time else slice(None)
        sample = sums[:, valid][:, ::stride]
        if sample.shape[1] < 32: continue
        center = cp.median(sample, axis=1, keepdims=True)
        scale  = 1.4826 * cp.median(cp.abs(sample - center), axis=1, keepdims=True)
        x, y   = cp.split((sums - center) / cp.maximum(scale, 1e-4), 2)
        hits   = (x * y > 0) & (cp.minimum(cp.abs(x), cp.abs(y)) > nsigma / np.sqrt(2))
        if n_valid < n_time: hits &= valid
        edges[:, :-width] += hits
        edges[:, width:]  -= hits

    # 4. 触发段去均值后补零至至少 2N − 1 点，线性互相关峰值在零延迟或相邻一格时判为同步
    active = cp.asnumpy(cp.cumsum(edges, axis=1, dtype=cp.int32)[:, :-1] > 0)
    if not active.any(): return cp.asarray(mask)
    low, high = cp.asnumpy(series).reshape(2, -1, n_time)
    bounds    = np.flatnonzero(np.diff(active.any(axis=0), prepend=False, append=False))
    for start, stop in bounds.reshape(-1, 2):
        selected = active[:, start:stop].any(axis=1)
        x, y     = low[selected, start:stop], high[selected, start:stop]
        size     = 1 << (2 * int(stop - start) - 1).bit_length()
        cross    = np.fft.rfft(x - x.mean(axis=1, keepdims=True), size) * np.fft.rfft(y - y.mean(axis=1, keepdims=True), size).conj()
        lag      = np.fft.irfft(cross.sum(axis=0), n=size).argmax()
        if min(lag, size - lag) > 1: continue

        # 单格可分辨时收紧箱宽带来的边缘，保留各一格斜坡
        core = np.flatnonzero(((x * y > 0) & (np.minimum(np.abs(x), np.abs(y)) > 2.5)).any(axis=0))
        if core.size:
            mask[max(start, start + core[0] - 1):min(stop, start + core[-1] + 2)] = True
        else:
            mask[start:stop] = True

    return cp.asarray(mask)


# 补齐段填充：每个采样取同一通道、随机一个源行的真实采样；没有源行时退回 [0, uniform_high) 均匀整数。
# 补齐段与源行不重叠，可在同一缓冲内原位读写。
FILL_PADDING_KERNEL = cp.RawKernel(RANDOM_U32_SOURCE + r"""
extern "C" __global__
void fill_padding(unsigned short* raw_data, const int* source_rows, int n_source,
                  int uniform_high, int row_begin, int row_end, int freq_size,
                  unsigned long long seed) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= freq_size) return;
    for (int t = row_begin + blockIdx.y; t < row_end; t += gridDim.y) {
        unsigned long long u = random_u32(seed, t, f, freq_size);
        raw_data[(size_t)t * freq_size + f] = n_source > 0
            ? raw_data[(size_t)source_rows[(u * (unsigned long long)n_source) >> 32] * freq_size + f]
            : (unsigned short)((u * (unsigned long long)uniform_high) >> 32);
    }
}
""", 'fill_padding')


# 补齐段的每个采样独立地取同一通道、source_rows 中随机一行的真实采样；source_rows 为空时退回均匀整数噪声
def fill_padding_gpu(raw_data_gpu, padding, source_rows, seed):

    uniform_high = (2 ** nbits - 1) * pol_count + 1
    for start, stop in padding:
        FILL_PADDING_KERNEL(
            ((nchan + 255) // 256, min(stop - start, 65535)), (256,),
            (
                raw_data_gpu, source_rows, source_rows.size, uniform_high,
                start, stop, nchan,
                np.uint64(seed),
            ),
        )


# RFI：在 393.216 us × 512 coarse channel 统计矩阵上 +1 -> 除以通道均值 -> 双尺度有界方差相对两遍局域平滑带通找坏通道 ->
# 零 DM 时间掩码按子带两端的同步性判定。接触补齐段的时间格不参与统计，
# 补齐段在这里填好，内容按通道从有效且未被零 DM 判坏的时间格中随机抽取。返回原始单位的通道均值，以及消色散与 binary cutout
# 两个 kernel 共用的掩码参数 (坏通道, 坏时间格, 填充源行, 源行数, 种子)：坏时间格只在 kernel 读取时替换，显存中的原始数据保留给原始切片与下一窗口复用
def rfi_mask_gpu(raw_data_gpu, padding, cfg, seed):

    input_time    = raw_data_gpu.shape[0]
    rfi_time_bins = -(-input_time // rfi_down_time_rate)

    # 有效时间格：不接触补齐段；窗口内完全没有真实数据时先用均匀噪声填满，整段参与统计
    valid = np.ones(rfi_time_bins, dtype=bool)
    for start, stop in padding:
        valid[start // rfi_down_time_rate:-(-stop // rfi_down_time_rate)] = False
    if not valid.any():
        fill_padding_gpu(raw_data_gpu, padding, cp.empty(0, dtype=cp.int32), seed)
        valid[:], padding = True, []
    valid_gpu = cp.asarray(valid)

    # 统计矩阵与原始单位的通道均值（消色散带通归一化用）
    coarse_time_gpu = cp.empty((rfi_time_bins, 512), dtype=cp.float32)
    COARSE_TIME_KERNEL(
        ((rfi_time_bins * 512 + 255) // 256,), (256,),
        (
            raw_data_gpu, coarse_time_gpu,
            rfi_time_bins, input_time, nchan, rfi_down_time_rate, down_freq_rate,
        ),
    )
    coarse_time_gpu = coarse_time_gpu[valid_gpu]
    coarse_mean_gpu = coarse_time_gpu.mean(axis=0)
    bad_channel_gpu = cp.zeros(512, dtype=cp.bool_)
    bad_time_gpu    = cp.zeros(rfi_time_bins, dtype=cp.bool_)

    if cfg.rfi_filter:
        # 1. 带通归一化 (x + p) / (通道均值 + p)，p = pol_count：总强度是 p 路偏振之和，即在单偏振量级上 +1，
        # 与 binary 预处理和消色散输入一致，避免通道均值接近 0 时被放大
        coarse_time_gpu += pol_count
        coarse_time_gpu /= coarse_mean_gpu + pol_count

        # 2. 双尺度有界方差相对两遍局域平滑带通屏蔽坏通道与死通道
        bad_channel_gpu = bad_channel_mask_gpu(coarse_time_gpu, coarse_mean_gpu, cfg.rfi_channel_sigma, cfg.rfi_channel_max_time_bins)

        # 3. 零 DM：在完整时间轴上检测子带同步干扰，跨补齐段的滑动箱不参与判定
        if cfg.rfi_zero_dm_filter:
            dt           = time_reso * rfi_down_time_rate
            coarse_freq  = freq.reshape(512, -1).mean(axis=1, dtype=np.float64)
            bad_time_gpu = zero_dm_time_mask_gpu(coarse_time_gpu, bad_channel_gpu, coarse_freq, dt, cfg.rfi_zero_dm_sigma, valid_gpu)

        if cfg.verbose:
            print(
                f'[RFI] masked {int(bad_channel_gpu.sum())}/512 coarse channels, '
                f'{int(bad_time_gpu.sum())}/{rfi_time_bins} zero-DM bins of {RFI_TIME_RESOLUTION_US:g} us'
            )

    # 噪声填充的源行：有效且未被零 DM 判坏的时间格内的全部原始采样行；补齐段直接写入显存
    clean_bins    = cp.flatnonzero(valid_gpu & ~bad_time_gpu).astype(cp.int32)
    fill_rows_gpu = (clean_bins[:, None] * rfi_down_time_rate + cp.arange(rfi_down_time_rate, dtype=cp.int32)).ravel()
    fill_rows_gpu = fill_rows_gpu[fill_rows_gpu < input_time]
    if not fill_rows_gpu.size: bad_channel_gpu.fill(True)  # 全窗无干净采样时，整窗置零
    fill_padding_gpu(raw_data_gpu, padding, fill_rows_gpu, seed)

    return coarse_mean_gpu, (bad_channel_gpu, bad_time_gpu, fill_rows_gpu, np.int32(fill_rows_gpu.size), np.uint64(seed))


# 窗口和（R = rate）：一个线程块处理 32 个细通道 × 32 个相邻的 R 采样块 q0..q0+31。第 r 步读入每块第 r 个
# 采样组成 32×32 tile（第二遍多读块 q0+32），应用 RFI 掩码与带通归一化后经 shared memory 转置，使每个 warp
# 负责一个通道、lane j 负责块 q0+j。第一遍 (write_out=0) 写出块和 B[q]；第二遍写出窗口和
#   out[ch][r][q] = sum(x[qR + r, (q+1)R + r)) = (B[q] - S_q(r)) + S_{q+1}(r)，S_q(r) 为块 q 前 r 个采样之和。
# 带通归一化与 RFI 统计相同，为 (x + offset) / (通道均值 + offset)，offset = pol_count；坏通道取 0，坏时间格的采样换成
# 同一细通道 fill_rows 中随机一行的真实采样（与补齐段相同的抽样规则）；窗口超出数据末尾的位置不写。
WINDOW_SUM_KERNEL = cp.RawKernel(RANDOM_U32_SOURCE + r"""
#define TILE 32
extern "C" __global__
void window_sum(const unsigned short* raw_data, const float* coarse_mean, float offset,
                const unsigned char* rfi_bad_coarse, const unsigned char* rfi_bad_time,
                const int* fill_rows, int n_fill, unsigned long long fill_seed,
                float* block_sum, float* window_out,
                int time_size, int freq_size, int freq_start, int freq_count,
                int rfi_down_time_rate, int down_freq_rate,
                int rate, int q_len, int write_out) {
    __shared__ float tile[TILE + 1][TILE + 1];

    // Load phase: threadIdx.x = channel, threadIdx.y = block row.
    int load_ch      = blockIdx.y * TILE + threadIdx.x;
    int f_in         = freq_start + load_ch;
    bool load_ok     = load_ch < freq_count;
    int coarse_f     = f_in / down_freq_rate;
    float denom      = load_ok ? coarse_mean[coarse_f] + offset : 1.0f;
    bool bad_channel = load_ok && rfi_bad_coarse[coarse_f];

    // Scan phase: warp threadIdx.y = channel, lane = block q0 + lane.
    int lane     = threadIdx.x;
    int scan_ch  = blockIdx.y * TILE + threadIdx.y;
    bool scan_ok = scan_ch < freq_count;
    int q        = blockIdx.x * TILE + lane;
    size_t ch_q  = (size_t)scan_ch * (size_t)q_len;
    float total  = (write_out && scan_ok && q < q_len) ? block_sum[ch_q + q] : 0.0f;
    float* out   = window_out + ch_q * (size_t)rate;
    float s      = 0.0f;  // S_q(r)
    float s_next = 0.0f;  // S_{q0+32}(r), tracked by lane 31
    int rows     = write_out ? TILE + 1 : TILE;

    for (int r = 0; r < rate; r++) {
        for (int row = threadIdx.y; row < rows; row += TILE) {
            int t   = (blockIdx.x * TILE + row) * rate + r;
            float v = 0.0f;
            if (load_ok && !bad_channel && t < time_size) {
                size_t source = t;
                if (n_fill > 0 && rfi_bad_time[t / rfi_down_time_rate])
                    source = fill_rows[(random_u32(fill_seed, t, f_in, freq_size) * (unsigned long long)n_fill) >> 32];
                v = ((float)raw_data[source * (size_t)freq_size + (size_t)f_in] + offset) / denom;
            }
            tile[row][threadIdx.x] = v;
        }
        __syncthreads();
        if (write_out) {
            float next = __shfl_down_sync(0xffffffff, s, 1);
            if (lane == TILE - 1) {
                next    = s_next;
                s_next += tile[TILE][threadIdx.y];
            }
            if (scan_ok && (q + 1) * rate + r <= time_size)
                out[(size_t)r * (size_t)q_len + q] = (total - s) + next;
        }
        s += tile[lane][threadIdx.y];
        __syncthreads();
    }
    if (!write_out && scan_ok && q < q_len) block_sum[ch_q + q] = s;
}
""", 'window_sum')

# 消色散：线程块 (32 时间, 32 DM)，一个 warp 对应一个 DM、32 个相邻输出像素，读取窗口和的相邻地址。
# 每次 launch 累加一个细通道块，结果在 dm_time 中跨 launch 延续；低半带在 split_pos 处截取，
# 高半带 = 全带 - 低半带。split_pos 把通道循环切成两段，hot loop 内无分支。
DEDISPERSE_KERNEL = cp.RawKernel(r"""
extern "C" __global__
void dedisperse(float* dm_time, const float* window_sum, const int2* shift_qr,
                int freq_size, int split_pos, int dm_size, int freq_start, int freq_count,
                int dm_time_size, int data_time_size, int rate, int q_len, int down_freq_rate) {
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dm_size || y >= dm_time_size) return;

    int base              = x * dm_time_size + y;
    int freq_end          = freq_start + freq_count;
    int low_end           = min(split_pos + 1, freq_end);
    float td_i            = freq_start == 0 ? 0.0f : dm_time[base];
    float td_mid          = freq_start <= split_pos ? 0.0f : dm_time[dm_size * dm_time_size + base];
    float inv_rate        = 1.0f / (float)(rate * down_freq_rate);
    size_t channel_stride = (size_t)rate * (size_t)q_len;
    const int2* shift_row = shift_qr + (size_t)x * (size_t)freq_size;
    const float* channel  = window_sum;

    // Window [q * rate + r, (q + 1) * rate + r) of channel idx is window_sum[idx][r][q].
    for (int idx = freq_start; idx < low_end; idx++, channel += channel_stride) {
        int2 s = shift_row[idx];
        int q  = s.x + y;
        if (q >= 0 && (q + 1) * rate + s.y <= data_time_size)
            td_i += channel[(size_t)s.y * (size_t)q_len + q] * inv_rate;
    }
    if (freq_start <= split_pos) td_mid = td_i;
    for (int idx = max(split_pos + 1, freq_start); idx < freq_end; idx++, channel += channel_stride) {
        int2 s = shift_row[idx];
        int q  = s.x + y;
        if (q >= 0 && (q + 1) * rate + s.y <= data_time_size)
            td_i += channel[(size_t)s.y * (size_t)q_len + q] * inv_rate;
    }

    // Commit each half-band output once, when its contributing channels finish.
    if (freq_start <= split_pos && freq_end > split_pos) dm_time[dm_size * dm_time_size + base] = td_mid;
    if (freq_end == freq_size) dm_time[2 * dm_size * dm_time_size + base] = td_i - td_mid;
    dm_time[base] = td_i;
}
""", 'dedisperse')


# 原始分辨率消色散，结果写入 dm_time_gpu：(3, dm_trials, 输出像素数) 的全带 / 低半带 / 高半带 DM-time。
# shift_qr_gpu 为 (dm_trials, NCHAN, 2) 的时移 (s // R, s % R)，R 为每个输出像素的原始采样数；window_sum_gpu 为
# (channel_chunk, R, q_len) 的窗口和缓冲，block_sum_gpu 为 (channel_chunk, q_len) 的块和缓冲。逐细通道块先求窗口和
# （块和 -> 窗口和两遍），再按时移累加。低 / 高半带按频带中点二分，例如 4096 通道、1000-1500 MHz 即 [1000, 1250) 与 [1250, 1500) MHz
def d_dm_time_g(raw_data_gpu, coarse_mean_gpu, rfi_args, shift_qr_gpu, dm_time_gpu, window_sum_gpu, block_sum_gpu):

    input_time                 = raw_data_gpu.shape[0]
    dm_trials, n_pixels        = dm_time_gpu.shape[1:]
    channel_chunk, rate, q_len = window_sum_gpu.shape
    for freq_start in range(0, nchan, channel_chunk):
        freq_count = min(channel_chunk, nchan - freq_start)
        grid       = ((q_len + 31) // 32, (freq_count + 31) // 32)
        args       = (
            raw_data_gpu, coarse_mean_gpu, np.float32(pol_count), *rfi_args,
            block_sum_gpu, window_sum_gpu,
            input_time, nchan, freq_start, freq_count,
            rfi_down_time_rate, down_freq_rate, rate, q_len,
        )
        WINDOW_SUM_KERNEL(grid, (32, 32), (*args, 0))  # 第一遍：块和
        WINDOW_SUM_KERNEL(grid, (32, 32), (*args, 1))  # 第二遍：窗口和
        DEDISPERSE_KERNEL(
            ((n_pixels + 31) // 32, (dm_trials + 31) // 32), (32, 32),
            (
                dm_time_gpu, window_sum_gpu, shift_qr_gpu,
                nchan, nchan // 2 - 1, dm_trials,
                freq_start, freq_count,
                n_pixels, input_time, rate, q_len, down_freq_rate,
            ),
        )


# normalize_batch_gpu 在 d-center-binary-core.py 与 d-dm-time.py 中逐字相同，修改时两边同步。
# 逐图按 low / high 分位截断，并原位线性缩放到 [0, 1]（截断阈值即缩放端点）
def normalize_batch_gpu(data, low=0.01, high=0.995):

    flat = data.reshape(data.shape[0], -1)
    lo   = flat.kthvalue(round(flat.shape[1] * low), dim=1).values[:, None, None]
    hi   = flat.kthvalue(round(flat.shape[1] * high), dim=1).values[:, None, None]
    data.clamp_(lo, hi).sub_(lo).div_(hi - lo + 1e-8)


# binary cutout：grid.y 为 batch 内序号，每个线程输出一个 (时间, coarse channel) 像素，对 down_freq_rate 个细通道
# 各自按整数时移取 down_time_rate 个原始采样求平均；apply_rfi 时坏通道取 0（预处理后成为常数背景），坏时间格的采样
# 按消色散相同的规则换成同一细通道 fill_rows 中随机一行的真实采样。raw_scale = 1 / 相加的偏振数，使输出为单偏振量级。
CUTOUT_KERNEL = cp.RawKernel(RANDOM_U32_SOURCE + r"""
extern "C" __global__
void make_cutout(float* output, const unsigned short* raw_data, const int* shifts, const int* start_raw,
                 const unsigned char* rfi_bad_coarse, const unsigned char* rfi_bad_time,
                 const int* fill_rows, int n_fill, unsigned long long fill_seed,
                 int apply_rfi, int data_time_size, int freq_size, int output_time_size,
                 int down_time_rate, int down_freq_rate, int rfi_down_time_rate, float raw_scale) {
    int b                = blockIdx.y;
    int pos              = blockIdx.x * blockDim.x + threadIdx.x;
    int output_freq_size = freq_size / down_freq_rate;
    int total            = output_time_size * output_freq_size;
    if (pos >= total) return;

    int y                = pos / output_freq_size;
    int coarse_f         = pos - y * output_freq_size;
    const int* shift_row = shifts + (size_t)b * (size_t)freq_size;
    int t_base           = start_raw[b] + y * down_time_rate;
    float value          = 0.0f;
    if (!(apply_rfi && rfi_bad_coarse[coarse_f])) {
        for (int f = coarse_f * down_freq_rate; f < (coarse_f + 1) * down_freq_rate; f++) {
            int t0 = t_base + shift_row[f];
            for (int t = t0; t < t0 + down_time_rate; t++) {
                if ((unsigned)t < (unsigned)data_time_size) {
                    size_t source = t;
                    if (apply_rfi && n_fill > 0 && rfi_bad_time[t / rfi_down_time_rate])
                        source = fill_rows[(random_u32(fill_seed, t, f, freq_size) * (unsigned long long)n_fill) >> 32];
                    value += (float)raw_data[source * (size_t)freq_size + (size_t)f];
                }
            }
        }
    }
    output[(size_t)b * (size_t)total + pos] = value * raw_scale / (float)(down_time_rate * down_freq_rate);
}
""", 'make_cutout')


# binary 分类：先判原始切片，通过者再判 RFI 掩码切片，两次正类概率都须严格大于 class_threshold。
# groups 为 [(start_raw, shifts, 候选列表), ...]，返回通过者的 [(group, 掩码切片 | None, S/N, 原始分数, 掩码分数), ...]，
# 切片只在保存图片时回传。切片预处理与训练侧一致：+1 后按通道除以时间均值，再按 5% / 95% 分位截断缩放到 [0, 1]
# （离散 kthvalue，训练侧为插值百分位数）。S/N 取掩码切片截断前的全频平均轮廓 (峰值 - 中位数) / (1.4826 × MAD)，轮廓为常数时为 None
def classify_dual_batch(groups, raw_data_gpu, rfi_args, class_model, cfg):

    starts_gpu = cp.asarray([start for start, _, _ in groups], dtype=cp.int32)
    shifts_gpu = cp.asarray(np.stack([shifts for _, shifts, _ in groups]))
    for apply_rfi in (0, 1):
        # 一次 launch 生成整批 (N, class_block_size, 512) cutout，原位预处理；S/N 只用第二轮掩码切片归一化前的轮廓
        cutout = cp.empty((len(groups), cfg.class_block_size, 512), dtype=cp.float32)
        CUTOUT_KERNEL(
            ((cfg.class_block_size * 512 + 127) // 128, len(groups)), (128,),
            (
                cutout, raw_data_gpu, shifts_gpu, starts_gpu,
                *rfi_args, np.int32(apply_rfi),
                raw_data_gpu.shape[0], nchan, cfg.class_block_size,
                down_time_rate, down_freq_rate, rfi_down_time_rate,
                np.float32(1.0 / pol_count),
            ),
        )
        batch  = torch.from_dlpack(cutout).add_(1.0)
        batch /= batch.mean(dim=1, keepdim=True)
        if apply_rfi: profile = batch.mean(dim=2)
        normalize_batch_gpu(batch, low=0.05, high=0.95)

        # 分类：分数转 float64 保持配置阈值的 Python 浮点精度；NaN 比较恒为 False
        with torch.inference_mode():
            scores = torch.softmax(class_model(batch.unsqueeze(1)), dim=1)[:, 1].cpu().numpy().astype(np.float64)
        keep = np.flatnonzero(scores > cfg.class_threshold)
        if not keep.size: return []
        if not apply_rfi:
            # 第二轮只处理第一轮通过的切片；先释放第一轮 batch 以降低峰值显存
            keep_gpu               = cp.asarray(keep)
            groups, raw_scores     = [groups[i] for i in keep], scores[keep]
            starts_gpu, shifts_gpu = starts_gpu[keep_gpu], shifts_gpu[keep_gpu]
            del cutout, batch

    # 通过者的掩码切片与 S/N
    selected = torch.as_tensor(keep, device=batch.device)
    images   = batch[selected].cpu().numpy() if cfg.save_plot else [None] * len(keep)
    snrs     = []
    for p in profile[selected].cpu().numpy():
        median = np.median(p)
        noise  = 1.4826 * np.median(np.abs(p - median))
        snrs.append(float((p.max() - median) / noise) if noise > 0 else None)

    return list(zip((groups[i] for i in keep), images, snrs, raw_scores[keep], scores[keep]))


# 在当前子图画时间轴：n_pixels 个像素对应 duration_ms 毫秒，5 个刻度；时长达到 1 s 时改用秒
def set_time_axis(n_pixels, duration_ms, ms_decimals):

    seconds = duration_ms >= 1000.0
    ticks   = np.linspace(0, duration_ms, 5) / (1000.0 if seconds else 1.0)
    plt.xticks(np.linspace(0, n_pixels, 5), np.round(ticks, 3 if seconds else ms_decimals))
    plt.xlabel(f"Time ({'s' if seconds else 'ms'})")


# 后台输出：依次保存 DM-time 数组、候选图、manifest；单个写线程保证顺序。
# 左图为检测图：同图其余候选（centers 中送 binary 分类的全部候选，含未通过分类的）画橙色圆圈，当前候选画绿色准星；
# 右图显示掩码消色散切片。输入数组属于当前输出批次
def save_output(npy_arrays, plots, records, manifest, num_dm_chunks, dm_span, cfg):

    for path, array in npy_arrays:
        np.save(path, array)

    for image, cand, burst, path, centers in plots:
        # 其余候选画橙色圆圈，当前候选画绿色十字准星与小圆圈
        marked = image.copy()
        x, y   = int(round(cand['cx'])), int(round(cand['cy']))
        color  = (0, 220, 0)
        for u, v in {(int(round(cx)), int(round(cy))) for cx, cy in centers} - {(x, y)}:
            cv2.circle(marked, (u, v), 6, (255, 140, 0), 1)
        for begin, end in (((x - 9, y), (x - 3, y)), ((x + 3, y), (x + 9, y)), ((x, y - 9), (x, y - 3)), ((x, y + 3), (x, y + 9))):
            cv2.line(marked, begin, end, color, 1)
        cv2.circle(marked, (x, y), 3, color, 1)

        dm_start = cfg.dm_min + dm_span * cand['chunk']
        plt.figure(figsize=(7.5, 3))
        plt.subplot(121)
        plt.imshow(marked, origin='lower')
        set_time_axis(512, cfg.block_size * time_reso * down_time_rate * 1e3, 1)
        plt.yticks(np.linspace(0, 512, 5), [f'{value:g}' for value in np.linspace(dm_start, dm_start + dm_span, 5)])
        plt.ylabel('DM (pc cm-3)')
        plt.title(f"DM chunk {cand['chunk'] + 1}/{num_dm_chunks}: {dm_start:g}-{dm_start + dm_span:g}", fontsize=10)
        plt.subplot(122)
        plt.imshow(burst.T, origin='lower', cmap='mako')
        set_time_axis(burst.shape[0], burst.shape[0] * time_reso * down_time_rate * 1e3, 2)
        plt.yticks(np.linspace(0, 512, 6), np.round(np.linspace(freq.min(), freq.max(), 6)).astype(np.int64))
        plt.ylabel('Frequency (MHz)')
        try:
            plt.savefig(path, dpi=200, bbox_inches='tight')
        finally:
            plt.close()

    for record in records:
        manifest.write(json.dumps(record, ensure_ascii=False) + '\n')


# 两阶段搜索主循环：读窗口 -> 上传 -> RFI -> 消色散 -> 检测 -> 分类 -> 保存。检测模型、binary 模型与解码函数由 gate 提供：
#   fits_list       : 已排序的 FITS 路径列表；开头 task_info['read_prefix_files'] 个文件只作负 DM 余量
#   save_path       : 输出目录，JPG / NPY / manifest 都写在这里
#   model           : CenterNet 检测模型（已 eval、已在 device 上）；class_model 为 binary 分类模型
#   cfg             : ProcessConfig
#   decode_fn       : decode_fn(raw_pred, conf_thr) -> [(scores_np, centers_xy_np), ...]，每张检测图一项，无检测为 (None, None)
#   n_search_files  : 从 read_prefix_files 起搜索的文件数；后续文件只作正 DM 余量。候选 TOA 限定在本段搜索文件内，None 表示搜索全部剩余文件
#   task_identifier : 写入 manifest 与坏文件日志的任务标识；task_info 为任务信息（source / date / beam / root 等写入 manifest）
#   bad_fits_log    : 坏文件日志路径（TSV 追加写入），None 时只打印
def process_fits_list(fits_list, save_path, model, class_model, cfg, decode_fn, n_search_files=None, task_identifier=None, task_info=None, bad_fits_log=None):

    # 1. 观测参数与配置自检
    task_info         = task_info or {}
    read_prefix_files = task_info.get('read_prefix_files', 0)
    read_obs_params(fits_list[0], cfg.time_factor)
    dm_trials, dm_last_trial, pre_files, post_files = validate_config(cfg)
    os.makedirs(save_path, exist_ok=True)

    # 2. 窗口几何：一个搜索 block 跨 files_per_block 个文件，搜索采样数向上补齐到 block_size 的整数倍，即 num_slices 个时间切片；
    # 输入窗口在 block 前后再加负 / 正 DM 的读取余量，读取不足的部分由 RFI 步骤填充。
    # 检测图每 1024 个 DM trial 一张，DM 方向每像素平均 dm_pool 个 trial，时间方向每像素 time_pool 个搜索采样
    files_per_block = -(-down_time_rate * cfg.block_size // file_leng)
    num_slices      = -(-files_per_block * file_leng // (down_time_rate * cfg.block_size))
    window_files    = pre_files + files_per_block + post_files
    block_origin    = pre_files * file_leng
    window_samples  = (pre_files + post_files) * file_leng + num_slices * cfg.block_size * down_time_rate
    num_dm_chunks   = dm_trials // DM_TRIALS_PER_CHUNK
    dm_span         = DM_TRIALS_PER_CHUNK * cfg.dm_step
    dm_pool         = DM_TRIALS_PER_CHUNK // 512
    time_pool       = cfg.block_size // 512
    rate            = down_time_rate * time_pool
    if cfg.verbose: print(f'[Window] files_per_block={files_per_block}, window_files={window_files}, {num_slices} slices x {num_dm_chunks} DM chunks')

    # 3. 逐细通道色散时移（以最高频为参考，保留原始采样精度），预先拆成 (s // R, s % R) 并含搜索起点偏移；shift_unit_raw 为每单位 DM 的时移，cutout 用
    freq_inv2      = np.float32(1.0) / np.square(freq)
    shift_unit_raw = np.float32(DISPERSION_CONSTANT / time_reso) * (freq_inv2 - freq_inv2[-1])
    dm_values      = np.arange(dm_trials, dtype=np.float32) * cfg.dm_step + cfg.dm_min
    shift          = np.trunc(dm_values[:, None] * shift_unit_raw).astype(np.int32) + np.int32(block_origin)
    shift_qr_gpu   = cp.asarray(np.stack((shift // rate, shift % rate), axis=-1))

    # 4. 常驻显存缓冲：输入窗口、窗口和、块和与 DM-time 在第一次推理前一次分配、跨 block 复用。
    # 块和沿用窗口和的通道数与块数，省去中间的块内偏移轴
    raw_data_gpu   = cp.empty((window_samples, nchan), dtype=cp.uint16)
    window_sum_gpu = cp.empty((min(cfg.prefix_channel_chunk, nchan), rate, -(-window_samples // rate)), dtype=cp.float32)
    block_sum_gpu  = cp.empty((window_sum_gpu.shape[0], window_sum_gpu.shape[2]), dtype=cp.float32)
    dm_time_gpu    = cp.empty((3, dm_trials, num_slices * 512), dtype=cp.float32)
    resident       = []

    # 5. 搜索范围与预读计划：搜索 block 起点为 [read_prefix_files, search_stop) 内每 files_per_block 个文件一个；
    # 每个 block 只保留自身搜索文件内的候选，余量和补齐区域供消色散读取
    search_stop     = len(fits_list) if n_search_files is None else min(len(fits_list), read_prefix_files + n_search_files)
    block_starts    = range(read_prefix_files, search_stop, files_per_block)
    final_read_stop = block_starts[-1] - pre_files + window_files  # 只作切片上界，自动截到列表末尾
    prefetch_next   = max(0, read_prefix_files - pre_files)

    # 6. manifest 中整个 run 不变的字段
    input_start_mjd = get_fits_start_mjd(fits_list[read_prefix_files]) if cfg.save_manifest else None
    run_meta        = {
        'task_identifier'           : task_identifier,
        'root'                      : task_info.get('root'),
        'source'                    : task_info.get('source'),
        'date'                      : task_info.get('date'),
        'beam'                      : task_info.get('beam'),
        'input_start_mjd'           : input_start_mjd,
        'time_reso'                 : time_reso,
        'down_time_rate'            : down_time_rate,
        'rfi_down_time_rate'        : rfi_down_time_rate,
        'rfi_time_reso'             : time_reso * rfi_down_time_rate,
        'rfi_filter'                : bool(cfg.rfi_filter),
        'rfi_channel_sigma'         : float(cfg.rfi_channel_sigma),
        'rfi_channel_max_time_bins' : int(cfg.rfi_channel_max_time_bins),
        'rfi_zero_dm_filter'        : bool(cfg.rfi_zero_dm_filter),
        'rfi_zero_dm_sigma'         : float(cfg.rfi_zero_dm_sigma),
        'rfi_method'                : 'bounded_var_mad_subband_coincidence',
        'class_mode'                : 'raw_and_masked',
        'snr_method'                : 'masked_bandpass_fullband_peak_mad',
        'file_leng'                 : file_leng,
        'det_prob'                  : float(cfg.det_prob),
        'class_threshold'           : float(cfg.class_threshold),
        'dm_threshold'              : float(cfg.dm_threshold),
        'dm_min'                    : float(cfg.dm_min),
        'dm_range'                  : float(cfg.dm_range),
        'dm_max'                    : float(cfg.dm_min + cfg.dm_range),
        'dm_step'                   : float(cfg.dm_step),
        'block_size'                : int(cfg.block_size),
        'dm_span'                   : float(dm_span),
        'dm_trials'                 : dm_trials,
        'dm_chunk_trials'           : DM_TRIALS_PER_CHUNK,
        'dm_last_trial'             : dm_last_trial,
    }

    # 7. 逐个搜索 block；manifest 行缓冲追加写入，后台写线程最多积压 16 个输出批次
    file_cache, prefetch_futures, pending_output = {}, {}, deque()
    manifest_context = open(os.path.join(save_path, cfg.manifest_name), 'a', encoding='utf-8', buffering=1) if cfg.save_manifest else nullcontext(None)
    with manifest_context as manifest, ThreadPoolExecutor(max_workers=cfg.fits_prefetch_workers) as prefetcher, ThreadPoolExecutor(max_workers=1) as writer:
        for i in block_starts:
            block_name = os.path.splitext(os.path.basename(fits_list[i]))[0]
            if cfg.verbose: print(block_name)

            # 7.1 manifest 的 block 字段：起始 MJD 优先读 FITS 头，读不到时按文件序号推算
            if manifest is not None:
                try:
                    block_start_mjd = get_fits_start_mjd(fits_list[i])
                except FITS_ERRORS:
                    block_start_mjd = input_start_mjd + (i - read_prefix_files) * file_leng * time_reso / 86400.0
                block_meta = {
                    'block_start_mjd'        : block_start_mjd,
                    'block_start_fits_path'  : fits_list[i],
                    'block_start_fits_index' : i - read_prefix_files,
                    'block_fits_count'       : min(files_per_block, search_stop - i),
                }

            # 7.2 读取窗口内的文件：滑动缓存 + 按文件顺序预读；缓存直接保存 (路径, 原始数据, 采样数)，坏文件保存为补齐段
            input_start = i - pre_files
            read_stop   = input_start + window_files  # 只作切片上界，自动截到列表末尾
            needed      = fits_list[max(0, input_start):read_stop]
            for path in file_cache.keys() - set(needed):
                del file_cache[path]
            prefetch_stop = min(final_read_stop, read_stop + cfg.fits_prefetch_workers)
            for path in fits_list[prefetch_next:prefetch_stop]:
                prefetch_futures[path] = prefetcher.submit(read_fits_data, path, pin_memory=True)
            prefetch_next = prefetch_stop
            for path in needed:
                if path in file_cache: continue
                future = prefetch_futures.pop(path)
                try:
                    host_data        = future.result()
                    file_cache[path] = (path, host_data, host_data[1]['samples'])
                except FITS_ERRORS as exc:
                    if bad_fits_log:
                        with open(bad_fits_log, 'a', encoding='utf-8') as f:
                            f.write(f'{task_identifier}\t{path}\t{type(exc).__name__}: {exc}\n')
                    print(f'[Bad FITS] {path}: {exc}; replaced with samples drawn from real data in the window')
                    file_cache[path] = (None, None, file_leng)

            # 7.3 拼装输入窗口：观测起点之前、坏文件、末尾不足 window_samples 的部分都是补齐段；
            # 搜索长度按本 block 的实际文件采样数计算，排除 section 余量和末尾补齐段
            window  = [(None, None, -input_start * file_leng)] if input_start < 0 else []
            window += [file_cache[path] for path in needed]
            missing = window_samples - sum(length for _, _, length in window)
            if missing < 0:
                raise ValueError(f'输入窗口比显存缓冲多 {-missing} 个采样：窗口内有长于首个文件的 FITS')
            if missing: window.append((None, None, missing))
            search_samples = sum(file_cache[path][2] for path in fits_list[i:min(i + files_per_block, search_stop)])

            # 7.4 上传 -> RFI -> 消色散
            padding, resident         = upload_window(window, raw_data_gpu, resident)
            coarse_mean_gpu, rfi_args = rfi_mask_gpu(raw_data_gpu, padding, cfg, seed=i)
            d_dm_time_g(raw_data_gpu, coarse_mean_gpu, rfi_args, shift_qr_gpu, dm_time_gpu, window_sum_gpu, block_sum_gpu)

            # 7.5 DM 方向每 dm_pool 个 trial 平均成一行：(3, dm_trials, 像素) -> (3 × num_dm_chunks, 512, 像素)，
            # 第 band × num_dm_chunks + chunk 张为频带 band（全带 / 低半带 / 高半带）的第 chunk 个 DM chunk；保留归一化前的值供 NPY 保存
            dm_images = torch.from_dlpack(dm_time_gpu).unflatten(1, (num_dm_chunks, 512, dm_pool)).mean(dim=3).flatten(0, 1)

            # 末 block 只运行含搜索数据的切片，省去整张补齐图的检测与分类
            for j in range(-(-search_samples // (cfg.block_size * down_time_rate))):
                # 7.6 检测：时间切片拷贝后原位归一化，整批送 CenterNet
                pixels = slice(j * 512, (j + 1) * 512)
                images = dm_images[..., pixels].clone(memory_format=torch.contiguous_format)
                normalize_batch_gpu(images)
                with torch.inference_mode():
                    raw_pred = model(images.unsqueeze(1))

                # 7.7 候选：亚像素中心换算 DM 与 TOA（搜索采样），保留 DM 高于阈值、TOA 位于本 block 搜索文件内的；
                # 起点与逐通道时移完全相同的候选共用一个 cutout。image_centers 按检测图记下全部候选中心，review 图上一并标出
                groups, image_centers = {}, {}
                for idx, (det_scores, centers) in enumerate(decode_fn(raw_pred, conf_thr=cfg.det_prob)):
                    if centers is None: continue
                    band, chunk = divmod(idx, num_dm_chunks)
                    for box_idx, (cx, cy) in enumerate(np.asarray(centers, dtype=np.float64)):
                        dm_value = cfg.dm_min + chunk * dm_span + cy * dm_pool * cfg.dm_step
                        if dm_value <= cfg.dm_threshold: continue
                        toa_samp = int(round(cx * time_pool + j * cfg.block_size))
                        if not 0 <= toa_samp * down_time_rate < search_samples: continue
                        image_centers.setdefault(idx, []).append((cx, cy))
                        start  = max(0, toa_samp - cfg.class_block_size // 2)
                        shifts = np.trunc(np.float32(dm_value) * shift_unit_raw).astype(np.int32)
                        group  = groups.setdefault((start, shifts.tobytes()), (block_origin + start * down_time_rate, shifts, []))
                        group[2].append({
                            'idx'      : idx,
                            'band'     : band,
                            'chunk'    : chunk,
                            'box_idx'  : box_idx,
                            'cx'       : float(cx),
                            'cy'       : float(cy),
                            'dm'       : float(dm_value),
                            'score'    : float(det_scores[box_idx]),
                            'toa_samp' : toa_samp,
                        })
                groups = list(groups.values())
                if cfg.verbose and (n_cands := sum(len(cands) for _, _, cands in groups)) > len(groups):
                    print(f'[Binary] {n_cands} candidates share {len(groups)} cutouts')

                # 7.8 binary 分类与输出：按 classifier_batch_size 分批；同一张检测图的 NPY 与底图只生成一次，后台顺序写出
                npy_paths, base_images = {}, {}
                for batch_start in range(0, len(groups), cfg.classifier_batch_size):
                    # 积压 16 个待写批次时，先等最早一批输出完成
                    if len(pending_output) == 16:
                        pending_output.popleft().result()
                    npy_arrays, plots, records = [], [], []
                    for (_, _, cands), burst, snr, raw_score, masked_score in classify_dual_batch(
                        groups[batch_start:batch_start + cfg.classifier_batch_size],
                        raw_data_gpu, rfi_args, class_model, cfg,
                    ):
                        class_score = min(raw_score, masked_score)
                        for cand in cands:
                            idx, band, chunk = cand['idx'], cand['band'], cand['chunk']
                            if cfg.verbose: print(f"Score: {cand['score']:.3f}, DM: {cand['dm']:.2f}, CLS: {class_score:.3f}")
                            npy_path = jpg_path = None
                            if cfg.save_npy:
                                if idx not in npy_paths:
                                    npy_paths[idx] = os.path.join(save_path, f'{block_name}-TS{j:0>2d}-FS{band}-DC{chunk}.npy')
                                    npy_arrays.append((npy_paths[idx], dm_images[idx, :, pixels].cpu().numpy()))
                                npy_path = npy_paths[idx]
                            if cfg.save_plot:
                                if idx not in base_images:
                                    base_images[idx] = cv2.cvtColor((images[idx].cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                                snr_label = f'{snr:.2f}' if snr is not None else 'NA'
                                jpg_path  = os.path.join(
                                    save_path,
                                    f"{block_name}-TS{j:0>2d}-FS{band}-BX{cand['box_idx']}-DM{cand['dm']:.1f}-SNR{snr_label}.jpg",
                                )
                                plots.append((base_images[idx], cand, burst, jpg_path, image_centers[idx]))
                            if manifest is not None:
                                toa_sec = cand['toa_samp'] * (time_reso * down_time_rate)
                                records.append({
                                    **run_meta,
                                    **block_meta,
                                    'toa_sec'                     : toa_sec,
                                    'signal_mjd'                  : block_start_mjd + toa_sec / 86400.0,
                                    'toa_sample_from_block_start' : cand['toa_samp'] * down_time_rate,
                                    'toa_sample_from_input_start' : (i - read_prefix_files) * file_leng + cand['toa_samp'] * down_time_rate,
                                    'slice_index'                 : j,
                                    'freq_slice'                  : band,
                                    'dm_chunk'                    : chunk,
                                    'box_idx'                     : cand['box_idx'],
                                    'cx'                          : cand['cx'],
                                    'cy'                          : cand['cy'],
                                    'dm'                          : cand['dm'],
                                    'det_score'                   : cand['score'],
                                    'class_score'                 : float(class_score),
                                    'class_score_raw'             : float(raw_score),
                                    'class_score_masked'          : float(masked_score),
                                    'snr'                         : snr,
                                    'dm_chunk_start'              : float(cfg.dm_min + chunk * dm_span),
                                    'dm_chunk_stop'               : float(cfg.dm_min + (chunk + 1) * dm_span),
                                    'jpg_path'                    : jpg_path,
                                    'npy_path'                    : npy_path,
                                })
                    if npy_arrays or plots or records:
                        pending_output.append(writer.submit(save_output, npy_arrays, plots, records, manifest, num_dm_chunks, dm_span, cfg))
        for future in pending_output:
            future.result()

# fmt: on
