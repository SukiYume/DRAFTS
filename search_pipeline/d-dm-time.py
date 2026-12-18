# fmt: off

# 固定 DM 单脉冲搜索：读取原始整数 -> RFI 掩码 -> GPU 消色散 -> 多倍率时间平均 -> binary 分类 -> 保存候选。
#   1. 输入窗口覆盖最大倍率的一张 512 点图像，并向后补读色散余量；重叠文件在显存中复用。
#   2. RFI 掩码（rfi_filter 开启时）：在 393.216 us × 512 coarse channel 统计矩阵上执行双尺度有界方差坏通道屏蔽，
#      可选子带同步性检测标记整格时间，坏通道在整个窗口置零。
#   3. 按细通道原始采样时移消色散（坏通道置 0、坏时间格随机替换为干净时刻真实采样），再平均到公共倍率与 512 通道。
#   4. 各倍率从公共结果继续平均；每张图加 1、除以通道均值，再按 5% / 95% 离散分位点截断并缩放到 [0, 1]。
#   5. binary 分批分类；通过阈值且峰值位于真实数据段的候选保存 NPY 和 JPG。
# 输出目录：save_base/source/CalData/date/beam/倍率/；观测末尾的窗口与色散余量用噪声补齐。
# 运行：CUDA_VISIBLE_DEVICES=0 python d-dm-time.py 0；观测路径、DM、section 数和模型路径在底部配置。

import os, re, sys, traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import cupy as cp
from astropy.io import fits

import seaborn  # noqa: F401  导入时注册 mako 色表
import matplotlib.pyplot as plt
from matplotlib import gridspec
plt.style.use('default')

import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
device = torch.device('cuda')  # 读取后的计算全在 GPU 上，本脚本要求 CUDA

from binary_model import build_binary_model

# 常量
RFI_TIME_RESOLUTION_US = 393.216                                                 # RFI 统计时间格，与下采样倍率无关
DISPERSION_CONSTANT    = 4.15e3                                                  # 色散延迟 Δt (s) = 4.15e3 × DM × (f_lo^-2 - f_hi^-2)，频率以 MHz 计


# 固定 DM 搜索配置；批处理入口也用关键字构造。DM 为物理单位 pc cm^-3，只支持非负值
@dataclass
class ProcessConfig:

    DM                         : float = 273.5  # 消色散使用的 DM
    prob                       : float = 0.6    # binary 正类概率不低于该值的块记为命中
    section_num                : int   = 32     # 切分任务的逻辑 section 总数（s-pbsspt.py 读取主配置中的同名字面量）
    down_sampling_rate_list    : tuple = (8,)   # 消色散后的时间下采样倍率，可设多个
    classifier_batch_size      : int   = 16     # 每批分类的图像数，控制峰值显存
    fits_prefetch_workers      : int   = 2      # FITS 读取线程数兼预读深度；0 为单线程、不预读后续文件
    # RFI
    rfi_filter                 : bool  = True   # 启用 393.216 us × 512 coarse channel 的双尺度有界方差坏通道掩码
    rfi_channel_sigma          : float = 10.0   # 双尺度有界方差相对两遍局域平滑带通的稳健偏离阈值（上侧 + 死通道）
    rfi_channel_max_time_bins  : int   = 4096   # 慢变尺度有界方差时间压缩上限点数
    rfi_zero_dm_filter         : bool  = False  # 多子带零 DM 检测，确认干扰后替换全频带
    rfi_zero_dm_sigma          : float = 5.5    # 子带两端滑动箱的联合触发阈值


# 以下 EXCLUDED_NAME_TAGS 与两个 organize 函数在 d-center-binary-gate.py、d-dm-time.py、c-manifest-build.py 中逐字相同，修改时同步。
# 文件名含这些标记的 FITS 不参与搜索
EXCLUDED_NAME_TAGS = ('_N_', '_W_', '_F_')


# 按 source/date/beam 聚合 data_path 下的 FITS，返回 [(identifier, 按文件名排序的 FITS 路径列表, info), ...]，
# info 含 source / date / beam；目录内没有 FITS 时逐个子目录递归
def organize_file_lists(data_path, beam_filter=None):

    path     = Path(data_path)
    all_fits = sorted(
        item.name for item in path.iterdir()
        if item.is_file() and item.suffix == '.fits'
        and not item.name.startswith('.')
        and not any(tag in item.name for tag in EXCLUDED_NAME_TAGS)
    )
    if not all_fits:
        subdirs = sorted(item for item in path.iterdir() if item.is_dir())
        return [task for subdir in subdirs for task in organize_file_lists(subdir, beam_filter)]

    # 每个文件只解析一次 -Mxx_ 标识，直接加入对应 beam；各组沿用文件名顺序
    beam_files, skipped = {}, 0
    for name in all_fits:
        match = re.search(r'-(M\d{2})_', name)
        if match is None:
            skipped += 1
        else:
            beam_files.setdefault(match.group(1), []).append(str(path / name))
    if skipped: print(f'[organize] {path}: 跳过 {skipped} 个无 -Mxx_ beam 标识的 FITS')
    if beam_filter and beam_filter != 'all':
        beam_files = {beam: files for beam, files in beam_files.items() if beam == beam_filter}
    source, date = path.parent.name, path.name

    return [(f'{source}_{date}_{beam}', beam_files[beam], {'source': source, 'date': date, 'beam': beam}) for beam in sorted(beam_files)]


# 从任意层级的输入路径收集任务。identifier 默认加输入路径名前缀，路径名等于 source 或 date 时沿用原标识；
# info 另记 root，以及 FITS 是否直接位于输入路径下（direct_fits，决定唯一的任务能否按文件切分）
def organize_file_lists_from_roots(data_paths, beam_filter=None):

    tasks = []
    for data_path in data_paths:
        root   = Path(data_path).name
        tasks += [
            (
                identifier if root in (info['source'], info['date']) else f'{root}_{identifier}',
                files, {**info, 'root': root, 'direct_fits': Path(files[0]).parent == Path(data_path)},
            )
            for identifier, files, info in organize_file_lists(data_path, beam_filter)
        ]

    return tasks


# 为当前 section 分配任务；分配规则与 d-center-binary-gate.py 相同，只有色散余量的计算不同。多个任务按文件数均衡地整 beam
# 分配；只有一个任务、且它的 FITS 直接位于输入路径下时，把文件按连续区间切成 section_num 段，identifier 以本段搜索的文件区间
# 结尾。每段末尾补读色散余量（只读不检索），info 记录 n_search_files（本段搜索的文件数）与 reference_file_leng（TOA 换算用的标称文件长度）
def distribute_file_lists(file_lists, section_num, section, config):

    if not 0 <= section < section_num:
        raise ValueError(f'section={section} 必须位于 [0, {section_num})')
    if len(file_lists) != 1 or not file_lists[0][2].get('direct_fits'):
        # 整 beam 分配：按文件数从大到小，依次交给当前文件总数最少的 section；各 section 由同一份任务列表算出相同结果
        loads, owner = [0] * section_num, {}
        for index in sorted(range(len(file_lists)), key=lambda i: -len(file_lists[i][1])):
            owner[index]         = loads.index(min(loads))
            loads[owner[index]] += len(file_lists[index][1])
        return [task for index, task in enumerate(file_lists) if owner[index] == section]

    identifier, fits_list, info = file_lists[0]
    section_size                = -(-len(fits_list) // section_num)
    start, stop                 = section * section_size, min((section + 1) * section_size, len(fits_list))
    if start >= stop: return []
    # 后向余量文件数由最低频相对最高频的色散时移换算，计算方式与 process_fits_list 相同
    with fits.open(fits_list[0], memmap=True, lazy_load_hdus=True) as f:
        time_reso      = f[1].header['TBIN']
        nominal_length = f[1].header['NAXIS2'] * f[1].header['NSBLK']
        freq           = f[1].data['DAT_FREQ'][0, :].astype(np.float64)
    max_shift  = int(4.15 * config.DM * (freq.min() ** -2 - freq.max() ** -2) * 1e3 / time_reso)
    post_files = -(-max_shift // nominal_length)
    task_info  = {**info, 'n_search_files': stop - start, 'reference_file_leng': nominal_length}

    return [(f'{identifier}_files{start:04d}-{stop - 1:04d}', fits_list[start:stop + post_files], task_info)]


# 以下 load_eval_model 与 load_binary_classifier 在 d-center-binary-gate.py 与 d-dm-time.py 中逐字相同，修改时两边同步。
# 加载权重并切换到 eval 模式：依次取 ema_state_dict、model_state_dict 或纯权重字典，去掉 DataParallel 保存的 module. 前缀
def load_eval_model(model, ckpt_path):

    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:  # torch < 1.13 没有 weights_only 参数
        state = torch.load(ckpt_path, map_location=device)
    state = state.get('ema_state_dict', state.get('model_state_dict', state))
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)

    return model.to(device).eval()


# 构建 binary 分类器（默认 2 类）并加载权重
def load_binary_classifier(ckpt_path, model_type='ConvNeXtNet', model_name='convnext_tiny', num_classes=2, dropout=0.5):

    model = build_binary_model(model_type=model_type, model_name=model_name, num_classes=num_classes, pretrained=False, dropout=dropout)

    return load_eval_model(model, ckpt_path)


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


# 固定 DM 消色散：每个线程输出一个 (时间, coarse channel) 像素，对 down_freq_rate 个细通道各自按原始采样时移取 rate 个采样，
# 求平均后再除以 pol_count 得到单偏振量级；apply_rfi 开启时坏通道输出 0（+1 归一化后成为常数背景），坏时间格按同一通道从
# fill_rows 中随机抽取干净采样替换。shifts 为以最高频为参考的细通道时移；融合 kernel 不生成完整的 float32 消色散矩阵与二维索引矩阵。
DEDISPERSE_KERNEL = cp.RawKernel(RANDOM_U32_SOURCE + r"""
extern "C" __global__
void dedisperse(const unsigned short* raw, const long long* shifts, float* out,
                const unsigned char* rfi_bad_coarse, const unsigned char* rfi_bad_time,
                const int* fill_rows, int n_fill, unsigned long long fill_seed,
                int apply_rfi, int rfi_down_time_rate,
                long long output_samples, int nchan, int down_freq_rate, int rate, int pol_count) {
    long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_samples * 512) return;
    long long t  = index / 512;
    int coarse_f = (int)(index % 512);
    if (apply_rfi && rfi_bad_coarse[coarse_f]) {
        out[index] = 0.0f;
        return;
    }
    int f0    = coarse_f * down_freq_rate;
    float sum = 0.0f;
    for (int dt = 0; dt < rate; ++dt) {
        for (int df = 0; df < down_freq_rate; ++df) {
            int f            = f0 + df;
            long long sample = t * rate + dt + shifts[f];
            long long source = sample;
            if (apply_rfi && n_fill > 0 && rfi_bad_time[sample / rfi_down_time_rate])
                source = fill_rows[(random_u32(fill_seed, sample, f, nchan) * (unsigned long long)n_fill) >> 32];
            sum += raw[source * nchan + f];
        }
    }
    out[index] = sum / ((float)pol_count * rate * down_freq_rate);
}
""", 'dedisperse')


# normalize_batch_gpu 在 d-center-binary-core.py 与 d-dm-time.py 中逐字相同，修改时两边同步。
# 逐图按 low / high 分位截断，并原位线性缩放到 [0, 1]（截断阈值即缩放端点）
def normalize_batch_gpu(data, low=0.01, high=0.995):

    flat = data.reshape(data.shape[0], -1)
    lo   = flat.kthvalue(round(flat.shape[1] * low), dim=1).values[:, None, None]
    hi   = flat.kthvalue(round(flat.shape[1] * high), dim=1).values[:, None, None]
    data.clamp_(lo, hi).sub_(lo).div_(hi - lo + 1e-8)


# 保存候选：归一化时频图 NPY，以及上方 profile、下方时频图的 JPG。path 为带目录的文件名前缀，JPG 文件名追加峰值时刻 (s)；
# time_start 为图像起点 (s)，time_reso 为下采样后的时间分辨率 (s)，peak_idx 已在主循环检查位于真实数据段
def save_output(data, peak_idx, time_start, time_reso, path, freq):

    np.save(f'{path}.npy', data)
    w, h      = data.shape
    profile   = np.mean(data, axis=1)
    peak_time = time_start + peak_idx * time_reso

    plt.figure(figsize=(5, 5))
    gs = gridspec.GridSpec(4, 1)
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.subplot(gs[0, 0])
    plt.plot(profile, color='royalblue', alpha=0.8, lw=1)
    plt.scatter(peak_idx, profile[peak_idx], color='red', s=100, marker='x')
    plt.xlim(0, w)
    plt.xticks([])
    plt.yticks([])

    plt.subplot(gs[1:, 0])
    plt.imshow(data.T, origin='lower', cmap='mako', aspect='auto')
    plt.scatter(peak_idx, 0, color='red', s=100, marker='x')
    plt.yticks(np.linspace(0, h, 6), np.int64(np.linspace(freq.min(), freq.max(), 6)))
    plt.xticks(np.linspace(0, w, 6), np.round(time_start + np.arange(6) * time_reso * w / 5, 2))
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (MHz)')
    plt.savefig(f'{path}-{peak_time}.jpg', format='jpg', dpi=200, bbox_inches='tight')
    plt.close()


# 固定 DM 搜索主循环：逐个输入块消色散，按各倍率下采样并分类，保存命中块：
#   fits_list           : 已排序的 FITS 路径列表
#   model               : binary 分类模型（已 eval、已在 device 上）
#   config              : ProcessConfig
#   save_path           : 结果目录，各倍率写入其下的 {rate:04d}/ 子目录
#   n_search_files      : 只检索前 n_search_files 个文件，其余只作色散读取余量；None 表示全部检索
#   reference_file_leng : 观测的标称单文件采样数，用于 TOA 换算；None 时取首个文件长度
def process_fits_list(fits_list, model, config, save_path, n_search_files=None, reference_file_leng=None):

    # 1. 配置检查；倍率用于除法、窗口长度和循环推进，检查后统一转为 Python 整数
    # 负 DM 的时移为负，消色散 kernel 会读到输入缓冲之前的显存
    if not np.isfinite(config.DM) or config.DM < 0:
        raise ValueError(f'DM={config.DM} 必须是有限非负数')
    if not len(config.down_sampling_rate_list) or any(not isinstance(rate, (int, np.integer)) or rate <= 0 for rate in config.down_sampling_rate_list):
        raise ValueError('down_sampling_rate_list 必须包含正整数倍率')
    if config.rfi_filter and (not isinstance(config.rfi_channel_max_time_bins, (int, np.integer)) or config.rfi_channel_max_time_bins <= 0):
        raise ValueError(f'rfi_channel_max_time_bins={config.rfi_channel_max_time_bins} 必须是正整数')
    rates        = [int(rate) for rate in config.down_sampling_rate_list]
    common_rate  = int(np.gcd.reduce(rates))  # 公共时间平均倍率，各倍率都能由它整数倍平均得到
    search_limit = len(fits_list) if n_search_files is None else n_search_files  # 排除 section 末尾只读的余量文件
    for rate in rates:
        os.makedirs(os.path.join(save_path, f'{rate:04d}'), exist_ok=True)

    # 2. 观测参数：各文件的真实采样数（最后一个 FITS 的 NAXIS2 可以不同）及其在列表中的起始采样；标称长度只用于 TOA
    lengths = [h['NAXIS2'] * h['NSBLK'] for h in (fits.getheader(path, 1) for path in fits_list)]
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    with fits.open(fits_list[0], memmap=True, lazy_load_hdus=True) as f:
        h         = f[1].header
        time_reso = h['TBIN']
        nchan     = h['NCHAN']
        pol_type  = str(h.get('POL_TYPE', '')).strip().upper()
        pol_count = 1 if h['NPOL'] == 1 or pol_type.startswith('IQUV') else 2
        freq      = f[1].data['DAT_FREQ'][0].astype(np.float64)
    # kernel 按 NCHAN / 512 个细通道平均成一个输出通道
    if nchan < 512 or nchan % 512:
        raise ValueError(f'NCHAN={nchan} 必须是 512 的正整数倍')
    file_leng = reference_file_leng or lengths[0]

    # 3. 频率统一为升序，预计算以最高频为参考的细通道原始采样时移与 RFI 统计格参数
    reverse_flag       = freq[0] > freq[-1]
    if reverse_flag: freq = freq[::-1]
    down_freq_rate     = nchan // 512
    rfi_down_time_rate = max(1, round(RFI_TIME_RESOLUTION_US / 1e6 / time_reso))
    coarse_freq        = freq.reshape(512, down_freq_rate).mean(axis=1)
    shifts             = (DISPERSION_CONSTANT * config.DM * (freq ** -2 - freq.max() ** -2) / time_reso).astype(np.int64)
    max_shift          = int(shifts.max())
    print(f'GPU 原始分辨率消色散：DM={config.DM}, 最大时移={max_shift}, 后下采样={rates}')

    # 4. 逐个输入块：读取 -> 消色散 -> 下采样 -> 分类 -> 保存；CuPy 共用 PyTorch 当前的 CUDA 设备与 stream，保证执行顺序
    file_cache, prefetch_futures, prefetch_next = {}, {}, 0
    with (
        ThreadPoolExecutor(max_workers=max(1, config.fits_prefetch_workers)) as prefetcher,
        cp.cuda.Device(torch.cuda.current_device()),
        cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream),
    ):
        shifts_gpu = cp.asarray(shifts)
        i          = 0
        while i < search_limit:
            # 4.1 检索文件 [i, end) 至少覆盖最大倍率的一张 512 点图像，每个倍率均向上补齐 512 点窗口；读取范围 [i, read_end) 再覆盖色散余量
            end            = min(search_limit, int(np.searchsorted(offsets, offsets[i] + max(rates) * 512)))
            real_samples   = int(offsets[end] - offsets[i])
            target_samples = max(-(-real_samples // (rate * 512)) * rate * 512 for rate in rates)
            needed_samples = target_samples + max_shift
            read_end       = min(len(fits_list), int(np.searchsorted(offsets, offsets[i] + needed_samples)))

            # 4.2 后台按文件顺序预读主机数组；GPU 上传和计算在主线程的同一 stream 上执行
            prefetch_stop = read_end + config.fits_prefetch_workers  # 切片自动截到列表末尾
            for path in fits_list[prefetch_next:prefetch_stop]:
                prefetch_futures[path] = prefetcher.submit(read_fits_data, path)
            prefetch_next = prefetch_stop

            # 4.3 逐文件上传并填入连续缓冲；只缓存与下一输入块重叠的文件，其余用完立即释放，节省峰值显存
            raw_data = cp.empty((needed_samples, nchan), dtype=cp.uint16)
            offset   = 0
            for file_index in range(i, read_end):
                path = fits_list[file_index]
                data = file_cache.pop(path, None)
                if data is None: data = load_fits_file(prefetch_futures.pop(path).result(), reverse_flag)
                count                           = min(data.shape[0], needed_samples - offset)
                raw_data[offset:offset + count] = data[:count]
                offset                         += count
                if file_index >= end: file_cache[path] = data
                del data  # 解码下一个文件前释放当前文件

            # 4.4 观测结束后用末尾真实采样的统计量生成噪声，补足窗口及色散余量
            if offset < needed_samples:
                tail              = raw_data[max(0, offset - 4096):offset].astype(cp.float32)
                noise             = cp.random.random((needed_samples - offset, nchan), dtype=cp.float32)
                noise            *= tail.std()
                noise            += tail.mean()
                raw_data[offset:] = cp.clip(noise, 0, 65535).astype(cp.uint16)
                del tail, noise

            # 4.5 多文件输入块以首文件命名，block 编号从零开始；起点时刻按标称文件长度换算，末尾短文件不改变 TOA
            filename           = Path(fits_list[i]).stem
            fits_number        = int(re.search(r'(\d{4})\.fits$', fits_list[i]).group(1))
            file_start_seconds = (fits_number - 1) * file_leng * time_reso
            print(f'Processing file {fits_number}: {filename}; real_samples={real_samples}, padded_samples={target_samples}')

            # 4.6 RFI 掩码与消色散：仅用真实数据段 [0, offset) 统计坏通道与零 DM 坏时间格，排除末尾合成噪声；每个输入块只消色散一次
            rfi_time_bins   = -(-needed_samples // rfi_down_time_rate)
            bad_channel_gpu = cp.zeros(512, dtype=cp.bool_)
            bad_time_gpu    = cp.zeros(rfi_time_bins, dtype=cp.bool_)
            fill_rows_gpu   = cp.empty(0, dtype=cp.int32)
            if config.rfi_filter:
                valid_bins      = max(1, offset // rfi_down_time_rate)
                valid_gpu       = cp.arange(rfi_time_bins) < valid_bins
                coarse_time_gpu = cp.empty((rfi_time_bins, 512), dtype=cp.float32)
                COARSE_TIME_KERNEL(
                    ((rfi_time_bins * 512 + 255) // 256,), (256,),
                    (
                        raw_data, coarse_time_gpu,
                        rfi_time_bins, needed_samples, nchan,
                        rfi_down_time_rate, down_freq_rate,
                    ),
                )
                coarse_time_gpu  = coarse_time_gpu[valid_gpu]
                coarse_mean_gpu  = coarse_time_gpu.mean(axis=0)
                coarse_time_gpu += pol_count
                coarse_time_gpu /= coarse_mean_gpu + pol_count
                bad_channel_gpu  = bad_channel_mask_gpu(coarse_time_gpu, coarse_mean_gpu, config.rfi_channel_sigma, config.rfi_channel_max_time_bins)
                if config.rfi_zero_dm_filter:
                    bad_time_gpu  = zero_dm_time_mask_gpu(
                        coarse_time_gpu, bad_channel_gpu, coarse_freq,
                        time_reso * rfi_down_time_rate, config.rfi_zero_dm_sigma, valid_gpu,
                    )
                    clean_bins    = cp.flatnonzero(valid_gpu & ~bad_time_gpu).astype(cp.int32)
                    fill_rows_gpu = (clean_bins[:, None] * rfi_down_time_rate + cp.arange(rfi_down_time_rate, dtype=cp.int32)).ravel()
                    fill_rows_gpu = fill_rows_gpu[fill_rows_gpu < offset]
                    if not fill_rows_gpu.size: bad_channel_gpu.fill(True)  # 全窗无干净采样时，整窗置零
                del coarse_time_gpu, coarse_mean_gpu, valid_gpu

            common_gpu = cp.empty((target_samples // common_rate, 512), dtype=cp.float32)
            DEDISPERSE_KERNEL(
                ((common_gpu.size + 255) // 256,), (256,),
                (
                    raw_data, shifts_gpu, common_gpu,
                    bad_channel_gpu, bad_time_gpu, fill_rows_gpu, np.int32(fill_rows_gpu.size),
                    np.uint64(i), np.int32(config.rfi_filter), np.int32(rfi_down_time_rate),
                    np.int64(common_gpu.shape[0]), np.int32(nchan),
                    np.int32(down_freq_rate), np.int32(common_rate), np.int32(pol_count),
                ),
            )
            common_data = torch.from_dlpack(common_gpu)
            del raw_data, bad_channel_gpu, bad_time_gpu, fill_rows_gpu  # 同一 CUDA stream 顺序执行，消色散后即可释放输入缓冲
            # CuPy 和 PyTorch 各自维护内存池；归还闲置的原始数据缓冲，留给模型及同卡进程
            cp.get_default_memory_pool().free_all_blocks()

            # 4.7 各倍率下采样、分类与保存
            for rate in rates:
                nblocks    = -(-real_samples // (rate * 512))
                extra_rate = rate // common_rate
                image_reso = time_reso * rate  # 该倍率图像每个时间点的时长 (s)

                # 各倍率使用独立图像缓冲（extra_rate 为 1 时 mean 同样新分配），后续原位归一化不会修改公共消色散结果
                images = common_data[:nblocks * 512 * extra_rate].reshape(nblocks, 512, extra_rate, 512).mean(dim=2)

                # 每个倍率独立记录命中结果，分批推理以限制模型和归一化的显存峰值
                detected_blocks, detected_scores = [], []
                for batch_start in range(0, nblocks, config.classifier_batch_size):
                    with torch.inference_mode():
                        # 预处理与 core 的 binary 分支一致：先校正带通，再用离散分位点缩放
                        batch  = images[batch_start:batch_start + config.classifier_batch_size].add_(1.0)
                        batch /= batch.mean(dim=1, keepdim=True)
                        normalize_batch_gpu(batch, low=0.05, high=0.95)
                        scores = model(batch[:, None]).softmax(dim=1)[:, 1]

                        # 分数和编号体积很小；完整图像只在命中时下载
                        for hit in torch.nonzero(scores >= config.prob).flatten().cpu().tolist():
                            block     = batch_start + hit
                            candidate = batch[hit].cpu().numpy()
                            peak_idx  = int(candidate.mean(axis=1).argmax())
                            # 峰值时间点的起始采样位于补齐段时跳过；真实末尾半窗口仍参与检测
                            if (block * 512 + peak_idx) * rate >= real_samples: continue
                            detected_blocks.append(block)
                            detected_scores.append(scores[hit].item())
                            save_output(
                                candidate, peak_idx, file_start_seconds + block * 512 * image_reso, image_reso,
                                os.path.join(save_path, f'{rate:04d}', f'{filename}-{block:04d}'), freq,
                            )

                print(f'{rate:04d} Detected blocks: {detected_blocks} Score: {detected_scores}')
                del images, batch  # batch 是 images 的视图，两者都释放后显存才能归还

            # 公共消色散结果在全部倍率完成后释放，随后推进到下一输入块
            del common_data, common_gpu
            i = end


if __name__ == '__main__':

    # 1. 配置：section 编号由提交器传入，默认执行第 0 段
    section = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    # s-pbsspt.py 用正则读取这里唯一的字面量 "section_num = N,"，修改时保持该写法
    config = ProcessConfig(
        DM                      = 1376.5,
        prob                    = 0.6,
        section_num             = 32,
        down_sampling_rate_list = (8,),  # 支持多个倍率，例如 (4, 8, 16, 32)；公共数据按最大公约数复用
        classifier_batch_size   = 32,    # 每批分类的图像数，控制峰值显存
        fits_prefetch_workers   = 2,     # FITS 读取线程数兼预读深度；0 为单线程、不预读后续文件
    )

    # 模型：ConvNeXt Small binary 分类器
    classifier_name = 'convnext_small'
    classifier_ckpt = './models/binary_best_model_conv_small_ema.pth'

    # 观测路径与输出位置：data_path 可以是任意层级的目录（数据根、source、date，或直接含 FITS 的目录），非 None 时覆盖
    # data_paths；多目标时设 data_path=None，在 data_paths 中列出各观测路径，或用 data_paths_file 逐行记录观测目录
    data_path       = '/path/to/fast_observation/source/date/'
    data_paths      = []
    data_paths_file = None
    save_base       = '/path/to/drafts_search_output/'
    output_source   = None   # 可设统一的输出源名，用于合并同一源的目录别名
    beam_filter     = 'M01'  # 'M01' / 'M02' / ... / 'all' / None
    if data_path is not None:
        data_paths = [data_path]
    elif data_paths_file is not None:
        data_paths = [
            line.strip() for line in Path(data_paths_file).read_text(encoding='utf-8').splitlines()
            if line.strip() and not line.lstrip().startswith('#')
        ]
        if not data_paths: raise ValueError(f'{data_paths_file} 中没有观测路径')

    # 2. 收集并分配任务；当前 section 为空时直接结束
    print(f'Organizing file lists from {data_paths}')
    all_file_lists = organize_file_lists_from_roots(data_paths, beam_filter)
    print(f'Total file lists: {len(all_file_lists)}')
    section_file_lists = distribute_file_lists(all_file_lists, config.section_num, section, config)
    print(f'Section {section} processing {len(section_file_lists)} file lists')
    if not section_file_lists: sys.exit(0)

    # 3. 加载一次模型，供当前 section 的全部任务复用
    model = load_binary_classifier(classifier_ckpt, model_name=classifier_name)
    print(f'[Model] classifier={classifier_name} ckpt={classifier_ckpt}')

    # 4. 逐任务执行；单个任务失败后继续处理其余任务
    save_root = Path(save_base)
    failures  = []
    for identifier, fits_list, info in section_file_lists:
        print(f"\n{'=' * 60}\nProcessing: {identifier}\nFiles: {len(fits_list)}\n{'=' * 60}")
        # save_base 可以是公共输出根目录，也可以已经包含 source；避免重复追加同名目录
        source_name = output_source or info['source']
        save_path   = (save_root if save_root.name == source_name else save_root / source_name) / 'CalData' / info['date'] / info['beam']
        try:
            process_fits_list(
                fits_list, model, config, save_path,
                n_search_files=info.get('n_search_files'), reference_file_leng=info.get('reference_file_leng'),
            )
            print(f'Successfully processed {identifier}')
        except Exception as exc:  # 单个任务失败不中断其余任务；失败原因已随 traceback 打印
            print(f'Error processing {identifier}: {exc}')
            traceback.print_exc()
            failures.append(identifier)

    # 有失败任务时 sys.exit 把失败列表写到 stderr 并以状态 1 退出，s-pbsspt.py 据此把该 section 计为失败
    if failures: sys.exit(f'Failed tasks ({len(failures)}): {", ".join(failures)}')

# fmt: on
