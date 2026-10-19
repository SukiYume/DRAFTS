# fmt: off
"""两阶段单脉冲搜索核心：原始时间/频率分辨率 GPU 消色散 + CenterNet 检测 + binary 分类。

每个搜索 block 的数据流：
  1. 读盘：输入窗口 = 负 DM 余量 + 搜索 block + 正 DM 余量；后台线程只读原始整数（2-bit 保持打包），
     滑动缓存让重叠文件只读一次盘，并预读后续文件
  2. 上传：原始整数上传后在 GPU 上解包并按 NPOL/POL_TYPE 合成 uint16 总强度；与上一 block 重叠的文件在
     显存内前移复用，只上传新文件
  3. RFI：在 393.216 us × 512 coarse channel 统计矩阵上求通道均值、entropy 频率掩码与可选的零 DM 时间掩码（步骤见
     ``rfi_channel_mask_gpu`` / ``rfi_zero_dm_mask_gpu``）；坏文件与观测首尾的补齐段不参与统计，内容按通道
     从本窗口干净的真实采样中随机抽取
  4. 消色散：应用均值与掩码后求每个起点的 R 采样窗口和，按细通道整数时移累加，直接输出检测图时间
     分辨率的全带 / 低半带 / 高半带三幅 DM-time
  5. 检测：DM 方向每 2 个 trial 平均成 512×512 检测图，分位数归一化后送 CenterNet；decode_fn 由 caller
     传入，对每张图返回 ``(scores_np, centers_xy_np)``，亚像素中心一直保留到 DM 与 TOA 换算
  6. 分类：候选按起点与逐通道时移去重后生成消色散时频 cutout，binary 分类器对原始切片与 RFI 掩码切片
     分别判定，两次都通过才保存 JPG / NPY / manifest

性能设计：
  * 原始数据、时移表与窗口和缓冲常驻显存；CuPy ↔ PyTorch 经 DLPack 零拷贝
  * 窗口和按 (freq, r, q) 存放：消色散每个输出、每个细通道只读一次，同一 warp 读取相邻地址；
    直接累加窗口和，没有前缀和大数相减的 float32 抵消误差
  * 时移预先拆成 (s // R, s % R)，消色散 hot loop 内没有整数除法
  * 窗口和按 prefix_channel_chunk 个细通道分块，缓冲在块间复用，消色散在块间延续 float32 累加
  * binary cutout 用一个 kernel 完成整批候选的消色散、时间与频率平均
"""

import os, json
from statistics import NormalDist
import numpy as np
import cupy as cp
from astropy.io import fits
from contextlib import nullcontext
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from cupyx.scipy.ndimage import uniform_filter1d

import cv2
import seaborn as sns
import matplotlib.pyplot as plt
cv2.setNumThreads(4)
plt.style.use('default')
_BURST_CMAP = sns.color_palette('mako', as_cmap=True)

import torch
# gate 通过 core.device 选择模型设备。
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. 常量与配置 -------------------------------------------------------------------------------

# 检测图 DM 轴 512 像素、每像素平均 2 个 trial，即每张图 1024 个 DM trial。
DM_TRIALS_PER_CHUNK    = 1024
# 搜索时间分辨率 = SEARCH_TIME_UNIT_US × time_factor；RFI 统计时间分辨率固定。
SEARCH_TIME_UNIT_US    = 49.152
RFI_TIME_RESOLUTION_US = 393.216
# 色散延迟 Δt (s) = DISPERSION_CONSTANT × DM × (f_lo^-2 - f_hi^-2)，频率以 MHz 计。
DISPERSION_CONSTANT    = 4.15e3
# 读取失败时整个文件以补齐段替代的异常类型。
_FITS_ERRORS           = (OSError, ValueError, KeyError, IndexError, TypeError)


@dataclass
class ProcessConfig:
    """搜索配置。DM 为物理单位 pc cm^-3，搜索区间 ``[dm_min, dm_min + dm_range)``；
    trial 数 dm_range / dm_step 必须是 1024 的整数倍（每张检测图 1024 个 trial）。"""

    # DM 网格与检测
    dm_min: float                  = 0.0
    dm_range: float                = 4096.0
    dm_step: float                 = 1.0
    dm_threshold: float            = 50.0   # 只保留 DM 高于该值的候选
    block_size: int                = 8192   # 每张检测图的搜索采样数（512 的整数倍）
    det_prob: float                = 0.45   # CenterNet 置信度阈值
    section_num: int               = 5      # gate 切分任务用，core 不读取
    time_factor: float             = 8.0    # 搜索时间分辨率 = 49.152 us × time_factor
    # binary 分类
    class_block_size: int          = 512    # cutout 的搜索采样数
    class_threshold: float         = 0.5    # 原始与掩码切片的正类概率都须严格大于该值
    classifier_batch_size: int     = 64
    # 性能
    prefix_channel_chunk: int      = 512    # 每轮窗口和覆盖的细通道数
    fits_prefetch_workers: int     = 2      # FITS 读取线程数兼预读深度；1 为串行
    # RFI：*_sigma 均为稳健标准差的倍数（活跃格由下侧分位数换算，entropy 与零 DM 用 1.4826 × MAD）；*_bins 均以 393.216 us 统计格计
    rfi_filter: bool               = True
    rfi_active_sigma: float        = 3.0    # 宽带活跃时间格阈值（高于安静电平的标准差倍数）；活跃格不参与通道均值、entropy 与零 DM 的 CV 统计，数据不屏蔽
    rfi_active_smooth_bins: int    = 64     # 判定活跃格前逐格通道中位数的平滑格数（≈ 25 ms）
    rfi_active_quantile: float     = 0.3    # 活跃格判定的安静电平分位数；宽带脉冲占窗口不超过 1 - 该值时仍能判出
    rfi_entropy_sigma: float       = 13.5   # entropy 偏离中位数（双边）超过该倍数的通道屏蔽；13.5 σ ≈ 20 MAD
    rfi_entropy_max_time_bins: int = 4096   # 慢变尺度 entropy 时间方向压缩到的最多点数；另在不压缩的统计分辨率上再判一次
    rfi_zero_dm_filter: bool       = False  # 零 DM 时间掩码默认关闭：它会切掉宽于色散延迟的真实宽脉冲（如 LPT）
    rfi_zero_dm_sigma: float       = 8.0    # 零 DM 平均高于中位数的倍数
    rfi_zero_dm_cv_sigma: float    = 3.0    # 单个好通道高于 1 + 该倍数 × CV 记为占用
    rfi_zero_dm_occupancy: float   = 0.03   # 零 DM 判坏还要求占用的好通道达到该占比
    rfi_zero_dm_dilate_bins: int   = 1      # 零 DM 坏时间格向两侧各扩的格数
    # 输出
    save_npy: bool                 = True
    save_plot: bool                = True
    save_manifest: bool            = True
    manifest_name: str             = 'candidate_manifest.jsonl'
    verbose: bool                  = False

# 2. 观测参数与 FITS 读取 --------------------------------------------------------------------

# 观测参数（模块级全局量），由 read_obs_params 按首个 FITS 头写入：
#   freq               (NCHAN,) float32 升序频率 (MHz)；reverse_freq 为 True 时解码翻转频率轴
#   nchan              细通道数 NCHAN；down_freq_rate = NCHAN / 512，即每个 coarse channel 的细通道数
#   time_reso          采样时间 TBIN (s)；file_leng 为单个 FITS 的采样数
#   down_time_rate     搜索时间分辨率（49.152 us × time_factor）对应的原始采样数
#   rfi_down_time_rate RFI 统计时间分辨率（393.216 us）对应的原始采样数
#   nbits / pol_count  采样位数；合成总强度时相加的偏振数（1 或 2）
freq = nchan = time_reso = file_leng = down_freq_rate = down_time_rate = rfi_down_time_rate = None
nbits = pol_count = reverse_freq = None


def raw_sample_count(target_us, label):
    """目标时间分辨率对应的原始采样数，必须是 TBIN 的正整数倍。"""

    ratio = target_us / 1e6 / time_reso
    count = round(ratio)
    if count < 1 or not np.isclose(ratio, count, rtol=0.0, atol=1e-6):
        raise ValueError(f'{label} {target_us:g} us 必须是 TBIN={time_reso:g} s 的正整数倍；当前比值为 {ratio:g}')

    return count


def read_obs_params(file_name, time_factor):
    """读取 FITS 头并写入观测参数全局量（见上方说明）；pol_count 与 read_fits_data 的偏振合成规则相同。"""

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

    bandwidth          = abs(obs_bw)
    pol_count          = 1 if npol == 1 or pol_type.startswith('IQUV') else 2
    reverse_freq       = obs_bw < 0
    freq               = obs_freq - bandwidth / 2 + np.arange(nchan, dtype=np.float32) * bandwidth / nchan
    down_freq_rate     = nchan // 512
    down_time_rate     = raw_sample_count(SEARCH_TIME_UNIT_US * time_factor, f'搜索时间分辨率（time_factor={time_factor:g}）')
    rfi_down_time_rate = raw_sample_count(RFI_TIME_RESOLUTION_US, 'RFI 统计时间分辨率')


# 以下 read_fits_data、_UNPACK_KERNEL、load_fits_file 在 d-center-binary-core.py 与 d-dm-time.py 中逐字相同，修改时两边同步。
def read_fits_data(file_name):
    """后台线程只读原始整数、不解码，返回 ``(raw, layout)`` 交给 load_fits_file 上传。

    raw 为按 FITS 行排列的 uint8：8-bit 只保留合成总强度要用的前 pol_count 路偏振，2-bit 保持整行打包。
    总强度按 NPOL/POL_TYPE 合成：单偏振或 Stokes（IQUV，I 在第 0 路）取第 0 路，其余（AABB、AABBCRCI 等）
    取前两路自相关之和。
    """

    with fits.open(file_name, memmap=True, lazy_load_hdus=True) as f:
        h                  = f[1].header
        nrows, nsblk       = h['NAXIS2'], h['NSBLK']
        npol, nchan, nbits = h['NPOL'], h['NCHAN'], h['NBITS']
        pol_type           = str(h.get('POL_TYPE', '')).strip().upper()
        pol_count          = 1 if npol == 1 or pol_type.startswith('IQUV') else 2
        if nbits == 8:
            # 先选偏振再拷贝，省掉其余偏振的主机副本与上传。
            raw  = np.ascontiguousarray(f[1].data['DATA'].reshape(nrows, nsblk, npol, nchan)[:, :, :pol_count])
            npol = pol_count
        elif nbits == 2:
            raw = np.ascontiguousarray(f[1].data['DATA'].reshape(nrows, -1))
        else:
            raise ValueError(f'NBITS={nbits} 不受支持，只支持 2 或 8')
    layout = dict(samples=nrows * nsblk, nsblk=nsblk, npol=npol, nchan=nchan, nbits=nbits, pol_count=pol_count)

    return raw.reshape(nrows, -1), layout


# 每个线程输出一个 (时间, 频率) 的 uint16 总强度：前 pol_count 路偏振相加，频率翻转同时完成。8-bit 每字节一个采样；
# 2-bit 每字节 4 个采样、高位在前。按 FITS 行定位，行尾的字节对齐填充不会被读到。
_UNPACK_KERNEL = cp.RawKernel(r"""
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


def load_fits_file(host_data, reverse, out=None):
    """上传 read_fits_data 读出的原始整数，在 GPU 上解码成 (采样数, NCHAN) uint16 总强度；reverse 为 True 时翻转频率轴。

    结果写入 out（连续的 uint16 显存，None 时新分配）并返回。
    """

    raw, layout = host_data
    out         = cp.empty((layout['samples'], layout['nchan']), dtype=cp.uint16) if out is None else out
    _UNPACK_KERNEL(((out.size + 255) // 256,), (256,),
                   (cp.asarray(raw), out, np.int64(out.size), np.int64(raw.shape[1]), np.int32(layout['nsblk']),
                    np.int32(layout['npol']), np.int32(layout['nchan']), np.int32(layout['nbits']),
                    np.int32(layout['pol_count']), np.int32(reverse)))

    return out


def get_fits_start_mjd(file_name):
    """由 PSRFITS 主头的 STT_IMJD / STT_SMJD / STT_OFFS 计算文件起始 MJD。"""

    with fits.open(file_name, memmap=True, lazy_load_hdus=True) as f:
        h = f[0].header
        return h['STT_IMJD'] + (h['STT_SMJD'] + h['STT_OFFS']) / 86400.0

# 3. DM 网格、色散余量与参数自检 ---------------------------------------------------------------

def validate_config(cfg):
    """观测参数读入后检查 DM 网格、检测图时间轴与采样整除关系，汇总报告全部错误。

    返回 ``(dm_trials, 末 trial DM, 前向余量文件数, 后向余量文件数)``：负 / 正 DM 分别需要向前 / 向后补读的 FITS 文件数，
    由最低频相对最高频的最大色散延迟换算。
    """

    errors = []
    # DM 网格：trial 数 dm_range / dm_step 须是整数，且是每张检测图 trial 数的整数倍。
    dm_min, dm_range, dm_step = cfg.dm_min, cfg.dm_range, cfg.dm_step
    dm_trials                 = round(dm_range / dm_step)
    if not np.isclose(dm_range / dm_step, dm_trials, rtol=0.0, atol=1e-6):
        errors.append(f'dm_range / dm_step = {dm_range / dm_step:g} 必须是整数')
    elif dm_trials % DM_TRIALS_PER_CHUNK:
        chunks      = dm_trials // DM_TRIALS_PER_CHUNK
        suggestions = ' 或 '.join(f'{n * DM_TRIALS_PER_CHUNK * dm_step:g}' for n in (chunks, chunks + 1) if n > 0)
        errors.append(f'DM trial 总数 {dm_trials} 必须是 {DM_TRIALS_PER_CHUNK} 的整数倍；保持 dm_step 不变时，可将 dm_range 改为 {suggestions}')
    # 检测图时间轴 512 像素；单文件采样数须能被时间降采样率整除。
    if cfg.block_size % 512:
        errors.append(f'block_size {cfg.block_size} 必须是 512 的整数倍')
    if file_leng % down_time_rate:
        errors.append(f'file_leng {file_leng} 必须能被 down_time_rate {down_time_rate} 整除')
    if cfg.rfi_filter and file_leng % rfi_down_time_rate:
        errors.append(f'file_leng {file_leng} 必须能被固定 RFI 下采样率 rfi_down_time_rate {rfi_down_time_rate} 整除')
    if errors:
        raise ValueError('ProcessConfig 参数自检失败:\n  - ' + '\n  - '.join(errors))

    dm_last_trial  = float(dm_min + (dm_trials - 1) * dm_step)
    samples_per_dm = DISPERSION_CONSTANT * (freq.min() ** -2 - freq.max() ** -2) / time_reso
    pre_files      = int(np.ceil(int(max(0.0, -dm_min) * samples_per_dm) / file_leng))
    post_files     = int(np.ceil(int(max(0.0, dm_last_trial) * samples_per_dm) / file_leng))

    return dm_trials, dm_last_trial, pre_files, post_files

def compute_dispersion_margins(fits_file, cfg):
    """gate 用：读取观测参数、自检配置，返回 ``(前向余量文件数, 后向余量文件数)``。"""

    read_obs_params(fits_file, cfg.time_factor)

    return validate_config(cfg)[2:]

# 4. 常驻显存缓冲 -----------------------------------------------------------------------------

@dataclass
class DedispersionCache:
    """跨 block 复用的常驻显存缓冲。

    令 R 为检测图一个时间像素的原始采样数。``window_sum_gpu[ch, r, q]`` 是从原始采样 q R + r 起 R 个
    归一化采样之和；时移 s 预先拆成 ``(s // R, s % R)``，输出像素 y 的时间窗 [s + y R, s + (y + 1) R)
    即 ``window_sum_gpu[ch, s % R, s // R + y]``。
    """

    shift_qr_gpu: cp.ndarray    # (dm_trials, NCHAN, 2) int32，含搜索起点偏移的时移 (s // R, s % R)
    shift_unit_raw: np.ndarray  # (NCHAN,) float32，每单位 DM 的原始采样时移（cutout 用）
    dm_time_gpu: cp.ndarray     # (3, dm_trials, 输出像素数) float32：全带 / 低半带 / 高半带
    raw_data_gpu: cp.ndarray    # (窗口采样数, NCHAN) uint16 输入窗口
    window_sum_gpu: cp.ndarray  # (channel_chunk, R, ceil(窗口采样数 / R)) float32，R 采样窗口和
    block_sum_gpu: cp.ndarray   # (channel_chunk, ceil(窗口采样数 / R)) float32，各 R 采样块之和
    resident_parts: list = field(default_factory=list)  # 显存中各分段的 [(来源 key, 采样数)]；key 为 None 不可复用


def build_dedispersion_cache(dm_trials, n_pixels, rate, window_samples, block_origin, cfg):
    """预计算逐细通道时移表并分配常驻显存缓冲。

    Args:
        dm_trials      : DM trial 数。
        n_pixels       : 每个 block 的输出像素数（每 512 像素对应一个 block_size）。
        rate           : 每个输出像素的原始采样数 R = down_time_rate × block_size / 512。
        window_samples : 输入窗口的原始采样数，含负/正 DM 两侧的读取余量。
        block_origin   : 搜索 block 起点在输入窗口中的原始采样位置。
    """

    # 以最高频为参考的色散时移；保留原始采样精度，时间平均在频率对齐之后由 kernel 完成。
    freq_inv2      = np.float32(1.0) / np.square(freq)
    shift_unit_raw = np.float32(DISPERSION_CONSTANT / time_reso) * (freq_inv2 - freq_inv2[-1])
    dm_values      = np.arange(dm_trials, dtype=np.float32) * cfg.dm_step + cfg.dm_min
    shift          = np.trunc(dm_values[:, None] * shift_unit_raw).astype(np.int32) + np.int32(block_origin)
    shift_q        = shift // rate
    channel_chunk  = min(cfg.prefix_channel_chunk, nchan)
    q_len          = -(-window_samples // rate)

    return DedispersionCache(
        shift_qr_gpu   = cp.asarray(np.stack((shift_q, shift - shift_q * rate), axis=-1)),
        shift_unit_raw = shift_unit_raw,
        dm_time_gpu    = cp.empty((3, dm_trials, n_pixels), dtype=cp.float32),
        raw_data_gpu   = cp.empty((window_samples, nchan), dtype=cp.uint16),
        window_sum_gpu = cp.empty((channel_chunk, rate, q_len), dtype=cp.float32),
        block_sum_gpu  = cp.empty((channel_chunk, q_len), dtype=cp.float32),
    )

# 5. 输入窗口：上传与补齐 -----------------------------------------------------------------------

def part_length(part):
    """输入分段的采样数：文件分段为 read_fits_data 的 ``(raw, layout)``，补齐段本身就是长度。"""

    return part[1]['samples'] if isinstance(part, tuple) else int(part)


def upload_window(window, dd_cache):
    """把输入窗口 ``[(来源 key, 文件原始整数或补齐段长度), ...]`` 解码写入 raw_data_gpu，返回补齐段 [(start, stop)]
    （内容稍后由 fill_padding_gpu 生成）。

    上一窗口末尾若干分段与本窗口开头相同（key 相同且非 None）时在显存内前移复用，只上传、解码其余文件分段。
    """

    layout       = [(key if isinstance(part, tuple) else None, part_length(part)) for key, part in window]
    previous     = dd_cache.resident_parts
    reuse, shift = 0, 0
    for start in range(len(previous)):
        tail = previous[start:]
        if tail == layout[:len(tail)] and all(key is not None for key, _ in tail):
            reuse, shift = len(tail), sum(length for _, length in previous[:start])
            break
    if shift:
        # 目标区间在源区间之前；每次最多复制 shift 个采样，保证源与目标不重叠。
        reuse_len = sum(length for _, length in layout[:reuse])
        for begin in range(0, reuse_len, shift):
            end = min(begin + shift, reuse_len)
            dd_cache.raw_data_gpu[begin:end] = dd_cache.raw_data_gpu[shift + begin:shift + end]

    offset, padding = 0, []
    for index, ((_, part), (_, length)) in enumerate(zip(window, layout)):
        if not isinstance(part, tuple):
            padding.append((offset, offset + length))
        elif index >= reuse:
            load_fits_file(part, reverse_freq, dd_cache.raw_data_gpu[offset:offset + length])
        offset += length
    dd_cache.resident_parts = layout

    return padding


# Kernel 源码只用 ASCII：部分 NVRTC 版本不接受非 ASCII 注释。
# 补齐段填充：每个采样用 splitmix64(seed, 行, 通道) 生成随机数，取同一通道、随机一个源行的真实采样；
# 没有源行时退回 [0, uniform_high) 均匀整数。补齐段与源行不重叠，可在同一缓冲内原位读写。
_FILL_PADDING_KERNEL = cp.RawKernel(r"""
extern "C" __global__
void fill_padding(unsigned short* raw_data, const int* source_rows, int n_source,
                  int uniform_high, int row_begin, int row_end, int freq_size,
                  unsigned long long seed) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= freq_size) return;
    for (int t = row_begin + blockIdx.y; t < row_end; t += gridDim.y) {
        unsigned long long z = seed + ((unsigned long long)t * freq_size + f + 1) * 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        unsigned long long u = (z ^ (z >> 31)) >> 32;
        raw_data[(size_t)t * freq_size + f] = n_source > 0
            ? raw_data[(size_t)source_rows[(u * (unsigned long long)n_source) >> 32] * freq_size + f]
            : (unsigned short)((u * (unsigned long long)uniform_high) >> 32);
    }
}
""", 'fill_padding')


def fill_padding_gpu(raw_data_gpu, padding, source_bins_gpu, seed):
    """补齐段的每个采样独立地取同一通道、``source_bins_gpu`` 选中的 RFI 时间格内随机时刻的真实采样；
    一个时间格都没选中时退回均匀整数噪声。"""

    bins         = cp.flatnonzero(source_bins_gpu).astype(cp.int32)
    source_rows  = (bins[:, None] * rfi_down_time_rate + cp.arange(rfi_down_time_rate, dtype=cp.int32)).ravel()
    source_rows  = source_rows[source_rows < raw_data_gpu.shape[0]]
    uniform_high = (2 ** nbits - 1) * pol_count + 1
    for start, stop in padding:
        _FILL_PADDING_KERNEL(((nchan + 255) // 256, min(stop - start, 65535)), (256,),
                             (raw_data_gpu, source_rows, source_rows.size, uniform_high, start, stop, nchan, np.uint64(seed)))

# 6. RFI 统计 ---------------------------------------------------------------------------------

@dataclass
class RFIMask:
    """单个输入窗口的 RFI 统计，DM-time 与 binary cutout 共用。"""

    coarse_mean_gpu: cp.ndarray  # (512,) float32，真实数据上的 coarse channel 均值（原始单位；RFI 开启时只取非活跃时间格）
    bad_channel_gpu: cp.ndarray  # (512,) bool，entropy 频率掩码
    bad_time_gpu: cp.ndarray     # (ceil(窗口采样数 / rfi_down_time_rate),) bool，零 DM 时间掩码


# 393.216 us × 512 coarse channel 统计矩阵：每个线程对一个 (时间格, coarse channel) 求原始采样均值。
_COARSE_TIME_KERNEL = cp.RawKernel(r"""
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


def robust_outliers_gpu(values_gpu, nsigma, floor=0.0, two_sided=False):
    """偏离中位数超过 nsigma 倍稳健标准差（1.4826 × MAD）的点；two_sided 为 False 时只判高于中位数。

    entropy、零 DM 两处阈值统一用这一约定；``floor`` 是稳健标准差的数值下限，保护 MAD 为 0 的常量输入。
    """

    deviation = values_gpu - cp.median(values_gpu)
    sigma     = cp.maximum(np.float32(1.4826) * cp.median(cp.abs(deviation)), floor)

    return (cp.abs(deviation) if two_sided else deviation) > nsigma * sigma


# entropy 所需的两个逐通道和 sum(e^-x) 与 sum(x e^-x)；双精度累加，不生成中间矩阵。
_SOFTMIN_WEIGHT_SUM = cp.ReductionKernel('T x', 'float64 out', 'exp(-(double)x)', 'a + b', 'out = a', '0', 'softmin_weight_sum')
_SOFTMIN_MOMENT_SUM = cp.ReductionKernel('T x', 'float64 out', '(double)x * exp(-(double)x)', 'a + b', 'out = a', '0', 'softmin_moment_sum')


def rfi_channel_mask_gpu(raw_data_gpu, valid_bins_gpu, cfg):
    """频率通道掩码：在 393.216 us × 512 coarse channel 统计矩阵上求通道均值 → 单偏振量级 +1 后除以均值 → 排除宽带活跃
    时间格后重求通道均值 → 两种时间尺度的 entropy 判坏。

    ``valid_bins_gpu`` 为 False 的时间格（补齐段）不参与统计，None 表示全部有效。返回
    ``(coarse_mean_gpu, bad_channel_gpu, normalized_gpu, quiet_gpu)``：通道均值为原始单位（RFI 开启时只取非活跃时间格）；
    normalized_gpu 是归一化到通道均值 1 的有效时间格统计矩阵，quiet_gpu 是其中的非活跃时间格，两者供零 DM 判定，
    RFI 关闭时均为 None。
    """

    input_time      = int(raw_data_gpu.shape[0])
    coarse_count    = nchan // down_freq_rate
    rfi_time_bins   = -(-input_time // rfi_down_time_rate)
    coarse_time_gpu = cp.empty((rfi_time_bins, coarse_count), dtype=cp.float32)
    _COARSE_TIME_KERNEL(((rfi_time_bins * coarse_count + 255) // 256,), (256,),
                        (raw_data_gpu, coarse_time_gpu, rfi_time_bins, input_time, nchan, rfi_down_time_rate, down_freq_rate))
    if valid_bins_gpu is not None: coarse_time_gpu = coarse_time_gpu[valid_bins_gpu]
    coarse_mean_gpu = coarse_time_gpu.mean(axis=0)
    bad_channel_gpu = cp.zeros(coarse_count, dtype=cp.bool_)
    if not cfg.rfi_filter: return coarse_mean_gpu, bad_channel_gpu, None, None

    # 与消色散输入相同的带通归一化 (x + p) / (通道均值 + p)，p = pol_count：总强度是 p 路偏振之和，即在单偏振量级上
    # 全局 +1，与 binary 预处理一致，避免通道均值接近 0 时被放大。
    offset           = np.float32(pol_count)
    coarse_time_gpu += offset
    coarse_time_gpu /= coarse_mean_gpu + offset
    # 宽带活跃时间格：逐格通道中位数平滑 rfi_active_smooth_bins 格后，高于安静电平 rfi_active_sigma 倍标准差。安静电平的均值与
    # 标准差由 rfi_active_quantile 及其 1/3 两个下侧分位数按正态分布换算，宽带脉冲占窗口不超过 1 - rfi_active_quantile 时
    # 仍能判出。宽于色散延迟的脉冲（如 LPT）与宽带电平抬升会同时抬高所有通道的方差，使 entropy 的 MAD 阈值失效；活跃格只是
    # 不参与通道均值、entropy 与零 DM 的 CV 统计，数据本身不屏蔽。阈值不低于 rfi_active_quantile 分位，活跃格不超过
    # 1 - rfi_active_quantile。
    level_gpu            = uniform_filter1d(cp.median(coarse_time_gpu, axis=1), cfg.rfi_active_smooth_bins, mode='nearest')
    quantiles            = (cfg.rfi_active_quantile, cfg.rfi_active_quantile / 3)
    upper_gpu, lower_gpu = cp.percentile(level_gpu, [100 * q for q in quantiles])
    z_upper, z_lower     = (NormalDist().inv_cdf(q) for q in quantiles)
    sigma_gpu            = (upper_gpu - lower_gpu) / (z_upper - z_lower)
    active_gpu           = level_gpu > upper_gpu + (cfg.rfi_active_sigma - z_upper) * sigma_gpu
    # 通道均值只在非活跃时间格上求，宽带活跃段（如 LPT 脉冲）不会抬高均值；已归一化矩阵在这些格上的均值即所需缩放。
    quiet_gpu        = coarse_time_gpu[~active_gpu]
    scale_gpu        = quiet_gpu.mean(axis=0, dtype=cp.float64).astype(cp.float32)
    quiet_gpu       /= scale_gpu
    coarse_time_gpu /= scale_gpu
    coarse_mean_gpu  = (coarse_mean_gpu + offset) * scale_gpu - offset

    # entropy：非活跃时间格上逐通道求 softmax(-x) 的香农熵 log Σe^-x + Σx e^-x / Σe^-x，偏离中位数（双边）超过
    # rfi_entropy_sigma 倍稳健标准差即判坏。两种时间尺度各判一次、任一判坏即屏蔽：慢变尺度先在时间方向平均压缩到最多
    # rfi_entropy_max_time_bins 个点，抓缓慢漂移的窄带线；不压缩的 393.216 us 尺度抓毫秒周期的脉冲雷达，压缩会把它平均掉。
    # 输入已归一化到通道均值约 1 且恒为正，e^-x 不溢出、其和不下溢，不必先减通道最小值；双精度累加保护接近 log N 的熵差。
    factor      = -(-quiet_gpu.shape[0] // cfg.rfi_entropy_max_time_bins)
    time_scales = [quiet_gpu]
    if factor > 1:
        count = quiet_gpu.shape[0] // factor
        time_scales.append(quiet_gpu[:count * factor].reshape(count, factor, -1).mean(axis=1, dtype=cp.float64))
    for values_gpu in time_scales:
        weight_sum       = _SOFTMIN_WEIGHT_SUM(values_gpu, axis=0)
        entropy          = cp.log(weight_sum) + _SOFTMIN_MOMENT_SUM(values_gpu, axis=0) / weight_sum
        bad_channel_gpu |= robust_outliers_gpu(entropy, cfg.rfi_entropy_sigma, floor=1.0e-7, two_sided=True)
    if cfg.verbose:
        print(f'[RFI] masked {int(cp.count_nonzero(bad_channel_gpu).get())}/{coarse_count} coarse channels; '
              f'{int(cp.count_nonzero(active_gpu).get())}/{active_gpu.size} active bins excluded from channel statistics')

    return coarse_mean_gpu, bad_channel_gpu, coarse_time_gpu, quiet_gpu


def rfi_zero_dm_mask_gpu(normalized_gpu, quiet_gpu, bad_channel_gpu, valid_bins_gpu, rfi_time_bins, cfg):
    """零 DM 时间掩码：只看好通道，零 DM 平均高于中位数 rfi_zero_dm_sigma 倍稳健标准差、且高于 1 + rfi_zero_dm_cv_sigma × CV
    的通道占比达到 rfi_zero_dm_occupancy 的时间格判坏。CV 取好通道在非活跃时间格（quiet_gpu）上的时间标准差中位数。

    判定只在有效时间格上做，放回长 rfi_time_bins 的完整时间轴后向两侧各扩 rfi_zero_dm_dilate_bins 格，紧邻坏时间格的
    补齐段格也会因此被标上（消色散时取归一化均值 1）。RFI 关闭（quiet_gpu 为 None）或没有好通道时不判。
    """

    bad_time_gpu = cp.zeros(rfi_time_bins, dtype=cp.bool_)
    if quiet_gpu is None or not cfg.rfi_zero_dm_filter or bad_channel_gpu.all(): return bad_time_gpu
    # 输入已按非活跃时间格的通道均值归一化，标准差即 (x + pol_count) 的 CV；与 entropy 一样只用非活跃时间格，宽脉冲不会
    # 抬高 CV、放宽占用率阈值。
    good_gpu      = normalized_gpu[:, ~bad_channel_gpu]
    cv_gpu        = cp.median(quiet_gpu[:, ~bad_channel_gpu].std(axis=0))
    occupancy_gpu = (good_gpu > 1 + cfg.rfi_zero_dm_cv_sigma * cv_gpu).mean(axis=1)
    bad_time_gpu[slice(None) if valid_bins_gpu is None else valid_bins_gpu] = (
        robust_outliers_gpu(good_gpu.mean(axis=1), cfg.rfi_zero_dm_sigma, floor=1.0e-4)
        & (occupancy_gpu >= cfg.rfi_zero_dm_occupancy))
    flagged_gpu = bad_time_gpu.copy()
    for shift in range(1, cfg.rfi_zero_dm_dilate_bins + 1):
        bad_time_gpu[shift:]  |= flagged_gpu[:-shift]
        bad_time_gpu[:-shift] |= flagged_gpu[shift:]
    if cfg.verbose:
        bad_time_count = int(cp.count_nonzero(bad_time_gpu).get())
        rfi_bin_us     = time_reso * rfi_down_time_rate * 1e6
        print(f'[RFI] masked {bad_time_count}/{rfi_time_bins} zero-DM bins '
              f'({bad_time_count * rfi_bin_us / 1e3:.3f} ms; {rfi_bin_us:.3f} us/bin)')

    return bad_time_gpu

# 7. 消色散 -----------------------------------------------------------------------------------

# 窗口和（R = rate）：一个线程块处理 32 个细通道 × 32 个相邻的 R 采样块 q0..q0+31。第 r 步读入每块第 r 个
# 采样组成 32×32 tile（第二遍多读块 q0+32），应用 RFI 掩码与带通归一化后经 shared memory 转置，使每个 warp
# 负责一个通道、lane j 负责块 q0+j。第一遍 (write_out=0) 写出块和 B[q]；第二遍写出窗口和
#   out[ch][r][q] = sum(x[qR + r, (q+1)R + r)) = (B[q] - S_q(r)) + S_{q+1}(r)，S_q(r) 为块 q 前 r 个采样之和。
# 带通归一化与 RFI 统计相同，为 (x + offset) / (通道均值 + offset)，offset = pol_count；坏通道取 0、坏时间取归一化均值 1；窗口超出数据末尾的位置不写。
_WINDOW_SUM_KERNEL = cp.RawKernel(r"""
#define TILE 32
extern "C" __global__
void window_sum(const unsigned short* raw_data, const float* coarse_mean, float offset,
                const unsigned char* rfi_bad_coarse, const unsigned char* rfi_bad_time,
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
            if (load_ok && t < time_size)
                v = bad_channel ? 0.0f : (rfi_bad_time[t / rfi_down_time_rate]
                    ? 1.0f : ((float)raw_data[(size_t)t * (size_t)freq_size + (size_t)f_in] + offset) / denom);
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
_DEDISPERSE_KERNEL = cp.RawKernel(r"""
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


def d_dm_time_g(window, dd_cache, cfg, noise_seed):
    """上传输入窗口、统计 RFI、填充补齐段，再在原始分辨率消色散，返回 ``(dm_time_gpu, RFIMask)``。

    Args:
        window     : ``[(来源 key, 分段), ...]``；分段为 read_fits_data 返回的 ``(raw, layout)``，或表示补齐段长度的整数。
                     key 为 FITS 路径时跨 block 复用显存数据，None 表示不可复用。
        noise_seed : 补齐段随机抽样的种子。
    """

    input_time = sum(part_length(part) for _, part in window)
    if input_time != dd_cache.raw_data_gpu.shape[0]:
        raise ValueError(f'data input_time {input_time} must equal cache window width {dd_cache.raw_data_gpu.shape[0]}')
    padding = upload_window(window, dd_cache)

    # RFI 只统计真实数据：接触补齐段的时间格无效；窗口内完全没有真实数据时先用均匀噪声填满，再整体参与统计。
    rfi_time_bins  = -(-input_time // rfi_down_time_rate)
    valid_bins_gpu = None
    if padding:
        valid_bins = np.ones(rfi_time_bins, dtype=bool)
        for start, stop in padding:
            valid_bins[start // rfi_down_time_rate:-(-stop // rfi_down_time_rate)] = False
        valid_bins_gpu = cp.asarray(valid_bins)
        if not valid_bins.any():
            fill_padding_gpu(dd_cache.raw_data_gpu, padding, valid_bins_gpu, noise_seed)
            valid_bins_gpu = None
    coarse_mean_gpu, bad_channel_gpu, normalized_gpu, quiet_gpu = rfi_channel_mask_gpu(dd_cache.raw_data_gpu, valid_bins_gpu, cfg)
    bad_time_gpu = rfi_zero_dm_mask_gpu(normalized_gpu, quiet_gpu, bad_channel_gpu, valid_bins_gpu, rfi_time_bins, cfg)
    del normalized_gpu, quiet_gpu  # 统计矩阵只供 RFI 判定，消色散前释放
    rfi_mask     = RFIMask(coarse_mean_gpu, bad_channel_gpu, bad_time_gpu)
    # 补齐段从未被零 DM 判坏的真实时间格中抽样，电平、带通、方差和量化分布与真实数据一致。
    if valid_bins_gpu is not None:
        fill_padding_gpu(dd_cache.raw_data_gpu, padding, valid_bins_gpu & ~rfi_mask.bad_time_gpu, noise_seed)

    # 逐细通道块：窗口和两遍（块和 → 窗口和），再按时移累加到三幅 DM-time。
    # 低/高半带按原始频带中点二分，例如 4096 通道、1000–1500 MHz 即 [1000, 1250) 与 [1250, 1500) MHz。
    dm_time_gpu, window_sum_gpu = dd_cache.dm_time_gpu, dd_cache.window_sum_gpu
    dm_trials, n_pixels         = dm_time_gpu.shape[1:]
    channel_chunk, rate, q_len  = window_sum_gpu.shape
    split_pos                   = nchan // 2 - 1
    dedisp_grid                 = ((n_pixels + 31) // 32, (dm_trials + 31) // 32)
    window_args                 = (dd_cache.raw_data_gpu, rfi_mask.coarse_mean_gpu, np.float32(pol_count),
                                   rfi_mask.bad_channel_gpu, rfi_mask.bad_time_gpu, dd_cache.block_sum_gpu, window_sum_gpu)
    for freq_start in range(0, nchan, channel_chunk):
        freq_count    = min(channel_chunk, nchan - freq_start)
        window_grid   = ((q_len + 31) // 32, (freq_count + 31) // 32)
        window_params = (input_time, nchan, freq_start, freq_count, rfi_down_time_rate, down_freq_rate, rate, q_len)
        _WINDOW_SUM_KERNEL(window_grid, (32, 32), (*window_args, *window_params, 0))
        _WINDOW_SUM_KERNEL(window_grid, (32, 32), (*window_args, *window_params, 1))
        _DEDISPERSE_KERNEL(dedisp_grid, (32, 32), (dm_time_gpu, window_sum_gpu, dd_cache.shift_qr_gpu, nchan, split_pos, dm_trials,
                                                   freq_start, freq_count, n_pixels, input_time, rate, q_len, down_freq_rate))

    return dm_time_gpu, rfi_mask

# 8. 检测图归一化 -----------------------------------------------------------------------------

def normalize_batch_gpu(data, low=0.01, high=0.995):
    """逐图按 low/high 分位截断，并原位线性缩放到 [0, 1]（截断阈值即缩放端点）。"""

    flat = data.reshape(data.shape[0], -1)
    lo   = flat.kthvalue(round(flat.shape[1] * low), dim=1).values[:, None, None]
    hi   = flat.kthvalue(round(flat.shape[1] * high), dim=1).values[:, None, None]
    data.clamp_(lo, hi).sub_(lo).div_(hi - lo + 1e-8)

# 9. binary 分类 ------------------------------------------------------------------------------

# binary cutout：grid.y 为 batch 内序号，每个线程输出一个 (时间, coarse channel) 像素，对 down_freq_rate 个细通道
# 各自按整数时移取 down_time_rate 个原始采样求平均；apply_rfi 时坏通道/坏时间采样以 coarse channel 均值代替，
# 归一化后成为中性背景。raw_scale = 1 / 相加的偏振数，使输出为单偏振量级。
_CUTOUT_KERNEL = cp.RawKernel(r"""
extern "C" __global__
void make_cutout(float* output, const unsigned short* raw_data, const int* shifts, const int* start_raw,
                 const float* coarse_mean, const unsigned char* rfi_bad_coarse, const unsigned char* rfi_bad_time,
                 int apply_rfi, int data_time_size, int freq_size, int output_time_size,
                 int down_time_rate, int down_freq_rate, int rfi_down_time_rate, float raw_scale) {
    int b                = blockIdx.y;
    int pos              = blockIdx.x * blockDim.x + threadIdx.x;
    int output_freq_size = freq_size / down_freq_rate;
    int total            = output_time_size * output_freq_size;
    if (pos >= total) return;

    int y                = pos / output_freq_size;
    int coarse_f         = pos - y * output_freq_size;
    float fill           = coarse_mean[coarse_f];
    bool bad_channel     = apply_rfi && rfi_bad_coarse[coarse_f];
    const int* shift_row = shifts + (size_t)b * (size_t)freq_size;
    int t_base           = start_raw[b] + y * down_time_rate;
    float value          = 0.0f;
    for (int f = coarse_f * down_freq_rate; f < (coarse_f + 1) * down_freq_rate; f++) {
        int t0 = t_base + shift_row[f];
        for (int t = t0; t < t0 + down_time_rate; t++) {
            if ((unsigned)t < (unsigned)data_time_size) {
                bool masked = bad_channel || (apply_rfi && rfi_bad_time[t / rfi_down_time_rate]);
                value += masked ? fill : (float)raw_data[(size_t)t * (size_t)freq_size + (size_t)f];
            }
        }
    }
    output[(size_t)b * (size_t)total + pos] = value * raw_scale / (float)(down_time_rate * down_freq_rate);
}
""", 'make_cutout')


def make_binary_batch(dd_cache, rfi_mask, shifts_gpu, starts_gpu, cfg, apply_rfi):
    """一次 launch 生成整批 (N, class_block_size, 512) cutout 并原位做 binary 预处理，返回 ``(batch, 全频平均轮廓)``。

    Args:
        shifts_gpu : (N, NCHAN) int32 逐细通道整数时移。
        starts_gpu : (N,) int32 各 cutout 在输入窗口中的原始采样起点。
        apply_rfi  : 是否把坏通道 / 坏时间采样替换为 coarse channel 均值。

    预处理与训练侧一致：+1 后按通道除以时间均值，再按 5%/95% 分位截断并缩放到 [0, 1]（离散 kthvalue，训练侧为插值
    百分位数）。轮廓 (N, time) 取截断前的值，供 S/N 计算。
    """

    output = cp.empty((len(starts_gpu), cfg.class_block_size, 512), dtype=cp.float32)
    _CUTOUT_KERNEL(((cfg.class_block_size * 512 + 127) // 128, len(starts_gpu)), (128,),
                   (output, dd_cache.raw_data_gpu, shifts_gpu, starts_gpu, rfi_mask.coarse_mean_gpu, rfi_mask.bad_channel_gpu,
                    rfi_mask.bad_time_gpu, np.int32(apply_rfi), dd_cache.raw_data_gpu.shape[0], nchan, cfg.class_block_size,
                    down_time_rate, down_freq_rate, rfi_down_time_rate, np.float32(1.0 / pol_count)))
    batch = torch.from_dlpack(output)
    batch.add_(1.0)
    batch.div_(batch.mean(dim=1, keepdim=True))
    profile = batch.mean(dim=2)
    normalize_batch_gpu(batch, low=0.05, high=0.95)

    return batch, profile


def classify_dual_batch(groups, dd_cache, rfi_mask, class_model, cfg):
    """先判定原始切片，再对通过者判定 RFI 掩码切片；两次正类概率都须严格大于 class_threshold。

    ``groups`` 为 ``[(start_raw, shifts, 候选列表), ...]``。返回通过者的
    ``[(group, 掩码切片 | None, 全频轮廓, 原始分数, 掩码分数), ...]``：切片只在保存图片时回传。
    """

    starts_gpu = cp.asarray([start for start, _, _ in groups], dtype=cp.int32)
    shifts_gpu = cp.asarray(np.stack([shifts for _, shifts, _ in groups]))
    for apply_rfi in (False, True):
        batch, profile = make_binary_batch(dd_cache, rfi_mask, shifts_gpu, starts_gpu, cfg, apply_rfi)
        with torch.inference_mode():
            scores = torch.softmax(class_model(batch.unsqueeze(1)), dim=1)[:, 1].cpu().numpy().astype(np.float64)
        # float64 保持配置阈值的 Python 浮点精度，避免比较时被舍入到 float32；NaN 比较恒为 False。
        keep = np.flatnonzero(scores > cfg.class_threshold)
        if not keep.size: return []
        if not apply_rfi:
            # 第二轮只处理第一轮通过的切片；先释放第一轮 batch 以降低峰值显存。
            keep_gpu               = cp.asarray(keep)
            groups, raw_scores     = [groups[i] for i in keep], scores[keep]
            shifts_gpu, starts_gpu = shifts_gpu[keep_gpu], starts_gpu[keep_gpu]
            del batch
    selected = torch.as_tensor(keep, device=batch.device)
    images   = batch[selected].cpu().numpy() if cfg.save_plot else [None] * len(keep)
    profiles = profile[selected].cpu().numpy()

    return list(zip((groups[i] for i in keep), images, profiles, raw_scores[keep], scores[keep]))


def profile_snr(profile):
    """峰值 S/N = (max - median) / (1.4826 × MAD)；轮廓为常数（如整段被掩码）时噪声为 0，返回 None。"""

    baseline = np.median(profile)
    noise    = 1.4826 * np.median(np.abs(profile - baseline))

    return float((profile.max() - baseline) / noise) if noise > 0 else None

# 10. 绘图 ------------------------------------------------------------------------------------

def plot_candidate(image_bgr, cx, cy, burst, out_path, chunk, num_dm_chunks, dm_span, cfg):
    """左：DM-time 检测图（共 num_dm_chunks 个、每个宽 dm_span 的 DM chunk 中的第 chunk 个），在 CenterNet 亚像素
    中心处画空心十字；右：消色散后的 burst 时频图。"""

    def time_axis(n_pixels, duration_ms, ms_decimals):
        """时间轴 5 个刻度；时长达到 1 s 时改用秒。"""

        seconds = duration_ms >= 1000.0
        ticks   = np.linspace(0, duration_ms, 5) / (1000.0 if seconds else 1.0)
        plt.xticks(np.linspace(0, n_pixels, 5), np.round(ticks, 3 if seconds else ms_decimals))
        plt.xlabel(f"Time ({'s' if seconds else 'ms'})")

    marked, x, y, color = image_bgr.copy(), int(round(cx)), int(round(cy)), (0, 220, 0)
    for begin, end in (((x - 9, y), (x - 3, y)), ((x + 3, y), (x + 9, y)), ((x, y - 9), (x, y - 3)), ((x, y + 3), (x, y + 9))):
        cv2.line(marked, begin, end, color, 1)
    cv2.circle(marked, (x, y), 3, color, 1)

    dm_start = cfg.dm_min + dm_span * chunk
    plt.figure(figsize=(7.5, 3))
    plt.subplot(121)
    plt.imshow(marked, origin='lower')
    time_axis(512, cfg.block_size * time_reso * down_time_rate * 1e3, 1)
    plt.yticks(np.linspace(0, 512, 5), [f'{value:g}' for value in np.linspace(dm_start, dm_start + dm_span, 5)])
    plt.ylabel('DM (pc cm-3)')
    plt.title(f'DM chunk {chunk + 1}/{num_dm_chunks}: {dm_start:g}-{dm_start + dm_span:g}', fontsize=10)
    plt.subplot(122)
    plt.imshow(burst.T, origin='lower', cmap=_BURST_CMAP)
    time_axis(burst.shape[0], burst.shape[0] * time_reso * down_time_rate * 1e3, 2)
    plt.yticks(np.linspace(0, 512, 6), np.round(np.linspace(freq.min(), freq.max(), 6)).astype(np.int64))
    plt.ylabel('Frequency (MHz)')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()

# 11. 主流程：读窗口 → 消色散 → 检测 → 分类 → 保存 --------------------------------------------------

def process_fits_list(fits_list, save_path, model, class_model, cfg, decode_fn,
                      n_search_files=None, task_identifier=None, task_info=None, bad_fits_log=None):
    """两阶段搜索主循环；检测模型、binary 模型与解码函数均由 caller 提供。

    Args:
        fits_list       : 已排序的 FITS 路径列表。
        save_path       : 结果目录。
        model           : CenterNet 检测模型（已 eval、已在 device 上）。
        class_model     : binary 分类模型（已 eval、已在 device 上）。
        cfg             : :class:`ProcessConfig`。
        decode_fn       : ``decode_fn(raw_pred, conf_thr) -> [(scores_np, centers_xy_np), ...]``，每张检测图一项；
                          无检测的图为 ``(None, None)``。
        n_search_files  : 只对前 n_search_files 个文件启动搜索 block，其余只作色散读取余量（gate 按 GPU 切分
                          连续观测时避免段间重复搜索）；None 表示全部搜索。
        task_identifier : 写入 manifest 与坏文件日志的任务标识。
        task_info       : 任务元数据；``read_prefix_files`` 为列表开头只作负 DM 余量的文件数。
        bad_fits_log    : 坏文件日志路径（TSV 追加写入）。
    """

    # ── 1. 观测参数与配置自检 ───────────────────────────────────────────────────────────────
    task_info         = task_info or {}
    read_prefix_files = task_info.get('read_prefix_files', 0)
    read_obs_params(fits_list[0], cfg.time_factor)
    dm_trials, dm_last_trial, pre_files, post_files = validate_config(cfg)
    os.makedirs(save_path, exist_ok=True)

    # ── 2. 窗口几何 ─────────────────────────────────────────────────────────────────────────
    # 一个搜索 block 跨 files_per_block 个文件，搜索采样数向上补齐到 block_size 的整数倍（短文件的缺口由补齐段
    # 填充），即 num_slices 个时间切片；输入窗口在 block 前后再加负 / 正 DM 的色散读取余量。
    block_size      = cfg.block_size
    files_per_block = -(-down_time_rate * block_size // file_leng)
    num_slices      = -(-files_per_block * file_leng // (down_time_rate * block_size))
    window_files    = pre_files + files_per_block + post_files
    block_origin    = pre_files * file_leng
    window_samples  = (pre_files + post_files) * file_leng + num_slices * block_size * down_time_rate
    # 检测图几何：每 1024 个 DM trial 一张图，DM 方向每像素 dm_pool 个 trial，时间方向每像素 time_pool 个搜索采样。
    num_dm_chunks   = dm_trials // DM_TRIALS_PER_CHUNK
    dm_span         = DM_TRIALS_PER_CHUNK * cfg.dm_step
    dm_pool         = DM_TRIALS_PER_CHUNK // 512
    dm_per_pixel    = dm_pool * cfg.dm_step
    time_pool       = block_size // 512
    sample_seconds  = time_reso * down_time_rate
    dd_cache        = build_dedispersion_cache(dm_trials, num_slices * 512, down_time_rate * time_pool,
                                               window_samples, block_origin, cfg)
    if cfg.verbose:
        print(f'[Window] files_per_block={files_per_block}, window_files={window_files}, '
              f'{num_slices} slices x {num_dm_chunks} DM chunks')

    # ── 3. 搜索范围与预读计划 ───────────────────────────────────────────────────────────────
    # 搜索 block 起点为 [read_prefix_files, search_stop) 内每 files_per_block 个文件一个；之后的文件只作色散余量。
    search_stop     = len(fits_list) if n_search_files is None else min(len(fits_list), read_prefix_files + n_search_files)
    block_starts    = range(read_prefix_files, search_stop, files_per_block)
    final_read_stop = min(len(fits_list), block_starts[-1] - pre_files + window_files)
    prefetch_next   = max(0, read_prefix_files - pre_files)

    # ── 4. manifest 中整个 run 不变的字段 ──────────────────────────────────────────────────
    input_start_mjd = get_fits_start_mjd(fits_list[read_prefix_files]) if cfg.save_manifest else None
    run_meta        = {
        'task_identifier'          : task_identifier,
        'root'                     : task_info.get('root'),
        'source'                   : task_info.get('source'),
        'date'                     : task_info.get('date'),
        'beam'                     : task_info.get('beam'),
        'input_start_mjd'          : input_start_mjd,
        'time_reso'                : time_reso,
        'down_time_rate'           : down_time_rate,
        'rfi_down_time_rate'       : rfi_down_time_rate,
        'rfi_time_reso'            : time_reso * rfi_down_time_rate,
        'rfi_filter'               : bool(cfg.rfi_filter),
        'rfi_active_sigma'         : float(cfg.rfi_active_sigma),
        'rfi_active_smooth_bins'   : int(cfg.rfi_active_smooth_bins),
        'rfi_active_quantile'      : float(cfg.rfi_active_quantile),
        'rfi_entropy_sigma'        : float(cfg.rfi_entropy_sigma),
        'rfi_entropy_max_time_bins': int(cfg.rfi_entropy_max_time_bins),
        'rfi_zero_dm_filter'       : bool(cfg.rfi_zero_dm_filter),
        'rfi_zero_dm_sigma'        : float(cfg.rfi_zero_dm_sigma),
        'rfi_zero_dm_cv_sigma'     : float(cfg.rfi_zero_dm_cv_sigma),
        'rfi_zero_dm_occupancy'    : float(cfg.rfi_zero_dm_occupancy),
        'rfi_zero_dm_dilate_bins'  : int(cfg.rfi_zero_dm_dilate_bins),
        'rfi_method'               : 'quiet_normalized_two_scale_entropy_mad_zero_dm_window',
        'class_mode'               : 'raw_and_masked',
        'snr_method'               : 'masked_bandpass_fullband_peak_mad',
        'file_leng'                : file_leng,
        'det_prob'                 : float(cfg.det_prob),
        'class_threshold'          : float(cfg.class_threshold),
        'dm_threshold'             : float(cfg.dm_threshold),
        'dm_min'                   : float(cfg.dm_min),
        'dm_range'                 : float(cfg.dm_range),
        'dm_max'                   : float(cfg.dm_min + cfg.dm_range),
        'dm_step'                  : float(cfg.dm_step),
        'block_size'               : int(block_size),
        'dm_span'                  : float(dm_span),
        'dm_trials'                : dm_trials,
        'dm_chunk_trials'          : DM_TRIALS_PER_CHUNK,
        'dm_last_trial'            : dm_last_trial,
    }

    # ── 5. 逐个搜索 block ──────────────────────────────────────────────────────────────────
    file_cache, prefetch_futures = {}, {}
    manifest_context = (open(os.path.join(save_path, cfg.manifest_name), 'a', encoding='utf-8', buffering=1)
                        if cfg.save_manifest else nullcontext(None))
    with manifest_context as manifest, ThreadPoolExecutor(max_workers=cfg.fits_prefetch_workers) as prefetcher:
        for i in block_starts:
            block_name = os.path.splitext(os.path.basename(fits_list[i]))[0]
            if cfg.verbose: print(block_name)

            # 5.1 manifest 的 block 字段：起始 MJD 优先读 FITS 头，读不到时按文件序号推算。
            if manifest is not None:
                block_start_mjd = input_start_mjd
                if i != read_prefix_files:
                    try:
                        block_start_mjd = get_fits_start_mjd(fits_list[i])
                    except _FITS_ERRORS:
                        block_start_mjd = input_start_mjd + (i - read_prefix_files) * file_leng * time_reso / 86400.0
                block_meta = {
                    'block_start_mjd'        : block_start_mjd,
                    'block_start_fits_path'  : fits_list[i],
                    'block_start_fits_index' : i - read_prefix_files,
                    'block_fits_count'       : int(min(files_per_block, search_stop - i)),
                }

            # 5.2 读取窗口内的文件：滑动缓存 + 按文件顺序预读；读取失败的坏文件以采样数（int）记为补齐段。
            input_start = i - pre_files
            read_stop   = min(len(fits_list), input_start + window_files)
            needed      = fits_list[max(0, input_start):read_stop]
            for path in file_cache.keys() - set(needed):
                del file_cache[path]
            prefetch_stop = min(final_read_stop, read_stop + cfg.fits_prefetch_workers)
            for path in fits_list[prefetch_next:prefetch_stop]:
                prefetch_futures[path] = prefetcher.submit(read_fits_data, path)
            prefetch_next = prefetch_stop
            for path in needed:
                if path in file_cache: continue
                try:
                    file_cache[path] = prefetch_futures.pop(path).result()
                except _FITS_ERRORS as exc:
                    if bad_fits_log:
                        with open(bad_fits_log, 'a', encoding='utf-8') as f:
                            f.write(f'{task_identifier}\t{path}\t{type(exc).__name__}: {exc}\n')
                    print(f'[Bad FITS] {path}: {exc}; replaced with samples drawn from real data in the window')
                    file_cache[path] = file_leng

            # 5.3 拼装输入窗口并消色散：观测起点之前、坏文件、末尾不足 window_samples 的部分都是补齐段，
            #     内容在 GPU 上从真实数据抽样生成。
            window  = [(None, -input_start * file_leng)] if input_start < 0 else []
            window += [(path, file_cache[path]) for path in needed]
            missing = window_samples - sum(part_length(part) for _, part in window)
            if missing > 0: window.append((None, missing))
            dm_time, rfi_mask = d_dm_time_g(window, dd_cache, cfg, noise_seed=i)

            # 5.4 DM 方向每 dm_pool 个 trial 平均成一行：(3, dm_trials, 像素) → (3 × num_dm_chunks, 512, 像素)，
            #     第 band × num_dm_chunks + chunk 张为频带 band（全带 / 低半带 / 高半带）的第 chunk 个 DM chunk；
            #     保留归一化前的值供 NPY 保存。
            dm_images = torch.from_dlpack(dm_time).unflatten(1, (num_dm_chunks, 512, dm_pool)).mean(dim=3).flatten(0, 1)

            for j in range(num_slices):
                # 5.5 检测：时间切片拷贝后原位归一化，整批送 CenterNet。
                pixels = slice(j * 512, (j + 1) * 512)
                images = dm_images[..., pixels].clone(memory_format=torch.contiguous_format)
                normalize_batch_gpu(images)
                with torch.inference_mode():
                    raw_pred = model(images.unsqueeze(1))
                det_results = decode_fn(raw_pred, conf_thr=cfg.det_prob)

                # 5.6 候选：亚像素中心换算 DM 与 TOA（搜索采样），只留 DM 高于 dm_threshold 的；
                #     起点与逐通道时移完全相同的候选共用一个 cutout。
                groups = {}
                for idx, (det_scores, centers) in enumerate(det_results):
                    if centers is None: continue
                    band, chunk = divmod(idx, num_dm_chunks)
                    for box_idx, (cx, cy) in enumerate(np.asarray(centers, dtype=np.float64)):
                        dm_value = cfg.dm_min + chunk * dm_span + cy * dm_per_pixel
                        if dm_value <= cfg.dm_threshold: continue
                        toa_samp = int(round(cx * time_pool + j * block_size))
                        start    = max(0, toa_samp - cfg.class_block_size // 2)
                        shifts   = np.trunc(np.float32(dm_value) * dd_cache.shift_unit_raw).astype(np.int32)
                        group    = groups.setdefault((start, shifts.tobytes()), (block_origin + start * down_time_rate, shifts, []))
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

                # 5.7 binary 分类与保存：按 classifier_batch_size 分批；同一张检测图的 NPY 与底图只生成一次。
                npy_paths, base_images = {}, {}
                for batch_start in range(0, len(groups), cfg.classifier_batch_size):
                    batch_groups = groups[batch_start:batch_start + cfg.classifier_batch_size]
                    passed       = classify_dual_batch(batch_groups, dd_cache, rfi_mask, class_model, cfg)
                    for (_, _, cands), burst, profile, raw_score, masked_score in passed:
                        class_score = min(raw_score, masked_score)
                        snr         = profile_snr(profile)
                        for cand in cands:
                            idx, band, chunk = cand['idx'], cand['band'], cand['chunk']
                            if cfg.verbose:
                                print(f"Score: {cand['score']:.3f}, DM: {cand['dm']:.2f}, CLS: {class_score:.3f}")
                            npy_path = jpg_path = None
                            if cfg.save_npy:
                                if idx not in npy_paths:
                                    npy_paths[idx] = os.path.join(save_path, f'{block_name}-TS{j:0>2d}-FS{band}-DC{chunk}.npy')
                                    np.save(npy_paths[idx], dm_images[idx, :, pixels].cpu().numpy())
                                npy_path = npy_paths[idx]
                            if cfg.save_plot:
                                if idx not in base_images:
                                    base_images[idx] = cv2.cvtColor((images[idx].cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                                snr_label = f'{snr:.2f}' if snr is not None else 'NA'
                                jpg_path  = os.path.join(save_path, f"{block_name}-TS{j:0>2d}-FS{band}-BX{cand['box_idx']}-DM{cand['dm']:.1f}-SNR{snr_label}.jpg")
                                plot_candidate(base_images[idx], cand['cx'], cand['cy'], burst, jpg_path, chunk, num_dm_chunks, dm_span, cfg)
                            if manifest is not None:
                                toa_sec = cand['toa_samp'] * sample_seconds
                                record  = {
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
                                }
                                manifest.write(json.dumps(record, ensure_ascii=False) + '\n')
# fmt: on
