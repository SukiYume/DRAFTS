# fmt: off

# 从 search_pipeline/d-center-binary-core.py 同步统计、掩码和原始采样窗口和消色散，保留封板段的原始注释。
#   1. rfi_mask_gpu 生成通道均值、坏通道、坏时间和填充采样索引。
#   2. d_dm_time_g 使用同一掩码对全带及两个半带消色散。
# 使用：multiscale_dataset.py 在每个场景设置采样参数后调用这两个函数。

from dataclasses import dataclass

import numpy as np
import cupy as cp
from astropy.io import fits

DM_TRIALS_PER_CHUNK    = 1024                                                    # 每张检测图的 DM trial 数：DM 轴 512 像素，每像素平均 2 个 trial
SEARCH_TIME_UNIT_US    = 49.152                                                  # 搜索时间分辨率 = 49.152 us × time_factor
RFI_TIME_RESOLUTION_US = 393.216                                                 # RFI 统计时间格，与 time_factor 无关
DISPERSION_CONSTANT    = 4.15e3                                                  # 色散延迟 Δt (s) = 4.15e3 × DM × (f_lo^-2 - f_hi^-2)，频率以 MHz 计


# 生成场景只需要搜索配置中的窗口分块和掩码参数
@dataclass
class ProcessConfig:

    prefix_channel_chunk      : int   = 512    # 每轮窗口和覆盖的细通道数
    # RFI
    rfi_filter                : bool  = True
    rfi_channel_sigma         : float = 10.0   # 双尺度有界方差相对两遍局域平滑带通的稳健偏离阈值（上侧 + 死通道）
    rfi_channel_max_time_bins : int   = 4096   # 慢变尺度有界方差时间方向压缩到的最多点数；另在不压缩的统计分辨率上再判一次
    rfi_zero_dm_filter        : bool  = False  # 多子带零 DM 检测，确认干扰后替换全频带
    rfi_zero_dm_sigma         : float = 5.5    # 子带两端滑动箱的联合触发阈值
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

# fmt: on
