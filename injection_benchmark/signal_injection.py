# fmt: off

# 本文件与 injection_benchmark/signal_injection.py 逐字相同，修改时同步两处。
# 统一射电暂现源时频注入模块：支持单脉冲与多子脉冲/闪烁结构、采样箱内解析积分、白化模板 L2 定标、亚 LSB 物理 8-bit 舍入与 2-bit 四分位量化。
#   1. scatter_time_ms / spectral_envelope：计算频率幂律散射时标（tau ∝ f^-4）与带可选闪烁调制的高斯频谱包络。
#   2. exgaussian_params / burst_l2_norm：求逐通道 ex-Gaussian 解析峰值面积与二维白化模板 L2 范数，实现 fluence S/N 定标。
#   3. burst_support_samples / accumulate_burst_signal：用 ex-Gaussian CDF 两端差分计算采样箱内积分信号并叠加到 CPU 或 GPU 缓冲。
#   4. quantize_add_8bit / quantize_stokes_8bit / quantize_stokes_to_2bit：模拟 ADC 量化前连续相位执行无偏 8-bit 整数叠加与 2-bit 四分位量化。
# 使用：generate_injections.py 与 multiscale_dataset.py 调用本模块。

import math

import numpy as np
from scipy import special

try:
    import cupy as cp
    from cupyx.scipy import special as gpu_special
except ImportError:
    cp = gpu_special = None

DISPERSION_CONSTANT = 4.15e3                      # 色散常数 K_DM (s MHz^2 pc^-1 cm^3)，与搜索核一致
TAU_FREQ_INDEX      = 4.0                         # 散射时标频率幂律指数（tau ∝ f^-4）
FWHM_PER_SIGMA      = math.sqrt(8 * math.log(2))  # 高斯 FWHM 与标准差 sigma 之比
SUPPORT_SIGMA       = 6.0                         # 高斯轮廓单侧支持半宽（sigma 倍数）
SUPPORT_TAU         = 12.0                        # 散射指数尾右侧支持长度（tau 倍数）
CHANNEL_CHUNK       = 256                         # 逐通道分块渲染粒度，控制显存与内存峰值


# 频率 freq_mhz (MHz) 处的散射时标 (ms)，tau_1ghz_ms 在 1 GHz 给定
def scatter_time_ms(tau_1ghz_ms, freq_mhz):

    return np.asarray(tau_1ghz_ms, dtype=np.float64) * (np.asarray(freq_mhz, dtype=np.float64) / 1000.0) ** (-TAU_FREQ_INDEX)


# 高斯频谱包络，ripple_depth > 0 时叠加余弦闪烁条纹并保持峰值不超过 1
def spectral_envelope(freqs_mhz, center_mhz, bandwidth_mhz, ripple_count=0.0, ripple_phase=0.0, ripple_depth=0.0):

    freqs      = np.asarray(freqs_mhz, dtype=np.float64)
    sigma_freq = max(float(bandwidth_mhz) / FWHM_PER_SIGMA, 1e-6)
    envelope   = np.exp(-0.5 * np.square((freqs - float(center_mhz)) / sigma_freq))
    if ripple_depth > 0.0 and ripple_count > 0.0 and freqs.size > 1:
        span       = max(float(freqs[-1] - freqs[0]), 1e-6)
        modulation = (1.0 + float(ripple_depth) * np.cos(
            2.0 * math.pi * float(ripple_count) * (freqs - float(freqs[0])) / span + float(ripple_phase
        ))) / (1.0 + float(ripple_depth))
        envelope   = envelope * modulation

    return envelope


# 规范化爆发子脉冲分量列表 [(offset_ms, width_ms_fwhm, weight), ...]，平移使流量加权中心严格位于 0
def normalize_components(burst):

    raw = burst.get('components') or [(0.0, float(burst['width_ms_fwhm']), 1.0)]
    arr = np.asarray(raw, dtype=np.float64).reshape(-1, 3)
    w   = np.maximum(arr[:, 2], 1e-6)
    off = arr[:, 0] - float(np.sum(arr[:, 0] * w) / np.sum(w))
    wid = np.maximum(arr[:, 1], 1e-4)

    return [(float(o), float(d), float(v)) for o, d, v in zip(off, wid, w / float(w.max()))]


# 求解逐通道单位峰值 ex-Gaussian 参数：返回 (纯高斯掩码, sigma/tau 比值, 峰值归一化面积, 解析 log_peak)
def exgaussian_params(sigma_bins, tau_bins):

    sigma    = max(float(sigma_bins), 1e-4)
    taus     = np.asarray(tau_bins, dtype=np.float64)
    gaussian = (taus <= 1e-3) | (sigma / np.maximum(taus, 1e-30) > 8.0)
    tau_safe = np.where(gaussian, sigma, taus)
    ratio    = sigma / tau_safe

    # 众数 m = sigma * (ratio - sqrt(2) * z)，z 满足单调方程 erfcx(z) = sqrt(2 / pi) / ratio
    lo, hi = np.full(taus.shape, -26.0), np.full(taus.shape, 30.0)
    target = math.sqrt(2.0 / math.pi) / ratio
    for _ in range(48):
        mid    = 0.5 * (lo + hi)
        above  = special.erfcx(mid) > target
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)

    mode     = sigma * (ratio - math.sqrt(2.0) * 0.5 * (lo + hi))
    log_peak = -np.log(tau_safe) + 0.5 * np.square(ratio) - mode / tau_safe + special.log_ndtr(mode / sigma - ratio)
    area     = np.where(gaussian, sigma * math.sqrt(2.0 * math.pi), np.exp(-log_peak))

    return gaussian, np.where(gaussian, np.inf, ratio), area, log_peak


# 计算单分量白化二维时频模板的连续积分 L2 范数
def template_l2_norm(freq_envelope, sigma_time_samples, tau_samples):

    envelope                  = np.asarray(freq_envelope, dtype=np.float64)
    taus                      = np.asarray(tau_samples, dtype=np.float64)
    sigma                     = max(float(sigma_time_samples), 1e-4)
    gaussian, ratio, _, lpeak = exgaussian_params(sigma, taus)
    tau_safe                  = np.where(gaussian, sigma, taus)
    scat_energy               = special.erfcx(np.where(gaussian, 1.0, ratio)) / (2.0 * tau_safe) * np.exp(-2.0 * lpeak)
    pulse_energy              = np.where(gaussian, math.sqrt(math.pi) * sigma, scat_energy)
    norm_sq                   = float(np.sum(np.square(envelope) * pulse_energy))
    if not math.isfinite(norm_sq) or norm_sq <= 0.0: raise ValueError(f'注入模板 L2 范数无效：{norm_sq}')

    return math.sqrt(norm_sq)


# 计算通用爆发（含多子脉冲与闪烁）在采样网格 dt 上的白化二维模板 L2 范数
def burst_l2_norm(burst, freqs_mhz, dt):

    freqs      = np.asarray(freqs_mhz, dtype=np.float64)
    envelope   = spectral_envelope(
        freqs, burst['center_freq_mhz'], burst['bandwidth_mhz_fwhm'],
        burst.get('scint_ripples', 0.0), burst.get('scint_phase', 0.0), burst.get('scint_depth', 0.0),
    )
    tau_bins   = scatter_time_ms(burst.get('scattering_ms_at_1ghz', 0.0), freqs) / (1000.0 * dt)
    components = normalize_components(burst)
    if len(components) == 1:
        sigma_bins = components[0][1] / FWHM_PER_SIGMA / (1000.0 * dt)
        return template_l2_norm(envelope, sigma_bins, tau_bins)

    # 多子脉冲分量间可能部分重叠，按代表通道的一维时间轮廓直接求离散 L2 能量后乘频谱包络平方和
    min_off  = min(off - SUPPORT_SIGMA * (wid / FWHM_PER_SIGMA) for off, wid, _ in components) / (1000.0 * dt)
    max_off  = max(off + SUPPORT_SIGMA * (wid / FWHM_PER_SIGMA) for off, wid, _ in components) / (1000.0 * dt)
    ref_idx  = np.linspace(0, len(freqs) - 1, min(len(freqs), 32), dtype=np.int64)
    span_end = max_off + SUPPORT_TAU * float(tau_bins[ref_idx].max()) + 2.0
    t_edges  = np.arange(math.floor(min_off) - 1, math.ceil(span_end) + 2, dtype=np.float64)
    prof     = np.zeros((len(ref_idx), len(t_edges) - 1), dtype=np.float64)
    for off_ms, wid_ms, weight in components:
        sigma_b               = max(wid_ms / FWHM_PER_SIGMA / (1000.0 * dt), 1e-4)
        gauss, ratio, area, _ = exgaussian_params(sigma_b, tau_bins[ref_idx])
        u                     = (t_edges[None, :] - off_ms / (1000.0 * dt)) / sigma_b
        r                     = np.where(gauss, 1.0, ratio)[:, None]
        cdf                   = special.ndtr(u) - np.where(gauss[:, None], 0.0, np.exp(np.minimum(0.0, -u * r + 0.5 * r * r + special.log_ndtr(u - r))))
        cdf                   = np.clip(cdf, 0.0, 1.0)
        prof                 += (cdf[:, 1:] - cdf[:, :-1]) * (weight * area)[:, None]
    energies = np.interp(np.arange(len(freqs), dtype=np.float64), ref_idx.astype(np.float64), np.sum(np.square(prof), axis=1))
    norm_sq  = float(np.sum(np.square(envelope) * np.maximum(energies, 1e-12)))
    if not math.isfinite(norm_sq) or norm_sq <= 0.0: raise ValueError(f'多子脉冲模板 L2 范数无效：{norm_sq}')

    return math.sqrt(norm_sq)


# 计算爆发相对 toa_sample 的无色散左支持半宽、右支持半宽与最低频最大色散延迟（均为采样数）
def burst_support_samples(burst, freqs_mhz, dt):

    freqs      = np.asarray(freqs_mhz, dtype=np.float64)
    f_min      = float(np.nanmin(freqs))
    f_max      = float(np.nanmax(freqs))
    components = normalize_components(burst)
    tau_max    = float(scatter_time_ms(burst.get('scattering_ms_at_1ghz', 0.0), f_min)) / (1000.0 * dt)
    left       = max(-(off - SUPPORT_SIGMA * (wid / FWHM_PER_SIGMA)) for off, wid, _ in components) / (1000.0 * dt) + 2.0
    right      = max(off + SUPPORT_SIGMA * (wid / FWHM_PER_SIGMA) for off, wid, _ in components) / (1000.0 * dt) + SUPPORT_TAU * tau_max + 2.0
    delay      = DISPERSION_CONSTANT * float(burst['dm_pc_cm3']) * (f_min ** -2 - f_max ** -2) / dt

    return int(math.ceil(max(left, 2.0))), int(math.ceil(max(right, 2.0))), int(math.ceil(max(delay, 0.0)))


# 将单条爆发在全局窗口 [win_start, win_stop) 内的离散积分信号累加到缓冲区 accumulated (win_len, nchan)
#   accumulated : CPU (np.ndarray) 或 GPU (cp.ndarray) float32 二维数组，形状 (win_stop - win_start, nchan)
#   chan_scale  : 逐通道幅度缩放（例如 per_channel_peak_snr * chan_std，或单位 1），长度 nchan
def accumulate_burst_signal(accumulated, win_start, burst, freqs_mhz, dt, chan_scale):

    use_gpu    = cp is not None and isinstance(accumulated, cp.ndarray)
    xp         = cp if use_gpu else np
    sp         = gpu_special if use_gpu else special
    freqs      = np.asarray(freqs_mhz, dtype=np.float64)
    f_max      = float(freqs[-1])
    win_len    = int(accumulated.shape[0])
    nchan      = len(freqs)
    envelope   = spectral_envelope(
        freqs, burst['center_freq_mhz'], burst['bandwidth_mhz_fwhm'],
        burst.get('scint_ripples', 0.0), burst.get('scint_phase', 0.0), burst.get('scint_depth', 0.0),
    )
    scale_host = envelope * (cp.asnumpy(chan_scale) if use_gpu and isinstance(chan_scale, cp.ndarray) else np.asarray(chan_scale, dtype=np.float64))
    tau_all    = scatter_time_ms(burst.get('scattering_ms_at_1ghz', 0.0), freqs) / (1000.0 * dt)
    delays     = DISPERSION_CONSTANT * float(burst['dm_pc_cm3']) * (freqs ** -2 - f_max ** -2) / dt
    toa_rel    = float(burst['toa_sample']) - float(win_start)
    components = normalize_components(burst)
    comp_specs = [(off_ms / (1000.0 * dt), max(wid_ms / FWHM_PER_SIGMA / (1000.0 * dt), 1e-4), weight) for off_ms, wid_ms, weight in components]
    min_off    = min(spec[0] - SUPPORT_SIGMA * spec[1] for spec in comp_specs)
    max_off    = max(spec[0] + SUPPORT_SIGMA * spec[1] for spec in comp_specs)

    touched = False
    for start in range(0, nchan, CHANNEL_CHUNK):
        end = min(start + CHANNEL_CHUNK, nchan)
        if float(np.max(np.abs(scale_host[start:end]))) <= 1e-7: continue
        ch_delays  = delays[start:end]
        ch_taus    = tau_all[start:end]
        left_edge  = np.floor(toa_rel + ch_delays + min_off).astype(np.int64)
        right_edge = np.ceil(toa_rel + ch_delays + max_off + SUPPORT_TAU * ch_taus).astype(np.int64) + 1
        if int(right_edge.max()) <= 0 or int(left_edge.min()) >= win_len: continue

        # 每个通道在各自局部起点 base[c] 上积分 span 个连续箱，再只把落入 [0, win_len) 的采样加回目标缓冲
        base  = np.clip(left_edge, 0, win_len)
        stops = np.clip(right_edge, 0, win_len)
        span  = int((stops - base).max())
        if span <= 0: continue

        edges   = xp.asarray(base, dtype=xp.float64)[:, None] + xp.arange(span + 1, dtype=xp.float64)[None, :]
        profile = xp.zeros((end - start, span), dtype=xp.float32)
        for off_b, sigma_b, weight in comp_specs:
            gauss, ratio, area, _ = exgaussian_params(sigma_b, ch_taus)
            centers               = xp.asarray(toa_rel + ch_delays + off_b, dtype=xp.float64)[:, None]
            u                     = (edges - centers) / sigma_b
            fin                   = xp.asarray(~gauss)[:, None]
            r                     = xp.asarray(np.where(gauss, 1.0, ratio), dtype=xp.float64)[:, None]
            cdf                   = sp.ndtr(u) - xp.where(fin, xp.exp(xp.minimum(0.0, -u * r + 0.5 * r * r + sp.log_ndtr(u - r))), 0.0)
            cdf                   = xp.clip(cdf, 0.0, 1.0)
            amp                   = xp.asarray(weight * area * scale_host[start:end], dtype=xp.float32)[:, None]
            profile              += (cdf[:, 1:] - cdf[:, :-1]).astype(xp.float32) * amp

        t_idx = xp.asarray(base, dtype=xp.int64)[:, None] + xp.arange(span, dtype=xp.int64)[None, :]
        valid = t_idx < xp.asarray(stops, dtype=xp.int64)[:, None]
        ch_id = xp.broadcast_to(xp.arange(start, end, dtype=xp.int64)[:, None], t_idx.shape)
        # 每个通道内的时间下标严格递增，所有 (t_idx, ch_id) 二元组互不重复，可直接向量化原位累加
        accumulated[t_idx[valid], ch_id[valid]] += profile[valid]
        touched = True

    return touched


# 用 1.4826 * MAD 稳健估计单偏振量级的逐通道噪声标准差（支持 NumPy 与 CuPy）
def robust_channel_std(stokes_i, max_samples=65536):

    use_gpu = cp is not None and isinstance(stokes_i, cp.ndarray)
    xp      = cp if use_gpu else np
    step    = max(1, int(math.ceil(stokes_i.shape[0] / max(int(max_samples), 1))))
    sample  = stokes_i[::step][:max_samples].astype(xp.float32, copy=False)
    med     = xp.nanmedian(sample, axis=0)
    std     = 1.4826 * xp.nanmedian(xp.abs(sample - med[None, :]), axis=0)
    std_np  = cp.asnumpy(std) if use_gpu else std
    fb_np   = cp.asnumpy(xp.nanstd(sample, axis=0)) if use_gpu else xp.nanstd(sample, axis=0)
    std_np  = np.where(np.isfinite(std_np) & (std_np > 0.1), std_np, fb_np)
    pos     = std_np[np.isfinite(std_np) & (std_np > 0)]
    floor   = float(np.median(pos)) if pos.size else 1.0
    out     = np.where(np.isfinite(std_np) & (std_np > 0), std_np, floor).astype(np.float32)

    return cp.asarray(out) if use_gpu else out


# SplitMix64 高 32 位哈希（NumPy 实现，与 CUDA random_u32 逐位一致）
def splitmix_u32(seed, row_ids, nchan):

    with np.errstate(over='ignore'):
        idx = np.asarray(row_ids, dtype=np.uint64)[:, None] * np.uint64(nchan) + np.arange(nchan, dtype=np.uint64)[None, :] + np.uint64(1)
        z   = np.uint64(seed) + idx * np.uint64(0x9E3779B97F4A7C15)
        z   = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z   = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)

        return ((z ^ (z >> np.uint64(31))) >> np.uint64(32)).astype(np.uint32)


# GPU 双偏振 8-bit 亚 LSB 物理量化求和 kernel：s == 0 时原样保留整数背景，s != 0 时按确定性均匀亚 LSB 相位无偏舍入后截断到 [0, 255] 求和
ADD_Q8_STOKES_KERNEL = cp.RawKernel(r'''
__device__ __forceinline__ unsigned int splitmix_u32(unsigned long long seed, long long row_id, int f, int nchan) {
    unsigned long long z = seed + ((unsigned long long)row_id * nchan + f + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (unsigned int)((z ^ (z >> 31)) >> 32);
}
extern "C" __global__ void add_q8_stokes(
    const unsigned char* bg_pair, const float* signal, unsigned short* stokes_out,
    long long global_t0, int n_time, int nchan, unsigned long long seed) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n_time * nchan) return;
    int f = (int)(idx % nchan);
    long long t = idx / nchan;
    const unsigned char* p = bg_pair + (t * 2) * nchan + f;
    int v0 = (int)p[0], v1 = (int)p[nchan];
    float s = signal ? signal[idx] : 0.0f;
    if (s != 0.0f) {
        long long gt = global_t0 + t;
        float u0 = (float)(splitmix_u32(seed, gt * 2, f, nchan) >> 8) * (1.0f / 16777216.0f);
        float u1 = (float)(splitmix_u32(seed, gt * 2 + 1, f, nchan) >> 8) * (1.0f / 16777216.0f);
        v0 += (int)floorf(s + u0);
        v1 += (int)floorf(s + u1);
        v0 = v0 < 0 ? 0 : (v0 > 255 ? 255 : v0);
        v1 = v1 < 0 ? 0 : (v1 > 255 ? 255 : v1);
    }
    stokes_out[idx] = (unsigned short)(v0 + v1);
}
''', 'add_q8_stokes') if cp is not None else None


# 向单偏振 uint8 背景叠加浮点信号并执行亚 LSB 无偏 8-bit 截断量化（signal == 0 处字节严格不变）
def quantize_add_8bit(bg_pol, signal, global_t0, pol, seed):

    out         = np.array(bg_pol, dtype=np.uint8, copy=True)
    if signal is None: return out
    active_rows = np.flatnonzero(np.any(signal != 0.0, axis=1))
    if not active_rows.size: return out

    nchan = int(out.shape[1])
    for r0 in range(0, active_rows.size, 16384):
        rows      = active_rows[r0:r0 + 16384]
        row_ids   = (np.int64(global_t0) + rows) * 2 + int(pol)
        u         = (splitmix_u32(seed, row_ids, nchan) >> np.uint32(8)).astype(np.float32) * np.float32(1.0 / 16777216.0)
        sig_block = np.asarray(signal[rows], dtype=np.float32)
        delta     = np.where(sig_block != 0.0, np.floor(sig_block + u).astype(np.int32), 0)
        out[rows] = np.clip(out[rows].astype(np.int32) + delta, 0, 255).astype(np.uint8)

    return out


# 将双偏振 uint8 背景 (n_time, 2, nchan) 与可选浮点信号 (n_time, nchan) 叠加量化为 uint16 总强度（CPU 与 GPU 逐位一致）
def quantize_stokes_8bit(bg_pair, signal, global_t0, seed, out=None):

    n_time, _, nchan = bg_pair.shape
    if cp is not None and isinstance(bg_pair, cp.ndarray):
        bg_c   = cp.ascontiguousarray(bg_pair, dtype=cp.uint8)
        sig_c  = np.uintp(0) if signal is None else cp.ascontiguousarray(signal, dtype=cp.float32)
        out    = cp.empty((n_time, nchan), dtype=cp.uint16) if out is None else out
        total  = int(n_time) * int(nchan)
        ADD_Q8_STOKES_KERNEL(((total + 255) // 256,), (256,), (bg_c, sig_c, out, np.int64(global_t0), np.int32(n_time), np.int32(nchan), np.uint64(seed)))
        return out

    p0 = quantize_add_8bit(bg_pair[:, 0], signal, global_t0, 0, seed)
    p1 = quantize_add_8bit(bg_pair[:, 1], signal, global_t0, 1, seed)
    if out is None: return p0.astype(np.uint16) + p1.astype(np.uint16)
    out[:] = p0.astype(np.uint16) + p1.astype(np.uint16)

    return out


# GPU 0..510 整数直方图四分位 2-bit 量化 kernel：每线程块负责一个频率通道，256 线程在片上共享内存累加直方图，支持输出 uint8 或原位更新 uint16
QUANTIZE_2BIT_KERNEL = cp.RawKernel(r'''
extern "C" __global__ void quantize_2bit(const unsigned short* stokes, unsigned char* levels_u8, unsigned short* levels_u16, int n_time, int nchan) {
    int ch = blockIdx.x;
    if (ch >= nchan) return;
    __shared__ unsigned int hist[512];
    __shared__ int thresh[3];
    for (int v = threadIdx.x; v < 512; v += blockDim.x) hist[v] = 0u;
    __syncthreads();
    for (int t = threadIdx.x; t < n_time; t += blockDim.x) {
        unsigned short val = stokes[(size_t)t * nchan + ch];
        atomicAdd(&hist[val <= 510 ? val : 510], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        long long q1 = n_time / 4, q2 = n_time / 2, q3 = (3LL * n_time) / 4, csum = 0;
        int t0 = 510, t1 = 510, t2 = 510;
        for (int v = 0; v < 511; ++v) {
            csum += (long long)hist[v];
            if (t0 == 510 && csum > q1) t0 = v;
            if (t1 == 510 && csum > q2) t1 = v;
            if (t2 == 510 && csum > q3) { t2 = v; break; }
        }
        thresh[0] = t0; thresh[1] = t1; thresh[2] = t2;
    }
    __syncthreads();
    int t0 = thresh[0], t1 = thresh[1], t2 = thresh[2];
    for (int t = threadIdx.x; t < n_time; t += blockDim.x) {
        size_t idx = (size_t)t * nchan + ch;
        unsigned short q = (unsigned short)((stokes[idx] > t0) + (stokes[idx] > t1) + (stokes[idx] > t2));
        if (levels_u16) levels_u16[idx] = q;
        else levels_u8[idx] = (unsigned char)q;
    }
}
''', 'quantize_2bit') if cp is not None else None


# 在 0..510 整数域按逐通道四分位数将双偏振和 stokes_sum (n_time, nchan) 量化为 2-bit 级别 0..3（inplace=True 时原位写入 GPU uint16 零额外分配）
def quantize_stokes_to_2bit(stokes_sum, inplace=False):

    n_time, nchan = stokes_sum.shape
    if cp is not None and isinstance(stokes_sum, cp.ndarray):
        if inplace and stokes_sum.dtype == cp.uint16 and stokes_sum.flags.c_contiguous:
            QUANTIZE_2BIT_KERNEL((int(nchan),), (256,), (stokes_sum, np.uintp(0), stokes_sum, np.int32(n_time), np.int32(nchan)))
            return stokes_sum
        src    = cp.ascontiguousarray(stokes_sum, dtype=cp.uint16)
        levels = cp.empty((n_time, nchan), dtype=cp.uint8)
        QUANTIZE_2BIT_KERNEL((int(nchan),), (256,), (src, levels, np.uintp(0), np.int32(n_time), np.int32(nchan)))
        return levels

    targets    = np.array([n_time // 4, n_time // 2, (3 * n_time) // 4], dtype=np.int64)
    thresholds = np.empty((3, nchan), dtype=np.uint16)
    for chan in range(nchan):
        cdf                 = np.cumsum(np.bincount(stokes_sum[:, chan], minlength=511))
        thresholds[:, chan] = np.searchsorted(cdf, targets, side='right')

    levels  = np.zeros((n_time, nchan), dtype=np.uint8)
    levels += stokes_sum > thresholds[0][None, :]
    levels += stokes_sum > thresholds[1][None, :]
    levels += stokes_sum > thresholds[2][None, :]

    return levels

# fmt: on
