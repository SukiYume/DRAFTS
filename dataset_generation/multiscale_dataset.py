# fmt: off

# FAST 真实背景时频注入与多尺度 time-DM 训练数据生成：背景收集 -> 原始采样时频注入与量化 -> 搜索核一致 RFI 掩码与消色散 -> 子脉冲级真值中心标注。
#   1. --prepare：扫描一个或多个背景根目录下的连续 M01 PSRFITS，排除首尾各 10 个文件，校验头信息与时间戳连续性，写出 OUT/shards/manifest.json。
#   2. load_raw_segment：按段顺序读取前两路自相关偏振原始字节，估计逐通道底噪标准差与各时间尺度的真实红噪声倍率。
#   3. plan_scene：均衡抽取 time_factor，采样覆盖低 DM、宽脉冲、多子脉冲簇、闪烁结构及零 DM 子带干扰硬负样本，按单子脉冲宽度匹配多视角。
#   4. render_scene：调用 signal_injection 在原始采样分辨率上注入爆发，执行 8-bit 截断或 2-bit 四分位量化，经 rfi_mask_gpu 与窗口和消色散生成 512x512 图像与单爆发净响应。
#   5. label_view：按可分辨子脉冲分组独立标注中心并固定物理真值 DM 行，屏蔽底边截断半锥正框，1%/99.5% 分位归一化后以 float16 写入分片 H5。
# 输出：OUT/shards/manifest.json、OUT/shards/shard_XXXXXX.h5。
# 运行：python -B multiscale_dataset.py --prepare --background-roots BG1 [BG2 ...] --output OUT --count 240000，随后直接运行分片生成。

import sys, importlib.util, json, math, time, argparse
from pathlib import Path

import h5py
import numpy as np
from astropy.io import fits

import signal_injection as inj

spec                   = importlib.util.spec_from_file_location('d_center_binary_core', Path(__file__).with_name('d-center-binary-core.py'))
core                   = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)

UPLOAD_CHUNK_ROWS  = 65536  # 分块上传的原始采样行数
TIME_FACTORS       = (2, 4, 6, 8, 16, 32, 64, 128, 256)
SKIPPED_FILES      = 10                                     # 每次观测首尾各排除的 FITS 文件数
SEGMENT_FILES      = 16                                     # 单次读入内存的连续 FITS 文件数（约 103 s）
SCENES_PER_SEGMENT = 125                                    # 每段背景复用的独立注入场景数（单段产出 1000 张图像）
MAX_VIEW_SECONDS   = 52.0                                   # 单张检测图最大物理时长 (s)，保证窗口加色散余量装入单段
SINGLE_FRACTION    = 0.35                                   # 单峰有效宽度占窗口时长的上限
MAX_PULSE_FRACTION = 0.65                                   # 多子脉冲簇总跨度占窗口时长的上限
MAX_PIXEL_DILUTION = 16.0                                   # 单像素时长不超过单子脉冲有效宽度的该倍数，避免窄脉冲被极端粗窗口稀释
MIN_SWEEP_PIXELS   = 4.0                                    # 信号有效频宽在视角 DM 跨度上的最小色散跨越（时间像素）
MIN_WIDTH_SWEEP    = 1.5                                    # 信号有效频宽色散跨越相对单子脉冲有效宽度的最小倍数
MIN_BAND_OVERLAP   = 25.0                                   # 计入有效收腰的频段最小重叠带宽 (MHz)
MIN_SUBPULSE_GAP   = 8.0                                    # 分组和定峰后正框的最小时间间距（stride 4 下两格）
BOTTOM_CLIP_PIXELS = 8.0                                    # 非负起点宽 DM 图底边半锥截断区高度（像素），该区跳过标注
ZOOM_PROB          = 0.25                                   # 天文信号视角中显式抽取窄 DM 小窗口的概率
SATURATION_PROB    = 0.10                                   # 强宽脉冲或强多子脉冲场景中模拟饱和的概率
SATURATION_SNR     = 20.0                                   # 主爆发饱和增强前的目标 S/N 下限
STRONG_SNR_RANGE   = (60.0, 260.0)                          # 强脉冲增强后的主子脉冲目标 S/N
LPT_WIDTH_MS       = 100.0                                  # 单峰宽脉冲的有效宽度下限（ms）
RECOVERY_FRACTION  = 0.20                                   # 峰后负响应相对注入幅度的比例
BOXCAR_WIDTHS      = (1, 2, 4, 8, 16, 32, 64, 128)          # 图内宽度匹配 S/N 的滑动箱宽（时间像素）
RED_NOISE_BINS     = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
POSITIVE_SNR       = 4.0                                    # 正框默认图内匹配 S/N 下限
PEAK_ROW_FRACTION  = 0.85                                   # 真值 DM 行上定位散射峰时间中心的等高比例
BOX_FRACTION       = 0.50                                   # 弱信号外接框相对峰值的上限等高比例
BOX_FLOOR          = 0.12                                   # 亮信号外接框沿 bow-tie 延伸的下限等高比例
MIN_BOX            = 20.0                                   # 单峰正框最小边长（像素）
MIN_SUB_BOX        = 14.0                                   # 多子脉冲相邻正框最小宽度（像素）
MAX_BOX            = 180.0                                  # 正框最大边长（像素）

# v20 物理与采样配置。生成清单时可从命令行覆盖。
def sampling_options(parser):

    parser.add_argument('--segment-files', type=int, default=SEGMENT_FILES)
    parser.add_argument('--scenes-per-segment', type=int, default=SCENES_PER_SEGMENT)
    parser.add_argument('--time-factors', type=int, nargs='+', default=list(TIME_FACTORS))
    parser.add_argument('--block-sizes', type=int, nargs='+', default=[512, 1024, 2048, 4096, 8192, 16384])
    parser.add_argument('--dm-spans', type=float, nargs='+', default=[64, 128, 256, 512, 1024, 2048, 4096])
    parser.add_argument('--dm-range', type=float, nargs=2, default=[5.0, 4000.0])
    parser.add_argument('--low-dm-fraction', type=float, default=0.30, help='在 [dm_min, 200] 对数均匀加密低 DM 抽样的比例')
    parser.add_argument('--negative-dm-fraction', type=float, default=0.20, help='DM < 500 时允许负 dm_start 对称窗口的比例')
    parser.add_argument('--edge-fraction', type=float, default=0.25, help='贴近图像四边放置信号的比例')
    parser.add_argument('--snr-range', type=float, nargs=2, default=[3.5, 100.0])
    parser.add_argument('--snr-index', type=float, default=1.4)
    parser.add_argument('--width-ms', type=float, nargs=2, default=[0.2, 500.0])
    parser.add_argument('--center-mhz', type=float, nargs=2, default=[1000.0, 1500.0])
    parser.add_argument('--bandwidth-mhz', type=float, nargs=2, default=[50.0, 500.0])
    parser.add_argument('--scatter-ms', type=float, nargs=2, default=[0.01, 100.0])
    parser.add_argument('--scatter-zero-fraction', type=float, default=0.15)
    parser.add_argument('--subpulse-prob', type=float, default=0.45, help='多子脉冲复杂结构比例')
    parser.add_argument('--scint-prob', type=float, default=0.30, help='频谱闪烁调制比例')
    parser.add_argument('--companion-prob', type=float, default=0.30, help='同窗伴随多爆发场景比例')
    parser.add_argument('--rfi-neg-prob', type=float, default=0.05, help='注入零 DM 子带干扰纯硬负样本场景的比例')
    parser.add_argument('--packed2-fraction', type=float, default=0.25, help='执行 2-bit 四分位量化的场景比例')
    parser.add_argument('--zero-dm-fraction', type=float, default=0.40, help='开启零 DM 时间掩码的场景比例')
    parser.add_argument('--views-per-signal', type=int, default=8)
    parser.add_argument('--continuous-crop-fraction', type=float, default=0.5)
    parser.add_argument('--positive-snr', type=float, default=POSITIVE_SNR)


# 将全带、低半带、高半带映射到升序频率通道区间
def band_channels(nf, band):

    return ((0, nf), (0, nf // 2), (nf // 2, nf))[band]


# 计算升序频率通道轴 (MHz)，与搜索核一致
def channel_freqs(meta):

    return meta['obsfreq_mhz'] - meta['obsbw_mhz'] / 2.0 + np.arange(meta['nchan'], dtype=np.float64) * meta['obsbw_mhz'] / meta['nchan']


# 按字节偏移直接读取 FITS 二进制表单元格，避免 NFS 上整文件预读
def read_cell(raw, start, row_bytes, field, row):

    raw.seek(start + row * row_bytes + field[1])

    return np.frombuffer(raw.read(field[0].itemsize), field[0].newbyteorder('>')).ravel()


# 稳健标准差 1.4826 * MAD
def noise_std(series):

    centered = np.asarray(series, dtype=np.float64) - np.median(series)

    return float(1.482602218505602 * np.median(np.abs(centered)))


# 宽度匹配 S/N：在 BOXCAR_WIDTHS 上求滑动和峰值与相邻等宽箱差分稳健标准差之比的最大值（消除慢基线斜率偏置）
def matched_snr(profile, series):

    signal, noise = np.cumsum(np.r_[0.0, profile]), np.cumsum(np.r_[0.0, series])
    widths        = [w for w in BOXCAR_WIDTHS if 2 * w < len(noise)]
    sigmas        = [noise_std(noise[2 * w:] - 2 * noise[w:-w] + noise[:-2 * w]) / math.sqrt(2.0) for w in widths]
    positive      = [s for s in sigmas if s > 1e-12]
    if not positive: return 0.0
    floor         = min(positive)

    return max(
        float((signal[min(w, len(profile)):] - signal[:len(signal) - min(w, len(profile))]).max()) / max(sigma, floor)
        for w, sigma in zip(widths, sigmas)
    )


# 递归扫描多个背景根目录中的连续 M01 8-bit AA/BB 观测并校验连续性
def discover_backgrounds(roots, segment_files):

    groups = {}
    for root in roots:
        root = root.resolve()
        for path in sorted(root.rglob('*-M01_????.fits')):
            if '_N_' in path.name or '_W_' in path.name or '_F_' in path.name: continue
            groups.setdefault((root, path.parent, path.name[:-9]), []).append(path)

    observations, skipped = [], []
    min_keep              = max(4, segment_files // 2)
    for (root, folder, prefix), paths in groups.items():
        if len(paths) <= 2 * SKIPPED_FILES + min_keep - 1:
            skipped.append(dict(observation=str(folder / prefix), reason=f'只有 {len(paths)} 个 FITS，扣除首尾后不足 {min_keep} 个'))
            continue
        numbers = [int(p.stem[-4:]) for p in paths]
        if numbers != list(range(numbers[0], numbers[-1] + 1)): raise ValueError(f'FITS 编号不连续：{paths[0]}')

        offsets, files, meta, previous_end = [0], [], None, None
        for path in paths[SKIPPED_FILES:-SKIPPED_FILES]:
            with fits.open(path, memmap=True) as hdus:
                primary, sub = hdus[0].header, hdus[1].header
                current      = dict(
                    nchan=int(sub['NCHAN']), npol=int(sub['NPOL']), nbits=int(sub['NBITS']),
                    nsblk=int(sub['NSBLK']), naxis2=int(sub['NAXIS2']), time_reso_seconds=float(sub['TBIN']),
                    obsfreq_mhz=float(primary['OBSFREQ']), obsbw_mhz=float(primary['OBSBW']),
                )
                if meta is not None and meta != current: raise ValueError(f'同一观测内头信息不一致：{path}')
                if str(sub.get('POL_TYPE', '')).strip().upper().startswith('IQUV'): raise ValueError(f'需要 AA/BB 偏振，当前为 Stokes：{path}')
                meta         = current
                rows, fields = meta['naxis2'], hdus[1].columns.dtype.fields
                start, width = hdus[1].fileinfo()['datLoc'], int(sub['NAXIS1'])
                epoch        = float(primary.get('STT_IMJD', 0)) * 86400.0 + float(primary.get('STT_SMJD', 0)) + float(primary.get('STT_OFFS', 0))
            with open(path, 'rb', buffering=0) as raw:
                if 'OFFS_SUB' in fields:
                    first, last = (float(read_cell(raw, start, width, fields['OFFS_SUB'], row)[0]) for row in (0, rows - 1))
                    duration    = meta['nsblk'] * meta['time_reso_seconds']
                    if abs(last - first - (rows - 1) * duration) > meta['time_reso_seconds']: raise ValueError(f'SUBINT 时间戳不连续：{path}')
                    if previous_end is not None and abs(epoch + first - duration / 2.0 - previous_end) > 2.0 * meta['time_reso_seconds']:
                        raise ValueError(f'与上一个 FITS 之间有时间间隙：{path}')
                    previous_end = epoch + last + duration / 2.0
                if 'DAT_FREQ' in fields and np.any(np.diff(read_cell(raw, start, width, fields['DAT_FREQ'], 0)) <= 0):
                    raise ValueError(f'需要频率升序的 FAST 数据：{path}')
            files.append(str(path.resolve()))
            offsets.append(offsets[-1] + rows * meta['nsblk'])

        rfi_ratio  = (core.RFI_TIME_RESOLUTION_US * 1e-6) / meta['time_reso_seconds']
        unit_ratio = (core.SEARCH_TIME_UNIT_US * 1e-6) / meta['time_reso_seconds']
        if (
            meta['nbits'] != 8 or meta['npol'] < 2
            or meta['nchan'] % 512 or meta['obsbw_mhz'] <= 0
            or not np.isclose(rfi_ratio, round(rfi_ratio))
            or not np.isclose(unit_ratio, round(unit_ratio))
        ):
            raise ValueError(f'需要频率升序 8-bit AA/BB 数据、512 倍数通道与标准采样间隔，当前 {meta}：{files[0]}')
        rel      = folder.relative_to(root)
        obs_id   = '__'.join((root.name, *rel.parts, prefix.rstrip('_-')))
        observations.append(dict(obs_id=obs_id, files=files, samples_per_file=meta['naxis2'] * meta['nsblk'], total_samples=offsets[-1], meta=meta))

    return observations, skipped


# 原生字节流顺序读取一段连续 FITS 的前两路偏振，同时计算逐通道噪声标准差与屏蔽坏通道后的局域红噪声膨胀表
def load_raw_segment(files, meta):

    nsblk, npol, nchan, rows = meta['nsblk'], meta['npol'], meta['nchan'], meta['naxis2']
    per_file                 = rows * nsblk
    data_bytes               = nsblk * npol * nchan
    with fits.open(files[0], memmap=False, lazy_load_hdus=True) as hdus:
        dat_loc   = hdus[1].fileinfo()['datLoc']
        row_bytes = int(hdus[1].header['NAXIS1'])
        data_off  = hdus[1].columns.dtype.fields['DATA'][1]

    segment = np.empty((len(files) * per_file, 2, nchan), dtype=np.uint8)
    row_buf = bytearray(row_bytes * rows)
    for idx, path in enumerate(files):
        with open(path, 'rb') as fp:
            fp.seek(dat_loc)
            if fp.readinto(row_buf) != len(row_buf): raise EOFError(f'FITS 数据段不完整 {path}')
        table                                  = np.frombuffer(row_buf, dtype=np.uint8).reshape(rows, row_bytes)
        segment[idx * per_file:(idx + 1) * per_file] = table[:, data_off:data_off + data_bytes].reshape(per_file, npol, nchan)[:, :2]

    # 等间距抽样估计单偏振量级底噪，并在去坏通道、带通归一化的 393.216 us 全带序列上用相邻箱差分估计局域红噪声倍率
    step        = max(1, len(segment) // 16384)
    stokes_i    = 0.5 * (segment[::step, 0].astype(np.float32) + segment[::step, 1].astype(np.float32))
    chan_std    = inj.robust_channel_std(stokes_i, 16384)
    rfi_rate    = round((core.RFI_TIME_RESOLUTION_US * 1e-6) / meta['time_reso_seconds'])
    sample_bins = min(len(segment) // rfi_rate, 32768)
    down_f      = nchan // 512
    coarse      = np.empty((sample_bins, 512), dtype=np.float32)
    for b0 in range(0, sample_bins, 4096):
        b1            = min(sample_bins, b0 + 4096)
        chunk         = segment[b0 * rfi_rate:b1 * rfi_rate].reshape(b1 - b0, rfi_rate, 2, 512, down_f)
        coarse[b0:b1] = chunk.sum(axis=(1, 2, 4), dtype=np.uint32) / np.float32(rfi_rate * down_f)
    norm_c      = (coarse + 2.0) / (coarse.mean(axis=0) + 2.0)
    ch_mad      = np.median(np.abs(np.diff(norm_c, axis=0)), axis=0)
    med_mad     = float(np.median(ch_mad))
    mad_scatter = max(float(1.4826 * np.median(np.abs(ch_mad - med_mad))), 1e-6)
    good_ch     = np.abs(ch_mad - med_mad) <= 5.0 * mad_scatter
    full_band   = norm_c[:, good_ch if good_ch.any() else slice(None)].mean(axis=1, dtype=np.float64)
    sigma_white = max(noise_std(np.diff(full_band)) / math.sqrt(2.0), 1e-6)
    csum        = np.cumsum(np.r_[0.0, full_band])
    red_widths  = [w for w in RED_NOISE_BINS if 4 * w <= sample_bins]
    red_ratios  = [float(np.clip(noise_std(csum[2 * w:] - 2 * csum[w:-w] + csum[:-2 * w]) / (math.sqrt(2.0 * w) * sigma_white), 1.0, 3.5)) for w in red_widths]

    return segment, chan_std, (np.asarray(red_widths, dtype=np.float64), np.asarray(red_ratios, dtype=np.float64))


# 抽样单个爆发的物理参数（25% 低 DM 对数加密 + 75% 全范围均匀，含多子脉冲簇与频谱闪烁，按主子脉冲定标峰值 S/N）
def sample_burst_params(rng, sampling, freqs, tbin, red_table, burst_id):

    dm_lo, dm_hi = sampling['dm_range']
    if rng.random() < sampling['low_dm_fraction'] and dm_lo < 200.0:
        dm = float(np.exp(rng.uniform(np.log(dm_lo), np.log(min(200.0, dm_hi)))))
    else:
        dm = float(rng.uniform(dm_lo, dm_hi))

    width_ms       = float(np.exp(rng.uniform(*np.log(sampling['width_ms']))))
    bandwidth_mhz  = float(np.exp(rng.uniform(*np.log(sampling['bandwidth_mhz']))))
    center_mhz     = float(rng.uniform(*sampling['center_mhz']))
    tau_1ghz_ms    = 0.0 if rng.random() < sampling['scatter_zero_fraction'] else float(np.exp(rng.uniform(*np.log(sampling['scatter_ms']))))
    snr_lo, snr_hi = sampling['snr_range']
    idx            = sampling['snr_index']
    target_snr     = (
        float(np.exp(rng.uniform(np.log(snr_lo), np.log(snr_hi)))) if idx == 1.0
        else float((snr_lo ** (1.0 - idx) + rng.random() * (snr_hi ** (1.0 - idx) - snr_lo ** (1.0 - idx))) ** (1.0 / (1.0 - idx)))
    )

    if rng.random() < sampling['subpulse_prob']:
        n_comp     = int(rng.integers(2, 15))
        span_ms    = min(2400.0, width_ms * float(np.exp(rng.uniform(np.log(2.0), np.log(20.0)))))
        offsets    = np.sort(rng.uniform(-0.5 * span_ms, 0.5 * span_ms, size=n_comp))
        widths     = np.clip(width_ms * np.exp(rng.uniform(-0.6, 0.4, size=n_comp)), 0.05, 500.0)
        weights    = np.exp(rng.uniform(-1.2, 0.0, size=n_comp))
        peak_idx   = int(np.argmax(weights))
        weights   /= float(weights[peak_idx])
        offsets   -= float(np.sum(offsets * weights) / np.sum(weights))
        components = [[float(o), float(w), float(v)] for o, w, v in zip(offsets, widths, weights)]
        env_span   = float(offsets[-1] - offsets[0] + 0.5 * (widths[0] + widths[-1]))
        peak_wid   = float(widths[peak_idx])
    else:
        components = [[0.0, width_ms, 1.0]]
        env_span   = width_ms
        peak_wid   = width_ms

    has_scint  = rng.random() < sampling['scint_prob']
    eff_f      = float(np.clip(center_mhz, freqs[0], freqs[-1]))
    scat_ms    = float(inj.scatter_time_ms(tau_1ghz_ms, eff_f))
    sub_ms     = math.hypot(peak_wid, scat_ms)
    eff_ms     = math.hypot(env_span, scat_ms)
    red_bins   = sub_ms / (1000.0 * (core.RFI_TIME_RESOLUTION_US * 1e-6))
    red_factor = float(np.interp(red_bins, red_table[0], red_table[1])) if len(red_table[0]) else 1.0

    burst = {
        'id'                    : burst_id,
        'toa_sample'            : 0.0,
        'dm_pc_cm3'             : dm,
        'width_ms_fwhm'         : width_ms,
        'subpulse_width_ms'     : sub_ms,
        'effective_width_ms'    : eff_ms,
        'center_freq_mhz'       : center_mhz,
        'bandwidth_mhz_fwhm'    : bandwidth_mhz,
        'scattering_ms_at_1ghz' : tau_1ghz_ms,
        'target_snr'            : target_snr,
        'red_factor'            : red_factor,
        'components'            : components,
        'scint_ripples'         : float(rng.uniform(2.0, 12.0)) if has_scint else 0.0,
        'scint_phase'           : float(rng.uniform(0.0, 2.0 * math.pi)) if has_scint else 0.0,
        'scint_depth'           : float(rng.uniform(0.25, 0.85)) if has_scint else 0.0,
    }
    peak_ref                 = dict(burst, components=[[0.0, peak_wid, 1.0]])
    burst['per_channel_snr'] = target_snr * red_factor / inj.burst_l2_norm(peak_ref, freqs, tbin)

    return burst


# 抽样固定零 DM 的窄带或阶梯子带雷达脉冲，纯硬负样本的标注列表为空
def sample_rfi_burst(rng, freqs, tbin, red_table, burst_id):

    f_lo, f_hi    = float(freqs[0]), float(freqs[-1])
    width_ms      = float(np.exp(rng.uniform(np.log(0.6), np.log(30.0))))
    bandwidth_mhz = float(np.exp(rng.uniform(np.log(35.0), np.log(220.0))))
    center_mhz    = float(rng.uniform(f_lo + 20.0, f_hi - 20.0))
    dm_eff        = 0.0
    target_snr    = float(np.exp(rng.uniform(np.log(6.0), np.log(90.0))))
    red_bins      = width_ms / (1000.0 * (core.RFI_TIME_RESOLUTION_US * 1e-6))
    red_factor    = float(np.interp(red_bins, red_table[0], red_table[1])) if len(red_table[0]) else 1.0

    burst = {
        'id'                    : burst_id,
        'is_rfi_negative'       : True,
        'toa_sample'            : 0.0,
        'dm_pc_cm3'             : dm_eff,
        'width_ms_fwhm'         : width_ms,
        'subpulse_width_ms'     : width_ms,
        'effective_width_ms'    : width_ms,
        'center_freq_mhz'       : center_mhz,
        'bandwidth_mhz_fwhm'    : bandwidth_mhz,
        'scattering_ms_at_1ghz' : 0.0,
        'target_snr'            : target_snr,
        'red_factor'            : red_factor,
        'components'            : [[0.0, width_ms, 1.0]],
        'scint_ripples'         : 0.0,
        'scint_phase'           : 0.0,
        'scint_depth'           : 0.0,
    }
    burst['per_channel_snr'] = target_snr * red_factor / inj.burst_l2_norm(burst, freqs, tbin)

    return burst


# 计算信号在指定频段内的物理匹配最小 DM 跨度，基于单子脉冲有效宽度与落入频段的有效带宽
def effective_span_floor(burst, band_freqs, dt_search, block_size, dm_spans):

    f_lo = max(float(band_freqs[0]), burst['center_freq_mhz'] - burst['bandwidth_mhz_fwhm'])
    f_hi = min(float(band_freqs[-1]), burst['center_freq_mhz'] + burst['bandwidth_mhz_fwhm'])
    if f_hi - f_lo < MIN_BAND_OVERLAP: f_lo, f_hi = float(band_freqs[0]), float(band_freqs[-1])
    sweep   = inj.DISPERSION_CONSTANT * (f_lo ** -2 - f_hi ** -2)
    dt_pix  = (block_size / 512.0) * dt_search
    width_s = burst.get('subpulse_width_ms', burst['effective_width_ms']) / 1000.0
    needed  = max(MIN_SWEEP_PIXELS * dt_pix, MIN_WIDTH_SWEEP * width_s) / sweep

    return float(np.clip(needed, min(dm_spans), max(dm_spans)))


# 在 [0, 1) 上抽样视角内相对落点，按 edge_fraction 比例将信号放到靠近四边区域
def sample_unit_position(rng, edge_fraction):

    if rng.random() < edge_fraction:
        return float(rng.uniform(0.015, 0.10) if rng.random() < 0.5 else rng.uniform(0.90, 0.985))

    return float(rng.uniform(0.08, 0.92))


# 规划单个注入场景：支持正常天文爆发场景与零 DM 子带干扰硬负样本场景，确定落在 segment 内的原始采样窗口
def plan_scene(rng, sampling, segment_len, freqs, tbin, red_table, scene_id):

    unit_raw   = round((core.SEARCH_TIME_UNIT_US * 1e-6) / tbin)
    blocks     = np.asarray(sampling['block_sizes'], dtype=np.int64)
    spans      = np.asarray(sampling['dm_spans'], dtype=np.float64)
    zoom_spans = [s for s in (128, 256, 512) if s in spans]
    max_unit   = inj.DISPERSION_CONSTANT * (float(freqs[0]) ** -2 - float(freqs[-1]) ** -2) / tbin
    is_rfi     = rng.random() < sampling['rfi_neg_prob']

    for _ in range(32):
        primary  = (
            sample_rfi_burst(rng, freqs, tbin, red_table, f'{scene_id}:rfi0') if is_rfi
            else sample_burst_params(rng, sampling, freqs, tbin, red_table, f'{scene_id}:0')
        )
        env_s    = primary['effective_width_ms'] / 1000.0
        sub_s    = primary.get('subpulse_width_ms', primary['effective_width_ms']) / 1000.0
        multi    = len(primary['components']) > 1
        fraction = MAX_PULSE_FRACTION if multi else SINGLE_FRACTION

        # 按簇总跨度保护基线、按单子脉冲宽度限制粗像素稀释，筛选匹配的 (time_factor, 可用 block_sizes)
        candidates = []
        for cand_f in sampling['time_factors']:
            dt_cand  = tbin * cand_f * unit_raw
            max_blk  = max(512, 512 * int(MAX_VIEW_SECONDS / max(512.0 * dt_cand, 1e-9)))
            blk_lo   = 512 * max(1, math.ceil(env_s / max(fraction * 512.0 * dt_cand, 1e-12)))
            blk_hi   = min(max_blk, max(512, 512 * int(max(MAX_PIXEL_DILUTION * sub_s, 1.5e-3) / max(dt_cand, 1e-12))))
            fit_blks = blocks[(blocks >= blk_lo) & (blocks <= blk_hi) & (blocks <= max_blk)]
            if len(fit_blks): candidates.append((int(cand_f), fit_blks))
        if not candidates:
            best_f     = int(min(sampling['time_factors'], key=lambda f: abs(math.log(max(sub_s, 1e-4) / (32.0 * tbin * f * unit_raw)))))
            dt_cand    = tbin * best_f * unit_raw
            max_blk    = max(512, 512 * int(MAX_VIEW_SECONDS / max(512.0 * dt_cand, 1e-9)))
            fit_blks   = blocks[blocks <= max_blk]
            candidates = [(best_f, fit_blks if len(fit_blks) else blocks[:1])]

        # 先抽视角，再选能容纳窄窗的共享时间倍率，保留每个视角的脉宽约束
        zoom_views = [not is_rfi and bool(zoom_spans) and rng.random() < ZOOM_PROB for _ in range(sampling['views_per_signal'])]
        if any(zoom_views):
            zoom_candidates = [(f, blks) for f, blks in candidates if np.any(blks <= 1024)]
            if zoom_candidates: candidates = zoom_candidates
            else: zoom_views = [False] * len(zoom_views)

        factor, valid_blocks = candidates[int(rng.integers(len(candidates)))]
        down_raw             = factor * unit_raw
        dt_search            = tbin * down_raw
        block_min            = int(valid_blocks.min())
        block_max            = int(valid_blocks.max())
        blk_weights          = np.where(valid_blocks <= 1024, 1.8, 1.0)
        blk_weights         /= blk_weights.sum()

        overlap_bands = []
        for b_cand in (0, 1, 2):
            bf0, bf1 = band_channels(len(freqs), b_cand)
            b_lo     = max(float(freqs[bf0]), primary['center_freq_mhz'] - primary['bandwidth_mhz_fwhm'])
            b_hi     = min(float(freqs[bf1 - 1]), primary['center_freq_mhz'] + primary['bandwidth_mhz_fwhm'])
            if b_hi - b_lo >= MIN_BAND_OVERLAP: overlap_bands.append(b_cand)
        if not overlap_bands: overlap_bands = [0]

        views       = []
        zoom_blocks = [b for b in (512, 1024) if b in valid_blocks]
        wide_spans  = spans[spans >= 512.0] if np.any(spans >= 512.0) else spans
        for zoom in zoom_views:
            band   = int(rng.choice(overlap_bands)) if rng.random() < 0.85 else int(rng.integers(3))
            f0, f1 = band_channels(len(freqs), band)
            if zoom:
                block = int(rng.choice(zoom_blocks))
            elif rng.random() < sampling['continuous_crop_fraction'] and block_max > block_min:
                raw_mult = round(np.exp(rng.uniform(np.log(0.75 * block_min / 512.0), np.log(1.25 * block_max / 512.0))))
                block    = int(np.clip(512 * max(1, raw_mult), block_min, block_max))
            else:
                block = int(rng.choice(valid_blocks, p=blk_weights))
            ux = sample_unit_position(rng, sampling['edge_fraction'])
            if is_rfi:
                span     = float(rng.choice(wide_spans))
                dm_start = 0.0 if rng.random() < 0.80 else float(-rng.uniform(0.15, 0.55) * span)
            else:
                # 高放大视角直接抽窄跨度，允许蝴蝶结两翼越过图边
                if zoom:
                    span = float(rng.choice(zoom_spans))
                else:
                    lowest = effective_span_floor(primary, freqs[f0:f1], dt_search, block, spans)
                    span   = (
                        float(np.exp(rng.uniform(np.log(lowest), np.log(spans.max()))))
                        if (rng.random() < sampling['continuous_crop_fraction'] and spans.max() > lowest)
                        else float(rng.choice(spans[spans >= lowest]))
                    )
                uy        = sample_unit_position(rng, sampling['edge_fraction'])
                neg_prob  = max(sampling['negative_dm_fraction'], 0.80) if primary['dm_pc_cm3'] < 80.0 else sampling['negative_dm_fraction']
                allow_neg = primary['dm_pc_cm3'] < 500.0 and rng.random() < neg_prob
                dm_start  = primary['dm_pc_cm3'] - uy * span if allow_neg else max(0.0, primary['dm_pc_cm3'] - uy * span)
            views.append(dict(
                block_size=int(block), raw_block=int(block * down_raw), ux=ux,
                dm_start=float(dm_start), dm_span=float(span), band=band, zoom=zoom,
            ))

        # 计算所有视角与注入支持相对主爆发 TOA 的最左/最右原始采样偏移，确保整窗严格落在 segment 内
        left_sup, right_sup, delay_p = inj.burst_support_samples(primary, freqs, tbin)
        if (
            not is_rfi and primary['target_snr'] >= SATURATION_SNR
            and (multi or primary['effective_width_ms'] >= LPT_WIDTH_MS)
            and rng.random() < SATURATION_PROB
        ):
            primary['recovery_samples'] = math.ceil(2.0 * sub_s / tbin)
            right_sup                  += primary['recovery_samples']
        rel_lo, rel_hi               = -left_sup - 64, delay_p + right_sup + 64
        for view in views:
            v_start = -int(round(view['ux'] * view['raw_block']))
            v_stop  = v_start + view['raw_block']
            dm_last = view['dm_start'] + view['dm_span'] * ((core.DM_TRIALS_PER_CHUNK - 1) / core.DM_TRIALS_PER_CHUNK)
            sh_min  = int(math.floor(min(0.0, view['dm_start']) * max_unit)) - 16
            sh_max  = int(math.ceil(max(0.0, dm_last) * max_unit)) + 16
            rel_lo  = min(rel_lo, v_start + sh_min)
            rel_hi  = max(rel_hi, v_stop + sh_max)
        if rel_hi - rel_lo + 64 < segment_len: break
    else:
        raise ValueError(f'背景段长度 {segment_len} 无法容纳场景窗口（需要 {rel_hi - rel_lo + 64} 采样）')

    toa_primary           = float(rng.uniform(-rel_lo + 16, segment_len - rel_hi - 16))
    primary['toa_sample'] = toa_primary
    raw_start             = max(0, int(math.floor(toa_primary + rel_lo)))
    raw_stop              = min(segment_len, int(math.ceil(toa_primary + rel_hi)))
    for view in views:
        view['raw_start']  = int(round(toa_primary - view['ux'] * view['raw_block']))

    bursts = [primary]
    if is_rfi:
        n_extra  = int(rng.integers(1, 5))
        ref_view = views[int(rng.integers(len(views)))]
        for c_idx in range(1, n_extra + 1):
            rfi_c                    = sample_rfi_burst(rng, freqs, tbin, red_table, f'{scene_id}:rfi{c_idx}')
            c_left, c_right, c_delay = inj.burst_support_samples(rfi_c, freqs, tbin)
            c_lo                     = max(raw_start + c_left + 16, ref_view['raw_start'] + ref_view['raw_block'] // 32)
            c_hi                     = min(raw_stop - c_delay - c_right - 16, ref_view['raw_start'] + ref_view['raw_block'] * 31 // 32)
            if c_hi > c_lo:
                rfi_c['toa_sample'] = float(rng.uniform(c_lo, c_hi))
                bursts.append(rfi_c)
        rfi_zero_dm = bool(rng.random() < 0.35)
    else:
        # 按概率在同一场景窗口内放置 1~2 个尺度相容的伴随爆发（覆盖重复暴密集簇与强弱相邻脉冲场景）
        if rng.random() < sampling['companion_prob']:
            n_extra   = 1 if rng.random() < 0.7 else 2
            ref_view  = views[int(rng.integers(len(views)))]
            min_gap   = max(int(3.0 * primary.get('subpulse_width_ms', primary['effective_width_ms']) / (1000.0 * tbin)), ref_view['raw_block'] // 32)
            comp_samp = dict(
                sampling,
                width_ms=[
                    max(sampling['width_ms'][0], 0.2 * primary['width_ms_fwhm']),
                    min(sampling['width_ms'][1], 2.0 * primary['width_ms_fwhm']),
                ],
                scatter_ms=[
                    sampling['scatter_ms'][0],
                    min(sampling['scatter_ms'][1], max(sampling['scatter_ms'][0] * 2.0, 2.0 * primary['effective_width_ms'])),
                ],
            )
            for c_idx in range(1, n_extra + 1):
                comp = sample_burst_params(rng, comp_samp, freqs, tbin, red_table, f'{scene_id}:{c_idx}')
                if rng.random() < 0.5:
                    comp['dm_pc_cm3'] = float(np.clip(
                        primary['dm_pc_cm3'] + rng.normal(0.0, 8.0),
                        sampling['dm_range'][0], sampling['dm_range'][1],
                    ))
                c_left, c_right, c_delay = inj.burst_support_samples(comp, freqs, tbin)
                c_lo                     = max(raw_start + c_left + 16, ref_view['raw_start'] + ref_view['raw_block'] // 16)
                c_hi                     = min(raw_stop - c_delay - c_right - 16, ref_view['raw_start'] + ref_view['raw_block'] * 15 // 16)
                if c_hi <= c_lo: continue
                for _ in range(32):
                    cand_toa = float(rng.uniform(c_lo, c_hi))
                    if all(abs(cand_toa - b['toa_sample']) >= min_gap for b in bursts):
                        comp['toa_sample'] = cand_toa
                        bursts.append(comp)
                        break
        rfi_zero_dm = bool(rng.random() < sampling['zero_dm_fraction'])

    quantization = 'packed2' if rng.random() < sampling['packed2_fraction'] else 'raw8'
    if 'recovery_samples' in primary:
        # 保留原有模板、红噪声补偿和逐通道底噪定标，限幅交给逐偏振 8 位量化
        target_snr                  = float(rng.uniform(*STRONG_SNR_RANGE))
        primary['per_channel_snr'] *= target_snr / primary['target_snr']
        primary['target_snr']       = target_snr


    return dict(raw_start=raw_start, raw_stop=raw_stop, quantization=quantization, rfi_zero_dm=rfi_zero_dm, bursts=bursts, views=views)


# 分块上传背景与脉冲，在原始采样分辨率合成 8 位或 2 位总强度
def build_stokes_stream(win_bg, raw_start, active_bursts, chan_std, freqs, tbin, quantization, seed):

    cp             = core.cp
    win_len, nchan = int(win_bg.shape[0]), int(win_bg.shape[2])
    spans          = []
    for burst in active_bursts:
        l_sup, r_sup, delay = inj.burst_support_samples(burst, freqs, tbin)
        start               = burst['toa_sample'] - l_sup - 2
        stop                = burst['toa_sample'] + delay + r_sup + 2
        scale               = burst['per_channel_snr'] * chan_std
        spans.append((burst, start, stop, scale))
        if 'recovery_samples' in burst:
            # 峰后负响应沿用原色散轨迹并独立跨块渲染
            lag      = burst['recovery_samples']
            recovery = dict(burst, toa_sample=burst['toa_sample'] + lag)
            spans.append((recovery, start + lag, stop + lag, -RECOVERY_FRACTION * scale))

    stokes = cp.empty((win_len, nchan), dtype=cp.uint16)
    for c0 in range(0, win_len, UPLOAD_CHUNK_ROWS):
        c1     = min(win_len, c0 + UPLOAD_CHUNK_ROWS)
        g0, g1 = raw_start + c0, raw_start + c1
        bg_gpu = cp.asarray(win_bg[c0:c1], dtype=cp.uint8)
        hit    = [(burst, scale) for burst, blo, bhi, scale in spans if blo < g1 and bhi > g0]
        if hit:
            sig_gpu = cp.zeros((c1 - c0, nchan), dtype=cp.float32)
            for burst, scale in hit: inj.accumulate_burst_signal(sig_gpu, g0, burst, freqs, tbin, scale)
            part = inj.quantize_stokes_8bit(bg_gpu, sig_gpu, g0, seed)
            del sig_gpu
        else:
            part = inj.quantize_stokes_8bit(bg_gpu, None, g0, seed)
        stokes[c0:c1] = part
        del bg_gpu, part

    if quantization == 'packed2':
        stokes = inj.quantize_stokes_to_2bit(stokes, inplace=True)

    return stokes


# 每个视角用原始采样计算时移，按像素跨度累加窗口和，两条相邻 DM trial 合并成一行
def dedisperse_views(raw, scene, mean, masks, channel_chunk):

    cp         = core.cp
    trials     = core.DM_TRIALS_PER_CHUNK
    inv        = np.float32(1.0) / np.square(core.freq)
    shift_unit = np.float32(core.DISPERSION_CONSTANT / core.time_reso) * (inv - inv[-1])
    planes     = cp.empty((3, trials, 512), dtype=cp.float32)
    images     = []
    for view in scene['views']:
        rate     = view['raw_block'] // 512
        dm       = np.arange(trials, dtype=np.float32) * (view['dm_span'] / trials) + view['dm_start']
        shift    = np.trunc(dm[:, None] * shift_unit).astype(np.int32) + np.int32(view['raw_start'] - scene['raw_start'])
        shift_qr = cp.asarray(np.stack((shift // rate, shift % rate), axis=-1))
        q_len    = -(-len(raw) // rate)
        windows  = cp.empty((channel_chunk, rate, q_len), dtype=cp.float32)
        blocks   = cp.empty((channel_chunk, q_len), dtype=cp.float32)
        core.d_dm_time_g(raw, mean, masks, shift_qr, planes, windows, blocks)
        images.append(cp.asnumpy(planes[view['band']].reshape(512, 2, 512).mean(axis=1)))
        del windows, blocks, shift_qr

    return images


# 同一场景的注入图、背景图和单爆发净响应共用注入后测得的掩码与填充源行
def render_scene(scene, segment, chan_std, freqs, tbin, rng_seed):

    start                      = scene['raw_start']
    background                 = segment[start:scene['raw_stop']]
    bursts                     = scene['bursts']
    quant                      = scene['quantization']
    cfg                        = core.ProcessConfig(rfi_zero_dm_filter=scene['rfi_zero_dm'])
    core.nbits, core.pol_count = (2, 1) if quant == 'packed2' else (8, 2)

    # 1. 注入并消色散。纯干扰场景只需要负样本图。
    raw         = build_stokes_stream(background, start, bursts, chan_std, freqs, tbin, quant, rng_seed)
    mean, masks = core.rfi_mask_gpu(raw, [], cfg, rng_seed)
    images      = dedisperse_views(raw, scene, mean, masks, cfg.prefix_channel_chunk)
    del raw
    if bursts[0].get('is_rfi_negative'): return images, [None] * len(images), [[] for _ in images]

    # 2. 逐爆发减去同一背景，多个伴随爆发分别定峰
    raw   = build_stokes_stream(background, start, (), chan_std, freqs, tbin, quant, rng_seed)
    noise = dedisperse_views(raw, scene, mean, masks, cfg.prefix_channel_chunk)
    del raw
    responses = []
    for burst in bursts:
        single = images
        if len(bursts) > 1:
            raw    = build_stokes_stream(background, start, (burst,), chan_std, freqs, tbin, quant, rng_seed)
            single = dedisperse_views(raw, scene, mean, masks, cfg.prefix_channel_chunk)
            del raw
        responses.append([image - bg for image, bg in zip(single, noise)])

    return images, noise, list(zip(*responses))


# 将多子脉冲分量按图内到达像素排序并合并间距小于 MIN_SUBPULSE_GAP 的相邻分量，返回可分辨子脉冲中心列表
def resolved_subpulse_xs(burst, view, tbin):

    comps  = sorted(
        ((burst['toa_sample'] + off_ms / (1000.0 * tbin) - view['raw_start']) * 512.0 / view['raw_block'], weight)
        for off_ms, _, weight in inj.normalize_components(burst)
    )
    groups = [[comps[0][0], comps[0][1]]]
    for gx, gw in comps[1:]:
        if gx - groups[-1][0] < MIN_SUBPULSE_GAP:
            tot           = groups[-1][1] + gw
            groups[-1][0] = (groups[-1][0] * groups[-1][1] + gx * gw) / tot
            groups[-1][1] = tot
        else:
            groups.append([gx, gw])

    return [float(item[0]) for item in groups]


# 只保留图内 DM、中心可分辨且净响应达标的正框，跳过底边截断的半锥
def label_view(burst, view, response, background, positive_snr, tbin):

    truth_y = (burst['dm_pc_cm3'] - view['dm_start']) * 512.0 / view['dm_span']
    groups  = resolved_subpulse_xs(burst, view, tbin)
    y_in    = 0.0 <= truth_y < 512.0
    in_ids  = [idx for idx, gx in enumerate(groups) if 0.0 <= gx < 512.0]
    if not y_in or not in_ids: return []
    if view['dm_start'] >= 0.0 and view['dm_span'] >= 512.0 and truth_y < BOTTOM_CLIP_PIXELS: return []

    ry             = min(511, max(0, int(truth_y)))
    row_resp       = response[ry] - float(np.median(response[ry]))
    bounds         = [0.0] + [0.5 * (groups[k] + groups[k + 1]) for k in range(len(groups) - 1)] + [512.0]
    min_w          = MIN_SUB_BOX if len(groups) > 1 else MIN_BOX
    results        = []

    for k in in_ids:
        gx     = groups[k]
        seg_lo = max(0, int(math.floor(bounds[k])))
        seg_hi = min(512, int(math.ceil(bounds[k + 1])))
        if seg_hi <= seg_lo: continue

        local_row                = np.zeros(512, dtype=np.float64)
        local_row[seg_lo:seg_hi] = row_resp[seg_lo:seg_hi]
        local_pk                 = float(local_row.max())
        if local_pk <= 0.0: continue
        snr       = matched_snr(local_row, background[ry])
        if snr <= positive_snr: continue
        near_mask = (np.abs(np.arange(512, dtype=np.float64) + 0.5 - gx) <= 64.0) & (local_row >= PEAK_ROW_FRACTION * local_pk)
        xx_row    = np.flatnonzero(near_mask)
        cx        = float(xx_row.mean() + 0.5) if xx_row.size else float(gx)
        cy        = float(truth_y)
        sub_resp  = response[:, seg_lo:seg_hi]
        peak      = max(float(sub_resp.max()), local_pk)
        fraction  = min(BOX_FRACTION, max(BOX_FLOOR, snr ** -0.5))
        yy, xx    = np.nonzero(sub_resp >= fraction * peak)
        xx_abs    = xx + seg_lo
        w_raw     = 2.0 * float(np.abs(np.r_[xx_abs, xx_abs + 1] - cx).max()) if xx.size else min_w
        if len(groups) > 1:
            half_cap = max(0.5 * min_w, 0.85 * min(cx - bounds[k], bounds[k + 1] - cx))
            w_raw    = min(w_raw, 2.0 * half_cap)
        w = min(MAX_BOX, max(min_w, w_raw))
        h = min(MAX_BOX, max(MIN_BOX, 2.0 * float(np.abs(np.r_[yy, yy + 1] - cy).max()))) if yy.size else MIN_BOX
        results.append((snr, [cx - 0.5 * w, cy - 0.5 * h, w, h]))

    return results


# 净响应定峰后，同一热图 DM 行按 S/N 从高到低保留相隔至少两格的中心，覆盖同窗伴随爆发
def suppress_close_centers(targets):

    rows, boxes = {}, []
    for _, box in sorted(targets, key=lambda item: item[0], reverse=True):
        left, top, width, height = map(float, np.asarray(box, np.float32))
        row                      = int((top + 0.5 * height) / 4)
        cx                       = left + 0.5 * width
        xs                       = rows.setdefault(row, [])
        if any(abs(cx - x) < MIN_SUBPULSE_GAP for x in xs): continue
        xs.append(cx)
        boxes.append(box)

    return boxes or [[-1.0] * 4]


# 生成单个分片 shard_XXXXXX.h5：先写入 .partial.h5，写满后原子改名
def generate_shard(manifest, output, shard):

    folder  = output / 'shards'
    path    = folder / f'shard_{shard:06d}.h5'
    partial = path.with_suffix('.partial.h5')
    count   = manifest['shards'][shard]
    if path.exists(): return

    sampling                  = manifest['sampling']
    observations              = manifest['observations']
    weights                   = np.asarray([obs['total_samples'] * obs['meta']['time_reso_seconds'] for obs in observations], dtype=np.float64)
    weights                  /= weights.sum()
    rng                       = np.random.default_rng(np.random.SeedSequence([manifest['seed'], shard]))
    boxes, sources, slices    = [], [], []
    started, index, seg_index = time.monotonic(), 0, 0

    with h5py.File(partial, 'w') as out:
        images   = out.create_dataset('images', (count, 512, 512), dtype='float16', chunks=(1, 512, 512), compression='gzip', compression_opts=1)

        while index < count:
            obs                          = observations[int(rng.choice(len(observations), p=weights))]
            n_files                      = min(sampling['segment_files'], len(obs['files']))
            first_f                      = int(rng.integers(0, len(obs['files']) - n_files + 1))
            seg_files                    = obs['files'][first_f:first_f + n_files]
            core.read_obs_params(seg_files[0], 1)
            freqs                        = channel_freqs(obs['meta'])
            tbin                         = obs['meta']['time_reso_seconds']
            segment, chan_std, red_table = load_raw_segment(seg_files, obs['meta'])

            for scene_idx in range(sampling['scenes_per_segment']):
                if index >= count: break
                scene                            = plan_scene(rng, sampling, len(segment), freqs, tbin, red_table, f'{shard}:{seg_index}:{scene_idx}')
                seed_u32                         = int(rng.integers(0, 2 ** 31 - 1))
                planes_inj, planes_bg, responses = render_scene(scene, segment, chan_std, freqs, tbin, seed_u32)
                primary                          = scene['bursts'][0]
                file_idx                         = min(len(seg_files) - 1, max(0, int(primary['toa_sample']) // obs['samples_per_file']))
                source_f                         = seg_files[file_idx]

                scene_start = index
                for view, image, bg_plane, view_resps in zip(scene['views'][:count - index], planes_inj, planes_bg, responses):
                    targets = [
                        item for burst, resp in zip(scene['bursts'], view_resps)
                        for item in label_view(burst, view, resp, bg_plane, sampling['positive_snr'], tbin)
                    ]
                    boxes.extend([index, *box] for box in suppress_close_centers(targets))
                    slices.append(scene_start)
                    sources.append(source_f)
                    ranks   = [round(image.size * 0.01) - 1, round(image.size * 0.995) - 1]
                    lo, hi  = np.partition(image.ravel(), ranks)[ranks]
                    if not (hi > lo and np.isfinite(image).all()):
                        norm_img = np.zeros_like(image, dtype=np.float16)
                    else:
                        norm_img = np.clip((image - lo) / (hi - lo), 0.0, 1.0).astype(np.float16)

                    images[index] = norm_img
                    index        += 1

            del segment
            seg_index += 1
            print(json.dumps(dict(
                event='progress', shard=shard,
                images=index, count=count, segment=seg_index, obs=obs['obs_id'],
                seconds=round(time.monotonic() - started, 2),
            )), flush=True)

        out.create_dataset('annotations', data=np.asarray(boxes, np.float32))
        out.create_dataset('original_slice', data=np.asarray(slices, np.int32))
        out.create_dataset('original_path', data=sources, dtype=h5py.string_dtype('utf-8'))
    partial.rename(path)


if __name__ == '__main__':

    # 1. 解析命令行参数
    parser = argparse.ArgumentParser(description='FAST 真实背景时频注入的多尺度 CenterNet 训练数据生成：--prepare -> 分片生成')
    parser.add_argument('--prepare', action='store_true', help='收集背景观测并写出 OUT/shards/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--background-roots', type=Path, nargs='+', help='--prepare 时指定一个或多个纯背景 FITS 根目录')
    parser.add_argument('--count', type=int, default=240000, help='最终 H5 的总图像数')
    parser.add_argument('--shard-size', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261216)
    parser.add_argument('--slot', type=int, default=0)
    parser.add_argument('--slots', type=int, default=1)
    sampling_options(parser)
    args = parser.parse_args()
    if not 0 <= args.slot < args.slots: parser.error(f'需要 0 <= slot < slots，当前 slot={args.slot}, slots={args.slots}')

    # 2. --prepare：参数校验、背景收集并写出 manifest.json
    if args.prepare:
        sampling = vars(args).copy()
        for key in ('prepare', 'output', 'background_roots', 'count', 'shard_size', 'seed', 'slot', 'slots'): sampling.pop(key)
        bounds   = ('dm_range', 'snr_range', 'width_ms', 'center_mhz', 'bandwidth_mhz', 'scatter_ms')
        errors   = [
            f'{key} 需要有限正数且下限小于上限，当前 {sampling[key]}'
            for key in bounds
            if not np.isfinite(sampling[key]).all() or not 0.0 < sampling[key][0] < sampling[key][1]
        ]
        probs    = (
            'low_dm_fraction', 'negative_dm_fraction', 'edge_fraction',
            'scatter_zero_fraction', 'subpulse_prob', 'scint_prob',
            'companion_prob', 'rfi_neg_prob',
            'packed2_fraction', 'zero_dm_fraction', 'continuous_crop_fraction',
        )
        errors  += [f'{key} 须位于 [0, 1] 内，当前 {sampling[key]}' for key in probs if not 0.0 <= sampling[key] <= 1.0]
        if min(
            args.count, args.shard_size, args.views_per_signal,
            args.segment_files, args.scenes_per_segment, *args.time_factors,
        ) < 1:
            errors.append('计数、分片、视角、段文件数与 time-factors 必须为正整数')
        if any(block < 512 or block % 512 for block in args.block_sizes): errors.append(f'block-sizes 必须是 512 的正整数倍，当前 {args.block_sizes}')
        if not np.isfinite(args.dm_spans).all() or min(args.dm_spans) <= 0.0: errors.append(f'dm-spans 必须为有限正数，当前 {args.dm_spans}')
        if not np.isfinite(args.positive_snr) or args.positive_snr <= 0: errors.append(f'positive-snr 必须为有限正数，当前 {args.positive_snr}')
        if not args.background_roots: errors.append('--prepare 需要指定 --background-roots')
        if errors: parser.error('；'.join(errors))

        observations, skipped = discover_backgrounds(args.background_roots, args.segment_files)
        for item in skipped: print(json.dumps(dict(event='skipped', **item), ensure_ascii=False), flush=True)
        if not observations: raise ValueError('没有可用的连续 M01 8-bit 观测')

        shards     = [min(args.shard_size, args.count - i) for i in range(0, args.count, args.shard_size)]
        manifest   = dict(count=args.count, seed=args.seed, sampling=sampling, observations=observations, shards=shards)
        (args.output / 'shards').mkdir(parents=True)
        with (args.output / 'shards' / 'manifest.json').open('x', encoding='utf-8') as out: json.dump(manifest, out, indent=2)
        total_hours = sum(o['total_samples'] * o['meta']['time_reso_seconds'] for o in observations) / 3600.0
        print(json.dumps(dict(images=args.count, observations=len(observations), skipped=len(skipped), background_hours=round(total_hours, 2))), flush=True)

    # 3. 按 slot 轮询生成分片
    else:
        manifest = json.loads((args.output / 'shards' / 'manifest.json').read_text(encoding='utf-8'))
        for shard in range(args.slot, len(manifest['shards']), args.slots): generate_shard(manifest, args.output, shard)

# fmt: on
