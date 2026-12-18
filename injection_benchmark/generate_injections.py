# fmt: off

# 本文件与 injection_benchmark/generate_injections.py 逐字相同，修改时同步两处。
# 模拟暂现源全长 FAST FITS 注入器：LHS 分层抽样物理参数 -> 稳健估计逐通道噪声 -> 生成 raw8 与 2-bit packed2 注入 FITS 及真值清单。
#   1. 扫描背景目录中编号连续的 M01 FITS，校验头信息一致。
#   2. 对 DM、fluence S/N、脉宽 FWHM、频谱 FWHM 与散射时标做 5 维 Latin-hypercube 分层抽样（可选多子脉冲与闪烁结构），在合法窗口内放置 TOA。
#   3. 调用 signal_injection 按白化二维模板 L2 范数定标并做箱内解析积分，向重叠 FITS 叠加脉冲写出 raw8 与可选 packed2。
# 输出：output_root/<run_label>_raw8 与 <run_label>_packed2（含注入 FITS、run_config.json 与 truth_manifest.jsonl）。
# 运行：python generate_injections.py --background-dir /path/to/rawdata --output-root simdata --run-label demo001 --count 64

import re, json, math, shutil, argparse, multiprocessing
import concurrent.futures
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

from signal_injection import (
    DISPERSION_CONSTANT, FWHM_PER_SIGMA,
    accumulate_burst_signal, burst_l2_norm, burst_support_samples,
    quantize_add_8bit, quantize_stokes_to_2bit, robust_channel_std, scatter_time_ms, spectral_envelope,
)

DEFAULT_BACKGROUND_DIR       = Path('/path/to/generation_data/rawdata')
DEFAULT_OUTPUT_ROOT          = Path('simdata')
DEFAULT_RUN_LABEL            = 'eval001'
DEFAULT_FILE_FIRST           = 11
DEFAULT_FILE_LAST            = 279
DEFAULT_COUNT                = 512
DEFAULT_SEED                 = 20260613
DM_RANGE_PC_CM3              = (100.0, 2000.0)
FLUENCE_SNR_RANGE            = (3.0, 100.0)
WIDTH_FWHM_MS_RANGE          = (1.0, 20.0)
BANDWIDTH_FWHM_MHZ_RANGE     = (50.0, 500.0)
SCATTERING_ZERO_FRACTION     = 0.15
SCATTERING_TAU_1GHZ_MS_RANGE = (0.03, 10.0)
MIN_TOA_SEPARATION_S         = 0.24
EDGE_GUARD_S                 = 0.18
IO_SEMAPHORE                 = None


# 单条注入真值记录，直接序列化到 truth_manifest.jsonl
@dataclass(frozen=True)
class InjectionTruth:

    injection_id                       : str
    run_label                          : str
    source_file                        : str
    output_file_stem                   : str
    output_file_index                  : int
    output_file_number                 : int
    highest_freq_toa_global_raw_sample : int
    highest_freq_toa_file_raw_sample   : int
    highest_freq_toa_seconds           : float
    dm_pc_cm3                          : float
    fluence_snr                        : float
    width_ms_fwhm                      : float
    sigma_time_ms                      : float
    bandwidth_mhz_fwhm                 : float
    sigma_freq_mhz                     : float
    center_freq_mhz                    : float
    scattering_ms_at_1ghz              : float
    scattering_ms_at_highest_freq      : float
    freq_low_mhz                       : float
    freq_high_mhz                      : float
    effective_channels_fwhm            : float
    template_l2_norm                   : float
    frequency_integrated_peak_snr      : float
    per_channel_peak_snr               : float
    components                         : list
    scint_ripples                      : float
    scint_phase                        : float
    scint_depth                        : float
    nchan                              : int
    nsblk                              : int
    rows_per_file                      : int
    naxis2                             : int
    time_reso_seconds                  : float


# 写出格式化 JSON
def write_json(path, payload):

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')


# 写出 JSONL
def write_jsonl(path, rows):

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


# 子进程初始化：绑定跨进程磁盘 I/O 并发信号量
def init_process_worker(io_semaphore):

    global IO_SEMAPHORE
    IO_SEMAPHORE = io_semaphore


# 合并有重叠或相邻的闭开区间列表
def merge_intervals(intervals):

    merged = []
    for start, stop in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append((start, stop))
        else:
            prev_start, prev_stop = merged[-1]
            merged[-1]            = (prev_start, max(prev_stop, stop))

    return merged


# 从文件名解析 4 位波束文件编号
def file_number(path_or_stem):

    match = re.search(r'[-_]M\d+_(\d{4})$', Path(path_or_stem).stem)
    if not match: raise ValueError(f'无法从文件名解析 M01 编号：{path_or_stem}')

    return int(match.group(1))


# 列出背景目录下编号在 [file_first, file_last] 内的连续 M01 FITS
def list_background_fits(background_dir, file_first, file_last):

    pattern = re.compile(r'.*-M01_(\d{4})\.fits$')
    files   = []
    for path in sorted(background_dir.glob('*.fits')):
        match = pattern.match(path.name)
        if not match or '_N_' in path.name or '_W_' in path.name or '_F_' in path.name: continue
        number = int(match.group(1))
        if file_first <= number <= file_last: files.append(path)

    expected = file_last - file_first + 1
    if len(files) != expected:
        found   = [file_number(path.stem) for path in files]
        missing = [num for num in range(file_first, file_last + 1) if num not in found]
        raise FileNotFoundError(f'{background_dir} 期望 {expected} 个 M01 FITS，实际 {len(files)} 个；缺少 {missing[:10]}')

    return files


# 读取单个 PSRFITS 的核心观测头参数
def read_metadata(path):

    with fits.open(path, memmap=True) as hdul:
        h0, h1 = hdul[0].header, hdul[1].header
        meta   = {
            'naxis2'            : int(h1['NAXIS2']),
            'nsblk'             : int(h1['NSBLK']),
            'npol'              : int(h1['NPOL']),
            'nchan'             : int(h1['NCHAN']),
            'nbits'             : int(h1['NBITS']),
            'time_reso_seconds' : float(h1['TBIN']),
            'obsfreq_mhz'       : float(h0['OBSFREQ']),
            'obsbw_mhz'         : float(h0['OBSBW']),
        }
    meta['samples_per_file']    = meta['naxis2'] * meta['nsblk']
    meta['duration_per_file_s'] = meta['samples_per_file'] * meta['time_reso_seconds']

    return meta


# 校验全部 FITS 具有一致的观测头信息
def validate_consistent_headers(files, meta0):

    keys = ('naxis2', 'nsblk', 'npol', 'nchan', 'nbits', 'time_reso_seconds', 'obsfreq_mhz', 'obsbw_mhz')
    for path in files[1:]:
        meta       = read_metadata(path)
        mismatches = {key: (meta0[key], meta[key]) for key in keys if meta0[key] != meta[key]}
        if mismatches: raise ValueError(f'头信息不一致 {path}：{mismatches}')


# 计算升序频率通道轴 (MHz)
def frequency_axis(meta):

    return meta['obsfreq_mhz'] - meta['obsbw_mhz'] / 2.0 + np.arange(meta['nchan'], dtype=np.float64) * meta['obsbw_mhz'] / meta['nchan']


# 在 [0, 1]^dimensions 上生成 Latin-hypercube 分层样本
def lhs_unit(count, dimensions, rng):

    values = np.empty((count, dimensions), dtype=np.float64)
    for dim in range(dimensions):
        values[:, dim] = (np.arange(count, dtype=np.float64) + rng.random(count)) / count
        rng.shuffle(values[:, dim])

    return values


# 将单位区间样本映射到 [lo, hi] 对数均匀分布
def log_uniform(lo, hi, unit_value):

    return float(np.exp(np.log(lo) + unit_value * (np.log(hi) - np.log(lo))))


# 抽取可选多子脉冲分量列表，流量加权中心归零
def sample_components(width_ms, subpulse_prob, rng):

    if subpulse_prob <= 0.0 or rng.random() >= subpulse_prob: return [[0.0, float(width_ms), 1.0]]
    n_comp   = int(rng.integers(2, 7))
    span_ms  = min(800.0, float(width_ms) * float(np.exp(rng.uniform(np.log(1.8), np.log(6.0)))))
    offsets  = np.sort(rng.uniform(-0.5 * span_ms, 0.5 * span_ms, size=n_comp))
    widths   = np.clip(float(width_ms) * np.exp(rng.uniform(-0.6, 0.4, size=n_comp)), 0.05, 500.0)
    weights  = np.exp(rng.uniform(-1.1, 0.0, size=n_comp))
    weights /= float(weights.max())
    offsets -= float(np.sum(offsets * weights) / np.sum(weights))

    return [[float(o), float(w), float(v)] for o, w, v in zip(offsets, widths, weights)]


# 采样 count 组物理参数（脉宽、带宽、fluence S/N、DM、1 GHz 散射时标及可选子脉冲/闪烁）
def sample_parameter_rows(args, rng, scattering_ref_freq_mhz):

    unit = lhs_unit(args.count, 5, rng)
    rows = []
    for row in unit:
        width_ms      = log_uniform(args.width_ms_range[0], args.width_ms_range[1], row[0])
        bandwidth_mhz = log_uniform(args.bandwidth_mhz_range[0], args.bandwidth_mhz_range[1], row[1])
        fluence_snr   = log_uniform(args.snr_range[0], args.snr_range[1], row[2])
        dm            = args.dm_range[0] + row[3] * (args.dm_range[1] - args.dm_range[0])
        if row[4] < args.scatter_zero_fraction:
            scattering_1ghz_ms = 0.0
        else:
            scattering_1ghz_ms = log_uniform(
                args.scatter_ms_range[0], args.scatter_ms_range[1],
                (row[4] - args.scatter_zero_fraction) / max(1.0 - args.scatter_zero_fraction, 1e-6),
            )
        scattering_high_ms = float(scatter_time_ms(scattering_1ghz_ms, scattering_ref_freq_mhz))
        components         = sample_components(width_ms, args.subpulse_prob, rng)
        has_scint          = args.scint_prob > 0.0 and rng.random() < args.scint_prob
        rows.append({
            'width_ms_fwhm'                 : width_ms,
            'bandwidth_mhz_fwhm'            : bandwidth_mhz,
            'fluence_snr'                   : fluence_snr,
            'dm_pc_cm3'                     : float(dm),
            'scattering_ms_at_1ghz'         : float(scattering_1ghz_ms),
            'scattering_ms_at_highest_freq' : scattering_high_ms,
            'components'                    : components,
            'scint_ripples'                 : float(rng.uniform(2.0, 12.0)) if has_scint else 0.0,
            'scint_phase'                   : float(rng.uniform(0.0, 2.0 * math.pi)) if has_scint else 0.0,
            'scint_depth'                   : float(rng.uniform(0.25, 0.85)) if has_scint else 0.0,
        })

    return rows


# 在合法采样窗口内随机放置高频到达时间，满足最小间隔且色散拖尾不越界
def choose_toas(params, total_samples, freqs_mhz, time_reso_seconds, rng, allowed_start_sample=0, allowed_stop_sample=None):

    out                  = []
    previous             = []
    min_sep              = int(round(MIN_TOA_SEPARATION_S / time_reso_seconds))
    base_guard           = int(round(EDGE_GUARD_S / time_reso_seconds))
    allowed_start_sample = int(allowed_start_sample)
    allowed_stop_sample  = int(total_samples if allowed_stop_sample is None else allowed_stop_sample)
    if allowed_start_sample < 0 or allowed_stop_sample > total_samples or allowed_stop_sample <= allowed_start_sample:
        raise ValueError(f'注入 TOA 窗口无效：start={allowed_start_sample}, stop={allowed_stop_sample}, total={total_samples}')

    for row in params:
        left_sup, right_sup, delay = burst_support_samples(row, freqs_mhz, time_reso_seconds)
        guard_left                 = max(base_guard, left_sup)
        guard_right                = max(base_guard, right_sup)
        earliest                   = max(guard_left, allowed_start_sample + guard_left)
        latest                     = min(total_samples - delay - guard_right - 1, allowed_stop_sample - guard_right - 1)
        if latest <= earliest: raise ValueError(f'注入窗口过短：earliest={earliest}, latest={latest}, delay={delay}, guard_right={guard_right}')
        for _ in range(1024):
            toa = int(rng.integers(earliest, latest))
            if all(abs(toa - old) >= min_sep for old in previous):
                previous.append(toa)
                out.append(toa)
                break
        else:
            raise ValueError(f'无法在最小间隔 {min_sep} 下放置全部注入：已放置 {len(previous)}，窗口 [{earliest}, {latest})')

    return out


# 将允许注入的文件编号区间换算为全局原始采样窗口 [start, stop)
def injection_sample_window(args, files, meta):

    samples_per_file = int(meta['samples_per_file'])
    index_by_number  = {file_number(path.stem): index for index, path in enumerate(files)}
    missing          = [number for number in range(args.inject_file_first, args.inject_file_last + 1) if number not in index_by_number]
    if missing: raise ValueError(f'注入文件窗口 {args.inject_file_first}-{args.inject_file_last} 缺失文件：{missing[:10]}')

    return index_by_number[args.inject_file_first] * samples_per_file, (index_by_number[args.inject_file_last] + 1) * samples_per_file


# 将 InjectionTruth 转为 signal_injection 所需的字典结构
def truth_to_burst(truth):

    return {
        'toa_sample'            : float(truth.highest_freq_toa_global_raw_sample),
        'dm_pc_cm3'             : truth.dm_pc_cm3,
        'width_ms_fwhm'         : truth.width_ms_fwhm,
        'center_freq_mhz'       : truth.center_freq_mhz,
        'bandwidth_mhz_fwhm'    : truth.bandwidth_mhz_fwhm,
        'scattering_ms_at_1ghz' : truth.scattering_ms_at_1ghz,
        'components'            : truth.components,
        'scint_ripples'         : truth.scint_ripples,
        'scint_phase'           : truth.scint_phase,
        'scint_depth'           : truth.scint_depth,
    }


# 抽样全部注入真值并按模板 L2 范数计算单通道峰值幅度
def build_truth_rows(args, files, meta):

    rng                       = np.random.default_rng(args.seed)
    freqs                     = frequency_axis(meta)
    freq_min, freq_max        = float(np.nanmin(freqs)), float(np.nanmax(freqs))
    params                    = sample_parameter_rows(args, rng, freq_max)
    total_samples             = len(files) * meta['samples_per_file']
    inject_start, inject_stop = injection_sample_window(args, files, meta)
    toas                      = choose_toas(
        params, total_samples, freqs, meta['time_reso_seconds'], rng,
        allowed_start_sample=inject_start, allowed_stop_sample=inject_stop,
    )

    truths = []
    for index, (row, toa) in enumerate(zip(params, toas), start=1):
        file_index                    = int(toa // meta['samples_per_file'])
        file_toa                      = int(toa - file_index * meta['samples_per_file'])
        source_file                   = files[file_index]
        bandwidth                     = row['bandwidth_mhz_fwhm']
        center_freq                   = float(rng.uniform(freq_min, freq_max))
        sigma_freq                    = bandwidth / FWHM_PER_SIGMA
        sigma_time                    = row['width_ms_fwhm'] / FWHM_PER_SIGMA
        envelope                      = spectral_envelope(freqs, center_freq, bandwidth, row['scint_ripples'], row['scint_phase'], row['scint_depth'])
        effective_channels            = max(1.0, float(np.sum(envelope > 0.5)))
        burst_spec                    = {**row, 'center_freq_mhz': center_freq, 'toa_sample': float(toa)}
        template_norm                 = burst_l2_norm(burst_spec, freqs, meta['time_reso_seconds'])
        per_channel_snr               = row['fluence_snr'] / template_norm
        frequency_integrated_peak_snr = per_channel_snr * math.sqrt(float(np.sum(np.square(envelope))))
        truths.append(InjectionTruth(
            injection_id                       = f'{args.run_label}_inj{index:05d}',
            run_label                          = args.run_label,
            source_file                        = str(source_file),
            output_file_stem                   = source_file.stem,
            output_file_index                  = file_index,
            output_file_number                 = file_number(source_file.stem),
            highest_freq_toa_global_raw_sample = int(toa),
            highest_freq_toa_file_raw_sample   = file_toa,
            highest_freq_toa_seconds           = float(toa * meta['time_reso_seconds']),
            dm_pc_cm3                          = row['dm_pc_cm3'],
            fluence_snr                        = row['fluence_snr'],
            width_ms_fwhm                      = row['width_ms_fwhm'],
            sigma_time_ms                      = sigma_time,
            bandwidth_mhz_fwhm                 = bandwidth,
            sigma_freq_mhz                     = sigma_freq,
            center_freq_mhz                    = center_freq,
            scattering_ms_at_1ghz              = row['scattering_ms_at_1ghz'],
            scattering_ms_at_highest_freq      = row['scattering_ms_at_highest_freq'],
            freq_low_mhz                       = max(freq_min, center_freq - bandwidth / 2.0),
            freq_high_mhz                      = min(freq_max, center_freq + bandwidth / 2.0),
            effective_channels_fwhm            = effective_channels,
            template_l2_norm                   = template_norm,
            frequency_integrated_peak_snr      = frequency_integrated_peak_snr,
            per_channel_peak_snr               = per_channel_snr,
            components                         = row['components'],
            scint_ripples                      = row['scint_ripples'],
            scint_phase                        = row['scint_phase'],
            scint_depth                        = row['scint_depth'],
            nchan                              = meta['nchan'],
            nsblk                              = meta['nsblk'],
            rows_per_file                      = meta['naxis2'],
            naxis2                             = meta['naxis2'],
            time_reso_seconds                  = meta['time_reso_seconds'],
        ))

    return truths


# 将 FITS DATA 列视图整理为 (rows, nsblk, npol, nchan, 1)
def data_5d_view(data_field, meta):

    view = np.asarray(data_field).reshape(meta['naxis2'], meta['nsblk'], meta['npol'], meta['nchan'], -1)
    if view.shape[-1] != 1: raise ValueError(f'DATA 末维异常：{view.shape}')

    return view


# 从单文件等间距抽样前两路偏振均值用于稳健通道噪声估计
def sampled_stokes_i_from_data(data_field, meta, max_samples):

    view         = data_5d_view(data_field, meta).reshape(meta['samples_per_file'], meta['npol'], meta['nchan'])
    sample_count = min(meta['samples_per_file'], max_samples)
    if sample_count <= 0: raise ValueError(f'max_samples 必须为正整数，当前 {max_samples}')
    indices = np.linspace(0, meta['samples_per_file'] - 1, sample_count, dtype=np.int64)

    return 0.5 * (view[indices, 0, :].astype(np.float32) + view[indices, 1, :].astype(np.float32))


# 子进程任务：估计单个 FITS 的逐通道噪声标准差
def estimate_std_job(job):

    path = Path(job['path'])
    with fits.open(path, memmap=True) as source:
        stokes_i = sampled_stokes_i_from_data(source[1].data['DATA'], job['meta'], int(job['max_samples_per_file']))
        std      = robust_channel_std(stokes_i, int(job['max_samples_per_file']))

    return {'index': int(job['index']), 'name': path.name, 'std': std}


# 在选定背景文件上并行估计逐通道噪声并跨文件取中位数
def estimate_global_channel_std(files, meta, max_samples_per_file, workers):

    jobs = [{'index': idx, 'path': str(path), 'meta': meta, 'max_samples_per_file': max_samples_per_file} for idx, path in enumerate(files, start=1)]
    if workers <= 1:
        std_rows = []
        for job in jobs:
            result = estimate_std_job(job)
            std_rows.append(result['std'])
            print(f"[std] {result['index']:03d}/{len(files):03d} {result['name']}", flush=True)
    else:
        ordered = [None] * len(jobs)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            for future in concurrent.futures.as_completed([executor.submit(estimate_std_job, job) for job in jobs]):
                result                       = future.result()
                ordered[result['index'] - 1] = result['std']
                print(f"[std] {result['index']:03d}/{len(files):03d} {result['name']}", flush=True)
        std_rows = [row for row in ordered if row is not None]

    return np.nanmedian(np.vstack(std_rows), axis=0).astype(np.float32)


# 计算落入当前文件 [file_global_start, file_global_start + n_time) 内的重叠注入窗口 [(truth, local_start, local_stop), ...]
def overlapping_truth_windows(truths, file_global_start, n_time, freqs_mhz):

    file_global_stop = file_global_start + n_time
    windows          = []
    for truth in truths:
        burst                      = truth_to_burst(truth)
        left_sup, right_sup, delay = burst_support_samples(burst, freqs_mhz, truth.time_reso_seconds)
        global_lo                  = truth.highest_freq_toa_global_raw_sample - left_sup
        global_hi                  = truth.highest_freq_toa_global_raw_sample + delay + right_sup + 1
        if global_lo >= file_global_stop or global_hi <= file_global_start: continue
        local_start = max(0, int(global_lo - file_global_start))
        local_stop  = min(n_time, int(global_hi - file_global_start))
        if local_stop > local_start: windows.append((truth, local_start, local_stop))

    return windows


# packed2 路径：将重叠注入叠加到整文件 DATA 数组，返回 (重叠注入数, 合并后的被改动时间窗口)
def add_injections_to_data(data_field, file_global_start, truths, freqs_mhz, chan_std, meta, seed):

    view          = data_5d_view(data_field, meta)
    n_time, nchan = meta['samples_per_file'], meta['nchan']
    windows       = overlapping_truth_windows(truths, file_global_start, n_time, freqs_mhz)
    if not windows: return 0, []

    accumulated = np.zeros((n_time, nchan), dtype=np.float32)
    has_signal  = False
    for truth, local_start, local_stop in windows:
        scale       = truth.per_channel_peak_snr * chan_std
        has_signal |= accumulate_burst_signal(
            accumulated[local_start:local_stop], file_global_start + local_start,
            truth_to_burst(truth), freqs_mhz, truth.time_reso_seconds, scale,
        )

    merged_windows = []
    if has_signal:
        merged_windows = merge_intervals([(local_start, local_stop) for _, local_start, local_stop in windows])
        data_tpf       = view.reshape(n_time, meta['npol'], nchan)
        for pol in (0, 1):
            for start, stop in merged_windows:
                data_tpf[start:stop, pol, :] = quantize_add_8bit(data_tpf[start:stop, pol, :], accumulated[start:stop], file_global_start + start, pol, seed)

    return len(windows), merged_windows


# raw8-only 路径：仅读取并更新包含注入信号的 SUBINT 行块，避免整文件常驻内存
def add_injections_to_table_rows(table_data, file_global_start, truths, freqs_mhz, chan_std, meta, seed):

    n_time, nchan, nsblk, npol = meta['samples_per_file'], meta['nchan'], meta['nsblk'], meta['npol']
    truth_windows              = overlapping_truth_windows(truths, file_global_start, n_time, freqs_mhz)
    if not truth_windows: return 0

    merged_rows = merge_intervals([(max(0, ls // nsblk), min(meta['naxis2'], (le + nsblk - 1) // nsblk)) for _, ls, le in truth_windows])
    for row_start, row_stop in merged_rows:
        block            = np.array([table_data[row_idx]['DATA'] for row_idx in range(row_start, row_stop)], copy=True)
        block_time       = (row_stop - row_start) * nsblk
        block_file_start = row_start * nsblk
        block_file_stop  = block_file_start + block_time
        accumulated      = np.zeros((block_time, nchan), dtype=np.float32)
        has_signal       = False

        for truth, local_start, local_stop in truth_windows:
            intersect_start = max(local_start, block_file_start)
            intersect_stop  = min(local_stop, block_file_stop)
            if intersect_stop > intersect_start:
                rel_slice   = slice(intersect_start - block_file_start, intersect_stop - block_file_start)
                scale       = truth.per_channel_peak_snr * chan_std
                has_signal |= accumulate_burst_signal(
                    accumulated[rel_slice], file_global_start + intersect_start,
                    truth_to_burst(truth), freqs_mhz, truth.time_reso_seconds, scale,
                )

        if not has_signal: continue
        block_tpf = block.reshape(block_time, npol, nchan)
        for pol in (0, 1):
            block_tpf[:, pol, :] = quantize_add_8bit(block_tpf[:, pol, :], accumulated, file_global_start + block_file_start, pol, seed)
        for rel_idx, row_idx in enumerate(range(row_start, row_stop)):
            table_data[row_idx]['DATA'] = block[rel_idx]

    return len(truth_windows)


# 计算双偏振整数和 pol0 + pol1 (范围 0..510)，用于 2-bit 四分位量化
def stokes_sum_from_data(data_field, meta):

    view = data_5d_view(data_field, meta).reshape(meta['samples_per_file'], meta['npol'], meta['nchan'])

    return view[:, 0, :].astype(np.uint16) + view[:, 1, :].astype(np.uint16)


# 将 2-bit 量化级别按行打包为 uint8 字节流
def pack_2bit_rows(levels, rows_per_file, nsblk, nchan):

    flat          = levels.reshape(rows_per_file, nsblk * nchan)
    bits          = np.empty((rows_per_file, flat.shape[1], 2), dtype=np.uint8)
    bits[:, :, 0] = (flat >> 1) & 1
    bits[:, :, 1] = flat & 1

    return np.packbits(bits.reshape(rows_per_file, -1), axis=1)


# 复制源 SUBINT 表头中的非结构化观测卡片到目标表头
def copy_table_header_cards(source_header, target_header):

    structural      = {'XTENSION', 'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2', 'PCOUNT', 'GCOUNT', 'TFIELDS', 'CHECKSUM', 'DATASUM'}
    column_prefixes = ('TTYPE', 'TFORM', 'TUNIT', 'TDIM', 'TNULL', 'TSCAL', 'TZERO', 'TDISP', 'TBCOL')
    for card in source_header.cards:
        key = card.keyword
        if key in ('', 'COMMENT', 'HISTORY') or key in structural or any(key.startswith(prefix) for prefix in column_prefixes): continue
        if key not in target_header: target_header[key] = (card.value, card.comment)


# 复制除 DATA 外的列，同时把 DAT_OFFS / DAT_SCL 降为单偏振以匹配 packed2
def packed2_aux_column(col, data, meta):

    if col.name in ('DAT_OFFS', 'DAT_SCL') and data.ndim == 2 and data.shape[1] == meta['npol'] * meta['nchan']:
        kwargs = {'name': col.name, 'format': f"{meta['nchan']}E", 'array': data.reshape(meta['naxis2'], meta['npol'], meta['nchan'])[:, 0, :]}
        if col.unit is not None: kwargs['unit'] = col.unit
        return fits.Column(**kwargs)

    kwargs = {'name': col.name, 'format': col.format, 'array': data}
    for attr in ('unit', 'null', 'bscale', 'bzero', 'disp', 'start', 'dim'):
        value = getattr(col, attr, None)
        if value is not None: kwargs[attr] = value

    return fits.Column(**kwargs)


# 从已注入的 raw8 DATA 写出单偏振 2-bit packed PSRFITS
def write_packed2_fits(template_path, output_path, data_field, meta):

    stokes_sum  = stokes_sum_from_data(data_field, meta)
    levels      = quantize_stokes_to_2bit(stokes_sum)
    packed_flat = pack_2bit_rows(levels, meta['naxis2'], meta['nsblk'], meta['nchan'])
    packed      = packed_flat.reshape(packed_flat.shape[0], meta['nsblk'] // 4, 1, meta['nchan'], 1)

    with fits.open(template_path, memmap=True) as source:
        primary = fits.PrimaryHDU(header=source[0].header.copy())
        columns = []
        for col in source[1].columns:
            if col.name == 'DATA':
                columns.append(fits.Column(name='DATA', format=f'{packed_flat.shape[1]}B', dim=f"(1,{meta['nchan']},1,{meta['nsblk'] // 4})", array=packed))
            else:
                columns.append(packed2_aux_column(col, np.array(source[1].data[col.name], copy=True), meta))
        table = fits.BinTableHDU.from_columns(columns, name=source[1].name or 'SUBINT')
        copy_table_header_cards(source[1].header, table.header)
        table.header['NPOL']    = 1
        table.header['NBITS']   = 2
        table.header['EXTNAME'] = 'SUBINT'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fits.HDUList([primary, table]).writeto(output_path, overwrite=True)


# 为输出目录写入 run_config.json 与 truth_manifest.jsonl
def write_manifests(output_dirs, args, files, meta, truths):

    payload = {
        'run_label'               : args.run_label,
        'background_dir'          : str(args.background_dir),
        'file_first'              : args.file_first,
        'file_last'               : args.file_last,
        'inject_file_first'       : args.inject_file_first,
        'inject_file_last'        : args.inject_file_last,
        'file_count'              : len(files),
        'count'                   : args.count,
        'seed'                    : args.seed,
        'std_samples_per_file'    : args.std_samples_per_file,
        'std_file_limit'          : args.std_file_limit,
        'workers'                 : args.workers,
        'io_workers'              : args.io_workers,
        'dispersion_constant'     : DISPERSION_CONSTANT,
        'metadata'                : meta,
        'parameter_ranges'        : {
            'dm_pc_cm3'                : list(args.dm_range),
            'fluence_snr'              : list(args.snr_range),
            'width_ms_fwhm'            : list(args.width_ms_range),
            'bandwidth_mhz_fwhm'       : list(args.bandwidth_mhz_range),
            'scattering_zero_fraction' : args.scatter_zero_fraction,
            'scattering_tau_1ghz_ms'   : list(args.scatter_ms_range),
            'subpulse_prob'            : args.subpulse_prob,
            'scint_prob'               : args.scint_prob,
        },
        'parameter_distributions' : {
            'dm_pc_cm3'          : 'Latin-hypercube stratified uniform',
            'fluence_snr'        : 'Latin-hypercube log-uniform; ideal matched-filter S/N of the whitened frequency-time template',
            'width_ms_fwhm'      : 'Latin-hypercube log-uniform',
            'bandwidth_mhz_fwhm' : 'Latin-hypercube log-uniform',
            'scattering'         : f'{args.scatter_zero_fraction:g} zero; otherwise tau_1GHz log-uniform, scaled as frequency^-4',
            'center_freq_mhz'    : 'uniform over the observed band; finite bandwidth truncates out-of-band tails',
        },
    }
    for out_dir in output_dirs:
        quantization = 'packed2' if out_dir.name.endswith('_packed2') else 'raw8'
        write_json(out_dir / 'run_config.json', {**payload, 'quantization': quantization})
        write_jsonl(out_dir / 'truth_manifest.jsonl', [{**asdict(truth), 'quantization': quantization} for truth in truths])


# 创建并按需清理输出目录
def prepare_dir(out_dir, overwrite):

    if out_dir.exists() and overwrite: shutil.rmtree(out_dir)
    if out_dir.exists(): raise FileExistsError(f'目录已存在：{out_dir}；传入 --overwrite 覆盖')
    out_dir.mkdir(parents=True, exist_ok=True)

    return out_dir


# 复制已有 raw8 manifest 到 packed2 目录并更新量化标签
def copy_existing_manifests(raw8_dir, packed2_dir):

    config_path, truth_path = raw8_dir / 'run_config.json', raw8_dir / 'truth_manifest.jsonl'
    if not config_path.exists() or not truth_path.exists(): raise FileNotFoundError(f'缺少 raw8 manifest：{raw8_dir}')

    config                          = json.loads(config_path.read_text(encoding='utf-8'))
    config['quantization']          = 'packed2'
    config['derived_from_raw8_dir'] = raw8_dir.name
    write_json(packed2_dir / 'run_config.json', config)

    rows = [{**json.loads(line), 'quantization': 'packed2'} for line in truth_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    write_jsonl(packed2_dir / 'truth_manifest.jsonl', rows)


# 单个 FITS 的注入与可选 packed2 写出（受 IO_SEMAPHORE 限流）
def process_file_job(job):

    if IO_SEMAPHORE is not None: IO_SEMAPHORE.acquire()
    try:
        idx               = int(job['index'])
        total             = int(job['total'])
        source_path       = Path(job['source_path'])
        raw_dir           = Path(job['raw_dir'])
        packed_dir        = Path(job['packed_dir']) if job['packed_dir'] else None
        meta              = job['meta']
        truths            = job['truths']
        chan_std          = job['chan_std']
        seed              = int(job['seed'])
        freqs             = frequency_axis(meta)
        file_global_start = idx * meta['samples_per_file']
        raw_path          = raw_dir / source_path.name
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        if raw_path.exists(): raw_path.unlink()
        shutil.copyfile(source_path, raw_path)

        with fits.open(raw_path, mode='update', memmap=True) as raw_hdul:
            if packed_dir is None:
                n_overlap = add_injections_to_table_rows(raw_hdul[1].data, file_global_start, truths, freqs, chan_std, meta, seed)
            else:
                data_field                 = np.array(raw_hdul[1].data['DATA'], copy=True)
                n_overlap, touched_windows = add_injections_to_data(data_field, file_global_start, truths, freqs, chan_std, meta, seed)
                if touched_windows:
                    touched_rows = set()
                    for start, stop in touched_windows:
                        touched_rows.update(range(max(0, start // meta['nsblk']), min(meta['naxis2'], (stop + meta['nsblk'] - 1) // meta['nsblk'])))
                    for row_idx in sorted(touched_rows): raw_hdul[1].data[row_idx]['DATA'] = data_field[row_idx]
            raw_hdul[1].header['NBITS'] = 8
            raw_hdul.flush()
            if packed_dir is not None: write_packed2_fits(raw_path, packed_dir / source_path.name, data_field, meta)

        return {'index': idx + 1, 'total': total, 'name': source_path.name, 'overlapping_injections': n_overlap}
    finally:
        if IO_SEMAPHORE is not None: IO_SEMAPHORE.release()


# 单个 raw8 FITS 转 packed2 任务（受 IO_SEMAPHORE 限流）
def process_packed2_conversion_job(job):

    if IO_SEMAPHORE is not None: IO_SEMAPHORE.acquire()
    try:
        raw8_path = Path(job['raw8_path'])
        meta      = read_metadata(raw8_path)
        with fits.open(raw8_path, memmap=True) as source:
            write_packed2_fits(raw8_path, Path(job['packed_dir']) / raw8_path.name, source[1].data['DATA'], meta)
        return {'index': int(job['index']) + 1, 'total': int(job['total']), 'name': raw8_path.name}
    finally:
        if IO_SEMAPHORE is not None: IO_SEMAPHORE.release()


# 统一多进程/I/O 限流任务调度器
def run_file_jobs(jobs, worker_fn, workers, io_workers, log_fn):

    if workers <= 1:
        for job in jobs: print(log_fn(worker_fn(job)), flush=True)
        return

    io_limit = min(io_workers, workers)
    if io_limit >= workers:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            for future in concurrent.futures.as_completed([executor.submit(worker_fn, job) for job in jobs]):
                print(log_fn(future.result()), flush=True)
        return

    with multiprocessing.Manager() as manager:
        semaphore = manager.BoundedSemaphore(io_limit)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=init_process_worker, initargs=(semaphore,)) as executor:
            for future in concurrent.futures.as_completed([executor.submit(worker_fn, job) for job in jobs]):
                print(log_fn(future.result()), flush=True)


# 主生成流程
def run_generate(args):

    # 1. 参数校验
    if args.inject_file_first is None: args.inject_file_first = args.file_first
    if args.inject_file_last is None: args.inject_file_last = args.file_last
    errors = []
    if args.file_first > args.file_last: errors.append('--file-first 不能大于 --file-last')
    if args.inject_file_first > args.inject_file_last: errors.append('--inject-file-first 不能大于 --inject-file-last')
    if not (args.file_first <= args.inject_file_first <= args.inject_file_last <= args.file_last):
        errors.append(f'注入窗口 {args.inject_file_first}-{args.inject_file_last} 须落在搜索窗口 {args.file_first}-{args.file_last} 内')
    if args.workers < 1 or args.io_workers < 1: errors.append('--workers 与 --io-workers 必须 >= 1')
    if args.packed2_only and args.no_packed2: errors.append('--packed2-only 与 --no-packed2 互斥')
    for label, pair in (
        ('dm-range', args.dm_range), ('snr-range', args.snr_range), ('width-ms-range', args.width_ms_range),
        ('bandwidth-mhz-range', args.bandwidth_mhz_range), ('scatter-ms-range', args.scatter_ms_range),
    ):
        if not np.isfinite(pair).all() or not 0.0 < pair[0] < pair[1]: errors.append(f'--{label} 须为有限正数且下限小于上限，当前 {pair}')
    if not 0.0 <= args.scatter_zero_fraction < 1.0: errors.append(f'--scatter-zero-fraction 须在 [0, 1) 内，当前 {args.scatter_zero_fraction}')
    if not (0.0 <= args.subpulse_prob <= 1.0 and 0.0 <= args.scint_prob <= 1.0): errors.append('--subpulse-prob 与 --scint-prob 须在 [0, 1] 内')
    if errors: raise SystemExit('；'.join(errors))

    # 2. 仅由已有 raw8 转换 packed2
    if args.packed2_only:
        raw8_dir   = args.raw8_dir or (args.output_root / f'{args.run_label}_raw8')
        raw8_files = list_background_fits(raw8_dir, args.file_first, args.file_last)
        meta       = read_metadata(raw8_files[0])
        validate_consistent_headers(raw8_files, meta)
        if meta['nbits'] != 8 or meta['npol'] < 2: raise SystemExit(f'--packed2-only 需要双偏振 8-bit raw8，当前 {meta}')
        if args.dry_run:
            print(f"[dry-run] packed2-only files={len(raw8_files)} input={raw8_dir} output={args.output_root / f'{args.run_label}_packed2'}", flush=True)
            return
        packed_dir = prepare_dir(args.output_root / f'{args.run_label}_packed2', args.overwrite)
        copy_existing_manifests(raw8_dir, packed_dir)
        jobs = [{'index': idx, 'total': len(raw8_files), 'raw8_path': str(p), 'packed_dir': str(packed_dir)} for idx, p in enumerate(raw8_files)]
        run_file_jobs(jobs, process_packed2_conversion_job, args.workers, args.io_workers, lambda r: f"[packed2] {r['index']:03d}/{r['total']:03d} {r['name']}")
        print(f'[done] packed2={packed_dir}', flush=True)
        return

    # 3. 完整注入流程：校验背景 -> 抽样真值 -> 估计噪声 -> 并行注入写盘
    files = list_background_fits(args.background_dir, args.file_first, args.file_last)
    meta  = read_metadata(files[0])
    validate_consistent_headers(files, meta)
    truths  = build_truth_rows(args, files, meta)
    total_s = len(files) * meta['duration_per_file_s']
    print(
        f"[data] files={len(files)} duration={total_s:.6f}s ({total_s / 60.0:.6f} min) "
        f"samples_per_file={meta['samples_per_file']} workers={args.workers} io_workers={args.io_workers} "
        f"inject_files={args.inject_file_first}-{args.inject_file_last}",
        flush=True,
    )
    print(f'[truth] sampled_injections={len(truths)} seed={args.seed}', flush=True)
    if args.dry_run:
        print(json.dumps({'preview': [asdict(truth) for truth in truths[:5]]}, indent=2, sort_keys=True), flush=True)
        return

    raw_dir     = prepare_dir(args.output_root / f'{args.run_label}_raw8', args.overwrite)
    packed_dir  = None if args.no_packed2 else prepare_dir(args.output_root / f'{args.run_label}_packed2', args.overwrite)
    output_dirs = [raw_dir] + ([packed_dir] if packed_dir is not None else [])
    write_manifests(output_dirs, args, files, meta, truths)

    std_files   = files if args.std_file_limit <= 0 else files[:min(args.std_file_limit, len(files))]
    std_workers = min(args.workers, len(std_files))
    print(f'[std] using_files={len(std_files)}/{len(files)} std_workers={std_workers} samples_per_file={args.std_samples_per_file}', flush=True)
    chan_std = estimate_global_channel_std(std_files, meta, args.std_samples_per_file, std_workers)

    jobs = [{
        'index': idx, 'total': len(files),
        'source_path': str(p), 'raw_dir': str(raw_dir), 'packed_dir': str(packed_dir) if packed_dir is not None else '',
        'meta': meta, 'truths': truths,
        'chan_std': chan_std, 'seed': args.seed,
    } for idx, p in enumerate(files)]
    run_file_jobs(
        jobs, process_file_job, args.workers, args.io_workers,
        lambda r: f"[write] {r['index']:03d}/{r['total']:03d} {r['name']} overlapping_injections={r['overlapping_injections']}",
    )
    print(f'[done] raw8={raw_dir}', flush=True)
    if packed_dir is not None: print(f'[done] packed2={packed_dir}', flush=True)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='向全长 FAST FITS 注入模拟暂现源并生成 raw8 / packed2 数据集')
    parser.add_argument('--background-dir', type=Path, default=DEFAULT_BACKGROUND_DIR)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--run-label', default=DEFAULT_RUN_LABEL)
    parser.add_argument('--file-first', type=int, default=DEFAULT_FILE_FIRST)
    parser.add_argument('--file-last', type=int, default=DEFAULT_FILE_LAST)
    parser.add_argument('--inject-file-first', type=int, default=None, help='允许放置高频到达时间的起始文件编号，默认等于 --file-first')
    parser.add_argument('--inject-file-last', type=int, default=None, help='允许放置高频到达时间的结束文件编号，默认等于 --file-last')
    parser.add_argument('--count', type=int, default=DEFAULT_COUNT)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--dm-range', type=float, nargs=2, default=list(DM_RANGE_PC_CM3))
    parser.add_argument('--snr-range', type=float, nargs=2, default=list(FLUENCE_SNR_RANGE))
    parser.add_argument('--width-ms-range', type=float, nargs=2, default=list(WIDTH_FWHM_MS_RANGE))
    parser.add_argument('--bandwidth-mhz-range', type=float, nargs=2, default=list(BANDWIDTH_FWHM_MHZ_RANGE))
    parser.add_argument('--scatter-ms-range', type=float, nargs=2, default=list(SCATTERING_TAU_1GHZ_MS_RANGE))
    parser.add_argument('--scatter-zero-fraction', type=float, default=SCATTERING_ZERO_FRACTION)
    parser.add_argument('--subpulse-prob', type=float, default=0.0, help='生成多子脉冲复杂爆发结构的概率')
    parser.add_argument('--scint-prob', type=float, default=0.0, help='生成频谱闪烁条纹调制的概率')
    parser.add_argument('--std-samples-per-file', type=int, default=16384)
    parser.add_argument('--std-file-limit', type=int, default=8, help='估计通道噪声使用的文件数；0 表示全部')
    parser.add_argument('--workers', type=int, default=1, help='并行处理的 FITS 文件数')
    parser.add_argument('--io-workers', type=int, default=8, help='同时读写 FITS 的最大进程数')
    parser.add_argument('--no-packed2', action='store_true', help='仅生成 raw8')
    parser.add_argument('--packed2-only', action='store_true', help='将已有 raw8 直接转换为 packed2')
    parser.add_argument('--raw8-dir', type=Path, default=None, help='--packed2-only 模式的输入目录')
    parser.add_argument('--dry-run', action='store_true', help='校验输入并抽样预览前 5 条真值，不写 FITS')
    parser.add_argument('--overwrite', action='store_true')
    run_generate(parser.parse_args())

# fmt: on
