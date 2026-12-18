# fmt: off

# PRESTO 盲搜单脉冲基线：按文件上下文窗口依次运行 rfifind -> prepsubband -> single_pulse_search.py -> 事件聚类、匹配与绘图。
#   1. 每个待搜 FITS 附带左右相邻上下文文件以覆盖高 DM 延迟，消色散后默认裁回中心文件时间区间并过滤零方差 .dat。
#   2. 在单任务内按事件直径容差流式聚类 .singlepulse 候选为事件并写出 events/*.jsonl，随后跨批次汇总并执行全局一对一匹配。
#   3. 单遍 Counter 统计全参数分箱表，绘制 raw8 / packed2 的热图与 fluence S/N 曲线并写出 run_summary.json。
# 输出：output_root 下的 events/、status/、aggregate/、analysis/、publication_figures/ 与 run_summary.json。
# 运行：python run_search.py --sim-root ../simdata --truth-root ../truth_archive --output-root results/presto_blind --mode blind

import os, sys, json, math, time, shutil, argparse, subprocess
import datetime as dt
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BENCHMARK_DIR = Path(__file__).resolve().parent.parent
if str(BENCHMARK_DIR) not in sys.path: sys.path.insert(0, str(BENCHMARK_DIR))

from matching import maximum_cardinality_min_cost_matching
from search_utils import (
    FLUENCE_SNR_BINS, QUANTIZATIONS,
    bin_index, candidate_key, event_ddm, event_dt_ms,
    event_matches_truth, nearest_truth_with_distance, param_specs_for_truth,
    plot_parameter_cells, plot_snr_rows, truth_key, write_csv,
)

DEFAULT_RUN_LABEL    = 'injection'
DEFAULT_BASE_ROOT    = Path(os.environ.get('INJECTION_BENCHMARK_ROOT') or BENCHMARK_DIR)
DEFAULT_SIM_ROOT     = DEFAULT_BASE_ROOT / 'simdata'
DEFAULT_TRUTH_ROOT   = DEFAULT_BASE_ROOT / 'truth_archive'
DEFAULT_OUTPUT_BASE  = Path(os.environ.get('PRESTO_OUTPUT_ROOT') or (BENCHMARK_DIR / 'presto_runtime'))
DEFAULT_SCRATCH_ROOT = Path(os.environ.get('PRESTO_SCRATCH_ROOT', str(DEFAULT_OUTPUT_BASE / 'scratch')))


# 单个中心 FITS 的 PRESTO 搜索任务描述
@dataclass(frozen=True)
class Job:

    quantization         : str
    batch                : int
    file_stem            : str
    fits_path            : str
    context_fits_paths   : tuple
    center_context_index : int
    center_start_sample  : int
    center_num_samples   : int
    truth_rows           : tuple
    gpu_id               : int


# 读取 JSONL 文件为字典列表
def read_jsonl(path):

    with path.open('r', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


# 写出 JSONL 文件
def write_jsonl(path, rows):

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')


# 单目录读取本地真值，多批次按运行名、批次和量化方式精确定位归档
def load_truth(args):

    if args.data_path:
        path = args.data_path / 'truth_manifest.jsonl'
        rows = read_jsonl(path)
        if not rows: raise ValueError(f'真值清单为空 {path}')
        args.batches       = [0]
        args.quantizations = [rows[0]['quantization']]
        args.numout        = int(rows[0]['rows_per_file']) * int(rows[0]['nsblk'])

        return [dict(row, batch=0, truth_manifest=str(path)) for row in rows]

    rows = []
    for batch in args.batches:
        for quant in args.quantizations:
            path = args.truth_root / f'{args.run_label}_b{batch:02d}_{quant}' / 'truth_manifest.jsonl'
            rows.extend(dict(row, batch=batch, quantization=quant, truth_manifest=str(path)) for row in read_jsonl(path))

    return rows


# 为所有选定 FITS 构建带上下文窗口与轮询 GPU 编号的任务列表
def build_jobs(args, truth):

    groups = {}
    for row in truth: groups.setdefault((str(row['quantization']), int(row['batch']), str(row['output_file_stem'])), []).append(row)

    job_items = []
    for batch in args.batches:
        for quant in args.quantizations:
            sim_dir    = args.data_path or args.sim_root / f'{args.run_label}_b{batch:02d}_{quant}'
            fits_files = sorted(sim_dir.glob('*.fits'))
            if not fits_files: raise FileNotFoundError(f'目录中缺少 FITS {sim_dir}')
            missing = {stem for q, b, stem in groups if q == quant and b == batch} - {p.stem for p in fits_files}
            if missing: raise FileNotFoundError(f'{sim_dir} 缺少真值对应文件 {sorted(missing)}')
            fits_by_stem = {path.stem: (index, path) for index, path in enumerate(fits_files)}
            stems        = [path.stem for path in fits_files] if args.search_all_files else sorted(stem for q, b, stem in groups if q == quant and b == batch)
            for stem in stems:
                file_index, fits_path = fits_by_stem[stem]
                context_start         = max(0, file_index - args.context_left_files)
                context_end           = min(len(fits_files), file_index + args.context_right_files + 1)
                context_paths         = tuple(fits_files[context_start:context_end])
                if context_paths: job_items.append((quant, batch, fits_path, groups.get((quant, batch, stem), []), context_paths, file_index - context_start))

    jobs = [
        Job(
            quantization         = quant,
            batch                = batch,
            file_stem            = fits_path.stem,
            fits_path            = str(fits_path),
            context_fits_paths   = tuple(str(path) for path in context_paths),
            center_context_index = center_context_index,
            center_start_sample  = center_context_index * args.numout,
            center_num_samples   = args.numout,
            truth_rows           = tuple(rows),
            gpu_id               = args.gpu_ids[index % len(args.gpu_ids)],
        )
        for index, (quant, batch, fits_path, rows, context_paths, center_context_index) in enumerate(job_items)
    ]

    return jobs[:args.limit_jobs] if args.limit_jobs is not None else jobs


# 生成 prepsubband 的 (lodm, numdms) 分块区间（盲搜覆盖全范围，known-window 仅作调试）
def dm_intervals(rows, args):

    if args.mode == 'blind':
        intervals, lodm, epsilon = [], args.dm_min, args.dm_step * 1e-6
        while lodm <= args.dm_max + epsilon:
            remaining = int(math.floor((args.dm_max - lodm) / args.dm_step + epsilon)) + 1
            numdms    = max(1, min(args.dm_block_size, remaining))
            intervals.append((lodm, numdms))
            lodm += numdms * args.dm_step
        return intervals

    raw    = sorted(
        (
            max(args.dm_min, math.floor((float(row['dm_pc_cm3']) - args.dm_window) / args.dm_step) * args.dm_step),
            min(args.dm_max, math.ceil((float(row['dm_pc_cm3']) + args.dm_window) / args.dm_step) * args.dm_step),
        )
        for row in rows
    )
    merged = []
    for lo, hi in raw:
        if not merged or lo > merged[-1][1] + args.dm_step:
            merged.append((lo, hi))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))

    return [(lo, max(1, int(round((hi - lo) / args.dm_step)) + 1)) for lo, hi in merged]


# 运行外部 PRESTO 命令并将输出追加到任务日志
def run_command(cmd, cwd, log_path, shell=False, env=None):

    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open('a', encoding='utf-8', errors='replace') as log:
        log.write(f"\n$ {cmd if isinstance(cmd, str) else ' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=str(cwd), shell=shell, stdout=log, stderr=subprocess.STDOUT, env=env, text=True)
        log.write(f'[exit={proc.returncode} elapsed={time.time() - started:.3f}s]\n')

    return int(proc.returncode)


# 清理任务临时目录中的 .dat/.inf/.singlepulse/.ps 产物
def remove_prepsubband_outputs(work_dir):

    for suffix in ('.dat', '.inf', '.singlepulse', '.ps'):
        for path in work_dir.glob(f'*{suffix}'):
            try:
                path.unlink()
            except FileNotFoundError:
                pass


# 重写裁切后的 .inf 文件样本数与起始 MJD
def rewrite_cropped_inf(path, sample_offset, num_samples, dt_seconds):

    lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    out   = []
    for line in lines:
        if line.startswith(' Number of bins in the time series'):
            out.append(f' Number of bins in the time series      =  {num_samples:<12d}')
        elif line.startswith(' Epoch of observation (MJD)'):
            try:
                mjd = float(line.split('=', 1)[1].strip()) + sample_offset * dt_seconds / 86400.0
                out.append(f' Epoch of observation (MJD)             =  {mjd:.17f}')
            except (IndexError, ValueError):
                out.append(line)
        elif line.startswith(' Any breaks in the data?'):
            out.append(' Any breaks in the data? (1 yes, 0 no)  =  0')
        elif not line.startswith(' On/Off bin pair #'):
            out.append(line)
    path.write_text('\n'.join(out) + '\n', encoding='utf-8')


# 将上下文长度的 .dat/.inf 裁回中心 FITS 区间
def crop_prepsubband_outputs(work_dir, job, dt_seconds, log_path):

    sample_offset    = int(job.center_start_sample)
    sample_end       = sample_offset + int(job.center_num_samples)
    cropped, skipped = 0, 0
    for dat_path in sorted(work_dir.glob('*.dat')):
        data = np.fromfile(dat_path, dtype=np.float32)
        if data.size < sample_end:
            skipped += 1
            continue
        data[sample_offset:sample_end].copy().tofile(dat_path)
        inf_path = dat_path.with_suffix('.inf')
        if inf_path.exists(): rewrite_cropped_inf(inf_path, sample_offset, int(job.center_num_samples), dt_seconds)
        cropped += 1

    with log_path.open('a', encoding='utf-8', errors='replace') as log:
        log.write(f'[center-crop] cropped={cropped} skipped={skipped} sample_offset={sample_offset} num_samples={job.center_num_samples}\n')


# 筛除全填充或非有限 .dat 文件并写出有效清单 valid_dat_files.txt
def write_valid_dat_list(work_dir, args, log_path):

    valid_path, invalid_path   = work_dir / 'valid_dat_files.txt', work_dir / 'invalid_dat_files.txt'
    valid_count, invalid_count = 0, 0
    with valid_path.open('w', encoding='utf-8') as valid, invalid_path.open('w', encoding='utf-8') as invalid:
        for path in sorted(work_dir.glob('*.dat')):
            try:
                data   = np.fromfile(path, dtype=np.float32)
                std    = float(np.nanstd(data)) if data.size else 0.0
                finite = bool(np.isfinite(data).all()) if data.size else False
            except Exception as exc:
                invalid.write(f'{path.name}\tread_error\t{exc}\n')
                invalid_count += 1
                continue
            if finite and std > args.min_dat_std:
                valid.write(f'{path.name}\n')
                valid_count += 1
            else:
                invalid.write(f'{path.name}\tstd={std:.8g}\tfinite={finite}\n')
                invalid_count += 1

    with log_path.open('a', encoding='utf-8', errors='replace') as log:
        log.write(f'[dat-filter] valid={valid_count} invalid={invalid_count} min_std={args.min_dat_std}\n')

    return valid_path


# 解析单个 .singlepulse 文件，仅保留落入中心 FITS 时间区间的候选
def parse_singlepulse_file(path, job, dt_seconds, sample_offset):

    rows      = []
    center_lo = int(sample_offset)
    center_hi = center_lo + int(job.center_num_samples)
    with path.open('r', encoding='utf-8', errors='replace') as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith('#'): continue
            parts = stripped.split()
            if len(parts) < 5: continue
            try:
                dm, sigma, time_s, sample, downfact = float(parts[0]), float(parts[1]), float(parts[2]), int(float(parts[3])), int(float(parts[4]))
            except ValueError:
                continue
            if sample < center_lo or sample >= center_hi: continue
            file_sample = sample - center_lo
            rows.append({
                'quantization'        : job.quantization,
                'batch'               : job.batch,
                'file_stem'           : job.file_stem,
                'source_file'         : job.fits_path,
                'dm_pc_cm3'           : dm,
                'sigma'               : sigma,
                'time_s'              : file_sample * dt_seconds,
                'sample'              : file_sample,
                'downfact'            : downfact,
                'time_ms'             : file_sample * dt_seconds * 1000.0,
                'context_sample'      : sample,
                'context_time_s'      : time_s,
                'center_start_sample' : center_lo,
                'context_fits_count'  : len(job.context_fits_paths),
                'dt_seconds'          : dt_seconds,
                'singlepulse_file'    : str(path),
            })

    return rows


# 用首条候选初始化事件字典
def event_from_candidate(row, event_id):

    dm, time_ms = float(row['dm_pc_cm3']), float(row['time_ms'])

    return {
        'event_id'            : event_id,
        'quantization'        : str(row['quantization']),
        'batch'               : int(row['batch']),
        'file_stem'           : str(row['file_stem']),
        'dm_pc_cm3'           : dm,
        'sigma'               : float(row['sigma']),
        'time_s'              : float(row['time_s']),
        'time_ms'             : time_ms,
        'sample'              : int(row['sample']),
        'downfact'            : int(row['downfact']),
        'dt_seconds'          : float(row.get('dt_seconds', 4.9152e-05)),
        'context_sample'      : int(row.get('context_sample', row['sample'])),
        'center_start_sample' : int(row.get('center_start_sample', 0)),
        'context_fits_count'  : int(row.get('context_fits_count', 1)),
        'event_size'          : 1,
        'dm_min_pc_cm3'       : dm,
        'dm_max_pc_cm3'       : dm,
        'time_min_ms'         : time_ms,
        'time_max_ms'         : time_ms,
        'source_file'         : row.get('source_file', ''),
    }


# 合并新候选到事件并更新直径边界及峰值代表属性
def update_event_if_stronger(event, row):

    event['event_size']   += 1
    dm, time_ms            = float(row['dm_pc_cm3']), float(row['time_ms'])
    event['dm_min_pc_cm3'] = min(float(event['dm_min_pc_cm3']), dm)
    event['dm_max_pc_cm3'] = max(float(event['dm_max_pc_cm3']), dm)
    event['time_min_ms']   = min(float(event['time_min_ms']), time_ms)
    event['time_max_ms']   = max(float(event['time_max_ms']), time_ms)
    if float(row['sigma']) <= float(event['sigma']): return
    event.update({
        'dm_pc_cm3'           : dm,
        'sigma'               : float(row['sigma']),
        'time_s'              : float(row['time_s']),
        'time_ms'             : time_ms,
        'sample'              : int(row['sample']),
        'downfact'            : int(row['downfact']),
        'dt_seconds'          : float(row.get('dt_seconds', 4.9152e-05)),
        'context_sample'      : int(row.get('context_sample', row['sample'])),
        'center_start_sample' : int(row.get('center_start_sample', 0)),
        'context_fits_count'  : int(row.get('context_fits_count', 1)),
        'source_file'         : row.get('source_file', ''),
    })


# 用二维网格桶加速流式事件直径聚类，返回更新后的 next_event_id
def add_candidate_to_event_index(row, key, events, buckets, next_event_id, args):

    dm_tol      = max(float(args.event_dedup_dm_tolerance), 1e-9)
    time_tol    = max(float(args.event_dedup_time_tolerance_ms), 1e-9)
    dm, time_ms = float(row['dm_pc_cm3']), float(row['time_ms'])
    dm_bucket   = math.floor(dm / dm_tol)
    time_bucket = math.floor(time_ms / time_tol)
    for ii in range(dm_bucket - 1, dm_bucket + 2):
        for jj in range(time_bucket - 1, time_bucket + 2):
            for event in buckets.get((ii, jj), []):
                dm_span   = max(dm, float(event['dm_max_pc_cm3'])) - min(dm, float(event['dm_min_pc_cm3']))
                time_span = max(time_ms, float(event['time_max_ms'])) - min(time_ms, float(event['time_min_ms']))
                if dm_span <= dm_tol and time_span <= time_tol:
                    update_event_if_stronger(event, row)
                    return next_event_id

    next_event_id += 1
    event          = event_from_candidate(row, f'{key[0]}_b{key[1]:02d}_{key[2]}_evt{next_event_id:05d}')
    events.append(event)
    buckets.setdefault((dm_bucket, time_bucket), []).append(event)

    return next_event_id


# 批量对候选列表按文件分组聚类（仅在 events/ 不存在但 candidates/ 存在时回退使用）
def cluster_events(candidates, args):

    groups = {}
    for row in candidates:
        key                            = candidate_key(row)
        events, buckets, next_event_id = groups.setdefault(key, ([], {}, 0))
        groups[key]                    = (events, buckets, add_candidate_to_event_index(row, key, events, buckets, next_event_id, args))

    return [event for key in sorted(groups) for event in groups[key][0]]


# 子进程执行单个中心 FITS 的 rfifind -> prepsubband -> single_pulse_search.py -> 事件聚类
def run_job(job, args_dict):

    args           = argparse.Namespace(**args_dict)
    candidate_path = args.output_root / 'candidates' / job.quantization / f'b{job.batch:02d}' / f'{job.file_stem}.jsonl'
    event_path     = args.output_root / 'events' / job.quantization / f'b{job.batch:02d}' / f'{job.file_stem}.jsonl'
    status_path    = args.output_root / 'status' / job.quantization / f'b{job.batch:02d}' / f'{job.file_stem}.json'
    if event_path.exists() and status_path.exists() and not args.overwrite:
        return {
            'status': 'skipped', 'quantization': job.quantization, 'batch': job.batch, 'file_stem': job.file_stem,
            'candidate_path': str(candidate_path), 'event_path': str(event_path),
        }

    file_token  = job.file_stem.rsplit('_', 1)[-1]
    quant_token = {'raw8': 'r8', 'packed2': 'p2'}.get(job.quantization, job.quantization[:4])
    work_dir    = args.scratch_root / args.output_root.name / f'{quant_token}b{job.batch:02d}_{file_token}'
    log_path    = args.output_root / 'logs' / job.quantization / f'b{job.batch:02d}' / f'{job.file_stem}.log'
    if args.overwrite and work_dir.exists(): shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    dt_seconds = args.time_reso_seconds
    started    = time.time()
    # PRESTO_GPU 在多进程下对物理 GPU ID 处理不稳定，每任务只暴露一张卡并在进程内统一传 -cuda 0
    env                         = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(job.gpu_id)
    env.setdefault('OMP_NUM_THREADS', '1')
    prefix    = work_dir / job.file_stem
    mask_path = work_dir / f'{job.file_stem}_rfifind.mask'

    status = {
        'status'               : 'running',
        'quantization'         : job.quantization,
        'batch'                : job.batch,
        'file_stem'            : job.file_stem,
        'fits_path'            : job.fits_path,
        'context_fits_paths'   : list(job.context_fits_paths),
        'context_fits_count'   : len(job.context_fits_paths),
        'center_context_index' : job.center_context_index,
        'center_start_sample'  : job.center_start_sample,
        'center_num_samples'   : job.center_num_samples,
        'prepsubband_numout'   : job.center_num_samples * len(job.context_fits_paths),
        'crop_dat_to_center'   : bool(args.crop_dat_to_center),
        'gpu_id'               : job.gpu_id,
        'cuda_visible_devices' : str(job.gpu_id),
        'presto_cuda_id'       : '0',
        'truth_count'          : len(job.truth_rows),
        'candidate_path'       : str(candidate_path),
        'event_path'           : str(event_path),
        'work_dir'             : str(work_dir),
        'started_unix'         : started,
    }

    try:
        # 1. rfifind 生成掩码
        if not args.skip_rfifind or not mask_path.exists():
            rc = run_command(['rfifind', *job.context_fits_paths, '-o', str(prefix), '-time', str(args.rfifind_time)], work_dir, log_path, env=env)
            if rc != 0 or not mask_path.exists(): raise RuntimeError(f'rfifind 失败 rc={rc}')

        # 2. 按 DM 区间运行 prepsubband
        intervals              = dm_intervals(job.truth_rows, args)
        status['dm_intervals'] = [{'lodm': lo, 'numdms': ndm} for lo, ndm in intervals]
        if not intervals:
            if args.keep_candidates: write_jsonl(candidate_path, [])
            write_jsonl(event_path, [])
            status.update({
                'status': 'done', 'candidate_count': 0, 'event_count': 0,
                'finished_unix': time.time(), 'elapsed_seconds': time.time() - started,
                'note': 'No DM intervals for this job.',
            })
            status_path.parent.mkdir(parents=True, exist_ok=True)
            status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            return status

        for interval_index, (lodm, numdms) in enumerate(intervals):
            block_prefix = work_dir / f'{job.file_stem}_dm{lodm:.2f}_n{numdms:04d}'
            cmd          = ['prepsubband', '-cuda', '0']
            if args.noclip: cmd.append('-noclip')
            cmd.extend([
                '-nobary', '-numout', str(job.center_num_samples * len(job.context_fits_paths)), '-nsub', str(args.nsub),
                '-lodm', f'{lodm:.6g}', '-dmstep', f'{args.dm_step:.6g}', '-numdms', str(numdms),
                '-downsamp', str(args.downsamp), '-mask', str(mask_path),
                '-o', str(block_prefix), *job.context_fits_paths,
            ])
            rc = run_command(cmd, work_dir, log_path, env=env)
            if rc != 0 and args.retry_nsub and args.retry_nsub > args.nsub:
                retry_cmd = list(cmd)
                retry_cmd[retry_cmd.index('-nsub') + 1] = str(args.retry_nsub)
                rc        = run_command(retry_cmd, work_dir, log_path, env=env)
            if rc != 0: raise RuntimeError(f'prepsubband 区间 {interval_index} 失败 rc={rc}')

        # 3. 裁切中心区间并筛选有效 .dat，随后运行 single_pulse_search.py
        sample_offset = 0
        if args.crop_dat_to_center:
            crop_prepsubband_outputs(work_dir, job, dt_seconds, log_path)
        else:
            sample_offset = int(job.center_start_sample)

        valid_dat_path = write_valid_dat_list(work_dir, args, log_path)
        single_pulse   = shutil.which('single_pulse_search.py') or 'single_pulse_search.py'
        xargs_cmd      = (
            f'cat {valid_dat_path.name} | xargs -r -n {args.xargs_chunk} -P {args.xargs_procs} '
            f'python {single_pulse} -b -m {args.maxwidth} -t {args.threshold} -p'
        )
        rc             = run_command(xargs_cmd, work_dir, log_path, shell=True, env=env)
        if rc != 0:
            fallback_cmd = (
                f'cat {valid_dat_path.name} | xargs -r -n {args.xargs_chunk} -P {args.xargs_procs} '
                f'sh -c \'for dat in "$@"; do python {single_pulse} -b -m {args.maxwidth} -t {args.threshold} -p "$dat" || exit 1; done\' sh'
            )
            rc           = run_command(fallback_cmd, work_dir, log_path, shell=True, env=env)
        if rc != 0: raise RuntimeError(f'single_pulse_search 失败 rc={rc}')

        # 4. 流式解析 .singlepulse 并聚类为事件
        candidates, events, event_buckets, next_event_id, candidate_count = [], [], {}, 0, 0
        key = (job.quantization, job.batch, job.file_stem)
        for path in sorted(work_dir.glob('*.singlepulse')):
            rows             = parse_singlepulse_file(path, job, dt_seconds, sample_offset)
            candidate_count += len(rows)
            if args.keep_candidates: candidates.extend(rows)
            for row in rows: next_event_id = add_candidate_to_event_index(row, key, events, event_buckets, next_event_id, args)

        if args.keep_candidates: write_jsonl(candidate_path, candidates)
        write_jsonl(event_path, events)
        status.update({
            'status': 'done', 'candidate_count': candidate_count, 'event_count': len(events),
            'finished_unix': time.time(), 'elapsed_seconds': time.time() - started,
        })
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        if not args.keep_dat: remove_prepsubband_outputs(work_dir)
        return status
    except Exception as exc:
        status.update({'status': 'failed', 'error': str(exc), 'finished_unix': time.time(), 'elapsed_seconds': time.time() - started})
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        return status


# 递归读取目录下 */*/*.jsonl 全部记录
def load_jsonl_tree(root):

    return [row for path in sorted(root.glob('*/*/*.jsonl')) for row in read_jsonl(path)]


# 读取 status/ 下全部合法任务状态 JSON
def load_statuses(output_root):

    rows = []
    for path in sorted((output_root / 'status').glob('*/*/*.json')):
        try:
            rows.append(json.loads(path.read_text(encoding='utf-8')))
        except json.JSONDecodeError:
            continue

    return rows


# 对所有已处理文件执行二分图全局一对一匹配并归因误报，返回 (matches, false_positives)
def analyze(truth, events, args, processed_keys=None):

    if processed_keys is None: processed_keys = {candidate_key(row) for row in events}
    truth = [row for row in truth if truth_key(row) in processed_keys]

    truths_by_key, events_by_key = {}, {}
    for row in truth: truths_by_key.setdefault(truth_key(row), []).append(row)
    for event in events: events_by_key.setdefault(candidate_key(event), []).append(event)

    ordered_truth        = sorted(
        truth,
        key=lambda item: (str(item['quantization']), int(item['batch']), str(item['output_file_stem']), str(item['injection_id'])),
    )
    truth_indices_by_key = {}
    for truth_index, row in enumerate(ordered_truth): truth_indices_by_key.setdefault(truth_key(row), []).append(truth_index)

    assignments = {}
    for key, truth_indices in truth_indices_by_key.items():
        local_events = sorted(events_by_key.get(key, []), key=lambda event: str(event['event_id']))
        edges        = []
        for local_truth_index, truth_index in enumerate(truth_indices):
            row = ordered_truth[truth_index]
            for event_index, event in enumerate(local_events):
                if not event_matches_truth(event, row, args.source_dm_tolerance, args.source_time_tolerance_ms): continue
                score = (
                    abs(event_dt_ms(event, row)) / max(args.source_time_tolerance_ms, 1e-6)
                    + abs(event_ddm(event, row)) / max(args.source_dm_tolerance, 1e-6)
                    - 0.001 * float(event['sigma'])
                )
                edges.append((local_truth_index, event_index, score))
        for local_truth_index, event_index in maximum_cardinality_min_cost_matching(len(truth_indices), len(local_events), edges).items():
            assignments[truth_indices[local_truth_index]] = local_events[event_index]

    used_events = {str(event['event_id']) for event in assignments.values()}
    matches     = []
    for truth_index, row in enumerate(ordered_truth):
        best_event = assignments.get(truth_index)
        detected   = best_event is not None
        if detected:
            dm_error     = event_ddm(best_event, row)
            toa_error_ms = event_dt_ms(best_event, row)
            localized    = abs(dm_error) <= args.localize_dm_tolerance and abs(toa_error_ms) <= args.localize_time_tolerance_ms
        else:
            dm_error, toa_error_ms, localized = '', '', False
        matches.append({
            **row,
            'detected'                   : bool(detected),
            'localized_within_tolerance' : bool(localized),
            'matched_event_id'           : best_event['event_id'] if best_event else '',
            'pred_dm_pc_cm3'             : best_event['dm_pc_cm3'] if best_event else '',
            'pred_toa_file_raw_sample'   : best_event['sample'] if best_event else '',
            'dm_error_pc_cm3'            : dm_error,
            'toa_error_ms'               : toa_error_ms,
            'classifier_score'           : best_event['sigma'] if best_event else '',
            'detector_score'             : '',
            'event_size'                 : best_event['event_size'] if best_event else '',
            'presto_downfact'            : best_event['downfact'] if best_event else '',
        })

    false_positives = []
    for event in events:
        if event['event_id'] in used_events: continue
        local_truth = truths_by_key.get(candidate_key(event), [])
        if any(event_matches_truth(event, row, args.source_dm_tolerance, args.source_time_tolerance_ms) for row in local_truth): continue
        assigned, _ = nearest_truth_with_distance(event, local_truth) if local_truth else (None, float('inf'))
        false_positives.append({
            **event,
            'assigned_quantization'          : event['quantization'],
            'assigned_injection_id'          : assigned.get('injection_id', '') if assigned else '',
            'assigned_fluence_snr'           : assigned.get('fluence_snr', '') if assigned else '',
            'assigned_dm_pc_cm3'             : assigned.get('dm_pc_cm3', '') if assigned else '',
            'assigned_width_ms_fwhm'         : assigned.get('width_ms_fwhm', '') if assigned else '',
            'assigned_bandwidth_mhz_fwhm'    : assigned.get('bandwidth_mhz_fwhm', '') if assigned else '',
            'assigned_scattering_ms_at_1ghz' : assigned.get('scattering_ms_at_1ghz', '') if assigned else '',
            'assigned_center_freq_mhz'       : assigned.get('center_freq_mhz', '') if assigned else '',
            'assigned_per_channel_peak_snr'  : assigned.get('per_channel_peak_snr', '') if assigned else '',
            'assigned_toa_delta_ms'          : event_dt_ms(event, assigned) if assigned else '',
            'assigned_dm_delta_pc_cm3'       : event_ddm(event, assigned) if assigned else '',
            'classifier_score'               : event['sigma'],
            'detector_score'                 : '',
        })

    return matches, false_positives


# 单遍线性扫描统计所有参数网格表与 fluence S/N 曲线数据
def detailed_tables(matches, false_positives, specs):

    injected, detected, false_positive             = Counter(), Counter(), Counter()
    snr_injected, snr_detected, snr_false_positive = Counter(), Counter(), Counter()

    for row in matches:
        quant, snr_bin = str(row.get('quantization', '')), bin_index(float(row['fluence_snr']), FLUENCE_SNR_BINS)
        if quant not in QUANTIZATIONS or snr_bin is None: continue
        is_det = bool(row.get('detected'))
        snr_injected[(quant, snr_bin)] += 1
        if is_det: snr_detected[(quant, snr_bin)] += 1
        for parameter, spec in specs.items():
            param_bin = bin_index(float(row[parameter]), spec['bins'])
            if param_bin is None: continue
            key            = (parameter, quant, param_bin, snr_bin)
            injected[key] += 1
            if is_det: detected[key] += 1

    for row in false_positives:
        quant, assigned_snr = str(row.get('assigned_quantization', '')), row.get('assigned_fluence_snr')
        if quant not in QUANTIZATIONS or assigned_snr in ('', None): continue
        snr_bin = bin_index(float(assigned_snr), FLUENCE_SNR_BINS)
        if snr_bin is None: continue
        snr_false_positive[(quant, snr_bin)] += 1
        for parameter, spec in specs.items():
            assigned_value = row.get(f'assigned_{parameter}')
            if assigned_value in ('', None): continue
            param_bin = bin_index(float(assigned_value), spec['bins'])
            if param_bin is not None: false_positive[(parameter, quant, param_bin, snr_bin)] += 1

    tables = {}
    for parameter, spec in specs.items():
        bins, rows = spec['bins'], []
        for quant in QUANTIZATIONS:
            for y, (param_lo, param_hi) in enumerate(zip(bins[:-1], bins[1:])):
                for x, (snr_lo, snr_hi) in enumerate(zip(FLUENCE_SNR_BINS[:-1], FLUENCE_SNR_BINS[1:])):
                    key                       = (parameter, quant, y, x)
                    total, found, fp_count    = injected[key], detected[key], false_positive[key]
                    rows.append({
                        'quantization'              : quant,
                        'parameter'                 : parameter,
                        'param_bin'                 : y,
                        'fluence_snr_bin'           : x,
                        'param_low'                 : param_lo,
                        'param_high'                : param_hi,
                        'fluence_snr_low'           : snr_lo,
                        'fluence_snr_high'          : snr_hi,
                        'n_injected'                : total,
                        'n_detected'                : found,
                        'n_false_positive_assigned' : fp_count,
                        'recall'                    : found / total if total else '',
                        'precision_proxy'           : found / (found + fp_count) if found + fp_count else '',
                    })
        tables[parameter] = rows

    snr_rows = []
    for quant in QUANTIZATIONS:
        for x, (lo, hi) in enumerate(zip(FLUENCE_SNR_BINS[:-1], FLUENCE_SNR_BINS[1:])):
            total, found, fp_count = snr_injected[(quant, x)], snr_detected[(quant, x)], snr_false_positive[(quant, x)]
            snr_rows.append({
                'quantization'              : quant,
                'fluence_snr_low'           : lo,
                'fluence_snr_high'          : hi,
                'fluence_snr_center'        : math.sqrt(lo * hi),
                'n_injected'                : total,
                'n_detected'                : found,
                'n_false_positive_assigned' : fp_count,
                'recall'                    : found / total if total else np.nan,
                'precision_proxy'           : found / (found + fp_count) if found + fp_count else np.nan,
            })

    return tables, snr_rows


# 按量化类型汇总总体 recall / localized_fraction / precision_proxy
def summarize(matches, false_positives):

    rows = []
    for quant in QUANTIZATIONS:
        subset    = [row for row in matches if row.get('quantization') == quant]
        fp_count  = sum(1 for row in false_positives if row.get('assigned_quantization') == quant)
        total     = len(subset)
        detected  = sum(1 for row in subset if bool(row.get('detected')))
        localized = sum(1 for row in subset if bool(row.get('localized_within_tolerance')))
        rows.append({
            'quantization'         : quant,
            'truth_count'          : total,
            'detected_count'       : detected,
            'localized_count'      : localized,
            'false_positive_count' : fp_count,
            'recall'               : detected / total if total else '',
            'localized_fraction'   : localized / total if total else '',
            'precision_proxy'      : detected / (detected + fp_count) if detected + fp_count else '',
        })

    return rows


# 汇总全量事件、写出表与图表并保存 run_summary.json
def aggregate_and_plot(args, truth):

    events = load_jsonl_tree(args.output_root / 'events')
    if not events and (args.output_root / 'candidates').exists(): events = cluster_events(load_jsonl_tree(args.output_root / 'candidates'), args)
    statuses       = load_statuses(args.output_root)
    processed_keys = {
        (str(row['quantization']), int(row['batch']), str(row['file_stem']))
        for row in statuses if row.get('status') in {'done', 'skipped'}
    } or {candidate_key(row) for row in events}

    matches, false_positives     = analyze(truth, events, args, processed_keys)
    aggregate, analysis, figures = args.output_root / 'aggregate', args.output_root / 'analysis', args.output_root / 'publication_figures'
    write_csv(aggregate / 'all_matches.csv', matches, sorted({key for row in matches for key in row}))
    write_csv(aggregate / 'all_false_positives.csv', false_positives, sorted({key for row in false_positives for key in row}) or ['event_id'])
    write_csv(aggregate / 'all_events.csv', events, sorted({key for row in events for key in row}) or ['event_id'])

    summary = summarize(matches, false_positives)
    write_csv(aggregate / 'summary.csv', summary, [
        'quantization', 'truth_count', 'detected_count', 'localized_count', 'false_positive_count',
        'recall', 'localized_fraction', 'precision_proxy',
    ])

    specs            = param_specs_for_truth(matches)
    cell_fields      = [
        'quantization', 'parameter', 'param_bin', 'fluence_snr_bin',
        'param_low', 'param_high', 'fluence_snr_low', 'fluence_snr_high',
        'n_injected', 'n_detected', 'n_false_positive_assigned', 'recall', 'precision_proxy',
    ]
    tables, snr_rows = detailed_tables(matches, false_positives, specs)
    all_cells        = []
    for parameter, spec in specs.items():
        cells = tables[parameter]
        all_cells.extend(cells)
        write_csv(analysis / f'cells_{parameter}.csv', cells, cell_fields)
        plot_parameter_cells(parameter, spec, cells, figures / 'parameter_maps')
    write_csv(analysis / 'cells_all_parameters.csv', all_cells, cell_fields)
    plot_snr_rows(snr_rows, figures / 'summary')

    run_summary = {
        'output_root'              : str(args.output_root),
        'sim_root'                 : str(args.sim_root),
        'truth_root'               : str(args.truth_root),
        'candidate_count'          : int(sum(int(row.get('candidate_count', 0) or 0) for row in statuses)),
        'event_count'              : len(events),
        'job_count'                : len(statuses),
        'failed_jobs'              : int(sum(1 for row in statuses if row.get('status') == 'failed')),
        'matches'                  : len(matches),
        'false_positives'          : len(false_positives),
        'summary'                  : summary,
        'mode'                     : args.mode,
        'dm_window'                : args.dm_window,
        'dm_step'                  : args.dm_step,
        'threshold'                : args.threshold,
        'maxwidth'                 : args.maxwidth,
        'context_left_files'       : args.context_left_files,
        'context_right_files'      : args.context_right_files,
        'crop_dat_to_center'       : args.crop_dat_to_center,
        'center_numout'            : args.numout,
        'source_dm_tolerance'      : args.source_dm_tolerance,
        'source_time_tolerance_ms' : args.source_time_tolerance_ms,
    }
    (args.output_root / 'run_summary.json').write_text(json.dumps(run_summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')


# 解析批次范围字符串（如 '0-19' 或 '0,2,5-7'）
def parse_batches(text):

    out = []
    for item in text.split(','):
        item = item.strip()
        if not item: continue
        if '-' in item:
            lo, hi = item.split('-', 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(item))

    return sorted(set(out))


# 执行完整 PRESTO 基线搜索与聚合
def run_presto_campaign(args):

    # 1. 补全默认路径并校验参数
    if args.output_root is None: args.output_root = DEFAULT_OUTPUT_BASE / 'results' / f"presto_blind_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if args.context_left_files < 0 or args.context_right_files < 0: raise SystemExit('--context-left-files 与 --context-right-files 不能为负')
    if args.sim_root is None: args.sim_root = args.input_run_root / 'simdata' if args.input_run_root is not None else DEFAULT_SIM_ROOT
    if args.truth_root is None: args.truth_root = args.input_run_root / 'truth_archive' if args.input_run_root is not None else DEFAULT_TRUTH_ROOT
    if args.input_run_root is not None: args.input_run_root = args.input_run_root.resolve()
    args.sim_root, args.truth_root, args.output_root, args.scratch_root = (
        args.sim_root.resolve(), args.truth_root.resolve(),
        args.output_root.resolve(), args.scratch_root.resolve(),
    )
    if args.data_path:
        args.data_path = args.data_path.resolve()
        args.sim_root  = args.truth_root = args.data_path
    # 2. 读取指定数据集的真值及采样间隔
    truth = load_truth(args)
    if not truth: raise SystemExit(f'未在 {args.truth_root} 下找到真值记录')
    args.time_reso_seconds = float(truth[0]['time_reso_seconds'])
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.scratch_root.mkdir(parents=True, exist_ok=True)

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (args.output_root / 'campaign_config.json').write_text(json.dumps(config, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    (args.output_root / 'truth_manifest_used.jsonl').write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in truth), encoding='utf-8')

    # 3. 并行运行所有文件搜索任务
    if not args.aggregate_only:
        jobs = build_jobs(args, truth)
        if not jobs: raise SystemExit('没有选中可搜索的 FITS')
        for tool in ('rfifind', 'prepsubband', 'single_pulse_search.py'):
            if not shutil.which(tool): raise SystemExit(f'当前环境缺少 PRESTO 命令 {tool}')
        print(f'[campaign] output_root={args.output_root}', flush=True)
        print(f'[campaign] sim_root={args.sim_root} truth_root={args.truth_root}', flush=True)
        print(f'[campaign] truth_rows={len(truth)} jobs={len(jobs)} workers={args.workers} gpu_ids={args.gpu_ids}', flush=True)
        failures, done = 0, 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(run_job, job, vars(args)) for job in jobs]):
                status = future.result()
                done  += 1
                if status.get('status') == 'failed': failures += 1
                if done == 1 or done % 20 == 0 or status.get('status') == 'failed':
                    print(
                        f"[campaign] done={done}/{len(jobs)} failures={failures} "
                        f"last={status.get('quantization')} b{status.get('batch'):02d} {status.get('file_stem')} "
                        f"status={status.get('status')} cand={status.get('candidate_count', '')}",
                        flush=True,
                    )
        if failures: print(f'[WARN] {failures} jobs failed; aggregating successful jobs only.', flush=True)

    # 4. 聚合分析与绘图
    aggregate_and_plot(args, truth)
    print(json.dumps(json.loads((args.output_root / 'run_summary.json').read_text()), indent=2), flush=True)
    if not args.aggregate_only and failures: raise SystemExit(f'PRESTO 搜索失败 {failures} 项，统计只含成功项')


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='在注入基准数据上运行 PRESTO 盲搜单脉冲基线并汇总绘图', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--data-path', type=Path, help='单批注入 FITS 及 truth_manifest.jsonl 所在目录')
    parser.add_argument('--input-run-root', type=Path, default=None, help='同时包含 simdata/ 与 truth_archive/ 的根目录')
    parser.add_argument('--sim-root', type=Path, default=None, help='共享注入 FITS 根目录（默认 ../simdata）')
    parser.add_argument('--truth-root', type=Path, default=None, help='共享真值归档根目录（默认 ../truth_archive）')
    parser.add_argument('--run-label', type=str, default=DEFAULT_RUN_LABEL)
    parser.add_argument('--output-root', type=Path, default=None)
    parser.add_argument('--scratch-root', type=Path, default=DEFAULT_SCRATCH_ROOT)
    parser.add_argument('--batches', type=parse_batches, default=parse_batches('0-19'))
    parser.add_argument('--quantizations', type=lambda s: [x.strip() for x in s.split(',') if x.strip()], default=list(QUANTIZATIONS))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--gpu-ids', type=lambda s: [int(x) for x in s.split(',') if x.strip()], default=[0, 1, 2, 3, 4, 5, 6, 7])
    parser.add_argument('--limit-jobs', type=int, default=None)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--mode', choices=['blind', 'known-window'], default='blind')
    parser.add_argument('--search-all-files', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--dm-window', type=float, default=60.0)
    parser.add_argument('--dm-step', type=float, default=1.0)
    parser.add_argument('--dm-block-size', type=int, default=300)
    parser.add_argument('--dm-min', type=float, default=100.0)
    parser.add_argument('--dm-max', type=float, default=2000.0)
    parser.add_argument('--source-dm-tolerance', type=float, default=60.0)
    parser.add_argument('--source-time-tolerance-ms', type=float, default=30.0)
    parser.add_argument('--event-dedup-dm-tolerance', type=float, default=60.0)
    parser.add_argument('--event-dedup-time-tolerance-ms', type=float, default=30.0)
    parser.add_argument('--localize-dm-tolerance', type=float, default=25.0)
    parser.add_argument('--localize-time-tolerance-ms', type=float, default=30.0)
    parser.add_argument('--rfifind-time', type=float, default=1.0)
    parser.add_argument('--skip-rfifind', action='store_true')
    parser.add_argument('--numout', type=int, default=131072, help='单个中心 FITS 的采样数')
    parser.add_argument('--context-left-files', type=int, default=1)
    parser.add_argument('--context-right-files', type=int, default=1)
    parser.add_argument('--crop-dat-to-center', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--nsub', type=int, default=1024)
    parser.add_argument('--retry-nsub', type=int, default=4096)
    parser.add_argument('--downsamp', type=int, default=1)
    parser.add_argument('--noclip', action='store_true')
    parser.add_argument('--xargs-chunk', type=int, default=408)
    parser.add_argument('--xargs-procs', type=int, default=12)
    parser.add_argument('--maxwidth', type=float, default=2.0)
    parser.add_argument('--threshold', type=float, default=3.0)
    parser.add_argument('--min-dat-std', type=float, default=1e-6)
    parser.add_argument('--keep-dat', action='store_true')
    parser.add_argument('--keep-candidates', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    run_presto_campaign(parser.parse_args())

# fmt: on
