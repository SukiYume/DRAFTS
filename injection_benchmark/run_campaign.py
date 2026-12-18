# fmt: off

# 注入基准主控调度器：分批编排模拟注入、raw8/packed2 并行搜索、单批评估与跨批汇总。
#   1. 支持完整流水线（有界提前注入、搜完即删大体积 FITS）、--generate-only（仅生成与归档 truth）与 --search-only（复用已有注入重搜）。
#   2. 每个就绪批次同时或串行对 raw8 / packed2 调用 launch_search.py，全部搜索结束后调用 evaluate_results.py，全部批次结束后调用 aggregate_results.py。
#   3. 异常退出时自动 terminate/kill 全部活跃子进程并记录完整事件流到 campaign_status.jsonl。
# 输出：work_root/<run_label>/ 下的 search/、analysis/、aggregate/、logs/、campaign_config.json 与 campaign_status.jsonl。
# 运行：python run_campaign.py --background-dir /path/to/rawdata --run-label demo --batches 1 --count-per-batch 32 --dry-run

import os, sys, json, time, shutil, argparse, subprocess
from dataclasses import dataclass
from pathlib import Path

HERE                   = Path(__file__).resolve().parent
DEFAULT_BACKGROUND_DIR = Path('/path/to/generation_data/rawdata')
DEFAULT_BASE_ROOT      = Path(os.environ.get('INJECTION_BENCHMARK_ROOT') or str(HERE))
DEFAULT_WORK_ROOT      = Path(os.environ.get('INJECTION_WORK_ROOT', str(DEFAULT_BASE_ROOT / 'runs')))
DEFAULT_SIM_ROOT       = Path(os.environ.get('INJECTION_SIM_ROOT', str(DEFAULT_BASE_ROOT / 'simdata')))
DEFAULT_TRUTH_ROOT     = Path(os.environ.get('INJECTION_TRUTH_ROOT', str(DEFAULT_BASE_ROOT / 'truth_archive')))
DEFAULT_RUN_LABEL      = 'injection'
DEFAULT_GPU_IDS        = '0,1,2,3,4,5,6,7'
DEFAULT_PYTHON         = sys.executable


@dataclass(frozen=True)
class CampaignDirs:

    root      : Path
    sim       : Path
    search    : Path
    analysis  : Path
    truth     : Path
    logs      : Path
    aggregate : Path
    status    : Path


@dataclass(frozen=True)
class BatchPaths:

    index       : int
    label       : str
    seed        : int
    raw8_dir    : Path
    packed2_dir : Path


@dataclass
class RunningCommand:

    name       : str
    batch      : object
    phase      : str
    cmd        : list
    cwd        : Path
    log_path   : Path
    process    : object
    log_handle : object
    started    : float


@dataclass
class SearchState:

    batch                 : BatchPaths
    pending_quantizations : list
    running               : list
    started               : float


# 写出格式化 JSON
def write_json(path, payload):

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')


# 追加单条状态事件到 JSONL
def append_jsonl(path, payload):

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(payload, sort_keys=True) + '\n')


# 拼接命令行显示文本
def command_text(cmd):

    return ' '.join(str(part) for part in cmd)


# 同步运行外部命令并将输出重定向到日志
def run_command(cmd, cwd, log_path, dry_run=False):

    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f'[cmd] {command_text(cmd)}', flush=True)
    if dry_run: return 0.0
    started = time.time()
    with log_path.open('w', encoding='utf-8') as handle:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=handle, stderr=subprocess.STDOUT, check=False)
    elapsed = time.time() - started
    if proc.returncode != 0: raise RuntimeError(f'命令失败 exit={proc.returncode} log={log_path}')
    print(f'[done-cmd] seconds={elapsed:.1f} log={log_path}', flush=True)

    return elapsed


# 异步启动子进程并返回追踪句柄
def start_command(name, batch, phase, cmd, cwd, log_path):

    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f'[start] {name} {command_text(cmd)}', flush=True)
    handle = log_path.open('w', encoding='utf-8')
    proc   = subprocess.Popen(cmd, cwd=str(cwd), stdout=handle, stderr=subprocess.STDOUT)

    return RunningCommand(name=name, batch=batch, phase=phase, cmd=cmd, cwd=cwd, log_path=log_path, process=proc, log_handle=handle, started=time.time())


# 等待异步子进程结束并校验退出码
def finish_command(running):

    code = running.process.wait()
    running.log_handle.close()
    elapsed = time.time() - running.started
    if code != 0: raise RuntimeError(f'{running.name} 失败 exit={code} phase={running.phase} batch={running.batch} log={running.log_path}')
    print(f'[done] {running.name} seconds={elapsed:.1f} log={running.log_path}', flush=True)

    return elapsed


# 异常退出时优雅终止所有仍在运行的子进程（先 terminate 后 kill）
def terminate_running(commands):

    for running in commands:
        if running.process.poll() is None:
            print(f'[terminate] {running.name} pid={running.process.pid}', flush=True)
            running.process.terminate()

    deadline = time.time() + 30.0
    for running in commands:
        if running.process.poll() is None:
            try:
                running.process.wait(timeout=max(0.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                print(f'[kill] {running.name} pid={running.process.pid}', flush=True)
                running.process.kill()
                running.process.wait()
        running.log_handle.close()


# 归档单量化目录的 truth_manifest.jsonl 与 run_config.json
def archive_truth(data_dir, archive_dir):

    archive_dir.mkdir(parents=True, exist_ok=True)
    for name in ('truth_manifest.jsonl', 'run_config.json'):
        source = data_dir / name
        if source.exists(): shutil.copy2(source, archive_dir / name)


# 仅允许删除 campaign 生成的 *_raw8 / *_packed2 目录，防止误删背景数据
def remove_injected_fits_dir(data_dir):

    if not data_dir.exists(): return
    if not (data_dir.name.endswith('_raw8') or data_dir.name.endswith('_packed2')): raise RuntimeError(f'拒绝删除非注入数据目录：{data_dir}')
    shutil.rmtree(data_dir)


# 按量化名返回批次对应的数据目录
def quantization_dir(batch, quantization):

    if quantization == 'raw8': return batch.raw8_dir
    if quantization == 'packed2': return batch.packed2_dir

    raise ValueError(f'未知量化类型：{quantization}')


# 构造各批次共用的 launch_search.py 参数
def build_common_search_args(args):

    return [
        '--runtime-dir', str(args.runtime_dir),
        '--gpu-num', str(args.gpu_num),
        '--gpu-ids', args.gpu_ids,
        '--beam', args.beam,
        '--dm-range', str(args.dm_range),
        '--dm-step', str(args.dm_step),
        '--dm-min', str(args.dm_min),
        '--dm-threshold', str(args.dm_threshold),
        '--block-size', str(args.block_size),
        '--det-prob', str(args.det_prob),
        '--class-threshold', str(args.class_threshold),
        '--class-block-size', str(args.class_block_size),
        '--time-factor', str(args.time_factor),
        '--classifier-batch-size', str(args.classifier_batch_size),
        '--detector-type', args.detector_type,
        '--detector-ckpt', args.detector_ckpt,
        '--classifier-ckpt', args.classifier_ckpt,
        '--classifier-model-name', args.classifier_model_name,
        '--cpu-threads-per-process', str(args.search_cpu_threads),
        '--no-save-npy',
        '--no-save-plot',
    ]


# 构造单批次注入命令
def build_inject_cmd(args, dirs, batch):

    return [
        args.python, str(HERE / 'generate_injections.py'),
        '--background-dir', str(args.background_dir),
        '--output-root', str(dirs.sim),
        '--run-label', batch.label,
        '--file-first', str(args.search_file_first),
        '--file-last', str(args.search_file_last),
        '--inject-file-first', str(args.inject_file_first),
        '--inject-file-last', str(args.inject_file_last),
        '--count', str(args.count_per_batch),
        '--seed', str(batch.seed),
        '--workers', str(args.inject_workers),
        '--io-workers', str(args.inject_io_workers),
        '--std-file-limit', str(args.std_file_limit),
        '--std-samples-per-file', str(args.std_samples_per_file),
        '--overwrite',
    ]


# 构造单量化搜索命令
def build_search_cmd(args, dirs, batch, quantization, common_search_args):

    run_label = f'{batch.label}_{quantization}'

    return [
        args.python, str(HERE / 'launch_search.py'),
        '--data-path', str(quantization_dir(batch, quantization)),
        '--output-root', str(dirs.search / run_label),
        '--run-label', run_label, *common_search_args,
    ]


# 构造单量化评估命令
def build_analyze_cmd(args, dirs, batch, quantization):

    run_label = f'{batch.label}_{quantization}'
    cmd       = [
        args.python, str(HERE / 'evaluate_results.py'),
        '--truth', str(dirs.truth / run_label / 'truth_manifest.jsonl'),
        '--candidates', str(dirs.search / run_label / 'candidate_manifests'),
        '--output-dir', str(dirs.analysis / run_label),
        '--dm-tolerance', str(args.dm_tolerance),
        '--time-tolerance-ms', str(args.time_tolerance_ms),
        '--source-dm-tolerance', str(args.source_dm_tolerance),
    ]
    if args.source_time_tolerance_ms is not None: cmd.extend(['--source-time-tolerance-ms', str(args.source_time_tolerance_ms)])
    if args.event_dedup_dm_tolerance is not None: cmd.extend(['--event-dedup-dm-tolerance', str(args.event_dedup_dm_tolerance)])
    if args.event_dedup_time_tolerance_ms is not None: cmd.extend(['--event-dedup-time-tolerance-ms', str(args.event_dedup_time_tolerance_ms)])

    return cmd


# 构造跨批汇总命令
def build_aggregate_cmd(args, dirs):

    return [args.python, str(HERE / 'aggregate_results.py'), '--analysis-root', str(dirs.analysis), '--output-dir', str(dirs.aggregate)]


# 归档单批次 raw8 与 packed2 真值文件
def archive_batch_truth(batch, dirs):

    for quantization in ('raw8', 'packed2'):
        archive_truth(quantization_dir(batch, quantization), dirs.truth / f'{batch.label}_{quantization}')


# 按并行度上限拉起待搜索的量化任务
def maybe_start_more_searches(args, dirs, state, common_search_args):

    limit = 2 if args.parallel_quantization_searches else 1
    while state.pending_quantizations and len(state.running) < limit:
        quantization = state.pending_quantizations.pop(0)
        run_label    = f'{state.batch.label}_{quantization}'
        cmd          = build_search_cmd(args, dirs, state.batch, quantization, common_search_args)
        running      = start_command(f'{run_label}_search', state.batch.index, 'search', cmd, HERE, dirs.logs / f'{run_label}_search.log')
        append_jsonl(dirs.status, {
            'event': 'start_search', 'batch': state.batch.index, 'label': state.batch.label, 'quantization': quantization,
            'pid': running.process.pid, 'time': time.time(),
        })
        state.running.append((quantization, running))


# 为一个批次建立搜索状态并启动首批搜索
def start_search_state(args, dirs, batch, common_search_args):

    archive_batch_truth(batch, dirs)
    state = SearchState(batch=batch, pending_quantizations=['raw8', 'packed2'], running=[], started=time.time())
    maybe_start_more_searches(args, dirs, state, common_search_args)

    return state


# 轮询当前批次的活跃搜索并按需补充下一量化
def poll_search_state(args, dirs, state, common_search_args):

    progressed = False
    for quantization, running in list(state.running):
        if running.process.poll() is None: continue
        elapsed = finish_command(running)
        append_jsonl(dirs.status, {
            'event': 'done_search', 'batch': state.batch.index, 'label': state.batch.label, 'quantization': quantization,
            'seconds': elapsed, 'time': time.time(),
        })
        state.running.remove((quantization, running))
        progressed = True
    maybe_start_more_searches(args, dirs, state, common_search_args)

    return progressed


# 评估已完成搜索的批次，并在非保留模式下删除注入 FITS
def analyze_and_cleanup_batch(args, dirs, batch):

    for quantization in ('raw8', 'packed2'):
        run_label = f'{batch.label}_{quantization}'
        append_jsonl(dirs.status, {'event': 'start_analyze', 'batch': batch.index, 'label': batch.label, 'quantization': quantization, 'time': time.time()})
        elapsed = run_command(build_analyze_cmd(args, dirs, batch, quantization), HERE, dirs.logs / f'{run_label}_analyze.log', dry_run=False)
        append_jsonl(dirs.status, {
            'event': 'done_analyze', 'batch': batch.index, 'label': batch.label, 'quantization': quantization,
            'seconds': elapsed, 'time': time.time(),
        })

    if not args.keep_injected_fits and not args.search_only:
        remove_injected_fits_dir(batch.raw8_dir)
        remove_injected_fits_dir(batch.packed2_dir)
        append_jsonl(dirs.status, {'event': 'deleted_injected_fits', 'batch': batch.index, 'time': time.time()})

    append_jsonl(dirs.status, {'event': 'done_batch', 'batch': batch.index, 'label': batch.label, 'time': time.time()})


# 写出 campaign 配置快照
def write_campaign_config(args, dirs, filename='campaign_config.json'):

    config                     = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config['campaign_root']    = str(dirs.root)
    config['total_injections'] = args.batches * args.count_per_batch
    config['mode']             = 'generate-only' if args.generate_only else 'search-only' if args.search_only else 'pipeline'
    config['pipeline']         = {
        'parallel_injection_batches'                 : args.parallel_injection_batches,
        'parallel_quantization_searches'             : args.parallel_quantization_searches,
        'search_uses_full_gpu_list_per_quantization' : True,
    }
    write_json(dirs.root / filename, config)


# 启动单批次注入子进程并写状态事件
def start_injection_batch(args, dirs, batch):

    append_jsonl(dirs.status, {'event': 'start_batch', 'batch': batch.index, 'label': batch.label, 'seed': batch.seed, 'time': time.time()})
    running = start_command(f'{batch.label}_inject', batch.index, 'inject', build_inject_cmd(args, dirs, batch), HERE, dirs.logs / f'{batch.label}_inject.log')
    append_jsonl(dirs.status, {'event': 'start_inject', 'batch': batch.index, 'label': batch.label, 'pid': running.process.pid, 'time': time.time()})

    return running


# dry-run：按顺序打印完整执行计划，不运行子命令
def dry_run_campaign(args, dirs, batches, common_search_args):

    write_campaign_config(args, dirs)
    for batch in batches:
        if not args.search_only: run_command(build_inject_cmd(args, dirs, batch), HERE, dirs.logs / f'{batch.label}_inject.log', dry_run=True)
        if args.generate_only: continue
        for quantization in ('raw8', 'packed2'):
            run_label = f'{batch.label}_{quantization}'
            run_command(build_search_cmd(args, dirs, batch, quantization, common_search_args), HERE, dirs.logs / f'{run_label}_search.log', dry_run=True)
            run_command(build_analyze_cmd(args, dirs, batch, quantization), HERE, dirs.logs / f'{run_label}_analyze.log', dry_run=True)
    if not args.generate_only: run_command(build_aggregate_cmd(args, dirs), HERE, dirs.logs / 'aggregate.log', dry_run=True)
    print(f'[dry-run-done] campaign_root={dirs.root}', flush=True)


# 仅生成注入数据并归档 truth
def run_generate_only(args, dirs, batches):

    pending_batches    = list(batches)
    running_injections = []
    try:
        while pending_batches or running_injections:
            progressed = False
            while pending_batches and len(running_injections) < args.parallel_injection_batches:
                batch = pending_batches.pop(0)
                running_injections.append((batch, start_injection_batch(args, dirs, batch)))
                progressed = True

            for batch, running in list(running_injections):
                if running.process.poll() is None: continue
                elapsed = finish_command(running)
                running_injections.remove((batch, running))
                archive_batch_truth(batch, dirs)
                append_jsonl(dirs.status, {'event': 'done_inject', 'batch': batch.index, 'label': batch.label, 'seconds': elapsed, 'time': time.time()})
                append_jsonl(dirs.status, {'event': 'done_generate_batch', 'batch': batch.index, 'label': batch.label, 'time': time.time()})
                progressed = True

            if not progressed: time.sleep(args.poll_seconds)
    except Exception:
        terminate_running([running for _, running in running_injections])
        raise


# 复用已有注入数据执行搜索与评估（不删除 simdata）
def run_search_existing(args, dirs, batches, common_search_args):

    for batch in batches:
        for data_dir in (batch.raw8_dir, batch.packed2_dir):
            if not data_dir.exists(): raise RuntimeError(f'--search-only 缺少注入数据目录：{data_dir}')

    ready_batches = list(batches)
    active_search = None
    try:
        while ready_batches or active_search is not None:
            progressed = False
            if active_search is None and ready_batches:
                batch = ready_batches.pop(0)
                append_jsonl(dirs.status, {'event': 'start_search_batch', 'batch': batch.index, 'label': batch.label, 'time': time.time()})
                active_search = start_search_state(args, dirs, batch, common_search_args)
                progressed    = True

            if active_search is not None:
                progressed = poll_search_state(args, dirs, active_search, common_search_args) or progressed
                if not active_search.pending_quantizations and not active_search.running:
                    analyze_and_cleanup_batch(args, dirs, active_search.batch)
                    active_search = None
                    progressed    = True

            if not progressed: time.sleep(args.poll_seconds)
    except Exception:
        if active_search is not None: terminate_running([running for _, running in active_search.running])
        raise


# 完整有界流水线：边注入、边搜索、边评估并清理已完成的注入目录
def run_pipeline(args, dirs, batches, common_search_args):

    pending_batches    = list(batches)
    running_injections = []
    ready_batches      = []
    active_search      = None
    try:
        while pending_batches or running_injections or ready_batches or active_search is not None:
            progressed = False
            while pending_batches and (len(running_injections) + len(ready_batches)) < args.parallel_injection_batches:
                batch = pending_batches.pop(0)
                running_injections.append((batch, start_injection_batch(args, dirs, batch)))
                progressed = True

            for batch, running in list(running_injections):
                if running.process.poll() is None: continue
                elapsed = finish_command(running)
                running_injections.remove((batch, running))
                ready_batches.append(batch)
                append_jsonl(dirs.status, {'event': 'done_inject', 'batch': batch.index, 'label': batch.label, 'seconds': elapsed, 'time': time.time()})
                progressed = True

            if active_search is None and ready_batches:
                active_search = start_search_state(args, dirs, ready_batches.pop(0), common_search_args)
                progressed    = True

            if active_search is not None:
                progressed = poll_search_state(args, dirs, active_search, common_search_args) or progressed
                if not active_search.pending_quantizations and not active_search.running:
                    analyze_and_cleanup_batch(args, dirs, active_search.batch)
                    active_search = None
                    progressed    = True

            if not progressed: time.sleep(args.poll_seconds)
    except Exception:
        live = [running for _, running in running_injections]
        if active_search is not None: live.extend(running for _, running in active_search.running)
        terminate_running(live)
        raise


# 执行主控流程
def run_campaign(args):

    # 1. 参数校验
    errors = []
    if args.batches < 1 or args.count_per_batch < 1: errors.append('--batches 与 --count-per-batch 必须 >= 1')
    if args.generate_only and args.search_only: errors.append('--generate-only 与 --search-only 互斥')
    if args.search_only and args.overwrite: errors.append('--search-only 不能与 --overwrite 同时使用，请改用 --overwrite-search')
    if args.search_file_first > args.search_file_last or args.inject_file_first > args.inject_file_last: errors.append('文件起止编号无效')
    if not (args.search_file_first <= args.inject_file_first <= args.inject_file_last <= args.search_file_last):
        errors.append(f'注入窗口 {args.inject_file_first}-{args.inject_file_last} 须在搜索窗口 {args.search_file_first}-{args.search_file_last} 内')
    if min(
        args.inject_workers, args.inject_io_workers, args.parallel_injection_batches,
        args.gpu_num, args.search_cpu_threads,
    ) < 1:
        errors.append('并行度与 GPU 数必须 >= 1')
    if args.poll_seconds < 1.0: errors.append('--poll-seconds 必须 >= 1')
    if errors: raise SystemExit('；'.join(errors))

    # 2. 初始化目录布局与覆盖策略
    root = args.work_root / args.run_label
    dirs = CampaignDirs(
        root=root, sim=args.sim_root, search=root / 'search',
        analysis=root / 'analysis', truth=args.truth_root, logs=root / 'logs',
        aggregate=root / 'aggregate', status=root / 'campaign_status.jsonl',
    )
    if args.search_only:
        if not dirs.root.exists() and not args.dry_run: raise SystemExit(f'目录不存在，请先执行 --generate-only：{dirs.root}')
        if args.overwrite_search and not args.dry_run:
            for path in (dirs.search, dirs.analysis, dirs.aggregate):
                if path.exists(): shutil.rmtree(path)
    else:
        if dirs.root.exists() and args.overwrite: shutil.rmtree(dirs.root)
        if dirs.root.exists() and not args.dry_run: raise SystemExit(f'目录已存在：{dirs.root}；传入 --overwrite 或更换 --run-label')

    write_campaign_config(args, dirs, filename='search_config.json' if args.search_only else 'campaign_config.json')
    batches            = [BatchPaths(
        index=i, label=f'{args.run_label}_b{i:02d}', seed=args.seed + i,
        raw8_dir=dirs.sim / f'{args.run_label}_b{i:02d}_raw8',
        packed2_dir=dirs.sim / f'{args.run_label}_b{i:02d}_packed2',
    ) for i in range(args.batches)]
    common_search_args = build_common_search_args(args)
    mode               = 'generate-only' if args.generate_only else 'search-only' if args.search_only else 'pipeline'
    print(
        f'[config] mode={mode} batches={args.batches} count_per_batch={args.count_per_batch} '
        f'search_files={args.search_file_first}-{args.search_file_last} inject_files={args.inject_file_first}-{args.inject_file_last} '
        f'sim_root={dirs.sim} truth_root={dirs.truth} '
        f'parallel_injections={args.parallel_injection_batches} '
        f'parallel_quant_search={args.parallel_quantization_searches} '
        f'gpu_num={args.gpu_num} gpu_ids={args.gpu_ids}',
        flush=True,
    )

    # 3. 按模式分发执行
    if args.dry_run:
        dry_run_campaign(args, dirs, batches, common_search_args)
        return
    if args.generate_only:
        run_generate_only(args, dirs, batches)
        append_jsonl(dirs.status, {'event': 'all_generated', 'time': time.time(), 'campaign_root': str(dirs.root)})
        print(f'[all-generated] campaign_root={dirs.root}', flush=True)
        return

    if args.search_only:
        run_search_existing(args, dirs, batches, common_search_args)
    else:
        run_pipeline(args, dirs, batches, common_search_args)

    # 4. 跨批次汇总
    elapsed = run_command(build_aggregate_cmd(args, dirs), HERE, dirs.logs / 'aggregate.log', dry_run=False)
    append_jsonl(dirs.status, {'event': 'all_done', 'time': time.time(), 'aggregate_root': str(dirs.aggregate), 'aggregate_seconds': elapsed})
    print(f'[all-done] campaign_root={dirs.root}', flush=True)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='编排多批次 DRAFTS 注入评估流水线')
    parser.add_argument('--background-dir', type=Path, default=DEFAULT_BACKGROUND_DIR)
    parser.add_argument('--work-root', type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument('--sim-root', type=Path, default=DEFAULT_SIM_ROOT, help='共享 raw8/packed2 注入 FITS 根目录')
    parser.add_argument('--truth-root', type=Path, default=DEFAULT_TRUTH_ROOT, help='供 DL 与 PRESTO 共用的真值归档根目录')
    parser.add_argument('--run-label', type=str, default=DEFAULT_RUN_LABEL)
    parser.add_argument('--batches', type=int, default=20)
    parser.add_argument('--count-per-batch', type=int, default=500)
    parser.add_argument('--search-file-first', type=int, default=11)
    parser.add_argument('--search-file-last', type=int, default=279)
    parser.add_argument('--inject-file-first', type=int, default=12)
    parser.add_argument('--inject-file-last', type=int, default=275)
    parser.add_argument('--seed', type=int, default=20260626)
    parser.add_argument('--python', type=str, default=DEFAULT_PYTHON)
    parser.add_argument('--inject-workers', type=int, default=8)
    parser.add_argument('--inject-io-workers', type=int, default=8)
    parser.add_argument('--parallel-injection-batches', type=int, default=1)
    parser.add_argument('--poll-seconds', type=float, default=10.0)
    parser.add_argument('--std-file-limit', type=int, default=8)
    parser.add_argument('--std-samples-per-file', type=int, default=16384)
    parser.add_argument('--runtime-dir', type=Path, default=HERE / 'search_runtime')
    parser.add_argument('--gpu-num', type=int, default=8)
    parser.add_argument('--gpu-ids', type=str, default=DEFAULT_GPU_IDS)
    parser.add_argument('--beam', type=str, default='M01')
    parser.add_argument('--dm-range', type=float, default=2048.0)
    parser.add_argument('--dm-step', type=float, default=0.5)
    parser.add_argument('--dm-min', type=float, default=0.0)
    parser.add_argument('--dm-threshold', type=float, default=90.0)
    parser.add_argument('--block-size', type=int, default=4096)
    parser.add_argument('--det-prob', type=float, default=0.30)
    parser.add_argument('--class-threshold', type=float, default=0.5)
    parser.add_argument('--class-block-size', type=int, default=512)
    parser.add_argument('--time-factor', type=float, default=8.0)
    parser.add_argument('--classifier-batch-size', type=int, default=64)
    parser.add_argument('--detector-type', type=str, default='centernet_conv_tiny')
    parser.add_argument('--detector-ckpt', type=str, default='models/object_best_model_centernet_conv_tiny_ema_v10.pth')
    parser.add_argument('--classifier-ckpt', type=str, default='models/binary_best_model_conv_small_ema.pth')
    parser.add_argument('--classifier-model-name', type=str, default='convnext_small')
    parser.add_argument('--search-cpu-threads', type=int, default=1)
    parser.add_argument('--dm-tolerance', type=float, default=25.0)
    parser.add_argument('--time-tolerance-ms', type=float, default=30.0)
    parser.add_argument('--source-dm-tolerance', type=float, default=60.0, help='源级关联 DM 容差')
    parser.add_argument('--source-time-tolerance-ms', type=float, default=None, help='源级关联时间容差 (ms)，默认等于 --time-tolerance-ms')
    parser.add_argument('--event-dedup-dm-tolerance', type=float, default=None)
    parser.add_argument('--event-dedup-time-tolerance-ms', type=float, default=None)
    parser.add_argument('--keep-injected-fits', action='store_true')
    parser.add_argument('--generate-only', action='store_true', help='仅生成并归档注入数据')
    parser.add_argument('--search-only', action='store_true', help='复用已有注入数据重新搜索与分析')
    parser.add_argument('--overwrite-search', action='store_true', help='--search-only 模式下仅覆盖搜索、分析与汇总产物')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.set_defaults(parallel_quantization_searches=True)
    parser.add_argument('--parallel-quantization-searches', dest='parallel_quantization_searches', action='store_true')
    parser.add_argument('--no-parallel-quantization-searches', dest='parallel_quantization_searches', action='store_false')
    run_campaign(parser.parse_args())

# fmt: on
