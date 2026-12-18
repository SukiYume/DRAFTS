# fmt: off

# 启动单个注入数据目录的 DRAFTS 多 section 并行搜索：切分 section -> 每卡独立进程执行 t-blind-section.py -> 汇总元数据。
#   1. 为每个 section 分配独立 GPU、CPU 线程上限、日志与 candidate manifest，避免并发写冲突。
#   2. 等待全部 section 结束并写出 run_metadata.json，任一 section 非零退出则报错。
# 输出：output_root 下的 logs/、candidate_manifests/ 与 run_metadata.json。
# 运行：python launch_search.py --data-path simdata/demo_raw8 --output-root runs/demo --run-label demo --gpu-num 8

import os, sys, json, time, argparse, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


# 写出格式化 JSON 文件
def write_json(path, payload):

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')


# 限制每个 section 进程的 OpenMP/BLAS/Torch 线程数，避免并行启动多进程时线程耗尽
def apply_thread_limits(env, threads):

    if threads < 1: raise SystemExit(f'--cpu-threads-per-process 必须 >= 1，当前 {threads}')
    value = str(threads)
    for key in (
        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
        'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'TORCH_NUM_THREADS',
    ):
        env[key] = value
    env.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')


# 启动所有 section 进程并汇总退出状态
def run_launch(args):

    # 1. 校验运行时路径与 GPU 列表
    runtime_dir    = args.runtime_dir.resolve()
    section_script = runtime_dir / 't-blind-section.py'
    if not section_script.exists(): raise SystemExit(f'缺少 section 入口脚本：{section_script}')
    gpu_ids = [item.strip() for item in args.gpu_ids.split(',') if item.strip()] or [str(i) for i in range(args.gpu_num)]
    if args.gpu_num < 1 or len(set(gpu_ids[:args.gpu_num])) != args.gpu_num: raise SystemExit(f'GPU 编号数量不足或重复 {gpu_ids}')

    data_path     = args.data_path.resolve()
    output_root   = args.output_root.resolve()
    logs_dir      = output_root / 'logs'
    candidate_dir = output_root / 'candidate_manifests'
    if not args.dry_run and candidate_dir.exists() and any(candidate_dir.glob('*.jsonl')): raise FileExistsError(f'已有候选清单，请指定新的输出目录 {candidate_dir}')
    for folder in (logs_dir, candidate_dir):
        folder.mkdir(parents=True, exist_ok=True)

    # 2. 按 section 并行拉起搜索子进程
    started   = time.time()
    processes = []
    commands  = []
    for section in range(args.gpu_num):
        manifest          = candidate_dir / f'{args.run_label}_section{section:02d}_candidates.jsonl'
        cmd               = [
            sys.executable, str(section_script),
            '--section', str(section),
            '--gpu-num', str(args.gpu_num),
            '--data-path', str(data_path),
            '--output-root', str(output_root / 'search_outputs'),
            '--run-label', args.run_label,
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
            '--candidate-manifest', str(manifest),
        ]
        if args.no_save_npy: cmd.append('--no-save-npy')
        if args.no_save_plot: cmd.append('--no-save-plot')
        if args.dry_run: cmd.append('--dry-run')

        env                         = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gpu_ids[section]
        apply_thread_limits(env, args.cpu_threads_per_process)
        log_path = logs_dir / f'{args.run_label}_section{section:02d}.log'
        commands.append({
            'section'           : section,
            'gpu'               : gpu_ids[section],
            'log'               : str(log_path),
            'manifest'          : str(manifest),
            'cmd'               : cmd,
        })
        print(f'[launch] section={section} gpu={gpu_ids[section]} log={log_path}', flush=True)
        with log_path.open('w', encoding='utf-8') as log_handle:
            proc = subprocess.Popen(cmd, cwd=str(runtime_dir), env=env, stdout=log_handle, stderr=subprocess.STDOUT)
        processes.append((section, proc))

    # 3. 等待结束并记录运行元数据
    failures = []
    for section, proc in processes:
        code = proc.wait()
        print(f'[done] section={section} exit={code}', flush=True)
        if code != 0: failures.append({'section': section, 'exit_code': code})

    ended = time.time()
    write_json(output_root / 'run_metadata.json', {
        'run_label'        : args.run_label,
        'data_path'        : str(data_path),
        'output_root'      : str(output_root),
        'gpu_num'          : args.gpu_num,
        'gpu_ids'          : gpu_ids[:args.gpu_num],
        'det_prob'         : args.det_prob,
        'class_threshold'  : args.class_threshold,
        'duration_seconds' : ended - started,
        'commands'         : commands,
        'failures'         : failures,
        'dry_run'          : args.dry_run,
    })
    if failures: raise SystemExit(f'{len(failures)} 个 section 执行失败')


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='启动单个注入数据目录的 DRAFTS 多 section 搜索')
    parser.add_argument('--runtime-dir', type=Path, default=HERE / 'search_runtime')
    parser.add_argument('--data-path', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--run-label', type=str, required=True)
    parser.add_argument('--gpu-num', type=int, default=1)
    parser.add_argument('--gpu-ids', type=str, default='')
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
    parser.add_argument('--cpu-threads-per-process', type=int, default=1, help='每个 section 进程允许的 OpenMP/BLAS/Torch 线程数')
    parser.add_argument('--no-save-npy', action='store_true')
    parser.add_argument('--no-save-plot', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    run_launch(parser.parse_args())

# fmt: on
