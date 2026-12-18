# fmt: off

# 注入基准单 section 搜索入口：解析命令行参数 -> 加载 d-center-binary-gate.py -> 切分任务并执行搜索。
# 输出：output_root/<source>/CentData/<date>/<beam>/ 与命令行指定的 candidate manifest。
# 运行：python t-blind-section.py --section 0 --gpu-num 1 --data-path simdata/demo_raw8 --output-root runs/demo --candidate-manifest runs/demo/candidates.jsonl

import sys, argparse, importlib.util
from pathlib import Path

BASE_DIR  = Path(__file__).resolve().parent
GATE_PATH = BASE_DIR / 'd-center-binary-gate.py'


# 加载同目录 d-center-binary-gate.py 模块
def load_gate():

    spec = importlib.util.spec_from_file_location('d_center_binary_gate', GATE_PATH)
    if spec is None or spec.loader is None: raise ImportError(f'无法加载 gate 模块：{GATE_PATH}')
    gate = importlib.util.module_from_spec(spec)
    sys.modules['d_center_binary_gate'] = gate
    spec.loader.exec_module(gate)

    return gate


# 将相对路径解析为基于 search_runtime 目录的绝对路径
def resolve_runtime_path(value):

    path = Path(value)

    return str(path if path.is_absolute() else (BASE_DIR / path).resolve())


# 执行单个 section 搜索
def run_section(args):

    gate            = load_gate()
    detector_ckpt   = resolve_runtime_path(args.detector_ckpt)
    classifier_ckpt = resolve_runtime_path(args.classifier_ckpt)
    output_root     = Path(args.output_root).resolve()

    # 1. 每段使用独立的清单，保留搜索核输出的块起点和原始采样偏移
    manifest = Path(args.candidate_manifest).resolve()
    config   = gate.ProcessConfig(
        dm_min                = args.dm_min,
        dm_range              = args.dm_range,
        dm_step               = args.dm_step,
        dm_threshold          = args.dm_threshold,
        block_size            = args.block_size,
        det_prob              = args.det_prob,
        section_num           = args.gpu_num,
        time_factor           = args.time_factor,
        class_block_size      = args.class_block_size,
        class_threshold       = args.class_threshold,
        classifier_batch_size = args.classifier_batch_size,
        save_npy              = not args.no_save_npy,
        save_plot             = not args.no_save_plot,
        manifest_name         = str(manifest),
        verbose               = args.verbose,
    )
    tasks = gate.organize_file_lists_from_roots([args.data_path], args.beam)
    if not tasks: raise ValueError(f'找不到 {args.beam} 的 FITS {args.data_path}')
    section = gate.distribute_file_lists(tasks, config.section_num, args.section, config)
    print(f'{args.run_label} section={args.section} tasks={len(section)} {config}', flush=True)
    if args.dry_run or not section: return

    # 2. 加载两级模型，逐任务保留分段前向余量和有效搜索文件数
    manifest.parent.mkdir(parents=True, exist_ok=True)
    model, decode_fn = gate.load_detector(args.detector_type, detector_ckpt)
    classifier       = gate.load_binary_classifier(classifier_ckpt, model_name=args.classifier_model_name)
    for identifier, files, info in section:
        save_path = output_root / info['source'] / 'CentData' / info['date'] / info['beam']
        gate.process_fits_list(
            files, save_path, model, classifier, config, decode_fn,
            n_search_files=info.get('n_search_files'), task_identifier=identifier, task_info=info,
            bad_fits_log=str(output_root / 'bad_fits.log'),
        )


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='运行注入基准单个 DRAFTS 搜索 section')
    parser.add_argument('--section', type=int, required=True)
    parser.add_argument('--gpu-num', type=int, default=1)
    parser.add_argument('--data-path', type=str, required=True)
    parser.add_argument('--output-root', type=str, required=True)
    parser.add_argument('--run-label', type=str, default='')
    parser.add_argument('--detector-type', type=str, default='centernet_conv_tiny')
    parser.add_argument('--detector-ckpt', type=str, default='models/object_best_model_centernet_conv_tiny_ema_v10.pth')
    parser.add_argument('--classifier-ckpt', type=str, default='models/binary_best_model_conv_small_ema.pth')
    parser.add_argument('--classifier-model-name', type=str, default='convnext_small')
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
    parser.add_argument('--candidate-manifest', type=Path, required=True)
    parser.add_argument('--no-save-npy', action='store_true')
    parser.add_argument('--no-save-plot', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    run_section(parser.parse_args())

# fmt: on
