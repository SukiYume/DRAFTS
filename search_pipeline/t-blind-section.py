# fmt: off

# 对一个数据路径执行 d-center-binary-gate.py 的一个 section：交互节点上的盲搜测试入口，t-blind-batch.sh 逐 GPU 调用。
#   1. 任务聚合、section 切分、模型加载与搜索都调用 gate 的接口，搜索参数的默认值与 gate 的主配置相同。
#   2. 与 gate 相同：整个 beam 一次处理的任务先清掉旧结果；单个任务失败不中断其余任务，有失败时以状态 1 退出。
#   3. --dry-run 只列出本 section 的任务与输出目录，不加载模型。
# 输出：output_root/source/CentData/date/beam/，坏文件记录在 output_root/bad_fits.log。
# 运行：CUDA_VISIBLE_DEVICES=0 python t-blind-section.py --section 0 --gpu-num 1 --data-path /path/to/observations/source/date --output-root /path/to/outputs/blind --beam M01

import os, sys, shutil, argparse, traceback, importlib.util
from pathlib import Path


if __name__ == '__main__':

    # 1. 参数：--gpu-num 即 section 总数，每块 GPU 执行一个 section
    parser = argparse.ArgumentParser(description='对一个数据路径执行 d-center-binary-gate.py 的一个 section')
    parser.add_argument('--section', type=int, required=True)
    parser.add_argument('--data-path', type=str, required=True)
    parser.add_argument('--output-root', type=str, required=True)
    parser.add_argument('--detector-type', type=str, default='centernet_conv_tiny')
    parser.add_argument('--detector-ckpt', type=str, default='models/object_best_model_centernet_conv_tiny_ema_v10.pth')
    parser.add_argument('--classifier-ckpt', type=str, default='models/binary_best_model_conv_small_ema.pth')
    parser.add_argument('--beam', type=str, default='M01')
    parser.add_argument('--gpu-num', type=int, default=8)
    parser.add_argument('--dm-min', type=float, default=0.0)
    parser.add_argument('--dm-range', type=float, default=4096.0)
    parser.add_argument('--dm-step', type=float, default=1.0)
    parser.add_argument('--dm-threshold', type=float, default=10.0)
    parser.add_argument('--block-size', type=int, default=4096)
    parser.add_argument('--det-prob', type=float, default=0.45)
    parser.add_argument('--time-factor', type=float, default=8.0)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.section < args.gpu_num:
        raise ValueError(f'--section must be in [0, gpu_num), got {args.section}/{args.gpu_num}')

    # 2. 切到本脚本目录后加载 gate：模型路径与 gate 的相对导入都以该目录为准
    base_dir = Path(__file__).resolve().parent
    os.chdir(base_dir)
    spec = importlib.util.spec_from_file_location('d_center_binary_gate', base_dir / 'd-center-binary-gate.py')
    gate = importlib.util.module_from_spec(spec)
    sys.modules['d_center_binary_gate'] = gate
    spec.loader.exec_module(gate)

    detector_ckpt   = str((base_dir / args.detector_ckpt).resolve())
    classifier_ckpt = str((base_dir / args.classifier_ckpt).resolve())
    output_root     = Path(args.output_root).resolve()
    process_config  = gate.ProcessConfig(
        dm_min       = args.dm_min,
        dm_range     = args.dm_range,
        dm_step      = args.dm_step,
        dm_threshold = args.dm_threshold,
        block_size   = args.block_size,
        det_prob     = args.det_prob,
        section_num  = args.gpu_num,
        time_factor  = args.time_factor,
    )
    print(f'[Run] section={args.section} data_path={args.data_path}', flush=True)
    print(f'[Run] output_root={output_root}', flush=True)
    print(
        f'[Run] dm_min={args.dm_min} dm_range={args.dm_range} dm_step={args.dm_step} '
        f'dm_threshold={args.dm_threshold} block_size={args.block_size} time_factor={args.time_factor}',
        flush=True,
    )
    print(f'[Run] detector={args.detector_type} ckpt={detector_ckpt}', flush=True)
    print(f'[Run] classifier=convnext_small ckpt={classifier_ckpt}', flush=True)

    # 3. 收集任务并取出本 section 的部分；--dry-run 不加载模型
    all_file_lists     = gate.organize_file_lists_from_roots([args.data_path], args.beam)
    section_file_lists = gate.distribute_file_lists(all_file_lists, process_config.section_num, args.section, process_config)
    print(f'[Run] total_file_lists={len(all_file_lists)} section_file_lists={len(section_file_lists)}', flush=True)
    if not args.dry_run:
        model, decode_fn = gate.load_detector(args.detector_type, detector_ckpt)
        class_model      = gate.load_binary_classifier(classifier_ckpt, model_type='ConvNeXtNet', model_name='convnext_small')

    # 4. 逐任务执行；失败任务记下后继续
    failures = []
    for identifier, fits_list, info in section_file_lists:
        save_path = output_root / info['source'] / 'CentData' / info['date'] / info['beam']
        print(
            f"[{'DryRun' if args.dry_run else 'Run'}] {identifier}: files={len(fits_list)} "
            f"n_search_files={info.get('n_search_files', len(fits_list))} save_path={save_path}",
            flush=True,
        )
        if args.dry_run: continue
        try:
            # 与 gate 相同：整个 beam 一次处理时先清掉旧结果；section 切片任务（有 n_search_files）多段共用输出目录，不能清理
            if info.get('n_search_files') is None and save_path.is_dir():
                print(f'[Run] cleaning previous beam outputs: {save_path}', flush=True)
                shutil.rmtree(save_path)
            gate.process_fits_list(
                fits_list, save_path, model, class_model, process_config, decode_fn=decode_fn,
                n_search_files=info.get('n_search_files'), task_identifier=identifier, task_info=info,
                bad_fits_log=str(output_root / 'bad_fits.log'),
            )
            print(f'[Run] done {identifier}', flush=True)
        except Exception as exc:  # 单个任务失败不中断其余任务；失败原因已随 traceback 打印
            print(f'Error processing {identifier}: {exc}', flush=True)
            traceback.print_exc()
            failures.append(identifier)

    # 有失败任务时 sys.exit 把失败列表写到 stderr 并以状态 1 退出
    if failures: sys.exit(f'Failed tasks ({len(failures)}): {", ".join(failures)}')

# fmt: on
