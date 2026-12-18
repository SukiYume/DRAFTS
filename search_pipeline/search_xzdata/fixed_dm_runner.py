# fmt: off

# 对一个观测的一个 beam 执行固定 DM 搜索的一个 section：run_fixed_dm_xz.sh 生成的 PBS 作业的 Python 入口。
#   1. 先检查搜索实现不检查的参数（section 范围、概率）；DM 与倍率由搜索实现的 process_fits_list 检查。
#   2. 加载 --search-script 指定的搜索实现（d-dm-time.py），核对它提供所需的接口。
#   3. 数据路径须恰好给出一个观测 / beam 任务，本 section 须恰好分到一个非空任务，否则报错。
# 输出：output_root/CalData/date/beam/倍率/。
# 运行：python fixed_dm_runner.py --section 0 --section-num 8 --data-path DIR --output-root OUT --beam M01 --dm 500 --probability 0.6 --downsample-rates 8,16 --search-script ../d-dm-time.py --classifier CKPT --model-type ConvNeXtNet --model-name convnext_small

import sys, argparse, importlib.util
from pathlib import Path

import numpy as np


if __name__ == '__main__':

    # 1. 参数
    parser = argparse.ArgumentParser(description='对一个观测的一个 beam 执行固定 DM 搜索的一个 section')
    parser.add_argument('--section', type=int, required=True)
    parser.add_argument('--section-num', type=int, required=True)
    parser.add_argument('--data-path', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--beam', required=True)
    parser.add_argument('--dm', type=float, required=True)
    parser.add_argument('--probability', type=float, required=True)
    parser.add_argument('--downsample-rates', required=True)
    parser.add_argument('--search-script', type=Path, required=True)
    parser.add_argument('--classifier', type=Path, required=True)
    parser.add_argument('--model-type', required=True)
    parser.add_argument('--model-name', required=True)
    args = parser.parse_args()
    if not 0 <= args.section < args.section_num:
        raise ValueError('--section must be in [0, section_num)')
    if not np.isfinite(args.probability) or not 0 <= args.probability <= 1:
        raise ValueError('--probability must be in [0, 1]')
    downsample_rates = np.array(sorted({int(part) for part in args.downsample_rates.split(',')}), dtype=np.int64)
    classifier       = args.classifier.resolve()

    # 2. 加载搜索实现：它所在的目录加入 sys.path，供其导入同目录的模型定义
    search_script = args.search_script.resolve()
    if not search_script.is_file(): raise FileNotFoundError(search_script)
    sys.path.insert(0, str(search_script.parent))
    spec                   = importlib.util.spec_from_file_location('fixed_dm_search', search_script)
    search                 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = search
    spec.loader.exec_module(search)
    missing_api = [
        name for name in ('ProcessConfig', 'load_binary_classifier', 'organize_file_lists_from_roots', 'distribute_file_lists', 'process_fits_list')
        if not hasattr(search, name)
    ]
    if missing_api:
        raise AttributeError(f"{args.search_script} does not provide: {', '.join(missing_api)}")

    # 3. 配置与模型
    config = search.ProcessConfig(DM=args.dm, prob=args.probability, section_num=args.section_num, down_sampling_rate_list=downsample_rates)
    model  = search.load_binary_classifier(str(classifier), model_type=args.model_type, model_name=args.model_name)
    print(f'[Model] loaded classifier from {classifier}', flush=True)

    # 4. 取出本 section 的任务：一个数据路径加一个 beam 应只对应一个任务，切分后本 section 应恰好得到一段
    file_lists = search.organize_file_lists_from_roots([str(args.data_path.resolve())], args.beam)
    if len(file_lists) != 1:
        raise RuntimeError(f'Expected exactly one observation/beam list, got {len(file_lists)}: {[item[0] for item in file_lists]}')
    tasks = search.distribute_file_lists(file_lists, args.section_num, args.section, config)
    if len(tasks) != 1:
        raise RuntimeError(f'Section {args.section} expected one non-empty task, got {len(tasks)}')

    # 5. 搜索
    identifier, fits_list, info = tasks[0]
    output                      = args.output_root.resolve() / 'CalData' / info['date'] / info['beam']
    print(
        f'[Run] identifier={identifier} section={args.section}/{args.section_num} files={len(fits_list)} '
        f'dm={args.dm:g} rates={downsample_rates.tolist()} '
        f'output={output}',
        flush=True,
    )
    search.process_fits_list(fits_list, model, config, output, n_search_files=info.get('n_search_files'), reference_file_leng=info.get('reference_file_leng'))
    print(f'Successfully processed {identifier}', flush=True)

# fmt: on
