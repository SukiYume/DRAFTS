# fmt: off

# 为 d-center-binary-gate.py 生成任务清单：扫描数据根目录，按 source/date/beam 聚合 FITS，写成 gate 可直接加载的 JSON。
#   1. 参数：--data-path 可重复给出，缺省用 DEFAULT_DATA_PATHS；--beam-filter 取 M01 / M02 / ... / all / none。
#   2. organize_file_lists_from_roots 收集任务，规则与 gate 相同。
#   3. 先写同目录的临时文件再原子替换，搜索进程不会读到写了一半的清单。
# 本脚本不导入 gate：路径扫描不需要 torch / cupy 与模型代码。
# 输出：--output 指定的 JSON，含 version、created_at_utc、data_paths、beam_filter、task_count 与 tasks（每项为 identifier / files / info）。
# 运行：python c-manifest-build.py --data-path /path/to/CRAFTS -o task_manifest.json

import os, re, json, argparse
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DATA_PATHS = ['/path/to/CRAFTS/']
DEFAULT_OUTPUT     = '/path/to/observations/CRAFTS/task_manifest.json'

# 以下 EXCLUDED_NAME_TAGS 与两个 organize 函数在 d-center-binary-gate.py、d-dm-time.py、c-manifest-build.py 中逐字相同，修改时同步。
# 文件名含这些标记的 FITS 不参与搜索
EXCLUDED_NAME_TAGS = ('_N_', '_W_', '_F_')


# 按 source/date/beam 聚合 data_path 下的 FITS，返回 [(identifier, 按文件名排序的 FITS 路径列表, info), ...]，
# info 含 source / date / beam；目录内没有 FITS 时逐个子目录递归
def organize_file_lists(data_path, beam_filter=None):

    path     = Path(data_path)
    all_fits = sorted(
        item.name for item in path.iterdir()
        if item.is_file() and item.suffix == '.fits'
        and not item.name.startswith('.')
        and not any(tag in item.name for tag in EXCLUDED_NAME_TAGS)
    )
    if not all_fits:
        subdirs = sorted(item for item in path.iterdir() if item.is_dir())
        return [task for subdir in subdirs for task in organize_file_lists(subdir, beam_filter)]

    # 每个文件只解析一次 -Mxx_ 标识，直接加入对应 beam；各组沿用文件名顺序
    beam_files, skipped = {}, 0
    for name in all_fits:
        match = re.search(r'-(M\d{2})_', name)
        if match is None:
            skipped += 1
        else:
            beam_files.setdefault(match.group(1), []).append(str(path / name))
    if skipped: print(f'[organize] {path}: 跳过 {skipped} 个无 -Mxx_ beam 标识的 FITS')
    if beam_filter and beam_filter != 'all':
        beam_files = {beam: files for beam, files in beam_files.items() if beam == beam_filter}
    source, date = path.parent.name, path.name

    return [(f'{source}_{date}_{beam}', beam_files[beam], {'source': source, 'date': date, 'beam': beam}) for beam in sorted(beam_files)]


# 从任意层级的输入路径收集任务。identifier 默认加输入路径名前缀，路径名等于 source 或 date 时沿用原标识；
# info 另记 root，以及 FITS 是否直接位于输入路径下（direct_fits，决定唯一的任务能否按文件切分）
def organize_file_lists_from_roots(data_paths, beam_filter=None):

    tasks = []
    for data_path in data_paths:
        root   = Path(data_path).name
        tasks += [
            (
                identifier if root in (info['source'], info['date']) else f'{root}_{identifier}',
                files, {**info, 'root': root, 'direct_fits': Path(files[0]).parent == Path(data_path)},
            )
            for identifier, files, info in organize_file_lists(data_path, beam_filter)
        ]

    return tasks


if __name__ == '__main__':

    # 1. 参数
    parser = argparse.ArgumentParser(description='为 d-center-binary-gate.py 生成任务清单')
    parser.add_argument('-o', '--output', default=DEFAULT_OUTPUT, help=f'manifest output path, default: {DEFAULT_OUTPUT}')
    parser.add_argument('--beam-filter', default='all', help='beam filter: M01 / M02 / all / none; default: all')
    parser.add_argument('--data-path', action='append', dest='data_paths', help='data root path; repeat to override the default roots')
    args        = parser.parse_args()
    beam_filter = None if args.beam_filter.lower() == 'none' else args.beam_filter
    data_paths  = args.data_paths or DEFAULT_DATA_PATHS

    # 2. 收集任务
    print(f'Building manifest from {len(data_paths)} data roots')
    for data_path in data_paths: print(f'  {data_path}')
    print(f'Beam filter: {beam_filter}')
    tasks = organize_file_lists_from_roots(data_paths, beam_filter)

    # 3. 写清单：临时文件名带进程号，写完后原子替换正式文件
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'version'        : 1,
        'created_at_utc' : datetime.now(timezone.utc).isoformat(),
        'data_paths'     : data_paths,
        'beam_filter'    : beam_filter,
        'task_count'     : len(tasks),
        'tasks'          : [{'identifier': identifier, 'files': files, 'info': info} for identifier, files, info in tasks],
    }
    tmp_path = output.with_name(f'.{output.name}.tmp.{os.getpid()}')
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False)
        f.write('\n')
    os.replace(tmp_path, output)
    print(f'Wrote {len(tasks)} tasks to {args.output}')

# fmt: on
