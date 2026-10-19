# fmt: off
"""Build a CRAFTS search task manifest for d-center-binary-gate.py.

This script intentionally stays lightweight and does not import
d-center-binary-gate.py, because that would also import torch/cupy/model code
that is unnecessary for path discovery.
"""

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional


DEFAULT_DATA_PATHS = [
    "/path/to/CRAFTS/",
]
DEFAULT_OUTPUT = "/path/to/observations/CRAFTS/task_manifest_zd202x_1_1_2bit.json"


# 文件名含这些标记的 FITS 不参与搜索。
EXCLUDED_NAME_TAGS = ('_N_', '_W_', '_F_')


def organize_file_lists(data_path, beam_filter=None):
    """按 source/date/beam 聚合 data_path 下的 FITS；目录内没有 FITS 时逐个子目录递归。"""

    path     = Path(data_path)
    all_fits = sorted(item.name for item in path.iterdir()
                      if item.is_file() and item.suffix == '.fits' and not item.name.startswith('.')
                      and not any(tag in item.name for tag in EXCLUDED_NAME_TAGS))
    if not all_fits:
        subdirs = sorted(item for item in path.iterdir() if item.is_dir())
        return [task for subdir in subdirs for task in organize_file_lists(subdir, beam_filter)]

    beam_match = {name: re.search(r'-(M\d{2})_', name) for name in all_fits}
    all_fits   = [name for name in all_fits if beam_match[name]]
    if len(all_fits) < len(beam_match):
        print(f'[organize] {path}: 跳过 {len(beam_match) - len(all_fits)} 个无 -Mxx_ beam 标识的 FITS')
    beams = sorted({beam_match[name].group(1) for name in all_fits})
    if beam_filter and beam_filter != 'all':
        beams = [beam_filter] if beam_filter in beams else []
    # all_fits 已按文件名排序，各 beam 的文件列表保持该顺序。
    source, date = path.parent.name, path.name

    return [(f'{source}_{date}_{beam}', [str(path / name) for name in all_fits if beam in name],
             {'source': source, 'date': date, 'beam': beam}) for beam in beams]


def organize_file_lists_from_roots(data_paths, beam_filter=None):
    """从多个数据根收集任务；identifier 加数据根名称前缀，info 记录 root。"""

    tasks = []
    for data_path in data_paths:
        root   = Path(data_path).name
        tasks += [(f'{root}_{identifier}', files, {**info, 'root': root})
                  for identifier, files, info in organize_file_lists(data_path, beam_filter)]

    return tasks


def write_manifest(
    tasks, output_path: str, data_paths: List[str], beam_filter: Optional[str]
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_paths": data_paths,
        "beam_filter": beam_filter,
        "task_count": len(tasks),
        "tasks": [
            {"identifier": identifier, "files": files, "info": info}
            for identifier, files, info in tasks
        ],
    }
    tmp_path = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_path, output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output",
        default = DEFAULT_OUTPUT,
        help    = f"manifest output path, default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--beam-filter",
        default = "all",
        help    = "beam filter: M01 / M02 / all / none; default: all",
    )
    parser.add_argument(
        "--data-path",
        action = "append",
        dest   = "data_paths",
        help   = "data root path; repeat to override the default CRAFTS roots",
    )
    args = parser.parse_args()

    beam_filter = None if args.beam_filter.lower() == "none" else args.beam_filter
    data_paths  = args.data_paths or DEFAULT_DATA_PATHS

    print(f"Building manifest from {len(data_paths)} data roots")
    for data_path in data_paths:
        print(f"  {data_path}")
    print(f"Beam filter: {beam_filter}")

    tasks = organize_file_lists_from_roots(data_paths, beam_filter)
    write_manifest(tasks, args.output, data_paths, beam_filter)
    print(f"Wrote {len(tasks)} tasks to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
# fmt: on
