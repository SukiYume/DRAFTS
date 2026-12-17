# fmt: off

# 汇总各 beam 的 candidate_manifest.jsonl：递归收集 root 下的全部候选记录，写成便于复查的 CSV / JSON。
#   1. 逐个 manifest 逐行解析 JSON，每条记录补上 manifest_path；空行跳过，坏行连同文件与行号一起报出。
#   2. CSV 的列：PREFERRED_COLUMNS 中出现过的在前，其余列按名称排序接在后面。
# 输出：--csv（默认 c-candidates.csv，传空字符串关闭）与可选的 --json 数组。
# 运行：python c-manifest-summary.py --root /path/to/observations/CRAFTS --csv c-candidates.csv --json c-candidates.json

import csv, json, argparse
from pathlib import Path

# CSV 中排在前面的列，顺序即列顺序
PREFERRED_COLUMNS = [
    'manifest_path', 'task_identifier', 'root', 'source', 'date', 'beam', 'input_start_mjd', 'block_start_mjd',
    'block_start_fits_path', 'block_start_fits_index', 'block_fits_count', 'toa_sec', 'signal_mjd',
    'toa_sample_from_block_start', 'toa_sample_from_input_start', 'dm', 'det_score', 'class_score', 'class_score_raw',
    'class_score_masked', 'snr', 'det_prob', 'class_threshold', 'dm_threshold', 'slice_index', 'freq_slice', 'dm_chunk',
    'box_idx', 'cx', 'cy', 'jpg_path', 'npy_path',
]


if __name__ == '__main__':

    # 1. 参数
    parser = argparse.ArgumentParser(description='汇总各 beam 的 candidate_manifest.jsonl 为 CSV / JSON')
    parser.add_argument('--root', required=True, help='Search output root containing per-beam manifest files')
    parser.add_argument('--manifest-name', default='candidate_manifest.jsonl')
    parser.add_argument('--csv', default='c-candidates.csv', help='Output CSV path; use empty string to disable')
    parser.add_argument('--json', default='', help='Optional output JSON array path')
    args = parser.parse_args()

    # 2. 按路径顺序读取全部 manifest
    records = []
    for manifest_path in sorted(Path(args.root).rglob(args.manifest_name)):
        with manifest_path.open('r', encoding='utf-8') as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line: continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{manifest_path}:{line_no}: invalid JSONL line: {exc}') from exc
                records.append({'manifest_path': str(manifest_path), **record})

    # 3. 输出 CSV 与 JSON
    if args.csv:
        all_keys   = set().union(*records)
        fieldnames = [key for key in PREFERRED_COLUMNS if key in all_keys]
        fieldnames.extend(sorted(all_keys - set(fieldnames)))
        with Path(args.csv).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        print(f'[CSV] {args.csv} rows={len(records)}')
    if args.json:
        with Path(args.json).open('w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        print(f'[JSON] {args.json} rows={len(records)}')
    if not args.csv and not args.json:
        print(f'[INFO] rows={len(records)}; no output requested')

# fmt: on
