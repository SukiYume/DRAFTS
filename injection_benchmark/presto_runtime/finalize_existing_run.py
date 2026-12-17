# fmt: off

# PRESTO 后处理断点收尾：核对重建摘要与原始 aggregate/summary.csv 完全一致 -> 安装图表 -> 原子写出 run_summary.json。
#   1. 严格校验原汇总表、阈值重建表、紧凑包元数据与各 job 状态文件的计数和比率一致，不重跑 PRESTO 也不重写大体积 CSV。
#   2. 复制重建后的 analysis/ 与 figures/ 到 result_root，并写出 run_summary.json 与 analysis/recovery_validation.json。
# 输出：result_root/run_summary.json、result_root/analysis/、result_root/publication_figures/。
# 运行：python finalize_existing_run.py --result-root OUT --threshold-sweep-dir OUT/threshold_sweeps --threshold 3

import json, math, shutil, argparse
import datetime as dt
from collections import Counter
from pathlib import Path

from search_utils import read_csv, threshold_slug

COUNT_FIELDS = ('truth_count', 'detected_count', 'localized_count', 'false_positive_count')
RATE_FIELDS  = ('recall', 'localized_fraction', 'precision_proxy')


# 将 summary.csv 文字列转为整数与浮点类型
def typed_summary(rows):

    typed = []
    for row in rows:
        out = {'quantization': row['quantization']}
        for field in COUNT_FIELDS: out[field] = int(row[field])
        for field in RATE_FIELDS: out[field] = float(row[field])
        typed.append(out)

    return typed


# 严格比对主汇总表与重建汇总表的各项计数与浮点比率
def assert_summaries_equal(primary, reconstructed):

    primary_by_quant       = {row['quantization']: row for row in primary}
    reconstructed_by_quant = {row['quantization']: row for row in reconstructed}
    if primary_by_quant.keys() != reconstructed_by_quant.keys(): raise RuntimeError('主汇总与重建汇总的量化键集合不一致')
    for quant, expected in primary_by_quant.items():
        actual = reconstructed_by_quant[quant]
        for field in COUNT_FIELDS:
            if int(actual[field]) != int(expected[field]): raise RuntimeError(f'{quant} {field} 不一致：primary={expected[field]}, reconstructed={actual[field]}')
        for field in RATE_FIELDS:
            if not math.isclose(float(actual[field]), float(expected[field]), rel_tol=0.0, abs_tol=1e-12):
                raise RuntimeError(f'{quant} {field} 不一致：primary={expected[field]}, reconstructed={actual[field]}')


# 读取 status/ 下全部单任务状态 JSON
def load_statuses(result_root):

    rows = []
    for path in sorted((result_root / 'status').glob('*/*/*.json')):
        try:
            rows.append(json.loads(path.read_text(encoding='utf-8')))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f'状态 JSON 损坏：{path}') from exc

    return rows


# 校验并收尾已有 PRESTO 运行目录
def run_finalize(args):

    # 1. 核对主汇总、重建汇总、阈值包与各任务状态一致性
    result_root           = args.result_root.resolve()
    sweep_root            = args.threshold_sweep_dir.resolve()
    package_dir           = args.package_dir.resolve() if args.package_dir is not None else (result_root / 'threshold_sweep_package').resolve()
    reconstructed_root    = sweep_root / f'sigma_ge_{threshold_slug(args.threshold)}'
    primary_summary       = typed_summary(read_csv(result_root / 'aggregate' / 'summary.csv'))
    reconstructed_summary = typed_summary(read_csv(reconstructed_root / 'aggregate' / 'summary.csv'))
    assert_summaries_equal(primary_summary, reconstructed_summary)

    metadata             = json.loads((package_dir / 'metadata.json').read_text(encoding='utf-8'))
    statuses             = load_statuses(result_root)
    status_counts        = Counter(str(row.get('status', 'unknown')) for row in statuses)
    truth_count          = sum(int(row['truth_count']) for row in primary_summary)
    false_positive_count = sum(int(row['false_positive_count']) for row in primary_summary)
    event_count          = int(metadata['events_total'])
    status_event_count   = sum(int(row.get('event_count', 0) or 0) for row in statuses)

    if int(metadata['truth_count']) != truth_count: raise RuntimeError('阈值包真值数与主汇总不一致')
    if int(metadata['false_positive_events']) != false_positive_count: raise RuntimeError('阈值包误报数与主汇总不一致')
    if status_event_count != event_count: raise RuntimeError(f'阈值包事件总数与 job 状态合计不一致：package={event_count}, statuses={status_event_count}')

    # 2. 复制重建后的分析表与图表
    source_analysis, source_figures = reconstructed_root / 'analysis', reconstructed_root / 'figures'
    if not source_analysis.is_dir() or not source_figures.is_dir(): raise RuntimeError(f'重建目录不完整：{reconstructed_root}')
    shutil.copytree(source_analysis, result_root / 'analysis', dirs_exist_ok=True)
    shutil.copytree(source_figures, result_root / 'publication_figures', dirs_exist_ok=True)

    # 3. 原子写出 run_summary.json 与核验记录
    config      = json.loads((result_root / 'campaign_config.json').read_text(encoding='utf-8'))
    run_summary = {
        'output_root'                            : str(result_root),
        'sim_root'                               : config.get('sim_root'),
        'truth_root'                             : config.get('truth_root'),
        'candidate_count'                        : int(sum(int(row.get('candidate_count', 0) or 0) for row in statuses)),
        'event_count'                            : event_count,
        'job_count'                              : len(statuses),
        'failed_jobs'                            : int(status_counts.get('failed', 0)),
        'matches'                                : truth_count,
        'false_positives'                        : false_positive_count,
        'summary'                                : primary_summary,
        'mode'                                   : config.get('mode'),
        'dm_window'                              : config.get('dm_window'),
        'dm_step'                                : config.get('dm_step'),
        'threshold'                              : config.get('threshold'),
        'maxwidth'                               : config.get('maxwidth'),
        'context_left_files'                     : config.get('context_left_files'),
        'context_right_files'                    : config.get('context_right_files'),
        'crop_dat_to_center'                     : config.get('crop_dat_to_center'),
        'center_numout'                          : config.get('numout'),
        'source_dm_tolerance'                    : config.get('source_dm_tolerance'),
        'source_time_tolerance_ms'               : config.get('source_time_tolerance_ms'),
        'status_counts'                          : dict(sorted(status_counts.items())),
        'recovered_from_existing_aggregate'      : True,
        'recovery_completed_utc'                 : dt.datetime.now(dt.timezone.utc).isoformat(),
        'threshold_package'                      : str(package_dir),
        'threshold_sweep_dir'                    : str(sweep_root),
        'reconstruction_threshold'               : args.threshold,
        'reconstruction_matches_primary_summary' : True,
        'large_aggregate_csvs_rewritten'         : False,
    }
    destination = result_root / 'run_summary.json'
    temporary   = destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(run_summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temporary.replace(destination)

    validation = {
        'result_root'           : str(result_root),
        'primary_summary'       : primary_summary,
        'reconstructed_summary' : reconstructed_summary,
        'event_count'           : event_count,
        'job_count'             : len(statuses),
        'status_counts'         : dict(sorted(status_counts.items())),
        'analysis_source'       : str(reconstructed_root),
        'run_summary'           : str(destination),
    }
    (result_root / 'analysis' / 'recovery_validation.json').write_text(json.dumps(validation, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(validation, indent=2, sort_keys=True), flush=True)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='利用阈值重建包校验并收尾中断的 PRESTO 后处理结果目录')
    parser.add_argument('--result-root', type=Path, required=True)
    parser.add_argument('--threshold-sweep-dir', type=Path, required=True)
    parser.add_argument('--package-dir', type=Path, default=None)
    parser.add_argument('--threshold', type=float, default=3.0)
    run_finalize(parser.parse_args())

# fmt: on
