# fmt: off

# PRESTO 离线 sigma 阈值扫描：读取紧凑结果包 -> 逐阈值执行最大基数最小代价匹配 -> 输出各阈值汇总表与热图。
#   1. 从 export_threshold_data.py 产出的包加载精简真值、近真值事件与误报直方图，不重跑 PRESTO。
#   2. 对每个阈值调用与主搜索相同的二分图一对一匹配，计算 recall、定位率与 precision_proxy，并绘制分箱热图和 S/N 曲线。
# 输出：output_dir/sigma_ge_<thr>/（aggregate/、analysis/、figures/）与根目录 summary_by_threshold.csv、run_summary.json。
# 运行：python sweep_thresholds.py --package-dir threshold_sweep_package --output-dir threshold_sweeps --thresholds 3,5,7

import sys, json, math, argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BENCHMARK_DIR = Path(__file__).resolve().parent.parent
if str(BENCHMARK_DIR) not in sys.path: sys.path.insert(0, str(BENCHMARK_DIR))

from matching import maximum_cardinality_min_cost_matching
from search_utils import (
    FLUENCE_SNR_BINS, QUANTIZATIONS,
    bin_index, event_ddm, event_dt_ms, candidate_key, event_matches_truth,
    plot_parameter_cells, plot_snr_rows,
    read_csv, threshold_slug, truth_key, write_csv,
)


# 将浮点阈值向上换算为 0.01 精度整数门限
def sigma_threshold_centi(value):

    return int(math.ceil(value * 100.0 - 1e-9))


# 加载紧凑阈值包，返回 (truth, specs, events_by_key, fp_total_hist, fp_cell_hist)
def load_package(package_dir):

    metadata = json.loads((package_dir / 'metadata.json').read_text(encoding='utf-8'))
    truth    = read_csv(package_dir / 'truth_slim.csv.gz')
    specs    = metadata['param_specs']
    for row in truth:
        row['_fluence_snr_bin'] = bin_index(float(row['fluence_snr']), FLUENCE_SNR_BINS)
        for parameter, spec in specs.items():
            row[f'_bin_{parameter}'] = bin_index(float(row[parameter]), spec['bins'])

    events_by_key = defaultdict(list)
    for row in read_csv(package_dir / 'near_truth_events.csv.gz'):
        row['sigma_centi'] = int(row['sigma_centi'])
        events_by_key[candidate_key(row)].append(row)

    fp_total_hist = Counter()
    for row in read_csv(package_dir / 'fp_total_hist.csv'):
        fp_total_hist[(row['quantization'], int(row['sigma_centi']))] += int(row['count'])

    fp_cell_hist = Counter()
    for row in read_csv(package_dir / 'fp_cell_hist.csv'):
        fp_cell_hist[(row['parameter'], row['quantization'], int(row['sigma_centi']), int(row['fluence_snr_bin']), int(row['param_bin']))] += int(row['count'])

    return truth, specs, events_by_key, fp_total_hist, fp_cell_hist


# 汇总高于指定阈值的各量化误报总数
def fp_total_for_threshold(hist, threshold_centi):

    out = {quant: 0 for quant in QUANTIZATIONS}
    for (quant, sig), count in hist.items():
        if sig >= threshold_centi: out[quant] += count

    return out


# 汇总高于指定阈值的各参数单元格误报计数矩阵
def fp_cells_for_threshold(hist, specs, threshold_centi):

    out = {
        (parameter, quant): np.zeros((len(spec['bins']) - 1, len(FLUENCE_SNR_BINS) - 1), dtype=np.int64)
        for parameter, spec in specs.items() for quant in QUANTIZATIONS
    }
    for (parameter, quant, sig, fluence_snr_bin, param_bin), count in hist.items():
        if sig >= threshold_centi: out[(parameter, quant)][param_bin, fluence_snr_bin] += count

    return out


# 在指定 sigma 阈值下按文件执行与主搜索一致的最大基数最小代价一对一匹配
def threshold_assignments(sorted_truth, events_by_key, threshold_centi, source_dm_tol, source_time_tol_ms):

    truth_indices_by_key = defaultdict(list)
    for truth_index, row in enumerate(sorted_truth): truth_indices_by_key[truth_key(row)].append(truth_index)

    assignments = {}
    for key, truth_indices in truth_indices_by_key.items():
        local_events = sorted(
            (event for event in events_by_key.get(key, []) if int(event['sigma_centi']) >= threshold_centi),
            key=lambda event: str(event['event_id']),
        )
        edges        = []
        for local_truth_index, truth_index in enumerate(truth_indices):
            row = sorted_truth[truth_index]
            for event_index, event in enumerate(local_events):
                if not event_matches_truth(event, row, source_dm_tol, source_time_tol_ms): continue
                score = (
                    abs(event_dt_ms(event, row)) / max(source_time_tol_ms, 1e-6)
                    + abs(event_ddm(event, row)) / max(source_dm_tol, 1e-6)
                    - 0.001 * float(event['sigma'])
                )
                edges.append((local_truth_index, event_index, score))

        for local_truth_index, event_index in maximum_cardinality_min_cost_matching(len(truth_indices), len(local_events), edges).items():
            assignments[truth_indices[local_truth_index]] = local_events[event_index]

    return assignments


# 计算单个 sigma 阈值下的总体摘要、参数二维网格与 fluence S/N 曲线数据
def compute_threshold(
    threshold, truth, specs, events_by_key,
    fp_total_hist, fp_cell_hist,
    source_dm_tol, source_time_tol_ms, localize_dm_tol, localize_time_tol_ms,
):

    thr_centi    = sigma_threshold_centi(threshold)
    sorted_truth = sorted(truth, key=lambda row: (str(row['quantization']), int(row['batch']), str(row['output_file_stem']), str(row['injection_id'])))
    assignments  = threshold_assignments(sorted_truth, events_by_key, thr_centi, source_dm_tol, source_time_tol_ms)

    summary              = {quant: {'truth_count': 0, 'detected_count': 0, 'localized_count': 0} for quant in QUANTIZATIONS}
    fluence_snr_counts   = {quant: np.zeros(len(FLUENCE_SNR_BINS) - 1, dtype=np.int64) for quant in QUANTIZATIONS}
    fluence_snr_detected = {quant: np.zeros(len(FLUENCE_SNR_BINS) - 1, dtype=np.int64) for quant in QUANTIZATIONS}
    match_counts         = {
        (parameter, quant): np.zeros((len(spec['bins']) - 1, len(FLUENCE_SNR_BINS) - 1), dtype=np.int64)
        for parameter, spec in specs.items() for quant in QUANTIZATIONS
    }
    detected_counts      = {
        (parameter, quant): np.zeros((len(spec['bins']) - 1, len(FLUENCE_SNR_BINS) - 1), dtype=np.int64)
        for parameter, spec in specs.items() for quant in QUANTIZATIONS
    }

    for truth_index, row in enumerate(sorted_truth):
        quant                          = row['quantization']
        fluence_snr_bin                = row['_fluence_snr_bin']
        summary[quant]['truth_count'] += 1
        if fluence_snr_bin is not None: fluence_snr_counts[quant][fluence_snr_bin] += 1
        for parameter in specs:
            pbin = row[f'_bin_{parameter}']
            if fluence_snr_bin is not None and pbin is not None: match_counts[(parameter, quant)][pbin, fluence_snr_bin] += 1

        best_event = assignments.get(truth_index)
        if best_event is None: continue
        summary[quant]['detected_count'] += 1
        if fluence_snr_bin is not None: fluence_snr_detected[quant][fluence_snr_bin] += 1
        for parameter in specs:
            pbin = row[f'_bin_{parameter}']
            if fluence_snr_bin is not None and pbin is not None: detected_counts[(parameter, quant)][pbin, fluence_snr_bin] += 1
        if abs(event_ddm(best_event, row)) <= localize_dm_tol and abs(event_dt_ms(best_event, row)) <= localize_time_tol_ms:
            summary[quant]['localized_count'] += 1

    fp_total     = fp_total_for_threshold(fp_total_hist, thr_centi)
    fp_cells     = fp_cells_for_threshold(fp_cell_hist, specs, thr_centi)
    summary_rows = []
    for quant in QUANTIZATIONS:
        total, detected, localized, fp = summary[quant]['truth_count'], summary[quant]['detected_count'], summary[quant]['localized_count'], fp_total[quant]
        summary_rows.append({
            'quantization'         : quant,
            'truth_count'          : total,
            'detected_count'       : detected,
            'localized_count'      : localized,
            'false_positive_count' : fp,
            'recall'               : detected / total if total else '',
            'localized_fraction'   : localized / total if total else '',
            'precision_proxy'      : detected / (detected + fp) if detected + fp else '',
        })

    cell_rows = []
    for parameter, spec in specs.items():
        for quant in QUANTIZATIONS:
            for y, (param_lo, param_hi) in enumerate(zip(spec['bins'][:-1], spec['bins'][1:])):
                for x, (snr_lo, snr_hi) in enumerate(zip(FLUENCE_SNR_BINS[:-1], FLUENCE_SNR_BINS[1:])):
                    total, detected, fp = (
                        int(match_counts[(parameter, quant)][y, x]),
                        int(detected_counts[(parameter, quant)][y, x]),
                        int(fp_cells[(parameter, quant)][y, x]),
                    )
                    cell_rows.append({
                        'quantization'              : quant,
                        'parameter'                 : parameter,
                        'param_bin'                 : y,
                        'fluence_snr_bin'           : x,
                        'param_low'                 : param_lo,
                        'param_high'                : param_hi,
                        'fluence_snr_low'           : snr_lo,
                        'fluence_snr_high'          : snr_hi,
                        'n_injected'                : total,
                        'n_detected'                : detected,
                        'n_false_positive_assigned' : fp,
                        'recall'                    : detected / total if total else '',
                        'precision_proxy'           : detected / (detected + fp) if detected + fp else '',
                    })

    fluence_snr_rows = []
    for quant in QUANTIZATIONS:
        for x, (lo, hi) in enumerate(zip(FLUENCE_SNR_BINS[:-1], FLUENCE_SNR_BINS[1:])):
            total    = int(fluence_snr_counts[quant][x])
            detected = int(fluence_snr_detected[quant][x])
            fp       = sum(int(fp_cells[('dm_pc_cm3', quant)][y, x]) for y in range(fp_cells[('dm_pc_cm3', quant)].shape[0]))
            fluence_snr_rows.append({
                'quantization'              : quant,
                'fluence_snr_low'           : lo,
                'fluence_snr_high'          : hi,
                'fluence_snr_center'        : math.sqrt(lo * hi),
                'n_injected'                : total,
                'n_detected'                : detected,
                'n_false_positive_assigned' : fp,
                'recall'                    : detected / total if total else '',
                'precision_proxy'           : detected / (detected + fp) if detected + fp else '',
            })

    return {'summary': summary_rows, 'cells': cell_rows, 'fluence_snr': fluence_snr_rows}


# 写出单阈值的 CSV 表与热图/折线图
def write_threshold_outputs(result, specs, out_dir, threshold):

    aggregate, analysis, figures = out_dir / 'aggregate', out_dir / 'analysis', out_dir / 'figures'
    summary_fields               = [
        'quantization', 'truth_count', 'detected_count', 'localized_count', 'false_positive_count',
        'recall', 'localized_fraction', 'precision_proxy',
    ]
    cell_fields                  = [
        'quantization', 'parameter', 'param_bin', 'fluence_snr_bin',
        'param_low', 'param_high', 'fluence_snr_low', 'fluence_snr_high',
        'n_injected', 'n_detected', 'n_false_positive_assigned', 'recall', 'precision_proxy',
    ]
    snr_fields                   = [
        'quantization', 'fluence_snr_low', 'fluence_snr_high', 'fluence_snr_center',
        'n_injected', 'n_detected', 'n_false_positive_assigned', 'recall', 'precision_proxy',
    ]

    write_csv(aggregate / 'summary.csv', result['summary'], summary_fields)
    write_csv(analysis / 'cells_all_parameters.csv', result['cells'], cell_fields)
    write_csv(analysis / 'fluence_snr_metrics.csv', result['fluence_snr'], snr_fields)
    for parameter, spec in specs.items():
        rows = [row for row in result['cells'] if row['parameter'] == parameter]
        write_csv(analysis / f'cells_{parameter}.csv', rows, cell_fields)
        plot_parameter_cells(parameter, spec, rows, figures / 'parameter_maps', threshold=threshold)
    plot_snr_rows(result['fluence_snr'], figures / 'summary', threshold=threshold)


# 执行多阈值扫描
def run_sweep(args):

    thresholds = [float(item) for item in args.thresholds.split(',') if item.strip()]
    truth, specs, events_by_key, fp_total_hist, fp_cell_hist = load_package(args.package_dir.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    combined = []
    for threshold in thresholds:
        result = compute_threshold(
            threshold, truth, specs, events_by_key,
            fp_total_hist, fp_cell_hist,
            args.source_dm_tolerance, args.source_time_tolerance_ms,
            args.localize_dm_tolerance, args.localize_time_tolerance_ms,
        )
        write_threshold_outputs(result, specs, args.output_dir / f'sigma_ge_{threshold_slug(threshold)}', threshold)
        for row in result['summary']: combined.append({**row, 'threshold': threshold})

    write_csv(args.output_dir / 'summary_by_threshold.csv', combined, [
        'threshold', 'quantization',
        'truth_count', 'detected_count', 'localized_count', 'false_positive_count',
        'recall', 'localized_fraction', 'precision_proxy',
    ])
    (args.output_dir / 'run_summary.json').write_text(
        json.dumps(
            {'package_dir': str(args.package_dir.resolve()), 'thresholds': thresholds, 'summary': combined},
            indent=2, sort_keys=True,
        ) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({'output_dir': str(args.output_dir.resolve()), 'thresholds': thresholds, 'summary': combined}, indent=2, sort_keys=True), flush=True)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='从紧凑结果包离线重算不同 sigma 阈值下的 PRESTO 指标与图')
    parser.add_argument('--package-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--thresholds', type=str, default='3,5,7')
    parser.add_argument('--source-dm-tolerance', type=float, default=60.0)
    parser.add_argument('--source-time-tolerance-ms', type=float, default=30.0)
    parser.add_argument('--localize-dm-tolerance', type=float, default=25.0)
    parser.add_argument('--localize-time-tolerance-ms', type=float, default=30.0)
    run_sweep(parser.parse_args())

# fmt: on
