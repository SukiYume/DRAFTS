# fmt: off

# 跨批次汇总注入评估结果：合并单批 matches.csv 与 false_positives.csv -> 计算各量化总体与分箱指标 -> 绘制 fluence S/N 二维热图。
#   1. 递归收集 analysis/<batch>_<quant>/ 下的单批结果表并校验 raw8/packed2 标签。
#   2. 计算每格 recall（命中注入数 / 注入总数）与 precision_proxy（命中注入数 / (命中注入数 + 归入该格的去重误报事件数)）。
#   3. 绘制 raw8、packed2 各自的 recall/precision_proxy 热图与 raw8 - packed2 量化损失热图，并写出汇总表。
# 输出：output_dir 下的 all_matches.csv、all_false_positives.csv、cell_metrics.csv、campaign_summary.json 与热图 png。
# 运行：python aggregate_results.py --analysis-root runs/<label>/analysis --output-dir runs/<label>/aggregate

import csv, json, math, argparse
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

QUANTIZATIONS    = ('raw8', 'packed2')
FLUENCE_SNR_BINS = [3, 5, 7, 10, 15, 22, 33, 50, 75, 100]
PARAM_SPECS      = {
    'dm_pc_cm3'             : {'label': 'DM (pc cm$^{-3}$)', 'bins': [100, 300, 500, 800, 1100, 1400, 1700, 2000]},
    'width_ms_fwhm'         : {'label': 'Temporal FWHM (ms)', 'bins': [1, 1.5, 2.5, 4, 6.5, 10, 15, 20]},
    'bandwidth_mhz_fwhm'    : {'label': 'Spectral FWHM (MHz)', 'bins': [50, 75, 110, 160, 230, 340, 500]},
    'scattering_ms_at_1ghz' : {
        'label'  : 'Scattering tau at 1 GHz (ms)',
        'bins'   : [0, 1e-9, 0.03, 0.1, 0.3, 1, 3, 10],
        'labels' : ['0', '0.00-0.03', '0.03-0.10', '0.10-0.30', '0.30-1', '1-3', '3-10'],
    },
    'center_freq_mhz'       : {'label': 'Center frequency (MHz)', 'bins': None},
    'per_channel_peak_snr'  : {'label': 'Peak S/N per FWHM-band channel', 'bins': [0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.5, 8]},
}


# 读取 CSV 文件为字典列表，不存在时返回空列表
def read_csv(path):

    if not path.exists(): return []
    with path.open('r', newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


# 按指定列顺序写出 CSV
def write_csv(path, rows, fieldnames):

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, '') for key in fieldnames})


# 写出格式化 JSON
def write_json(path, payload):

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')


# 解析 CSV 字符串布尔值
def parse_bool(value):

    return str(value).strip().lower() in {'true', '1', 'yes', 'y'}


# 读取行内有限浮点数，无效时返回 None
def finite_float(row, key):

    try:
        value = float(row.get(key, ''))
    except (TypeError, ValueError):
        return None

    return value if math.isfinite(value) else None


# 判断当前行所属量化类型（raw8 / packed2），字段值与路径冲突时报错
def detect_quantization(path, row, prefix=''):

    key      = f'{prefix}quantization' if prefix else 'quantization'
    value    = str(row.get(key, '')).strip()
    text     = str(path).lower()
    inferred = 'packed2' if 'packed2' in text else 'raw8' if 'raw8' in text else ''
    if value in QUANTIZATIONS:
        if inferred and value != inferred: raise ValueError(f'量化标签冲突：field={value}, path={inferred}, file={path}')
        return value
    if inferred: return inferred

    raise ValueError(f'无法判断量化类型：{path}')


# 递归收集所有单批 matches.csv 与 false_positives.csv
def load_campaign_tables(analysis_root):

    matches, false_positives = [], []
    for path in sorted(analysis_root.glob('**/matches.csv')):
        for row in read_csv(path):
            row['source_analysis_dir'] = str(path.parent)
            row['quantization']        = detect_quantization(path, row)
            matches.append(row)
    for path in sorted(analysis_root.glob('**/false_positives.csv')):
        for row in read_csv(path):
            row['source_analysis_dir']   = str(path.parent)
            row['assigned_quantization'] = detect_quantization(path, row, prefix='assigned_')
            false_positives.append(row)

    return matches, false_positives


# 根据实测中心频率范围生成等宽分箱边界
def infer_center_freq_bins(rows, bins=7):

    values = [value for value in (finite_float(row, 'center_freq_mhz') for row in rows) if value is not None]
    if not values: return [1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700]
    lo = math.floor(min(values) / 10.0) * 10.0
    hi = math.ceil(max(values) / 10.0) * 10.0
    if hi <= lo: hi = lo + 10.0

    return np.linspace(lo, hi, bins + 1).round(3).tolist()


# 返回 value 落入的半开区间下标，末区间右闭
def bin_index(value, bins):

    if value is None: return None
    for idx, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        if (lo <= value < hi) or (idx == len(bins) - 2 and lo <= value <= hi): return idx

    return None


# 生成分箱轴刻度文字
def labels_for_bins(bins, custom=None):

    if custom is not None: return custom

    return [f'{lo:g}-{hi:g}' for lo, hi in zip(bins[:-1], bins[1:])]


# 在 (参数 x fluence S/N) 网格中统计每格的 (recall, precision_proxy, total, fp)
def cell_tables(matches, false_positives, parameter, parameter_bins, quantization):

    shape    = (len(parameter_bins) - 1, len(FLUENCE_SNR_BINS) - 1)
    total    = np.zeros(shape, dtype=int)
    detected = np.zeros(shape, dtype=int)
    fp       = np.zeros(shape, dtype=int)

    for row in matches:
        if row.get('quantization') != quantization: continue
        x = bin_index(finite_float(row, 'fluence_snr'), FLUENCE_SNR_BINS)
        y = bin_index(finite_float(row, parameter), parameter_bins)
        if x is None or y is None: continue
        total[y, x] += 1
        if parse_bool(row.get('detected')): detected[y, x] += 1

    assigned_key = f'assigned_{parameter}'
    for row in false_positives:
        if row.get('assigned_quantization') != quantization: continue
        x = bin_index(finite_float(row, 'assigned_fluence_snr'), FLUENCE_SNR_BINS)
        y = bin_index(finite_float(row, assigned_key), parameter_bins)
        if x is None or y is None: continue
        fp[y, x] += 1

    recall    = np.divide(detected, total, out=np.full(shape, np.nan, dtype=float), where=total > 0)
    precision = np.divide(detected, detected + fp, out=np.full(shape, np.nan, dtype=float), where=(detected + fp) > 0)

    return recall, precision, total, fp


# 在热图上叠加等值线
def draw_contours(ax, values, levels):

    valid = np.isfinite(values)
    if valid.sum() < 4: return
    filled         = values.copy()
    filled[~valid] = float(np.nanmedian(filled[valid]))
    try:
        contours = ax.contour(np.arange(values.shape[1]), np.arange(values.shape[0]), filled, levels=list(levels), colors='white', linewidths=0.8, alpha=0.85)
        ax.clabel(contours, inline=True, fontsize=7, fmt='%.2f')
    except ValueError:
        return


# 在热图每格中心标注数值与样本数
def annotate_counts(ax, values, counts):

    for y in range(values.shape[0]):
        for x in range(values.shape[1]):
            if counts[y, x] <= 0: continue
            value = values[y, x]
            label = f'{value:.2f}\nn={counts[y, x]}' if np.isfinite(value) else f'n={counts[y, x]}'
            color = 'white' if np.nan_to_num(value, nan=0.0) < 0.55 else 'black'
            ax.text(x, y, label, ha='center', va='center', fontsize=6.8, color=color)


# 绘制单量化版本的 recall 与 precision_proxy 双联热图
def plot_metric_pair(output, title, parameter_label, parameter_bins, parameter_labels, recall, precision, counts):

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), constrained_layout=True)
    for ax, data, name in zip(axes, [recall, precision], ['Recall', 'Precision proxy']):
        image = ax.imshow(data, origin='lower', vmin=0, vmax=1, cmap='viridis', aspect='auto')
        draw_contours(ax, data, [0.25, 0.5, 0.75, 0.9])
        annotate_counts(ax, data, counts)
        ax.set_title(name)
        ax.set_xticks(np.arange(len(FLUENCE_SNR_BINS) - 1), labels_for_bins(FLUENCE_SNR_BINS), rotation=35, ha='right')
        ax.set_yticks(np.arange(len(parameter_bins) - 1), labels_for_bins(parameter_bins, parameter_labels))
        ax.set_xlabel('Injected fluence S/N (matched-filter sigma)')
        ax.set_ylabel(parameter_label)
        ax.grid(color='white', alpha=0.18, linewidth=0.5)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, label=name.lower())

    fig.suptitle(title)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)


# 绘制 raw8 相对 packed2 的指标差值热图
def plot_loss_pair(output, title, parameter_label, parameter_bins, parameter_labels, recall_loss, precision_loss):

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), constrained_layout=True)
    vmax      = max(0.05, float(np.nanmax(np.abs([recall_loss, precision_loss]))) if np.isfinite([recall_loss, precision_loss]).any() else 0.05)
    for ax, data, name in zip(axes, [recall_loss, precision_loss], ['Recall loss raw8-packed2', 'Precision proxy loss raw8-packed2']):
        image = ax.imshow(data, origin='lower', vmin=-vmax, vmax=vmax, cmap='coolwarm', aspect='auto')
        draw_contours(ax, data, [-0.2, -0.1, 0, 0.1, 0.2])
        ax.set_title(name)
        ax.set_xticks(np.arange(len(FLUENCE_SNR_BINS) - 1), labels_for_bins(FLUENCE_SNR_BINS), rotation=35, ha='right')
        ax.set_yticks(np.arange(len(parameter_bins) - 1), labels_for_bins(parameter_bins, parameter_labels))
        ax.set_xlabel('Injected fluence S/N (matched-filter sigma)')
        ax.set_ylabel(parameter_label)
        ax.grid(color='black', alpha=0.12, linewidth=0.5)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, label='raw8 - packed2')

    fig.suptitle(title)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)


# 按量化类型汇总总体 recall / precision_proxy 及 packed2 - raw8 差值
def summarize(matches, false_positives):

    out = {}
    for quantization in QUANTIZATIONS:
        rows              = [row for row in matches if row.get('quantization') == quantization]
        fps               = [row for row in false_positives if row.get('assigned_quantization') == quantization]
        detected          = sum(1 for row in rows if parse_bool(row.get('detected')))
        total             = len(rows)
        fp_count          = len(fps)
        out[quantization] = {
            'truth_count'          : total,
            'detected_count'       : detected,
            'false_positive_count' : fp_count,
            'false_positive_unit'  : 'deduplicated_detection_event',
            'recall'               : detected / total if total else 0.0,
            'precision_proxy'      : detected / (detected + fp_count) if (detected + fp_count) else 0.0,
        }

    if out['raw8']['truth_count'] and out['packed2']['truth_count']:
        out['packed2_minus_raw8'] = {
            'recall_delta'          : out['packed2']['recall'] - out['raw8']['recall'],
            'precision_proxy_delta' : out['packed2']['precision_proxy'] - out['raw8']['precision_proxy'],
        }

    return out


# 执行跨批次聚合与绘图
def run_aggregate(args):

    # 1. 合并单批表并写出全局汇总
    matches, false_positives = load_campaign_tables(args.analysis_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if matches: write_csv(args.output_dir / 'all_matches.csv', matches, sorted({key for row in matches for key in row}))
    if false_positives: write_csv(args.output_dir / 'all_false_positives.csv', false_positives, sorted({key for row in false_positives for key in row}))

    summary = summarize(matches, false_positives)
    write_json(args.output_dir / 'campaign_summary.json', summary)

    # 2. 按物理参数与 fluence S/N 分箱统计并绘图
    specs                    = dict(PARAM_SPECS)
    specs['center_freq_mhz'] = {**specs['center_freq_mhz'], 'bins': infer_center_freq_bins(matches)}

    cell_rows = []
    for parameter, spec in specs.items():
        bins, labels = spec['bins'], spec.get('labels')
        per_quant    = {}
        for quantization in QUANTIZATIONS:
            recall, precision, counts, fp = cell_tables(matches, false_positives, parameter, bins, quantization)
            per_quant[quantization]       = (recall, precision, counts, fp)
            plot_metric_pair(
                args.output_dir / f'fluence_snr_vs_{parameter}_{quantization}.png',
                f"{quantization}: fluence S/N vs {spec['label']}",
                spec['label'], bins, labels, recall, precision, counts,
            )
            for y, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
                for x, (snr_lo, snr_hi) in enumerate(zip(FLUENCE_SNR_BINS[:-1], FLUENCE_SNR_BINS[1:])):
                    cell_rows.append({
                        'quantization'              : quantization,
                        'parameter'                 : parameter,
                        'param_low'                 : lo,
                        'param_high'                : hi,
                        'fluence_snr_low'           : snr_lo,
                        'fluence_snr_high'          : snr_hi,
                        'n_injected'                : int(counts[y, x]),
                        'n_detected'                : int(round(np.nan_to_num(recall[y, x]) * counts[y, x])),
                        'n_false_positive_assigned' : int(fp[y, x]),
                        'recall'                    : '' if not np.isfinite(recall[y, x]) else float(recall[y, x]),
                        'precision_proxy'           : '' if not np.isfinite(precision[y, x]) else float(precision[y, x]),
                    })

        raw_recall, raw_precision, _, _       = per_quant['raw8']
        packed_recall, packed_precision, _, _ = per_quant['packed2']
        plot_loss_pair(
            args.output_dir / f'fluence_snr_vs_{parameter}_raw8_minus_packed2.png',
            f"2-bit quantization loss: fluence S/N vs {spec['label']}",
            spec['label'], bins, labels, raw_recall - packed_recall, raw_precision - packed_precision,
        )

    cell_fields = [
        'quantization', 'parameter', 'param_low', 'param_high',
        'fluence_snr_low', 'fluence_snr_high',
        'n_injected', 'n_detected', 'n_false_positive_assigned', 'recall', 'precision_proxy',
    ]
    write_csv(args.output_dir / 'cell_metrics.csv', cell_rows, cell_fields)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='跨批次汇总注入基准分析结果并绘制热图')
    parser.add_argument('--analysis-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    run_aggregate(parser.parse_args())

# fmt: on
