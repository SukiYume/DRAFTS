# fmt: off

# PRESTO 注入基准的公共统计与绘图模块：提供参数分箱、truth/event 关联、CSV 读写以及 recall/precision-proxy 绘图。
#   1. read_csv / write_csv / threshold_slug：普通与 gzip CSV 读写及阈值目录名格式化。
#   2. bin_index / labels_for_bins / param_specs_for_truth：参数分箱边界与标签计算。
#   3. truth_key / candidate_key / event_dt_ms / event_ddm / event_matches_truth / nearest_truth：truth 与事件匹配辅助函数。
#   4. plot_parameter_cells / plot_snr_rows：输出参数二维热图与 fluence S/N 摘要折线图（PNG + PDF）。
# 使用：run_search.py、export_threshold_data.py、sweep_thresholds.py、finalize_existing_run.py 调用本模块。

import csv, gzip, math

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

QUANTIZATIONS    = ('raw8', 'packed2')
FLUENCE_SNR_BINS = [3, 5, 7, 10, 15, 22, 33, 50, 75, 100]
PARAM_SPECS      = {
    'dm_pc_cm3'             : {'label': 'DM (pc cm$^{-3}$)', 'short': 'DM', 'bins': [100, 300, 500, 750, 1000, 1250, 1500, 1750, 2000]},
    'width_ms_fwhm'         : {'label': 'Width FWHM (ms)', 'short': 'Width', 'bins': [1, 1.4, 2, 3, 4.5, 7, 10, 14, 20]},
    'bandwidth_mhz_fwhm'    : {'label': 'Bandwidth FWHM (MHz)', 'short': 'Bandwidth', 'bins': [50, 70, 95, 130, 180, 240, 320, 410, 500]},
    'scattering_ms_at_1ghz' : {
        'label': 'Scattering tau at 1 GHz (ms)', 'short': 'Scattering',
        'bins': [0, 1e-9, 0.07, 0.16, 0.36, 0.83, 1.9, 4.4, 10],
        'labels': ['0', '0.03-0.07', '0.07-0.16', '0.16-0.36', '0.36-0.83', '0.83-1.9', '1.9-4.4', '4.4-10'],
    },
    'center_freq_mhz'       : {'label': 'Center frequency (MHz)', 'short': 'Center freq.', 'bins': None},
}
MAKO_LIKE = LinearSegmentedColormap.from_list('mako_like', ['#0B0405', '#221150', '#352A87', '#276B8E', '#1F9E89', '#79D2A6', '#DEF5E5'])


# 将浮点阈值格式化为目录后缀（如 3.5 -> '3p5'）
def threshold_slug(value):

    return f'{value:g}'.replace('.', 'p')


# 读取普通 CSV 或 gzip 压缩 CSV
def read_csv(path):

    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


# 按指定字段写 CSV，忽略多余字段
def write_csv(path, rows, fields):

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


# 返回 value 所在的半开区间下标；末区间右闭
def bin_index(value, bins):

    for index, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        if (lo <= value < hi) or (index == len(bins) - 2 and value == hi): return index

    return None


# 生成图上使用的分箱标签
def labels_for_bins(bins, labels=None):

    if labels: return labels

    return [f'{lo:g}-{hi:g}' for lo, hi in zip(bins[:-1], bins[1:])]


# 按 truth 实际中心频率范围生成等宽分箱边界
def infer_center_freq_bins(truth, bins=8):

    values = [float(row['center_freq_mhz']) for row in truth if row.get('center_freq_mhz') not in ('', None)]
    if not values: return [1000, 1062.5, 1125, 1187.5, 1250, 1312.5, 1375, 1437.5, 1500]
    lo = math.floor(min(values) / 10.0) * 10.0
    hi = math.ceil(max(values) / 10.0) * 10.0
    if hi <= lo: hi = lo + 10.0

    return np.linspace(lo, hi, bins + 1).round(3).tolist()


# 复制默认参数规格并补齐中心频率分箱
def param_specs_for_truth(truth):

    specs = {key: dict(value) for key, value in PARAM_SPECS.items()}
    specs['center_freq_mhz']['bins'] = infer_center_freq_bins(truth)

    return specs


# 返回 truth 行所属的文件分组键 (quantization, batch, stem)
def truth_key(row):

    return (str(row['quantization']), int(row['batch']), str(row['output_file_stem']))


# 返回候选或事件行所属的文件分组键 (quantization, batch, stem)
def candidate_key(row):

    return (str(row['quantization']), int(row['batch']), str(row['file_stem']))


# 计算事件相对 truth 的到达时间误差 (ms)
def event_dt_ms(event, truth):

    dt = float(truth.get('time_reso_seconds') or event.get('dt_seconds') or 4.9152e-05)

    return (float(event['sample']) - float(truth['highest_freq_toa_file_raw_sample'])) * dt * 1000.0


# 计算事件相对 truth 的 DM 误差 (pc cm^-3)
def event_ddm(event, truth):

    return float(event['dm_pc_cm3']) - float(truth['dm_pc_cm3'])


# 判断事件是否落在 truth 的 DM 与时间容差内
def event_matches_truth(event, truth, dm_tol, time_tol_ms):

    return abs(event_ddm(event, truth)) <= dm_tol and abs(event_dt_ms(event, truth)) <= time_tol_ms


# 按 |dt_ms| + 0.5 * |ddm| 寻找同文件内最近的 truth，返回 (truth, 距离)
def nearest_truth_with_distance(event, truths):

    best, best_dist = None, float('inf')
    for truth in truths:
        dist = abs(event_dt_ms(event, truth)) + 0.5 * abs(event_ddm(event, truth))
        if dist < best_dist: best, best_dist = truth, dist

    return best, best_dist


# 返回同文件内最近的 truth
def nearest_truth(event, truths):

    return nearest_truth_with_distance(event, truths)[0]


# 将分箱表组装为 (param_bin, fluence_snr_bin) 二维矩阵与样本计数矩阵
def metric_matrix(cells, quant, metric, bins):

    values = np.full((len(bins) - 1, len(FLUENCE_SNR_BINS) - 1), np.nan)
    counts = np.zeros_like(values, dtype=int)
    for row in cells:
        if row['quantization'] != quant: continue
        y, x         = int(row['param_bin']), int(row['fluence_snr_bin'])
        counts[y, x] = int(row['n_injected'])
        value        = row.get(metric, '')
        if value != '': values[y, x] = float(value)

    return values, counts


# 统一坐标轴外观样式
def clean_axes(ax):

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(0.8)
    ax.tick_params(axis='both', which='both', top=True, right=True, direction='out', length=3.5, width=0.8, colors='black', labelsize=8.5)
    ax.grid(False)


# 在高召回区间绘制等值线
def draw_contours(ax, data):

    if np.isfinite(data).sum() < 4: return
    filled                       = data.copy()
    filled[~np.isfinite(filled)] = float(np.nanmedian(filled))
    levels                       = [level for level in (0.9, 0.95, 0.98, 0.99) if np.nanmin(filled) <= level <= np.nanmax(filled)]
    if not levels: return
    contours = ax.contour(np.arange(data.shape[1]), np.arange(data.shape[0]), filled, levels=levels, colors='white', linewidths=0.75, alpha=0.85)
    ax.clabel(contours, inline=True, fontsize=6.8, fmt='%.2f')


# 在热图单元格内标注数值与注入数
def annotate_cells(ax, data, counts):

    for y in range(data.shape[0]):
        for x in range(data.shape[1]):
            if counts[y, x] <= 0 or not np.isfinite(data[y, x]): continue
            color = 'white' if data[y, x] < 0.965 else 'black'
            ax.text(x, y, f'{data[y, x]:.2f}\nn={counts[y, x]}', ha='center', va='center', fontsize=6.3, color=color)


# 绘制单参数的 raw8 / packed2 双联 recall 与 precision_proxy 热图
def plot_parameter_cells(parameter, spec, cells, out_dir, threshold=None):

    bins, labels = spec['bins'], spec.get('labels')
    for quant in QUANTIZATIONS:
        recall, counts = metric_matrix(cells, quant, 'recall', bins)
        precision, _   = metric_matrix(cells, quant, 'precision_proxy', bins)
        fig, axes      = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=False)
        for ax, data, title, cbar_label in [(axes[0], recall, 'Recall', 'recall'), (axes[1], precision, 'Precision proxy', 'precision proxy')]:
            finite = data[np.isfinite(data)]
            vmin   = 0.0 if threshold is not None and finite.size and np.nanmin(finite) < 0.9 else 0.9
            image  = ax.imshow(data, origin='lower', vmin=vmin, vmax=1.0, cmap=MAKO_LIKE, aspect='auto')
            ax.set_title(title, fontsize=11)
            ax.set_xticks(np.arange(len(FLUENCE_SNR_BINS) - 1))
            ax.set_xticklabels(labels_for_bins(FLUENCE_SNR_BINS), rotation=35, ha='right')
            ax.set_yticks(np.arange(len(bins) - 1))
            ax.set_yticklabels(labels_for_bins(bins, labels))
            ax.set_xlabel('Injected fluence S/N (matched-filter sigma)')
            ax.set_ylabel(spec['label'])
            annotate_cells(ax, data, counts)
            draw_contours(ax, data)
            clean_axes(ax)
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.025).ax.set_ylabel(cbar_label)

        title = (
            f"PRESTO {quant}: source recovery over S/N and {spec['short']}" if threshold is None
            else f"PRESTO {quant}: sigma >= {threshold:g}, S/N vs {spec['short']}"
        )
        fig.suptitle(title, fontsize=12.5, y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f'{parameter}_{quant}_recall_precision.png', dpi=300)
        fig.savefig(out_dir / f'{parameter}_{quant}_recall_precision.pdf')
        plt.close(fig)


# 绘制 PRESTO recall 与 precision_proxy 随注入 fluence S/N 变化的折线图
def plot_snr_rows(snr_rows, out_dir, threshold=None):

    colors    = {'raw8': '#0072B2', 'packed2': '#D55E00'}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for metric, ax, ylabel in [('recall', axes[0], 'Recall'), ('precision_proxy', axes[1], 'Precision proxy')]:
        for quant in QUANTIZATIONS:
            part = [row for row in snr_rows if row['quantization'] == quant]
            ax.plot([row['fluence_snr_center'] for row in part], [row[metric] for row in part], marker='o', color=colors[quant], label=quant)
        ax.set_xscale('log')
        ax.set_ylim(0.0, 1.02)
        ax.set_xticks(FLUENCE_SNR_BINS)
        ax.set_xticklabels([f'{x:g}' for x in FLUENCE_SNR_BINS], rotation=35, ha='right')
        ax.set_xlabel('Injected fluence S/N (matched-filter sigma)')
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
        clean_axes(ax)

    title = (
        'PRESTO blind-search source-level performance versus fluence S/N' if threshold is None
        else f'PRESTO blind-search performance, sigma >= {threshold:g}'
    )
    fig.suptitle(title, fontsize=12.5, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / 'fluence_snr_recall_precision.png', dpi=300)
    fig.savefig(out_dir / 'fluence_snr_recall_precision.pdf')
    plt.close(fig)

# fmt: on
