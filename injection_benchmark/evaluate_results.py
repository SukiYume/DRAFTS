# fmt: off

# 单批注入评估：读取 truth 与各 section 候选 -> 候选直径聚类成事件 -> 二分图最大基数最小代价匹配 -> 统计召回、误报并绘图。
#   1. 按 fits_stem 映射 0 基文件索引，将所有候选对齐到全局原始采样时间轴。
#   2. build_candidate_events 按 DM/时间直径上限聚类同源候选为事件，避免单链桥接；后续 recall 与误报均以事件为单位。
#   3. match_candidates 在源级容差内做全局一对一匹配（最大基数优先、归一化距离最小），未落入任何注入容差内的事件记为误报并归因到最近注入。
#   4. 导出 matches.csv、false_positives.csv、各参数分箱 recall、summary_metrics.json 及 recall 曲线与 fluence S/N-DM 热图。
# 输出：--output-dir 目录下的 CSV、JSON 与 PNG。
# 运行：python evaluate_results.py --truth truth_manifest.jsonl --candidates candidate_manifests --output-dir analysis

import re, csv, json, argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from matching import maximum_cardinality_min_cost_matching

# 源级关联容差宽于严格定位容差：相邻 DM chunk 命中计入 recall，同时单独记录 localized_within_tolerance
DEFAULT_SOURCE_DM_TOLERANCE = 60.0


# 单个检测事件：同一物理信号在不同频段/DM 块产生的多个候选聚类为一个事件
@dataclass
class CandidateEvent:

    event_id       : int
    representative : dict
    members        : list = field(default_factory=list)

    def add(self, cand):

        self.members.append(cand)
        if candidate_rank_key(cand) < candidate_rank_key(self.representative): self.representative = cand

    @property
    def size(self):

        return len(self.members)


# 按行读取真值或搜索记录
def read_jsonl(path):

    with path.open('r', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


# 写出格式化 JSON
def write_json(path, payload):

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')


# 按指定列写出 CSV
def write_csv(path, rows, fieldnames):

    path.parent.mkdir(parents=True, exist_ok=True)
    if not fieldnames: fieldnames = ['empty']
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, '') for key in fieldnames})


# 将目录或文件列表展开为去重排序后的候选 manifest JSONL 列表
def candidate_paths(paths):

    out = []
    for path in paths:
        if path.is_dir():
            out.extend(sorted(path.glob('**/*candidates*.jsonl')))
            out.extend(sorted(path.glob('**/candidate_manifest*.jsonl')))
        else:
            out.append(path)

    return sorted(set(out))


# 从文件名末尾 _NNNN 提取 FITS 文件编号
def file_number_from_stem(stem):

    match = re.search(r'_(\d+)$', stem)

    return int(match.group(1)) if match else None


# 真值文件的绝对编号与零基编号之差对整组观测相同
def infer_file_number_base(truth_rows):

    bases = {file_number_from_stem(row['output_file_stem']) - int(row['output_file_index']) for row in truth_rows}
    if len(bases) != 1: raise ValueError(f'真值中的 FITS 编号基准不唯一 {bases}')

    return bases.pop()


# 将候选 fits_stem 映射为 0 基 file_index
def candidate_file_index(row, file_number_base, stem_to_index):

    stem = str(row.get('fits_stem', ''))
    if stem in stem_to_index: return stem_to_index[stem]
    number = file_number_from_stem(stem)

    return None if number is None else number - file_number_base


# 事件代表候选排序键：分类分高、检测分高者优先
def candidate_rank_key(cand):

    return (-float(cand.get('classifier_score', 0.0) or 0.0), -float(cand.get('detector_score', 0.0) or 0.0), int(cand.get('candidate_index', 0) or 0))


# 判断两个候选是否在 DM 与全局采样容差内
def candidate_close(a, b, dm_tolerance, time_tolerance_samples):

    return (
        abs(float(a['pred_dm_pc_cm3']) - float(b['pred_dm_pc_cm3'])) <= dm_tolerance
        and abs(int(a['_pred_toa_global_raw_sample']) - int(b['_pred_toa_global_raw_sample'])) <= time_tolerance_samples
    )


# 将分类后候选聚类成事件，要求新成员与事件内全部已有成员均满足容差（直径约束，防单链桥接）
def build_candidate_events(candidates_with_global, dm_tolerance, time_tolerance_samples):

    events  = []
    ordered = sorted(candidates_with_global, key=lambda item: candidate_rank_key(item[1]))
    for index, cand in ordered:
        cand       = {**cand, '_candidate_index_global': index}
        compatible = [event for event in events if all(candidate_close(cand, member, dm_tolerance, time_tolerance_samples) for member in event.members)]
        matched    = min(
            compatible,
            key     = lambda event: (
                abs(float(cand['pred_dm_pc_cm3']) - float(event.representative['pred_dm_pc_cm3'])) / max(float(dm_tolerance), 1e-6)
                + abs(int(cand['_pred_toa_global_raw_sample']) - int(event.representative['_pred_toa_global_raw_sample'])) / max(int(time_tolerance_samples), 1)
            ),
            default = None,
        )
        if matched is None:
            events.append(CandidateEvent(event_id=len(events), representative=cand, members=[cand]))
        else:
            matched.add(cand)

    return events


# 返回单个事件与单条真值之间的最优成员级匹配 (rank, cand, dm_error, time_error_samples)，不满足返回 None
def event_match_to_truth(event, truth, dm_tolerance, time_tolerance_samples):

    truth_global = int(float(truth['highest_freq_toa_global_raw_sample']))
    best         = None
    for cand in event.members:
        dm_error           = float(cand['pred_dm_pc_cm3']) - float(truth['dm_pc_cm3'])
        time_error_samples = int(cand['_pred_toa_global_raw_sample']) - truth_global
        if abs(dm_error) > dm_tolerance or abs(time_error_samples) > time_tolerance_samples: continue
        rank = (
            abs(time_error_samples) / max(1, time_tolerance_samples)
            + abs(dm_error) / max(1e-6, dm_tolerance)
            - 0.05 * float(cand.get('classifier_score', 0.0) or 0.0)
        )
        if best is None or rank < best[0]: best = (rank, cand, dm_error, time_error_samples)

    return best


# 确保源级关联容差不窄于严格定位容差
def normalize_source_tolerances(dm_tolerance, time_tolerance_ms, source_dm_tolerance, source_time_tolerance_ms):

    source_dm   = dm_tolerance if source_dm_tolerance is None else source_dm_tolerance
    source_time = time_tolerance_ms if source_time_tolerance_ms is None else source_time_tolerance_ms

    return max(dm_tolerance, source_dm), max(time_tolerance_ms, source_time)


# 判断事件是否落在批内任意注入源的源级关联容差内
def event_near_any_truth(event, truth_rows, source_dm_tolerance, source_time_tolerance_ms):

    for truth in truth_rows:
        tol_samples = max(1, int(round(source_time_tolerance_ms / (float(truth['time_reso_seconds']) * 1e3))))
        if event_match_to_truth(event, truth, source_dm_tolerance, tol_samples) is not None: return True

    return False


# 将误报事件归因到最近注入源的物理参数 cell，供跨批 precision_proxy 热图使用
def annotate_false_positive_cell(cand, truth_rows):

    out = dict(cand)
    if not truth_rows: return out

    cand_time  = int(float(out.get('_pred_toa_global_raw_sample', 0)))
    cand_dm    = float(out.get('pred_dm_pc_cm3', 0.0))
    best_truth = None
    best_rank  = None
    for truth in truth_rows:
        time_reso_ms = float(truth['time_reso_seconds']) * 1e3
        dt_ms        = (cand_time - int(float(truth['highest_freq_toa_global_raw_sample']))) * time_reso_ms
        dm_error     = cand_dm - float(truth['dm_pc_cm3'])
        rank         = abs(dt_ms) / 1000.0 + abs(dm_error) / 100.0
        if best_rank is None or rank < best_rank:
            best_rank, best_truth, best_dt_ms, best_dm_error = rank, truth, dt_ms, dm_error

    if best_truth is None: return out
    out['assigned_injection_id']    = best_truth.get('injection_id', '')
    out['assigned_run_label']       = best_truth.get('run_label', '')
    out['assigned_quantization']    = best_truth.get('quantization', '')
    out['assigned_toa_delta_ms']    = best_dt_ms
    out['assigned_dm_delta_pc_cm3'] = best_dm_error
    for key in (
        'fluence_snr', 'dm_pc_cm3', 'width_ms_fwhm', 'bandwidth_mhz_fwhm',
        'scattering_ms_at_1ghz', 'scattering_ms_at_highest_freq',
        'center_freq_mhz', 'effective_channels_fwhm',
        'template_l2_norm', 'frequency_integrated_peak_snr', 'per_channel_peak_snr',
    ):
        out[f'assigned_{key}'] = best_truth.get(key, '')

    return out


# 执行候选事件聚类、truth-event 二分图全局匹配与误报提取，返回 (matches, false_positives, 事件总数)
def match_candidates(
    truth_rows, candidate_rows, dm_tolerance, time_tolerance_ms,
    event_dedup_dm_tolerance=None, event_dedup_time_tolerance_ms=None,
    source_dm_tolerance=None, source_time_tolerance_ms=None,
):

    source_dm_tol, source_time_ms = normalize_source_tolerances(dm_tolerance, time_tolerance_ms, source_dm_tolerance, source_time_tolerance_ms)

    # 1. 将所有候选对齐到全局原始采样时间轴
    stem_to_index          = {
        str(row['output_file_stem']): int(float(row['output_file_index']))
        for row in truth_rows
        if 'output_file_stem' in row and 'output_file_index' in row
    }
    file_number_base       = infer_file_number_base(truth_rows)
    n_time                 = int(float(truth_rows[0]['rows_per_file'])) * int(float(truth_rows[0]['nsblk'])) if truth_rows else 0
    candidates_with_global = []
    for index, cand in enumerate(candidate_rows):
        file_index = candidate_file_index(cand, file_number_base, stem_to_index)
        if file_index is None: raise ValueError(f'无法解析 FITS 编号 {cand["fits_stem"]}')
        enriched = {**cand, '_candidate_file_index': file_index, '_pred_toa_global_raw_sample': file_index * n_time + int(cand['pred_toa_raw_sample'])}
        candidates_with_global.append((index, enriched))

    # 2. 按事件直径容差聚类候选
    dt_scale_ms0       = float(truth_rows[0]['time_reso_seconds']) * 1e3 if truth_rows else 1.0
    event_dm_tol       = dm_tolerance if event_dedup_dm_tolerance is None else event_dedup_dm_tolerance
    event_time_ms      = time_tolerance_ms if event_dedup_time_tolerance_ms is None else event_dedup_time_tolerance_ms
    event_time_samples = max(1, int(round(event_time_ms / dt_scale_ms0)))
    candidate_events   = build_candidate_events(candidates_with_global, event_dm_tol, event_time_samples)

    # 3. 构建 truth-event 合法边并求解最大基数最小代价一对一匹配
    truths       = [dict(truth) for truth in truth_rows]
    match_edges  = []
    edge_payload = {}
    for truth_index, truth in enumerate(truths):
        dt_scale_ms        = float(truth['time_reso_seconds']) * 1e3
        source_tol_samples = max(1, int(round(source_time_ms / dt_scale_ms)))
        for event_index, event in enumerate(candidate_events):
            event_match = event_match_to_truth(event, truth, source_dm_tol, source_tol_samples)
            if event_match is None: continue
            rank, cand, dm_error, time_error_samples = event_match
            match_edges.append((truth_index, event_index, rank))
            edge_payload[(truth_index, event_index)] = (cand, dm_error, time_error_samples)

    assignments = maximum_cardinality_min_cost_matching(len(truths), len(candidate_events), match_edges)
    matches     = []
    for truth_index, truth in enumerate(truths):
        dt_scale_ms        = float(truth['time_reso_seconds']) * 1e3
        strict_tol_samples = max(1, int(round(time_tolerance_ms / dt_scale_ms)))
        event_index        = assignments.get(truth_index)
        if event_index is None:
            matches.append({
                **truth,
                'detected'                   : False,
                'event_id'                   : '',
                'event_size'                 : '',
                'candidate_index'            : '',
                'pred_dm_pc_cm3'             : '',
                'dm_error_pc_cm3'            : '',
                'pred_toa_raw_sample'        : '',
                'pred_toa_global_raw_sample' : '',
                'candidate_file_index'       : '',
                'toa_error_ms'               : '',
                'localized_within_tolerance' : '',
                'detector_score'             : '',
                'classifier_score'           : '',
                'frequency_split'            : '',
                'plot_path'                  : '',
            })
        else:
            event     = candidate_events[event_index]
            cand, dm_error, time_error_samples = edge_payload[(truth_index, event_index)]
            localized = abs(dm_error) <= dm_tolerance and abs(time_error_samples) <= strict_tol_samples
            matches.append({
                **truth,
                'detected'                   : True,
                'event_id'                   : event.event_id,
                'event_size'                 : event.size,
                'candidate_index'            : cand.get('candidate_index', ''),
                'pred_dm_pc_cm3'             : cand.get('pred_dm_pc_cm3', ''),
                'dm_error_pc_cm3'            : dm_error,
                'pred_toa_raw_sample'        : cand.get('pred_toa_raw_sample', ''),
                'pred_toa_global_raw_sample' : cand.get('_pred_toa_global_raw_sample', ''),
                'candidate_file_index'       : cand.get('_candidate_file_index', ''),
                'toa_error_ms'               : time_error_samples * dt_scale_ms,
                'localized_within_tolerance' : localized,
                'detector_score'             : cand.get('detector_score', ''),
                'classifier_score'           : cand.get('classifier_score', ''),
                'frequency_split'            : cand.get('frequency_split', ''),
                'plot_path'                  : cand.get('plot_path', ''),
            })

    # 4. 收集不靠近任何注入源的剩余事件作为误报
    false_positives = []
    for event in candidate_events:
        if event_near_any_truth(event, truth_rows, source_dm_tol, source_time_ms): continue
        row                            = annotate_false_positive_cell(event.representative, truth_rows)
        row['event_id']                = event.event_id
        row['event_size']              = event.size
        row['event_candidate_indices'] = ','.join(str(member.get('candidate_index', '')) for member in event.members)
        false_positives.append(row)

    return matches, false_positives, len(candidate_events)


# 按单个物理参数分箱统计 recall
def bin_summary(rows, key, bins):

    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        subset   = [
            row for row in rows
            if key in row and row.get(key, '') != ''
            and (lo <= float(row[key]) < hi or (hi == bins[-1] and lo <= float(row[key]) <= hi))
        ]
        detected = sum(1 for row in subset if row['detected'])
        total    = len(subset)
        out.append({'parameter': key, 'bin_low': lo, 'bin_high': hi, 'n_injected': total, 'n_detected': detected, 'recall': detected / total if total else ''})

    return out


# 绘制单参数分箱 recall 曲线
def plot_recall_curve(rows, key, bins, output, xlabel):

    summary = bin_summary(rows, key, bins)
    centers = [(row['bin_low'] + row['bin_high']) / 2.0 for row in summary]
    recall  = [np.nan if row['recall'] == '' else float(row['recall']) for row in summary]
    counts  = [row['n_injected'] for row in summary]

    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(centers, recall, marker='o', color='#1f77b4')
    for x, y, n in zip(centers, recall, counts):
        if np.isfinite(y): ax.text(x, min(1.03, y + 0.04), str(n), ha='center', va='bottom', fontsize=8)
    ax.set_ylim(-0.03, 1.08)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Recall')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


# 绘制 fluence S/N x DM 二维 recall 热图
def plot_fluence_snr_dm_heatmap(rows, output):

    fluence_snr_bins = [3, 5, 7, 10, 15, 22, 33, 50, 75, 100]
    dm_bins          = [100, 500, 1000, 1500, 2000]
    heat             = np.full((len(dm_bins) - 1, len(fluence_snr_bins) - 1), np.nan)
    counts           = np.zeros_like(heat, dtype=int)

    for i, dm_lo in enumerate(dm_bins[:-1]):
        dm_hi = dm_bins[i + 1]
        for j, snr_lo in enumerate(fluence_snr_bins[:-1]):
            snr_hi       = fluence_snr_bins[j + 1]
            subset       = [row for row in rows if dm_lo <= float(row['dm_pc_cm3']) <= dm_hi and snr_lo <= float(row['fluence_snr']) <= snr_hi]
            counts[i, j] = len(subset)
            if subset: heat[i, j] = sum(1 for row in subset if row['detected']) / len(subset)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    image   = ax.imshow(heat, origin='lower', vmin=0, vmax=1, cmap='viridis', aspect='auto')
    ax.set_xticks(range(len(fluence_snr_bins) - 1), [f'{fluence_snr_bins[i]}-{fluence_snr_bins[i + 1]}' for i in range(len(fluence_snr_bins) - 1)])
    ax.set_yticks(range(len(dm_bins) - 1), [f'{dm_bins[i]}-{dm_bins[i + 1]}' for i in range(len(dm_bins) - 1)])
    ax.set_xlabel('Injected fluence S/N (matched-filter sigma)')
    ax.set_ylabel('DM (pc cm$^{-3}$)')
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            label = 'n=0' if counts[i, j] == 0 else f'{heat[i, j]:.2f}\nn={counts[i, j]}'
            ax.text(j, i, label, ha='center', va='center', fontsize=8, color='white' if np.nan_to_num(heat[i, j]) < 0.6 else 'black')
    fig.colorbar(image, ax=ax, label='Recall')
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


# 执行单批评估与结果导出
def evaluate(args):

    # 1. 读取真值与候选并匹配
    source_dm_tolerance, source_time_tolerance_ms = normalize_source_tolerances(
        args.dm_tolerance, args.time_tolerance_ms,
        args.source_dm_tolerance, args.source_time_tolerance_ms,
    )
    truth_rows     = read_jsonl(args.truth)
    if not truth_rows: raise ValueError(f'真值清单为空 {args.truth}')
    paths = candidate_paths(args.candidates)
    if not paths: raise FileNotFoundError(f'缺少候选清单 {args.candidates}')
    candidate_rows = []
    for path in paths:
        for row in read_jsonl(path):
            candidate_rows.append({
                'candidate_index'     : len(candidate_rows),
                'fits_stem'           : Path(row['block_start_fits_path']).stem,
                'pred_toa_raw_sample' : row['toa_sample_from_block_start'],
                'pred_dm_pc_cm3'      : row['dm'],
                'detector_score'      : row['det_score'],
                'classifier_score'    : row['class_score'],
                'frequency_split'     : row['freq_slice'],
                'plot_path'           : row['jpg_path'],
            })

    matches, false_positives, candidate_event_count = match_candidates(
        truth_rows, candidate_rows, args.dm_tolerance, args.time_tolerance_ms,
        args.event_dedup_dm_tolerance, args.event_dedup_time_tolerance_ms,
        source_dm_tolerance, source_time_tolerance_ms,
    )
    detected  = sum(1 for row in matches if row['detected'])
    localized = sum(1 for row in matches if row.get('localized_within_tolerance') is True)
    total     = len(matches)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 2. 写出匹配明细与误报明细
    match_fields = [
        'injection_id', 'run_label', 'quantization', 'detected', 'fluence_snr', 'dm_pc_cm3',
        'width_ms_fwhm', 'bandwidth_mhz_fwhm', 'scattering_ms_at_1ghz', 'scattering_ms_at_highest_freq',
        'center_freq_mhz', 'effective_channels_fwhm', 'template_l2_norm', 'frequency_integrated_peak_snr',
        'per_channel_peak_snr', 'highest_freq_toa_file_raw_sample', 'highest_freq_toa_global_raw_sample',
        'event_id', 'event_size', 'pred_toa_raw_sample', 'pred_toa_global_raw_sample',
        'candidate_file_index', 'toa_error_ms', 'pred_dm_pc_cm3', 'dm_error_pc_cm3',
        'localized_within_tolerance', 'detector_score', 'classifier_score', 'frequency_split',
        'output_file_stem', 'plot_path',
    ]
    write_csv(args.output_dir / 'matches.csv', matches, match_fields)
    write_csv(args.output_dir / 'false_positives.csv', false_positives, sorted({key for row in false_positives for key in row}))

    # 3. 导出各参数分箱 recall 与曲线图
    bin_specs = {
        'fluence_snr'                   : ([3, 5, 7, 10, 15, 22, 33, 50, 75, 100], 'recall_by_fluence_snr.png', 'Injected fluence S/N (matched-filter sigma)'),
        'dm_pc_cm3'                     : ([100, 500, 1000, 1500, 2000], 'recall_by_dm.png', 'DM (pc cm$^{-3}$)'),
        'width_ms_fwhm'                 : ([0.5, 1, 2, 5, 10, 20], 'recall_by_width.png', 'Temporal FWHM (ms)'),
        'bandwidth_mhz_fwhm'            : ([50, 100, 170, 300, 500], None, None),
        'scattering_ms_at_1ghz'         : ([0, 0.03, 0.1, 0.3, 1, 3, 10, 20], 'recall_by_scattering_1ghz.png', 'Scattering at 1 GHz (ms)'),
        'scattering_ms_at_highest_freq' : ([0, 0.01, 0.03, 0.1, 0.3, 1, 3, 5], 'recall_by_scattering_highest_freq.png', 'Scattering at highest channel (ms)'),
        'per_channel_peak_snr'          : ([0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.5], 'recall_by_per_channel_peak_snr.png', 'Peak S/N per FWHM-band channel'),
    }
    bin_fields = ['parameter', 'bin_low', 'bin_high', 'n_injected', 'n_detected', 'recall']
    all_bins   = []
    for key, (bins, plot_name, xlabel) in bin_specs.items():
        rows = bin_summary(matches, key, bins)
        all_bins.extend(rows)
        write_csv(args.output_dir / f'recall_by_{key}.csv', rows, bin_fields)
        if plot_name: plot_recall_curve(matches, key, bins, args.output_dir / plot_name, xlabel)
    write_csv(args.output_dir / 'recall_by_parameter_bins.csv', all_bins, bin_fields)
    plot_fluence_snr_dm_heatmap(matches, args.output_dir / 'recall_heatmap_fluence_snr_dm.png')

    # 4. 写出单批指标汇总 JSON
    dm_errors  = [float(row['dm_error_pc_cm3']) for row in matches if row['detected']]
    toa_errors = [float(row['toa_error_ms']) for row in matches if row['detected']]
    ge10_total = sum(1 for row in matches if float(row['fluence_snr']) >= 10.0)
    ge10_det   = sum(1 for row in matches if float(row['fluence_snr']) >= 10.0 and row['detected'])
    ge20_total = sum(1 for row in matches if float(row['fluence_snr']) >= 20.0)
    ge20_det   = sum(1 for row in matches if float(row['fluence_snr']) >= 20.0 and row['detected'])

    summary = {
        'truth_count'                         : total,
        'candidate_count'                     : len(candidate_rows),
        'candidate_event_count'               : candidate_event_count,
        'detected_count'                      : detected,
        'recall'                              : detected / total if total else 0.0,
        'localized_within_tolerance_count'    : localized,
        'localized_within_tolerance_fraction' : localized / total if total else 0.0,
        'detected_count_fluence_snr_ge_10'    : ge10_det,
        'truth_count_fluence_snr_ge_10'       : ge10_total,
        'recall_fluence_snr_ge_10'            : ge10_det / max(1, ge10_total),
        'detected_count_fluence_snr_ge_20'    : ge20_det,
        'truth_count_fluence_snr_ge_20'       : ge20_total,
        'recall_fluence_snr_ge_20'            : ge20_det / max(1, ge20_total),
        'false_positive_count'                : len(false_positives),
        'false_positive_unit'                 : 'deduplicated_detection_event',
        'false_positive_definition'           : (
            'A post-classifier detection event is a false positive only if none of its '
            'slice/chunk candidates falls within the source-level DM/time association tolerance of any injected source.'
        ),
        'dm_tolerance_pc_cm3'                 : args.dm_tolerance,
        'time_tolerance_ms'                   : args.time_tolerance_ms,
        'source_dm_tolerance_pc_cm3'          : source_dm_tolerance,
        'source_time_tolerance_ms'            : source_time_tolerance_ms,
        'event_dedup_dm_tolerance_pc_cm3'     : args.dm_tolerance if args.event_dedup_dm_tolerance is None else args.event_dedup_dm_tolerance,
        'event_dedup_time_tolerance_ms'       : args.time_tolerance_ms if args.event_dedup_time_tolerance_ms is None else args.event_dedup_time_tolerance_ms,
        'dm_error_abs_median_pc_cm3'          : float(np.median(np.abs(dm_errors))) if dm_errors else None,
        'dm_error_abs_p90_pc_cm3'             : float(np.percentile(np.abs(dm_errors), 90)) if dm_errors else None,
        'toa_error_abs_median_ms'             : float(np.median(np.abs(toa_errors))) if toa_errors else None,
        'toa_error_abs_p90_ms'                : float(np.percentile(np.abs(toa_errors), 90)) if toa_errors else None,
    }
    write_json(args.output_dir / 'summary_metrics.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='匹配 DRAFTS 搜索候选与注入真值并统计召回、误差和误报')
    parser.add_argument('--truth', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, nargs='+', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dm-tolerance', type=float, default=25.0)
    parser.add_argument('--time-tolerance-ms', type=float, default=30.0)
    parser.add_argument('--source-dm-tolerance', type=float, default=DEFAULT_SOURCE_DM_TOLERANCE, help='源级关联 DM 容差，严格定位仍使用 --dm-tolerance')
    parser.add_argument('--source-time-tolerance-ms', type=float, default=None, help='源级关联时间容差 (ms)，默认等于 --time-tolerance-ms')
    parser.add_argument('--event-dedup-dm-tolerance', type=float, default=None, help='事件聚类 DM 容差，默认等于 --dm-tolerance')
    parser.add_argument('--event-dedup-time-tolerance-ms', type=float, default=None, help='事件聚类时间容差 (ms)，默认等于 --time-tolerance-ms')
    evaluate(parser.parse_args())

# fmt: on
