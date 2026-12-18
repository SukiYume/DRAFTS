# fmt: off

# 本文件与 search_pipeline/centernet_eval.py、injection_benchmark/search_runtime/centernet_eval.py 逐字相同，修改时同步三处。
# CenterNet 输出解码与基于中心欧氏距离的 P / R / F1 / 中心偏差评估。
#   1. decode_centernet_outputs：heatmap 3x3 峰值检测 -> 每图 topk -> 加亚像素 offset 乘 stride 回原图坐标。
#   2. greedy_match / match_batch：按中心欧氏距离 <= dist_thr 与最近未占用 GT 匹配。
#   3. summarize_metrics：在召回优先的工作点统计 P / R / F1 与中心偏差分位数，给出择优总分 score。
# 使用：centernet_train.py、centernet_infer.py 与搜索流水线调用本模块。

import numpy as np

import torch
import torch.nn.functional as F

# 择优总分权重：检测阶段漏检不可恢复、误报可交给分类器过滤，因此工作点偏重召回并兼顾 p90 中心精度
RECALL_WEIGHT         = 0.50
PRECISION_WEIGHT      = 0.20
CENTER_QUALITY_WEIGHT = 0.30


# 将模型原始输出解码为每图 (scores, centers)，centers 已乘 down_ratio 还原到原图坐标；无检测时为 (None, None)
@torch.no_grad()
def decode_centernet_outputs(outputs, conf_thr=0.1, topk=100, down_ratio=4):

    # 1. 3x3 max-pool 峰值检测（heatmap NMS）
    hm = torch.sigmoid(outputs['hm'])
    hm = hm * (F.max_pool2d(hm, 3, stride=1, padding=1) == hm).float()

    # 2. 每图取 topk 峰值并叠加亚像素 offset，乘 stride 还原原图坐标
    b, _, h, w   = hm.shape
    scores, inds = torch.topk(hm.view(b, -1), min(topk, h * w))
    c            = outputs['offset'].shape[1]
    flat         = outputs['offset'].permute(0, 2, 3, 1).contiguous().view(b, h * w, c)
    offsets      = flat.gather(1, inds.unsqueeze(2).expand(b, inds.size(1), c))
    xs           = ((inds % w).float() + offsets[..., 0]) * down_ratio
    ys           = ((inds // w).float() + offsets[..., 1]) * down_ratio

    # 3. 整批一次拷回 CPU，按 conf_thr 过滤
    keep    = (scores > conf_thr).cpu().numpy()
    scores  = scores.cpu().numpy()
    centers = torch.stack([xs, ys], dim=2).cpu().numpy()

    return [(scores[i][keep[i]], centers[i][keep[i]]) if keep[i].any() else (None, None) for i in range(b)]


# 单图贪心匹配：按预测顺序匹配距离 <= dist_thr 的最近未占用 GT，返回 (tp[n_pred], matched_dist[n_pred])
def greedy_match(dist_matrix, dist_thr):

    n_pred, n_gt = dist_matrix.shape
    tp           = np.zeros(n_pred, dtype=np.float32)
    matched_dist = np.full(n_pred, np.nan, dtype=np.float32)
    if n_pred == 0 or n_gt == 0: return tp, matched_dist

    available = np.ones(n_gt, dtype=bool)
    for pi in np.flatnonzero(dist_matrix.min(axis=1) <= dist_thr):
        available_gt = np.flatnonzero(available)
        if available_gt.size == 0: break
        gi   = int(available_gt[np.argmin(dist_matrix[pi, available_gt])])
        best = float(dist_matrix[pi, gi])
        if best <= dist_thr: tp[pi], matched_dist[pi], available[gi] = 1.0, best, False

    return tp, matched_dist


# 将一个 batch 的解码结果逐图与 GT 中心匹配，返回每图 (tp, dist, scores)；无预测为 None
def match_batch(decoded, gt_centers_list, dist_thr):

    matches = []
    for (scores, centers), gt_centers in zip(decoded, gt_centers_list):
        gt_centers = gt_centers.cpu().numpy()
        if scores is None:
            matches.append(None)
        elif len(gt_centers) > 0:
            matches.append((*greedy_match(np.sqrt(((centers[:, None, :] - gt_centers[None, :, :]) ** 2).sum(axis=2)), dist_thr), scores))
        else:
            matches.append((np.zeros(len(centers), dtype=np.float32), np.full(len(centers), np.nan, dtype=np.float32), scores))

    return matches


# 汇总整集匹配结果，在召回优先工作点上计算 P / R / F1 / 中心偏差分位数与择优分数 score
def summarize_metrics(matches, total_gt, dist_thr):

    # 1. 构造按置信度降序的整集 PR 曲线
    worst = {
        'mean_center_dist' : float(dist_thr),
        'p50_center_dist'  : float(dist_thr),
        'p90_center_dist'  : float(dist_thr),
        'p95_center_dist'  : float(dist_thr),
        'center_quality'   : 0.0,
    }
    if not matches or total_gt == 0:
        return {'f1': 0.0, 'f1_conf': 0.0, 'precision': 0.0, 'recall': 0.0, **worst, 'score': 0.0, 'dist_thr': float(dist_thr)}

    tp, dist, conf = (np.concatenate(column) for column in zip(*matches))
    order          = np.argsort(-conf)
    tp, dist, conf = tp[order], dist[order], conf[order]
    cum_tp         = np.cumsum(tp)
    cum_fp         = np.cumsum(1 - tp)
    recall         = cum_tp / total_gt
    precision      = cum_tp / (cum_tp + cum_fp + 1e-8)
    f1             = 2 * precision * recall / (precision + recall + 1e-8)

    # 2. 在召回优先工作点上统计中心偏差并计算最终择优总分
    best     = int(np.argmax(RECALL_WEIGHT * recall + PRECISION_WEIGHT * precision))
    selected = dist[:best + 1]
    selected = selected[~np.isnan(selected)]
    if selected.size:
        p50, p90, p95 = (float(np.percentile(selected, q)) for q in (50, 90, 95))
        worst         = {
            'mean_center_dist': float(np.mean(selected)),
            'p50_center_dist': p50, 'p90_center_dist': p90, 'p95_center_dist': p95,
            'center_quality': max(0.0, 1.0 - p90 / float(dist_thr)),
        }

    precision_v, recall_v = float(precision[best]), float(recall[best])
    score                 = RECALL_WEIGHT * recall_v + PRECISION_WEIGHT * precision_v + CENTER_QUALITY_WEIGHT * worst['center_quality']

    return {
        'f1': float(f1[best]), 'f1_conf': float(conf[best]), 'precision': precision_v, 'recall': recall_v,
        **worst, 'score': score, 'dist_thr': float(dist_thr),
    }

# fmt: on
