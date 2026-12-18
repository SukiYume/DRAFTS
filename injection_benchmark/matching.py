# fmt: off

# 稀疏二分图最大基数最小代价一对一匹配：按连通分量拆解后用匈牙利算法求解，避免在大规模注入下分配整张稠密矩阵。
# 使用：evaluate_results.py、presto_runtime/run_search.py、presto_runtime/sweep_thresholds.py 调用本模块。

from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment


# 在合法边集上先最大化匹配数、再最小化总边权，返回 {left_idx: right_idx}
def maximum_cardinality_min_cost_matching(n_left, n_right, edges):

    if n_left < 0 or n_right < 0: raise ValueError(f'二分图顶点数不能为负：n_left={n_left}, n_right={n_right}')
    if n_left == 0 or n_right == 0 or not edges: return {}

    # 1. 构建去重后的合法边权表与双向邻接表
    edge_cost     = {}
    left_to_right = {}
    right_to_left = {}
    for left, right, cost in edges:
        left, right, cost = int(left), int(right), float(cost)
        if not (0 <= left < n_left and 0 <= right < n_right): raise IndexError(f'匹配边 ({left}, {right}) 越界')
        if not np.isfinite(cost): continue
        key = (left, right)
        if key not in edge_cost or cost < edge_cost[key]: edge_cost[key] = cost
        left_to_right.setdefault(left, set()).add(right)
        right_to_left.setdefault(right, set()).add(left)

    # 2. 按连通分量独立求解，每个左侧顶点附带一个高罚分虚设列以保证最大基数优先
    matched      = {}
    visited_left = set()
    for start_left in sorted(left_to_right):
        if start_left in visited_left: continue

        component_left, component_right = set(), set()
        queue = deque([('left', start_left)])
        while queue:
            side, vertex = queue.popleft()
            if side == 'left':
                if vertex in component_left: continue
                component_left.add(vertex)
                visited_left.add(vertex)
                queue.extend(('right', right) for right in left_to_right.get(vertex, ()))
            else:
                if vertex in component_right: continue
                component_right.add(vertex)
                queue.extend(('left', left) for left in right_to_left.get(vertex, ()))

        left_ids        = sorted(component_left)
        right_ids       = sorted(component_right)
        left_pos        = {vertex: index for index, vertex in enumerate(left_ids)}
        right_pos       = {vertex: index for index, vertex in enumerate(right_ids)}
        component_costs = [
            edge_cost[(left, right)]
            for left in left_ids for right in left_to_right.get(left, ())
            if right in component_right and (left, right) in edge_cost
        ]

        minimum         = min(component_costs)
        shift           = -minimum if minimum < 0 else 0.0
        maximum         = max(cost + shift for cost in component_costs)
        max_matches     = min(len(left_ids), len(right_ids))
        dummy_penalty   = (maximum + 1.0) * (max_matches + 1)
        invalid_penalty = dummy_penalty * (len(left_ids) + 2)

        cost_matrix                     = np.full((len(left_ids), len(right_ids) + len(left_ids)), invalid_penalty, dtype=np.float64)
        cost_matrix[:, len(right_ids):] = dummy_penalty
        for left in left_ids:
            for right in left_to_right.get(left, ()):
                key = (left, right)
                if right in right_pos and key in edge_cost: cost_matrix[left_pos[left], right_pos[right]] = edge_cost[key] + shift

        rows, columns = linear_sum_assignment(cost_matrix)
        for row, column in zip(rows, columns):
            if column >= len(right_ids): continue
            left, right = left_ids[int(row)], right_ids[int(column)]
            if (left, right) in edge_cost: matched[left] = right

    return matched

# fmt: on
