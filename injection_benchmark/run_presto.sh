#!/usr/bin/env bash
# 对一个注入目录执行 PRESTO 盲搜，按真值匹配并汇总各档探测率。
# 运行 bash run_presto.sh simdata/demo_raw8 [输出目录]
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data=${1:-${DATA_PATH:-"$here/simdata/demo_raw8"}}
output=${2:-${OUTPUT_DIR:-"$here/results/presto_$(basename "$data")"}}
scratch=${PRESTO_SCRATCH_ROOT:-"$output/scratch"}
gpus=${GPUS:-0}
workers=${WORKERS:-1}
dm_min=${DM_MIN:-100}
dm_max=${DM_MAX:-2000}
dm_step=${DM_STEP:-1}
threshold=${THRESHOLD:-3}

python -B "$here/presto_runtime/run_search.py" --data-path "$data" --output-root "$output" --scratch-root "$scratch" \
    --mode blind --gpu-ids "$gpus" --workers "$workers" --dm-min "$dm_min" --dm-max "$dm_max" \
    --dm-step "$dm_step" --threshold "$threshold" "${@:3}"
