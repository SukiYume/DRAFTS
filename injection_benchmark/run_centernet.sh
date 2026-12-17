#!/usr/bin/env bash
# 对一个含 FITS 和真值清单的注入目录执行两阶段搜索和事件评估。
# 运行 bash run_centernet.sh simdata/demo_raw8 [输出目录]
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data=${1:-${DATA_PATH:-"$here/simdata/demo_raw8"}}
label=${RUN_LABEL:-$(basename "$data")}
output=${2:-${OUTPUT_DIR:-"$here/results/centernet_$label"}}
truth=${TRUTH:-"$data/truth_manifest.jsonl"}
gpus=${GPUS:-0}
detector=${DETECTOR_CKPT:-models/object_best_model_centernet_conv_tiny_ema_v10.pth}
classifier=${CLASSIFIER_CKPT:-models/binary_best_model_conv_small_ema.pth}
det_prob=${DET_PROB:-0.30}
class_threshold=${CLASS_THRESHOLD:-0.5}
dm_min=${DM_MIN:-0}
dm_range=${DM_RANGE:-2048}
dm_step=${DM_STEP:-0.5}
time_factor=${TIME_FACTOR:-8}
block_size=${BLOCK_SIZE:-4096}

[[ -s "$truth" ]] || { echo "缺少真值清单 $truth" >&2; exit 1; }
IFS=',' read -r -a cards <<< "$gpus"
python -B "$here/launch_search.py" --data-path "$data" --output-root "$output" --run-label "$label" \
    --gpu-num "${#cards[@]}" --gpu-ids "$gpus" --detector-ckpt "$detector" --classifier-ckpt "$classifier" \
    --det-prob "$det_prob" --class-threshold "$class_threshold" --time-factor "$time_factor" --block-size "$block_size" \
    --dm-min "$dm_min" --dm-range "$dm_range" --dm-step "$dm_step" --no-save-npy --no-save-plot
python -B "$here/evaluate_results.py" --truth "$truth" --candidates "$output/candidate_manifests" --output-dir "$output/analysis"
