#!/usr/bin/env bash
# 扫描 FAST 背景，每张卡独立生成一组分片，所有进程成功后合并。
# 运行 bash generate.sh "0,1" [输出目录]
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
gpus=${1:-${GPUS:-0}}
output=${2:-${OUTPUT_DIR:-"$here/output"}}
name=${DATASET_NAME:-sim}
count=${COUNT:-240000}
seed=${SEED:-20261216}
shard_size=${SHARD_SIZE:-1000}
delete_shards=${DELETE_SHARDS:-1}
read -r -a roots <<< "${BACKGROUND_ROOTS:-/path/to/background_fits}"

[[ "$gpus" =~ ^[0-9]+(,[0-9]+)*$ && "$name" != *[/\\]* && "$delete_shards" =~ ^[01]$ ]] || { echo "请核对 GPUS=$gpus DATASET_NAME=$name DELETE_SHARDS=$delete_shards" >&2; exit 2; }
IFS=',' read -r -a cards <<< "$gpus"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for file in "$output/centernet_dataset_$name.h5" "$output/centernet_dataset_${name}_annotations.json"; do
    [[ ! -e "$file" ]] || { echo "输出已存在 $file" >&2; exit 1; }
done

# 1. 背景清单和物理采样参数由所有进程共用
python -B "$here/multiscale_dataset.py" --prepare --background-roots "${roots[@]}" --output "$output" --count "$count" --seed "$seed" --shard-size "$shard_size" "${@:3}"

# 2. 各进程按卡数轮转领取分片，任一失败均保留中间结果
pids=()
for slot in "${!cards[@]}"; do
    CUDA_VISIBLE_DEVICES="${cards[slot]}" python -B -u "$here/multiscale_dataset.py" --output "$output" --slot "$slot" --slots "${#cards[@]}" &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then exit 1; fi

# 3. 合并所有分片
args=(--output "$output" --dataset-name "$name")
if [[ "$delete_shards" == 1 ]]; then args+=(--delete-shards); fi
python -B "$here/finalize_multiscale.py" "${args[@]}"
