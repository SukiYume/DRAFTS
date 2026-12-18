# fmt: off

# 合并多尺度分片并导出按帧索引的标注字典。
#   1. 顺序复制压缩图像块，平移图像和场景编号，提取源文件名。
#   2. 发布完整 H5 与 JSON 后按需清理本次分片。
# 输出：OUT/centernet_dataset_NAME.h5 和 OUT/centernet_dataset_NAME_annotations.json。
# 运行：python finalize_multiscale.py --output OUT --dataset-name sim

import json, argparse
from pathlib import Path

import h5py
import numpy as np

if __name__ == '__main__':

    # 1. 核对分片与目标路径
    parser = argparse.ArgumentParser(description='合并多尺度训练图与按帧标注')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset-name', default='sim')
    parser.add_argument('--delete-shards', action='store_true')
    args = parser.parse_args()
    if not args.dataset_name or '/' in args.dataset_name or '\\' in args.dataset_name: parser.error(f'需要单个数据集名称，当前 {args.dataset_name!r}')
    folder        = args.output / 'shards'
    manifest_path = folder / 'manifest.json'
    manifest      = json.loads(manifest_path.read_text(encoding='utf-8'))
    n             = manifest['count']
    paths         = [folder / f'shard_{i:06d}.h5' for i in range(len(manifest['shards']))]
    missing       = [path.name for path in paths if not path.is_file()]
    if missing: raise FileNotFoundError(f'缺少 {len(missing)} 个分片 {missing[:20]}')
    if sum(manifest['shards']) != n: raise ValueError(f'分片总数与图像数 {n} 不符')

    stem        = f'centernet_dataset_{args.dataset_name}'
    destination = args.output / f'{stem}.h5'
    json_dest   = args.output / f'{stem}_annotations.json'
    partial     = destination.with_suffix('.h5.partial')
    json_part   = json_dest.with_suffix('.json.partial')
    for path in (destination, json_dest):
        if path.exists(): raise FileExistsError(f'输出已存在 {path}')

    # 2. 每个场景在分片内以首帧编号分组，加分片偏移后全局唯一
    offset, annotations, labels = 0, [], {}
    with h5py.File(partial, 'w') as out:
        images    = out.create_dataset('images', (n, 512, 512), dtype='float16', chunks=(1, 512, 512), compression='gzip', compression_opts=1)
        slices    = out.create_dataset('original_slice', (n,), dtype='int32')
        sources   = out.create_dataset('original_path', (n,), dtype=h5py.string_dtype('utf-8'))
        filenames = out.create_dataset('original_filename', (n,), dtype=h5py.string_dtype('utf-8'))
        for path, count in zip(paths, manifest['shards']):
            with h5py.File(path, 'r') as source:
                frames = source['images']
                if (
                    frames.shape != (count, 512, 512) or frames.dtype != images.dtype
                    or frames.chunks != images.chunks
                    or frames.compression != 'gzip' or frames.compression_opts != 1
                ):
                    raise ValueError(f'分片图像格式不符 {path}')
                for index in range(count):
                    mask, data = frames.id.read_direct_chunk((index, 0, 0))
                    images.id.write_direct_chunk((offset + index, 0, 0), data, filter_mask=mask)

                batch            = slice(offset, offset + count)
                paths_in_shard   = source['original_path'].asstr()[:]
                sources[batch]   = paths_in_shard
                filenames[batch] = [Path(name).name for name in paths_in_shard]
                slices[batch]    = source['original_slice'][:] + offset
                boxes            = source['annotations'][:]
                if not np.array_equal(np.unique(boxes[:, 0]), np.arange(count)): raise ValueError(f'分片标注缺帧或越界 {path}')
                boxes[:, 0] += offset
                annotations.append(boxes)
                for index, *box in boxes.tolist(): labels.setdefault(str(int(index)), []).append(box)
            offset += count
        out.create_dataset('annotations', data=np.concatenate(annotations), dtype='float32')

    # 3. 两份文件均写完后发布，只移除本次清单中的分片
    with json_part.open('w', encoding='utf-8') as output: json.dump(labels, output, separators=(',', ':'), allow_nan=False)
    json_part.rename(json_dest)
    partial.rename(destination)
    if args.delete_shards:
        for path in paths: path.unlink()
        manifest_path.unlink()
        folder.rmdir()
    print(json.dumps(dict(path=str(destination), annotations_json=str(json_dest), images=n, rows=sum(map(len, annotations)))))

# fmt: on
