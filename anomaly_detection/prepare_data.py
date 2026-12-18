# fmt: off

# PSRFITS 切片预处理：扫描 FITS 文件 → 平均偏振与频率 → 多倍率时间下采样 → 1%–99% 分位归一化 → 写入 HDF5。
#   1. 递归展开输入路径、目录与通配符，去重并排序得到 FITS 列表。
#   2. 每个 FITS 取前两路偏振均值，将频率轴平均到 512 通道，再按各时间倍率切出 (512, 512) 切片并归一化到 [0, 1]。
#   3. 全部写入同目录临时文件，全部完成后再原子替换为目标 HDF5，避免半成品残留。
# 输出：--output 指定的 HDF5 文件（默认当前目录 down_data_<timestamp>.h5），含 images/names/down_time/slice_idx。
# 运行：python prepare_data.py /path/to/fits --output train.h5 --down_times 8 16 32 64 128 256 --num_workers 8

import os, glob, argparse, tempfile, warnings
import multiprocessing as mp
from contextlib import ExitStack
from datetime import datetime

import h5py
import numpy as np
from astropy.io import fits
from tqdm import tqdm

IMAGE_SIZE         = 512
FITS_SUFFIXES      = {'.fit', '.fits'}
DEFAULT_DOWN_TIMES = (8, 16, 32, 64, 128, 256)


# 读取单个 PSRFITS 的 SUBINT 表，平均前两路偏振，返回 (时间, 频率) float32 数组
def load_fits_file(file_name):

    try:
        import fitsio
        table, header = fitsio.read(file_name, ext=1, header=True)
    except (ImportError, OSError, RuntimeError):
        with fits.open(file_name, memmap=False) as hdus:
            if len(hdus) < 2 or hdus[1].data is None: raise ValueError(f'FITS SUBINT 表无数据：{file_name}') from None
            header = hdus[1].header
            table  = hdus[1].data

    try:
        n_time = int(header['NAXIS2']) * int(header['NSBLK'])
        n_pol  = int(header['NPOL'])
        n_chan = int(header['NCHAN'])
        data   = table['DATA'].reshape(n_time, n_pol, n_chan)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f'PSRFITS DATA 布局异常：{file_name}') from error

    return data[:, :min(2, n_pol), :].mean(axis=1, dtype=np.float32)


# 用有限值中位数替换非有限像素，再按 1%–99% 分位数裁剪并线性缩放到 [0, 1]
def preprocess_slice(data2d):

    data = np.asarray(data2d, dtype=np.float32).copy()
    if data.ndim != 2: raise ValueError(f'期望二维切片，当前形状 {data.shape}')

    finite = np.isfinite(data)
    if not finite.any(): raise ValueError('切片中不含任何有限数值')
    if not finite.all(): data[~finite] = np.median(data[finite])

    lower, upper = np.percentile(data, [1, 99])
    if upper <= lower: return np.zeros_like(data, dtype=np.float32)

    data = np.clip(data, lower, upper)
    data = (data - lower) / (upper - lower)

    return data.astype(np.float32, copy=False)


# 将单个 FITS 的 (时间, 频率) 数据压缩到 512 频段，并按各时间倍率生成归一化 (N, 512, 512) 切片列表
def processing_fits_to_slices(data, down_time_list):

    data = np.asarray(data)
    if data.ndim != 2: raise ValueError(f'期望 (时间, 频率) 二维数据，当前形状 {data.shape}')

    factors = np.asarray(list(down_time_list), dtype=np.int32).reshape(-1)
    if factors.size == 0 or np.any(factors <= 0): raise ValueError('down_time_list 必须全部为正整数')
    factors = np.unique(factors)

    n_time, n_frequency = data.shape
    if n_frequency < IMAGE_SIZE or n_frequency % IMAGE_SIZE: raise ValueError(f'频率通道数 {n_frequency} 不能被 {IMAGE_SIZE} 整除')

    data_512 = data.reshape(n_time, IMAGE_SIZE, n_frequency // IMAGE_SIZE).mean(axis=2, dtype=np.float32)

    output = []
    for raw_factor in factors:
        factor            = int(raw_factor)
        samples_per_slice = factor * IMAGE_SIZE
        usable_time       = n_time // samples_per_slice * samples_per_slice
        if usable_time == 0: continue

        downsampled = data_512[:usable_time].reshape(usable_time // factor, factor, IMAGE_SIZE).mean(axis=1, dtype=np.float32)
        slices      = downsampled.reshape(-1, IMAGE_SIZE, IMAGE_SIZE)
        for index in range(slices.shape[0]):
            slices[index] = preprocess_slice(slices[index])
        output.append((factor, slices.astype(np.float32, copy=False)))

    return output


# 从文件、目录或通配符参数中递归收集所有 .fit/.fits 文件，返回去重排序后的绝对路径列表
def collect_fits_files(paths):

    if isinstance(paths, (str, os.PathLike)): paths = [paths]

    files = []
    for raw_path in paths:
        path = os.fspath(raw_path)
        if os.path.isdir(path):
            files.extend(candidate for candidate in glob.glob(os.path.join(path, '**', '*'), recursive=True) if os.path.isfile(candidate))
        elif any(character in path for character in '*?['):
            files.extend(glob.glob(path, recursive=True))
        else:
            files.append(path)

    return sorted({os.path.abspath(path) for path in files if os.path.isfile(path) and os.path.splitext(path)[1].lower() in FITS_SUFFIXES})


# 子进程入口：读取并切分单个 FITS 文件，异常时返回错误文本供主进程汇总记录
def process_one_fits(args):

    file_path, down_time_list = args
    try:
        slices_list   = processing_fits_to_slices(load_fits_file(file_path), down_time_list)
        images_blocks = []
        names_blocks  = []
        down_blocks   = []
        index_blocks  = []

        for down_time, images in slices_list:
            count = images.shape[0]
            if count == 0: continue
            images_blocks.append(images)
            names_blocks.append(np.full((count, 1), file_path, dtype=object))
            down_blocks.append(np.full((count, 1), down_time, dtype=np.int32))
            index_blocks.append(np.arange(count, dtype=np.int32).reshape(count, 1))

        if not images_blocks: return file_path, None, None, None, None, None

        return (
            file_path, np.concatenate(images_blocks).astype(np.float32, copy=False),
            np.vstack(names_blocks), np.vstack(down_blocks), np.vstack(index_blocks), None,
        )
    except Exception as error:
        return file_path, None, None, None, None, repr(error)


# 在新建的 HDF5 文件中初始化可扩展的 4 个核心数据集
def create_h5_datasets(h5_file):

    h5_file.create_dataset(
        'images', shape=(0, IMAGE_SIZE, IMAGE_SIZE), maxshape=(None, IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32, chunks=(1, IMAGE_SIZE, IMAGE_SIZE),
        compression='gzip', compression_opts=4, shuffle=True,
    )
    h5_file.create_dataset('names', shape=(0, 1), maxshape=(None, 1), dtype=h5py.string_dtype(encoding='utf-8'), chunks=(1024, 1))
    for name in ('down_time', 'slice_idx'):
        h5_file.create_dataset(name, shape=(0, 1), maxshape=(None, 1), dtype=np.int32, chunks=(1024, 1))


# 将单个 FITS 生成的切片批次追加写入 HDF5
def append_to_h5(h5_file, images, names, down_time, slice_idx):

    count = images.shape[0]
    if count == 0: return

    start = h5_file['images'].shape[0]
    end   = start + count
    for key in ('images', 'names', 'down_time', 'slice_idx'):
        h5_file[key].resize((end, *h5_file[key].shape[1:]))

    h5_file['images'][start:end]    = images
    h5_file['names'][start:end]     = names
    h5_file['down_time'][start:end] = down_time
    h5_file['slice_idx'][start:end] = slice_idx


# 批量转换 FITS 为统一 HDF5，返回 (输出路径, 实际倍率数组, 实际进程数)
def build_h5_from_fits_paths(fits_paths, out_h5_path=None, down_time_list=DEFAULT_DOWN_TIMES, num_workers=None):

    # 1. 校验输入与配置
    files = collect_fits_files(fits_paths)
    if not files: raise FileNotFoundError('未找到任何 FITS 文件')

    factors = np.asarray(list(down_time_list), dtype=np.int32).reshape(-1)
    if factors.size == 0 or np.any(factors <= 0): raise ValueError('down_time_list 必须全部为正整数')
    factors = np.unique(factors)

    if num_workers is None: num_workers = min(mp.cpu_count(), 8, len(files))
    num_workers = int(num_workers)
    if num_workers <= 0: raise ValueError(f'num_workers 必须为正整数，当前 {num_workers}')
    num_workers = min(num_workers, len(files))

    if out_h5_path is None: out_h5_path = f'down_data_{datetime.now().strftime("%Y%m%d_%H%M%S")}.h5'
    out_h5_path   = os.path.abspath(out_h5_path)
    output_parent = os.path.dirname(out_h5_path)
    os.makedirs(output_parent, exist_ok=True)

    # 2. 并行切片并写入同目录临时 HDF5，完成后原子替换目标文件
    descriptor, temporary_path = tempfile.mkstemp(prefix=f'.{os.path.basename(out_h5_path)}.', suffix='.tmp', dir=output_parent)
    os.close(descriptor)
    errors = []
    tasks  = [(path, factors) for path in files]

    try:
        with h5py.File(temporary_path, 'w') as h5_file:
            create_h5_datasets(h5_file)
            with ExitStack() as stack:
                if num_workers == 1:
                    results = map(process_one_fits, tasks)
                else:
                    pool    = stack.enter_context(mp.get_context('spawn').Pool(processes=num_workers))
                    results = pool.imap(process_one_fits, tasks)

                for file_path, images, names, down_time, slice_idx, error in tqdm(results, total=len(tasks), desc='Processing FITS', ncols=100, ascii=True):
                    if error is not None:
                        errors.append((file_path, error))
                    elif images is not None:
                        append_to_h5(h5_file, images, names, down_time, slice_idx)

            sample_count                     = h5_file['images'].shape[0]
            h5_file.attrs['down_time_list']  = factors
            h5_file.attrs['num_workers']     = num_workers
            h5_file.attrs['num_input_files'] = len(files)
            h5_file.attrs['num_errors']      = len(errors)
            if errors:
                h5_file.attrs['error_examples'] = np.array([f'{path} :: {error}' for path, error in errors[:50]], dtype=h5py.string_dtype('utf-8'))

        if sample_count == 0: raise ValueError(f'从 {len(files)} 个 FITS 文件未生成任何切片；失败 {len(errors)} 个')
        os.replace(temporary_path, out_h5_path)
    finally:
        if os.path.exists(temporary_path): os.remove(temporary_path)

    if errors: warnings.warn(f'已跳过 {len(errors)}/{len(files)} 个异常 FITS 文件，详情见 HDF5 属性', stacklevel=2)

    return out_h5_path, factors, num_workers


if __name__ == '__main__':

    # 1. 解析命令行参数
    parser = argparse.ArgumentParser(description='将 PSRFITS 观测文件转换为归一化 (512, 512) 时频图 HDF5 切片')
    parser.add_argument('fits_paths', nargs='+', help='FITS 文件、目录或通配符')
    parser.add_argument('--output', default=None, help='输出 HDF5 路径')
    parser.add_argument('--down_times', type=int, nargs='+', default=list(DEFAULT_DOWN_TIMES), help='时间下采样倍率列表')
    parser.add_argument('--num_workers', type=int, default=None, help='并行读取进程数')
    args = parser.parse_args()

    # 2. 执行转换并打印摘要
    output_path, used_factors, worker_count = build_h5_from_fits_paths(
        args.fits_paths, out_h5_path=args.output,
        down_time_list=args.down_times, num_workers=args.num_workers,
    )
    print(f'Saved: {output_path}')
    print(f'down_time_list: {used_factors.tolist()}')
    print(f'num_workers: {worker_count}')

# fmt: on
