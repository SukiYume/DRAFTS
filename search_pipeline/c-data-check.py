# fmt: off

# FITS 数据快速检查：每 group_size 个 8-bit FITS 拼成一张时间–频率瀑布图，用于肉眼查看观测质量，不属于搜索流程。
#   1. 按 beam 收集 data_path 下的 FITS，每 group_size 个一组，末尾不足一组的文件不画。
#   2. 每组逐文件读取总强度，时间按 down_time_rate 个采样、频率按 512 个通道平均后横向拼接。
#   3. 横轴为相对首个文件起始 MJD 的秒数，纵轴为频率。
# 输出：save_path 下每组一张 首文件名_末文件名.jpg。
# 运行：python c-data-check.py 0（0 -> M01，1 -> M02 ...）；data_path 与 save_path 在底部配置。

import os, sys
from functools import partial
from multiprocessing import Pool

import numpy as np
from astropy.io import fits

import seaborn  # noqa: F401  导入时注册 mako 色表
import matplotlib.pyplot as plt


# 由 PSRFITS 主头的 STT_IMJD / STT_SMJD / STT_OFFS 计算文件起始 MJD
def get_fits_mjd(file_path):

    with fits.open(file_path) as f:
        header = f[0].header

    return header['STT_IMJD'] + (header['STT_SMJD'] + header['STT_OFFS']) / 24 / 60 / 60


# 读取一组 8-bit FITS，下采样后横向拼接并保存瀑布图。总强度的偏振取法与搜索代码相同：单偏振或 IQUV 取第 0 路，
# 其余取前两路。start_mjd 为整个观测首个文件的起始 MJD，横轴以它为零点；时间刻度使用本组最后一个文件的 TBIN
def process_group(file_paths, start_mjd, save_path, down_time_rate=64):

    downs = []
    for path in file_paths:
        with fits.open(path, memmap=True) as f:
            h = f[1].header
            if h['NBITS'] != 8: raise ValueError(f"{path}: NBITS={h['NBITS']}，c-data-check 只支持 8-bit 数据")
            npol      = h['NPOL']
            pol_count = 1 if npol == 1 or str(h.get('POL_TYPE', '')).strip().upper().startswith('IQUV') else 2
            data      = f[1].data['DATA'].reshape(-1, npol, h['NCHAN'])[:, :pol_count]
            downs.append(data.reshape(h['NAXIS2'] * h['NSBLK'] // down_time_rate, down_time_rate, pol_count, 512, h['NCHAN'] // 512).mean(axis=(1, 2, 4)))
    concat      = np.vstack(downs)
    first, last = os.path.basename(file_paths[0]), os.path.basename(file_paths[-1])
    time_start  = (get_fits_mjd(file_paths[0]) - start_mjd) * 24 * 3600

    plt.figure(figsize=(10, 2.5))
    plt.imshow(concat.T, cmap='mako', vmin=1, vmax=40, aspect='auto', origin='lower')
    plt.yticks(np.linspace(0, 512, 6), np.linspace(1000, 1500, 6).astype(int))
    plt.xticks(np.linspace(0, concat.shape[0], 6), np.round(np.linspace(0, concat.shape[0], 6) * down_time_rate * h['TBIN'] + time_start, 1))
    plt.ylabel('Frequency (MHz)')
    plt.xlabel('Time (s)')
    plt.savefig(os.path.join(save_path, f'{first[:-5]}_{last[:-5]}.jpg'), dpi=200, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':

    # 1. 配置：命令行参数是 beam 序号（0 -> M01），不带参数时检查 M01
    beam       = int(sys.argv[1]) + 1 if len(sys.argv) > 1 else 1
    group_size = 5
    data_path  = '/path/to/observations/source/date/'
    save_path  = './DataCheck_Plots/'
    os.makedirs(save_path, exist_ok=True)

    # 2. 收集该 beam 的 FITS，每 group_size 个一组；横轴零点为首个文件的起始 MJD
    fits_files = sorted(os.path.join(data_path, name) for name in os.listdir(data_path) if name.endswith('.fits') and f'M{beam:02d}' in name)
    start_mjd  = get_fits_mjd(fits_files[0])
    groups     = [fits_files[i:i + group_size] for i in range(0, len(fits_files) - group_size + 1, group_size)]

    # 3. 8 个进程逐组画图
    with Pool(8) as pool:
        pool.map(partial(process_group, start_mjd=start_mjd, save_path=save_path), groups)

# fmt: on
