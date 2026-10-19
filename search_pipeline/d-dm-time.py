# fmt: off
"""固定 DM 单脉冲搜索：原始分辨率 GPU 消色散 + 多倍率下采样 + binary 分类。

每个输入块的数据流：
  1. 读盘：检索文件至少覆盖最大倍率的一张 512 点图像，读取范围再向后覆盖色散余量；后台线程只读原始整数，
     与下一输入块重叠的文件解码后缓存在显存
  2. 解码：原始整数上传后在 GPU 上解包，并按 NPOL/POL_TYPE 合成 uint16 总强度（读取代码与 core 相同）
  3. 消色散：融合 kernel 按细通道原始采样时移取值，平均到公共倍率（各倍率的最大公约数）和 512 个 coarse channel，
     并除以合成的偏振数得到单偏振量级；观测末尾不足的部分用末尾统计量生成的噪声补齐
  4. 分类：各倍率从公共结果再做整数倍时间平均，按图预处理后分批送 binary 分类器；峰值落在补齐段的块不作候选
  5. 保存：命中块的归一化图像写为 NPY，并画 profile 与时频图 JPG，目录为 save_base/source/CalData/date/beam/倍率/

性能设计：
  * 原始输入、重叠文件和公共消色散结果常驻显存；CuPy ↔ PyTorch 经 DLPack 零拷贝
  * 每个输入块只消色散一次，多倍率共用；分类分批进行，只有分数、命中编号和命中图像复制回 CPU

运行：CUDA_VISIBLE_DEVICES=0 python d-dm-time.py 0
使用前设置底部的观测路径、DM、section 数和模型路径。
"""

import os, re, sys, traceback
import numpy as np
import cupy as cp
from pathlib import Path
from astropy.io import fits
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor

import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib import gridspec
plt.style.use('default')
sns.set_color_codes()

import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
# 读取后的计算全在 GPU 上，本脚本要求 CUDA。
device = torch.device('cuda')

from binary_model import build_binary_model

# 1. 配置 -------------------------------------------------------------------------------------

@dataclass
class ProcessConfig:
    """固定 DM 搜索配置。DM 为物理单位 pc cm^-3，只支持非负值。"""

    DM: float                              = 273.5  # 消色散使用的 DM
    prob: float                            = 0.6    # binary 正类概率不低于该值的块记为命中
    section_num: int                       = 32     # 切分任务的逻辑 section 总数（s-pbsspt.py 读取主配置中的同名字面量）
    down_sampling_rate_list: tuple         = (8,)   # 消色散后的时间下采样倍率，可设多个
    classifier_batch_size: int             = 16     # 每批分类的图像数，控制峰值显存
    fits_prefetch_workers: int             = 2      # FITS 读取线程数兼预读深度；0 为同步读取

# 2. 路径聚合与 section 分配 ------------------------------------------------------------------

# 以下 EXCLUDED_NAME_TAGS 与两个 organize 函数在 d-center-binary-gate.py、d-dm-time.py、c-manifest-build.py 中逐字相同，修改时同步。
# 文件名含这些标记的 FITS 不参与搜索。
EXCLUDED_NAME_TAGS = ('_N_', '_W_', '_F_')


def organize_file_lists(data_path, beam_filter=None):
    """按 source/date/beam 聚合 data_path 下的 FITS；目录内没有 FITS 时逐个子目录递归。"""

    path     = Path(data_path)
    all_fits = sorted(item.name for item in path.iterdir()
                      if item.is_file() and item.suffix == '.fits' and not item.name.startswith('.')
                      and not any(tag in item.name for tag in EXCLUDED_NAME_TAGS))
    if not all_fits:
        subdirs = sorted(item for item in path.iterdir() if item.is_dir())
        return [task for subdir in subdirs for task in organize_file_lists(subdir, beam_filter)]

    beam_match = {name: re.search(r'-(M\d{2})_', name) for name in all_fits}
    all_fits   = [name for name in all_fits if beam_match[name]]
    if len(all_fits) < len(beam_match):
        print(f'[organize] {path}: 跳过 {len(beam_match) - len(all_fits)} 个无 -Mxx_ beam 标识的 FITS')
    beams = sorted({beam_match[name].group(1) for name in all_fits})
    if beam_filter and beam_filter != 'all':
        beams = [beam_filter] if beam_filter in beams else []
    # all_fits 已按文件名排序，各 beam 的文件列表保持该顺序。
    source, date = path.parent.name, path.name

    return [(f'{source}_{date}_{beam}', [str(path / name) for name in all_fits if beam in name],
             {'source': source, 'date': date, 'beam': beam}) for beam in beams]


def organize_file_lists_from_roots(data_paths, beam_filter=None):
    """从任意层级的输入路径收集任务。输入路径不是 source 或 date 目录时，identifier 加路径名前缀以区分数据根；info 记录
    root，以及该任务的 FITS 是否直接位于输入路径下（direct_fits，决定唯一的任务能否按文件切分）。"""

    tasks = []
    for data_path in data_paths:
        root   = Path(data_path).name
        tasks += [(identifier if root in (info['source'], info['date']) else f'{root}_{identifier}', files,
                   {**info, 'root': root, 'direct_fits': Path(files[0]).parent == Path(data_path)})
                  for identifier, files, info in organize_file_lists(data_path, beam_filter)]

    return tasks


def distribute_file_lists(file_lists, section_num, section, config):
    """为当前 section 分配任务（签名与 d-center-binary-gate.py 一致）。

    多个任务按文件数均衡地整 beam 分配。只有一个任务、且它的 FITS 直接位于输入路径下时，把文件按连续区间切成 section_num 段，
    每段末尾补上色散读取余量（只读不检索）；identifier 以本段搜索的文件区间结尾，info 记录 n_search_files（本段搜索的
    文件数）与 reference_file_leng（TOA 换算用的标称文件长度）。
    """

    if section_num <= 0:
        raise ValueError(f'section_num={section_num} 必须大于 0')
    if not 0 <= section < section_num:
        raise ValueError(f'section={section} 必须位于 [0, {section_num})')
    if len(file_lists) != 1 or not file_lists[0][2].get('direct_fits'):
        # 整 beam 分配：按文件数从大到小，依次交给当前文件总数最少的 section；各 section 由同一份任务列表算出相同结果。
        loads, owner = [0] * section_num, {}
        for index in sorted(range(len(file_lists)), key=lambda i: -len(file_lists[i][1])):
            owner[index]         = loads.index(min(loads))
            loads[owner[index]] += len(file_lists[index][1])
        return [task for index, task in enumerate(file_lists) if owner[index] == section]

    identifier, fits_list, info = file_lists[0]
    section_size = -(-len(fits_list) // section_num)
    start, stop  = section * section_size, min((section + 1) * section_size, len(fits_list))
    if start >= stop: return []
    with fits.open(fits_list[0], memmap=True, lazy_load_hdus=True) as f:
        time_reso      = f[1].header['TBIN']
        nominal_length = f[1].header['NAXIS2'] * f[1].header['NSBLK']
        freq           = f[1].data['DAT_FREQ'][0, :].astype(np.float64)
    dds_max    = int(4.15 * config.DM * (freq.min()**-2 - freq.max()**-2) * 1e3 / time_reso)
    post_files = int(np.ceil(dds_max / nominal_length))
    task_info  = {**info, 'n_search_files': stop - start, 'reference_file_leng': nominal_length}

    return [(f'{identifier}_files{start:04d}-{stop - 1:04d}', fits_list[start:stop + post_files], task_info)]

# 3. 模型加载 ---------------------------------------------------------------------------------

def load_binary_classifier(ckpt_path, model_type='ConvNeXtNet', model_name='convnext_tiny', num_classes=2, dropout=0.5):
    """构建 binary 分类器并加载权重，切换到 eval；兼容纯 state_dict 与带 ``model_state_dict`` 的 checkpoint。"""

    model = build_binary_model(model_type=model_type, model_name=model_name, num_classes=num_classes,
                               pretrained=False, dropout=dropout).to(device)

    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:  # torch < 1.13 没有 weights_only 参数
        state = torch.load(ckpt_path, map_location=device)
    state = state.get('model_state_dict', state)
    model.load_state_dict(state, strict=True)

    return model.eval()

# 4. FITS 读取与 GPU 偏振合并 -----------------------------------------------------------------

# 以下 read_fits_data、_UNPACK_KERNEL、load_fits_file 在 d-center-binary-core.py 与 d-dm-time.py 中逐字相同，修改时两边同步。
def read_fits_data(file_name):
    """后台线程只读原始整数、不解码，返回 ``(raw, layout)`` 交给 load_fits_file 上传。

    raw 为按 FITS 行排列的 uint8：8-bit 只保留合成总强度要用的前 pol_count 路偏振，2-bit 保持整行打包。
    总强度按 NPOL/POL_TYPE 合成：单偏振或 Stokes（IQUV，I 在第 0 路）取第 0 路，其余（AABB、AABBCRCI 等）
    取前两路自相关之和。
    """

    with fits.open(file_name, memmap=True, lazy_load_hdus=True) as f:
        h                  = f[1].header
        nrows, nsblk       = h['NAXIS2'], h['NSBLK']
        npol, nchan, nbits = h['NPOL'], h['NCHAN'], h['NBITS']
        pol_type           = str(h.get('POL_TYPE', '')).strip().upper()
        pol_count          = 1 if npol == 1 or pol_type.startswith('IQUV') else 2
        if nbits == 8:
            # 先选偏振再拷贝，省掉其余偏振的主机副本与上传。
            raw  = np.ascontiguousarray(f[1].data['DATA'].reshape(nrows, nsblk, npol, nchan)[:, :, :pol_count])
            npol = pol_count
        elif nbits == 2:
            raw = np.ascontiguousarray(f[1].data['DATA'].reshape(nrows, -1))
        else:
            raise ValueError(f'NBITS={nbits} 不受支持，只支持 2 或 8')
    layout = dict(samples=nrows * nsblk, nsblk=nsblk, npol=npol, nchan=nchan, nbits=nbits, pol_count=pol_count)

    return raw.reshape(nrows, -1), layout


# 每个线程输出一个 (时间, 频率) 的 uint16 总强度：前 pol_count 路偏振相加，频率翻转同时完成。8-bit 每字节一个采样；
# 2-bit 每字节 4 个采样、高位在前。按 FITS 行定位，行尾的字节对齐填充不会被读到。
_UNPACK_KERNEL = cp.RawKernel(r"""
extern "C" __global__
void unpack_fits(const unsigned char* raw, unsigned short* out, long long count, long long row_bytes,
                 int nsblk, int npol, int nchan, int nbits, int pol_count, int reverse) {
    long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    long long t = index / nchan;
    int f = index % nchan;
    if (reverse) f = nchan - 1 - f;
    const unsigned char* row = raw + (t / nsblk) * row_bytes;
    long long k = (t % nsblk) * npol * nchan + f;
    unsigned int value = 0;
    for (int p = 0; p < pol_count; ++p, k += nchan)
        value += nbits == 8 ? row[k] : (row[k >> 2] >> (6 - 2 * (k & 3))) & 3;
    out[index] = (unsigned short)value;
}
""", 'unpack_fits')


def load_fits_file(host_data, reverse, out=None):
    """上传 read_fits_data 读出的原始整数，在 GPU 上解码成 (采样数, NCHAN) uint16 总强度；reverse 为 True 时翻转频率轴。

    结果写入 out（连续的 uint16 显存，None 时新分配）并返回。
    """

    raw, layout = host_data
    out         = cp.empty((layout['samples'], layout['nchan']), dtype=cp.uint16) if out is None else out
    _UNPACK_KERNEL(((out.size + 255) // 256,), (256,),
                   (cp.asarray(raw), out, np.int64(out.size), np.int64(raw.shape[1]), np.int32(layout['nsblk']),
                    np.int32(layout['npol']), np.int32(layout['nchan']), np.int32(layout['nbits']),
                    np.int32(layout['pol_count']), np.int32(reverse)))

    return out

# 5. GPU 原始采样消色散 -----------------------------------------------------------------------

# 消色散：每个线程输出一个 (时间, coarse channel) 像素，对 freq_factor 个细通道各自按原始采样时移取 time_factor 个采样，
# 求平均后再除以 pol_count 得到单偏振量级。shifts 为以最高频为参考的细通道时移；融合 kernel 不生成完整的 float32
# 消色散矩阵与二维索引矩阵。
_DEDISPERSE_KERNEL = cp.RawKernel(r"""
extern "C" __global__
void dedisperse(const unsigned short* raw, const long long* shifts, float* out,
                long long output_samples, int nchan, int freq_factor, int time_factor, int pol_count) {
    long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_samples * 512) return;
    long long t = index / 512;
    int f0 = (index % 512) * freq_factor;
    float sum = 0.0f;
    for (int dt = 0; dt < time_factor; ++dt) {
        for (int df = 0; df < freq_factor; ++df) {
            int f = f0 + df;
            long long sample = t * time_factor + dt + shifts[f];
            sum += raw[sample * nchan + f];
        }
    }
    out[index] = sum / ((float)pol_count * time_factor * freq_factor);
}
""", 'dedisperse')

# 6. GPU 批量归一化 ---------------------------------------------------------------------------

def preprocess_data(data, exp_cut=5):
    """binary 输入原位预处理（与训练侧一致）：(N, time, freq) 每张图 +1 后按通道除以时间均值，按 exp_cut 与 100 - exp_cut
    百分位（线性插值）截断，再逐图线性缩放到 [0, 1]。"""

    # 每张图按时间轴计算频率通道基线，保持训练时的预处理定义。
    data.add_(1)
    data.div_(data.mean(dim=1, keepdim=True).clamp_min_(1e-8))
    flat = data.flatten(1)

    # 一次批量排序共用两个分位点，避免四次 kthvalue 扫描；保留线性插值定义。
    ordered = flat.sort(dim=1).values
    limits  = []
    for quantile in (exp_cut / 100, 1 - exp_cut / 100):
        position = (flat.shape[1] - 1) * quantile
        lower    = int(position)
        lo       = ordered[:, lower]
        hi       = ordered[:, min(lower + 1, flat.shape[1] - 1)]
        limits.append((lo + (hi - lo) * (position - lower))[:, None, None])
    del ordered

    # 截断后逐图映射到 [0, 1]；常量图通过分母 epsilon 得到全零结果。
    data.clamp_(limits[0], limits[1])
    minimum = data.amin(dim=(1, 2), keepdim=True)
    maximum = data.amax(dim=(1, 2), keepdim=True)
    data.sub_(minimum).div_(maximum - minimum + 1e-8)

    return data

# 7. 候选可视化与保存 -------------------------------------------------------------------------

def plot_burst(data, filename, block, time_reso, fits_number, block_size, save_path, file_leng, down_sampling_rate, freq,
               file_start_seconds=None):
    """上方为全频平均 profile 并标出峰值，下方为时频图；文件名带峰值时刻（s）。"""

    w, h       = data.shape
    profile    = np.mean(data, axis=1)
    peak_idx   = int(np.argmax(profile))
    time_start = ((fits_number - 1) * file_leng // down_sampling_rate + block * block_size) * time_reso
    # 短文件使用观测标称文件长度得到绝对起点，避免末文件长度改变 TOA。
    if file_start_seconds is not None:
        time_start = file_start_seconds + block * block_size * time_reso
    peak_time = time_start + peak_idx * time_reso

    plt.figure(figsize=(5, 5))
    gs = gridspec.GridSpec(4, 1)
    plt.subplots_adjust(wspace=0, hspace=0)
    plt.subplot(gs[0, 0])
    plt.plot(profile, color='royalblue', alpha=0.8, lw=1)
    plt.scatter(peak_idx, profile[peak_idx], color='red', s=100, marker='x')
    plt.xlim(0, w)
    plt.xticks([])
    plt.yticks([])

    plt.subplot(gs[1:, 0])
    plt.imshow(data.T, origin='lower', cmap='mako', aspect='auto')
    plt.scatter(peak_idx, 0, color='red', s=100, marker='x')
    plt.yticks(np.linspace(0, h, 6), np.int64(np.linspace(freq.min(), freq.max(), 6)))
    plt.xticks(np.linspace(0, w, 6), np.round(time_start + np.arange(6) * time_reso * block_size / 5, 2))
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (MHz)')
    plt.savefig('{}{}-{:0>4d}-{}.jpg'.format(save_path, filename, block, peak_time), format='jpg', dpi=300, bbox_inches='tight')
    plt.close()

# 8. 主处理函数 -------------------------------------------------------------------------------

def process_fits_list(fits_list, model, config, save_path, n_search_files=None, reference_file_leng=None):
    """固定 DM 搜索主循环：逐个输入块消色散，按各倍率下采样并分类，保存命中块。

    Args:
        fits_list           : 已排序的 FITS 路径列表。
        model               : binary 分类模型（已 eval、已在 device 上）。
        config              : :class:`ProcessConfig`。
        save_path           : 结果目录，各倍率写入其下的 ``{rate:04d}/`` 子目录。
        n_search_files      : 只检索前 n_search_files 个文件，其余只作色散读取余量；None 表示全部检索。
        reference_file_leng : 观测的标称单文件采样数，用于 TOA 换算；None 时取首个文件长度。
    """

    # ── 1. 观测参数 ─────────────────────────────────────────────────────────────────────────
    # 负 DM 的时移为负，消色散 kernel 会读到输入缓冲之前的显存。
    if config.DM < 0:
        raise ValueError(f'DM={config.DM} 必须非负')
    rates        = [int(r) for r in config.down_sampling_rate_list]
    common_rate  = int(np.gcd.reduce(rates))  # 公共时间平均倍率，各倍率都能由它整数倍平均得到
    search_limit = len(fits_list) if n_search_files is None else n_search_files  # 排除 section 末尾只读的重叠文件
    os.makedirs(save_path, exist_ok=True)

    # 各文件的真实采样数（最后一个 FITS 的 NAXIS2 可以不同）及其在列表中的起始采样；标称长度只用于 TOA。
    lengths = [h['NAXIS2'] * h['NSBLK'] for h in (fits.getheader(path, 1) for path in fits_list)]
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    with fits.open(fits_list[0], memmap=True, lazy_load_hdus=True) as f:
        header    = f[1].header
        time_reso = header['TBIN']
        freq_reso = header['NCHAN']
        pol_type  = str(header.get('POL_TYPE', '')).strip().upper()
        pol_count = 1 if header['NPOL'] == 1 or pol_type.startswith('IQUV') else 2
        freq      = f[1].data['DAT_FREQ'][0].astype(np.float64)
    # kernel 按 NCHAN / 512 个细通道平均成一个输出通道。
    if freq_reso % 512:
        raise ValueError(f'NCHAN={freq_reso} 必须是 512 的整数倍')

    # ── 2. 频率方向与色散时移 ───────────────────────────────────────────────────────────────
    # 频率统一为升序，预计算以最高频为参考的细通道原始采样时移。
    file_leng    = reference_file_leng or lengths[0]
    reverse_flag = freq[0] > freq[-1]
    if reverse_flag: freq = freq[::-1]
    shifts    = (4.15 * config.DM * (freq**-2 - freq.max()**-2) * 1e3 / time_reso).astype(np.int64)
    max_shift = int(shifts.max())
    print(f'GPU 原始分辨率消色散：DM={config.DM}, 最大时移={max_shift}, 后下采样={rates}')

    # ── 3. 逐个输入块 ───────────────────────────────────────────────────────────────────────
    file_cache, prefetch_futures, prefetch_next = {}, {}, 0
    # 共用 PyTorch 当前 CUDA stream，保证 CuPy kernel 与零拷贝 tensor 的执行顺序。
    with (ThreadPoolExecutor(max_workers=max(1, config.fits_prefetch_workers)) as prefetch_executor,
          cp.cuda.Device(device.index or torch.cuda.current_device()),
          cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)):
        shifts_gpu = cp.asarray(shifts)
        i          = 0
        while i < search_limit:
            # 3.1 检索文件 [i, end) 至少覆盖最大倍率的一张 512 点图像，每个倍率均向上补齐 512 点窗口；读取范围
            #     [i, read_end) 再覆盖色散余量，后续文件只为低频色散延迟提供提前量。
            end            = min(search_limit, int(np.searchsorted(offsets, offsets[i] + max(rates) * 512)))
            real_samples   = int(offsets[end] - offsets[i])
            target_samples = max(((real_samples + r * 512 - 1) // (r * 512)) * r * 512 for r in rates)
            needed_samples = target_samples + max_shift
            read_end       = min(len(fits_list), int(np.searchsorted(offsets, offsets[i] + needed_samples)))

            # 3.2 后台按文件顺序预读主机数组；GPU 上传和计算在主线程的同一 stream 上执行。
            if config.fits_prefetch_workers:
                prefetch_stop = min(len(fits_list), read_end + config.fits_prefetch_workers)
                for path in fits_list[prefetch_next:prefetch_stop]:
                    prefetch_futures[path] = prefetch_executor.submit(read_fits_data, path)
                prefetch_next = prefetch_stop

            # 3.3 逐文件上传并填入连续缓冲，消费过的文件立即释放；只缓存与下一输入块重叠的文件，下一输入块一定会用到。
            #     大倍率跨多个 FITS 时，省掉整组原始 GPU 文件与拼接结果同时驻留的显存。
            raw_data = cp.empty((needed_samples, freq_reso), dtype=cp.uint16)
            offset   = 0
            for file_index in range(i, read_end):
                path = fits_list[file_index]
                data = file_cache.pop(path, None)
                if data is None:
                    host_data = prefetch_futures.pop(path).result() if config.fits_prefetch_workers else read_fits_data(path)
                    data      = load_fits_file(host_data, reverse_flag)
                    del host_data
                count = min(data.shape[0], needed_samples - offset)
                raw_data[offset:offset + count] = data[:count]
                offset += count
                if file_index >= end: file_cache[path] = data
                del data

            # 3.4 观测结束后用末尾真实采样的统计量生成噪声，补足窗口及色散余量。
            if offset < needed_samples:
                tail   = raw_data[max(0, offset - 4096):offset].astype(cp.float32)
                noise  = cp.random.random((needed_samples - offset, freq_reso), dtype=cp.float32)
                noise *= tail.std()
                noise += tail.mean()
                raw_data[offset:] = cp.clip(noise, 0, 65535).astype(cp.uint16)
                del tail, noise

            # 3.5 多文件输入块以首文件命名，block 编号从零开始。
            filename           = Path(fits_list[i]).stem
            fits_number        = int(re.search(r'(\d{4})\.fits$', fits_list[i]).group(1))
            file_start_seconds = (fits_number - 1) * file_leng * time_reso
            print(f'Processing file {fits_number}: {filename}; real_samples={real_samples}, padded_samples={target_samples}')

            # 3.6 每个输入块只消色散一次：kernel 先按原始采样时移取值，再做公共倍率与频率平均。
            common_samples = target_samples // common_rate
            common_gpu     = cp.empty((common_samples, 512), dtype=cp.float32)
            _DEDISPERSE_KERNEL(((common_gpu.size + 255) // 256,), (256,),
                               (raw_data, shifts_gpu, common_gpu, np.int64(common_samples),
                                np.int32(freq_reso), np.int32(freq_reso // 512), np.int32(common_rate), np.int32(pol_count)))
            common_data = torch.utils.dlpack.from_dlpack(common_gpu)
            del raw_data  # 同一 CUDA stream 顺序执行，消色散后即可释放输入缓冲
            # CuPy 和 PyTorch 各自维护内存池；归还闲置的原始数据缓冲，留给模型及同卡进程。
            cp.get_default_memory_pool().free_all_blocks()

            # 3.7 各倍率下采样、分类与保存。
            for rate in rates:
                nblocks    = (real_samples + rate * 512 - 1) // (rate * 512)
                extra_rate = rate // common_rate

                # 各倍率使用独立图像缓冲（extra_rate 为 1 时 mean 同样新分配），后续原位归一化不会修改公共消色散结果。
                images = common_data[:nblocks * 512 * extra_rate].reshape(nblocks, 512, extra_rate, 512).mean(dim=2)

                save_path_down = os.path.join(save_path, f'{rate:04d}')
                os.makedirs(save_path_down, exist_ok=True)

                # 每个倍率独立记录命中结果，分批推理以限制模型和归一化的显存峰值。
                detected_blocks = []
                detected_scores = []
                for batch_start in range(0, nblocks, config.classifier_batch_size):
                    with torch.inference_mode():
                        batch  = preprocess_data(images[batch_start:batch_start + config.classifier_batch_size])
                        scores = model(batch[:, None]).softmax(dim=1)[:, 1]

                        # 分数和编号体积很小；完整图像只在命中时下载。
                        hits = torch.nonzero(scores >= config.prob).flatten().cpu().tolist()
                        for hit in hits:
                            block      = batch_start + hit
                            candidate  = batch[hit].cpu().numpy()
                            valid_time = min(512, (real_samples - block * rate * 512 + rate - 1) // rate)
                            # 补齐部分禁止成为候选峰值；真实末尾半窗口仍参与检测。
                            if int(candidate.mean(axis=1).argmax()) >= valid_time: continue
                            score = float(scores[hit].item())
                            detected_blocks.append(block)
                            detected_scores.append(score)

                            # 保存归一化后的 float32 图像及对应候选图。
                            np.save(os.path.join(save_path_down, f'{filename}-{block:04d}.npy'), candidate)
                            plot_burst(candidate, filename, block, time_reso * rate, fits_number, 512,
                                       save_path_down + os.sep, file_leng, rate, freq, file_start_seconds)
                    del batch, scores

                print(f'{rate:04d} Detected blocks: {detected_blocks} Score: {detected_scores}')
                del images

            # 公共消色散结果在全部倍率完成后释放，随后推进到下一输入块。
            del common_data, common_gpu
            i = end

# 9. 入口配置与任务执行 -----------------------------------------------------------------------

if __name__ == '__main__':

    # section 由提交器传入，默认处理第 0 段。
    section = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    # s-pbsspt.py 用正则读取这里唯一的字面量 "section_num = N,"，修改时保持该写法。
    config  = ProcessConfig(
        DM                      = 1376.5,
        prob                    = 0.6,
        section_num             = 32,
        # 支持多个倍率，例如 [4, 8, 16, 32]；公共数据按最大公约数复用。
        down_sampling_rate_list = np.array([8]),
        classifier_batch_size   = 32,  # 每批分类的图像数，控制峰值显存
        fits_prefetch_workers   = 2,   # FITS 读取线程数兼预读深度；0 为同步读取
    )

    # 加载分类模型。
    classifier_ckpt = './models/binary_best_model_conv_small_ema.pth'
    model           = load_binary_classifier(classifier_ckpt, model_type='ConvNeXtNet', model_name='convnext_small')
    print(f'[Model] loaded classifier from {classifier_ckpt}')

    # 观测路径与输出位置。
    # data_path 可以是任意层级的目录：数据根、source、date，或直接含 FITS 的目录。
    data_path   = '/path/to/fast_observation/source/date/'  # 非 None 时覆盖 data_paths
    data_paths  = [data_path]
    save_base   = '/path/to/drafts_search_output/'
    beam_filter = 'M01'                                     # 'M01' / 'M02' / ... / 'all' / None

    # 多目标时设 data_path=None，并在 data_paths 中列出各观测路径。
    if data_path is not None: data_paths = [data_path]

    # 收集任务。
    print(f'Organizing file lists from {data_paths}')
    all_file_lists = organize_file_lists_from_roots(data_paths, beam_filter)
    print(f'Total file lists: {len(all_file_lists)}')

    # 当前 section 分到的任务。
    section_file_lists = distribute_file_lists(all_file_lists, config.section_num, section, config)
    print(f'Section {section} processing {len(section_file_lists)} file lists')

    # 单个任务失败不中断其余任务；有失败时以非零状态退出，s-pbsspt.py 据此把该 section 计为失败。
    failures = 0
    for identifier, fits_list, info in section_file_lists:
        print(f"\n{'=' * 60}\nProcessing: {identifier}\nFiles: {len(fits_list)}\n{'=' * 60}")

        # save_base 可以是公共输出根目录，也可以已经包含 source；避免重复追加同名目录。
        save_root = Path(save_base)
        if save_root.name != info['source']: save_root = save_root / info['source']
        save_path = str(save_root / 'CalData' / info['date'] / info['beam']) + os.sep

        try:
            process_fits_list(fits_list, model, config, save_path, n_search_files=info.get('n_search_files'),
                              reference_file_leng=info.get('reference_file_leng'))
            print(f'Successfully processed {identifier}')
        except Exception as e:
            failures += 1
            print(f'Error processing {identifier}: {e}')
            traceback.print_exc()
    sys.exit(1 if failures else 0)
# fmt: on
