# fmt: off

# 注入评估从 search_pipeline/d-center-binary-gate.py 同步模型加载与观测分段函数。
# 使用：t-blind-section.py 导入同目录的搜索核，按分段前后补读色散余量。

import os, re, sys, importlib.util
from pathlib import Path

import torch
torch.set_num_threads(int(os.environ.get('TORCH_NUM_THREADS', 1)))
torch.set_num_interop_threads(1)

from binary_model import build_binary_model
from centernet_eval import decode_centernet_outputs
from centernet_model import build_centernet_model

# 按 gate 所在目录加载 core，注册模块名供 dataclass 使用；wrapper 经 gate 使用 ProcessConfig 与 process_fits_list
spec = importlib.util.spec_from_file_location('d_center_binary_core', Path(__file__).with_name('d-center-binary-core.py'))
core = importlib.util.module_from_spec(spec)
sys.modules['d_center_binary_core'] = core
spec.loader.exec_module(core)

ProcessConfig     = core.ProcessConfig
process_fits_list = core.process_fits_list
device            = core.device

# detector 名称 -> CenterNet backbone
CENTERNET_BACKBONES = {
    'centernet_conv_tiny'  : 'convnext_tiny',
    'centernet_conv_small' : 'convnext_small',
}


# 以下 load_eval_model 与 load_binary_classifier 在 d-center-binary-gate.py 与 d-dm-time.py 中逐字相同，修改时两边同步。
# 加载权重并切换到 eval 模式：依次取 ema_state_dict、model_state_dict 或纯权重字典，去掉 DataParallel 保存的 module. 前缀
def load_eval_model(model, ckpt_path):

    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:  # torch < 1.13 没有 weights_only 参数
        state = torch.load(ckpt_path, map_location=device)
    state = state.get('ema_state_dict', state.get('model_state_dict', state))
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)

    return model.to(device).eval()


# 构建 binary 分类器（默认 2 类）并加载权重
def load_binary_classifier(ckpt_path, model_type='ConvNeXtNet', model_name='convnext_tiny', num_classes=2, dropout=0.5):

    model = build_binary_model(model_type=model_type, model_name=model_name, num_classes=num_classes, pretrained=False, dropout=dropout)

    return load_eval_model(model, ckpt_path)


# 构建 CenterNet detector 并加载权重，返回 (model, decode_fn)
def load_detector(detector_type, ckpt_path):

    model = build_centernet_model(backbone=CENTERNET_BACKBONES[detector_type.lower()], pretrained=False, head_ch=128)

    return load_eval_model(model, ckpt_path), decode_centernet_outputs


# 以下 EXCLUDED_NAME_TAGS 与两个 organize 函数在 d-center-binary-gate.py、d-dm-time.py、c-manifest-build.py 中逐字相同，修改时同步。
# 文件名含这些标记的 FITS 不参与搜索
EXCLUDED_NAME_TAGS = ('_N_', '_W_', '_F_')


# 按 source/date/beam 聚合 data_path 下的 FITS，返回 [(identifier, 按文件名排序的 FITS 路径列表, info), ...]，
# info 含 source / date / beam；目录内没有 FITS 时逐个子目录递归
def organize_file_lists(data_path, beam_filter=None):

    path     = Path(data_path)
    all_fits = sorted(
        item.name for item in path.iterdir()
        if item.is_file() and item.suffix == '.fits'
        and not item.name.startswith('.')
        and not any(tag in item.name for tag in EXCLUDED_NAME_TAGS)
    )
    if not all_fits:
        subdirs = sorted(item for item in path.iterdir() if item.is_dir())
        return [task for subdir in subdirs for task in organize_file_lists(subdir, beam_filter)]

    # 每个文件只解析一次 -Mxx_ 标识，直接加入对应 beam；各组沿用文件名顺序
    beam_files, skipped = {}, 0
    for name in all_fits:
        match = re.search(r'-(M\d{2})_', name)
        if match is None:
            skipped += 1
        else:
            beam_files.setdefault(match.group(1), []).append(str(path / name))
    if skipped: print(f'[organize] {path}: 跳过 {skipped} 个无 -Mxx_ beam 标识的 FITS')
    if beam_filter and beam_filter != 'all':
        beam_files = {beam: files for beam, files in beam_files.items() if beam == beam_filter}
    source, date = path.parent.name, path.name

    return [(f'{source}_{date}_{beam}', beam_files[beam], {'source': source, 'date': date, 'beam': beam}) for beam in sorted(beam_files)]


# 从任意层级的输入路径收集任务。identifier 默认加输入路径名前缀，路径名等于 source 或 date 时沿用原标识；
# info 另记 root，以及 FITS 是否直接位于输入路径下（direct_fits，决定唯一的任务能否按文件切分）
def organize_file_lists_from_roots(data_paths, beam_filter=None):

    tasks = []
    for data_path in data_paths:
        root   = Path(data_path).name
        tasks += [
            (
                identifier if root in (info['source'], info['date']) else f'{root}_{identifier}',
                files, {**info, 'root': root, 'direct_fits': Path(files[0]).parent == Path(data_path)},
            )
            for identifier, files, info in organize_file_lists(data_path, beam_filter)
        ]

    return tasks


# 为当前 section 分配任务；分配规则与 d-dm-time.py 相同，只有色散余量的计算不同。多个任务按文件数均衡地整 beam 分配；
# 只有一个任务、且它的 FITS 直接位于输入路径下时，把文件按连续区间切成 section_num 段，identifier 以本段搜索的文件区间结尾。
# 每段前后补读负 / 正 DM 的色散余量，info 记录 n_search_files（本段搜索的文件数）与 read_prefix_files（开头只作余量的文件数）
def distribute_file_lists(file_lists, section_num, section, config):

    if not 0 <= section < section_num:
        raise ValueError(f'section={section} 必须位于 [0, {section_num})')
    if len(file_lists) != 1 or not file_lists[0][2].get('direct_fits'):
        # 整 beam 分配：按文件数从大到小，依次交给当前文件总数最少的 section；各 section 由同一份任务列表算出相同结果
        loads, owner = [0] * section_num, {}
        for index in sorted(range(len(file_lists)), key=lambda i: -len(file_lists[i][1])):
            owner[index]         = loads.index(min(loads))
            loads[owner[index]] += len(file_lists[index][1])
        return [task for index, task in enumerate(file_lists) if owner[index] == section]

    identifier, fits_list, info = file_lists[0]
    section_size                = -(-len(fits_list) // section_num)
    start, stop                 = section * section_size, min((section + 1) * section_size, len(fits_list))
    if start >= stop: return []
    # 由 core 按物理 DM 网格计算前 / 后向余量文件数，观测起点之前没有可补读的文件
    core.read_obs_params(fits_list[0], config.time_factor)
    _, _, pre_files, post_files = core.validate_config(config)
    read_start                  = max(0, start - pre_files)
    task_info                   = {**info, 'n_search_files': stop - start, 'read_prefix_files': start - read_start}

    return [(f'{identifier}_files{start:04d}-{stop - 1:04d}', fits_list[read_start:stop + post_files], task_info)]

# fmt: on
