# fmt: off
"""原始分辨率 GPU 两阶段搜索的 gate / 调度入口。

职责：
  1. 解析数据路径（支持 source/date/ 直接含 FITS 或 source/ 含多个 date 子目录），或读取预构建任务清单
  2. 按 source/date/beam 聚合后切片分配给当前 section
  3. 加载 CenterNet detector 和 binary 分类器
  4. 调用 :mod:`d-center-binary-core.py` 完成 RFI 掩码、原始分辨率消色散和两阶段推理
  5. 维护 ``processing_log.txt`` 实现任务级断点续跑

DM 参数均为真实物理量。默认盲搜区间为 ``[0, 4096)`` pc cm^-3，步长为
1 pc cm^-3；原始时间和频率数据上传 GPU 后才做消色散与下采样。

Usage:
  CUDA_VISIBLE_DEVICES=0 python d-center-binary-gate.py 0
  # PBS 生产运行使用 s-pbsspt.py；提交器按 section_num 分配全部 section。
"""

import os, re, sys, json, shutil, traceback, importlib.util
from pathlib import Path

import torch
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

from binary_model import build_binary_model
from centernet_eval import decode_centernet_outputs
from centernet_model import build_centernet_model

# 1. 加载 core --------------------------------------------------------------------------------

# 文件名带短横线，只能按路径加载；注册到 sys.modules，按模块名查找（pickle、dataclass 等）时能找到它。
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
CORE_PATH = os.path.join(BASE_DIR, 'd-center-binary-core.py')
spec      = importlib.util.spec_from_file_location('d_center_binary_core', CORE_PATH)
core      = importlib.util.module_from_spec(spec)
sys.modules['d_center_binary_core'] = core
spec.loader.exec_module(core)

# t-blind-section.py 等 wrapper 经 gate 使用这两个 core 入口。
ProcessConfig     = core.ProcessConfig
process_fits_list = core.process_fits_list

# 2. 模型加载 ---------------------------------------------------------------------------------

# detector 名称 → CenterNet backbone。
CENTERNET_BACKBONES = {
    'centernet_conv_tiny' : 'convnext_tiny',
    'centernet_conv_small': 'convnext_small',
}


def _load_eval_model(model, ckpt_path):
    """加载权重并切换到 GPU eval 模式；兼容纯 state_dict、EMA checkpoint 和 DataParallel 的 ``module.`` 前缀。"""

    try:
        state = torch.load(ckpt_path, map_location=core.device, weights_only=False)
    except TypeError:  # torch < 1.13 没有 weights_only 参数
        state = torch.load(ckpt_path, map_location=core.device)
    state = state.get('ema_state_dict', state.get('model_state_dict', state))
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)

    return model.to(core.device).eval()


def load_detector(detector_type, ckpt_path):
    """构建 CenterNet detector 并加载权重，返回 ``(model, decode_fn)``。"""

    model = build_centernet_model(backbone=CENTERNET_BACKBONES[detector_type.lower()], pretrained=False, head_ch=128)

    return _load_eval_model(model, ckpt_path), decode_centernet_outputs


def load_binary_classifier(ckpt_path, model_type='ConvNeXtNet', model_name='convnext_tiny'):
    """构建 2 类 binary 分类器并加载权重。"""

    model = build_binary_model(model_type=model_type, model_name=model_name, num_classes=2, pretrained=False)

    return _load_eval_model(model, ckpt_path)

# 3. 任务聚合与 section 分配 --------------------------------------------------------------------

# 任务为 (identifier, 按文件名排序的 FITS 路径列表, info)；info 含 source / date / beam / root / direct_fits，source、date、beam
# 决定输出目录。聚合规则与 c-manifest-build.py 一致，扫描目录与读取清单得到相同的任务。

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


def load_file_lists_from_manifest(manifest_path):
    """读取 c-manifest-build.py 生成的任务清单（``{"tasks": [...]}`` 或任务列表）。"""

    with open(manifest_path, encoding='utf-8') as stream:
        payload = json.load(stream)
    tasks = payload['tasks'] if isinstance(payload, dict) else payload

    return [(task['identifier'], task['files'], task['info']) for task in tasks]


def distribute_file_lists(file_lists, section_num, section, process_config):
    """为当前 section 分配任务（签名与 d-dm-time*.py 一致）。

    多个任务按文件数均衡地整 beam 分配。只有一个任务、且它的 FITS 直接位于输入路径下时，把文件按连续区间切成 section_num 段，
    每段前后补上负 / 正 DM 的色散读取余量；identifier 以本段搜索的文件区间结尾，info 记录 n_search_files（本段搜索的
    文件数）与 read_prefix_files（开头只作余量的文件数）。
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
    pre_files, post_files = core.compute_dispersion_margins(fits_list[0], process_config)
    read_start            = max(0, start - pre_files)
    task_info             = {**info, 'n_search_files': stop - start, 'read_prefix_files': start - read_start}

    return [(f'{identifier}_files{start:04d}-{stop - 1:04d}', fits_list[read_start:stop + post_files], task_info)]

# 4. 主入口 -----------------------------------------------------------------------------------

if __name__ == '__main__':

    section = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    # 盲搜默认区间 [0, 4096) pc cm^-3：4096 个 trial、4 张 DM-time 图。
    # s-pbsspt.py 用正则读取这里唯一的字面量 "section_num = N,"，修改时保持该写法。
    process_config = ProcessConfig(
        dm_min                = 0,
        dm_range              = 4096,
        dm_step               = 1,
        dm_threshold          = 10,
        block_size            = 4096,
        det_prob              = 0.45,
        section_num           = 32,
        time_factor           = 8,
        fits_prefetch_workers = 2,
        rfi_filter            = True,
    )

    # 模型：v10 CenterNet ConvNeXt Tiny detector + ConvNeXt Small binary 分类器。
    detector_type   = 'centernet_conv_tiny'
    detector_ckpt   = './models/object_best_model_centernet_conv_tiny_ema_v10.pth'
    classifier_name = 'convnext_small'
    classifier_ckpt = './models/binary_best_model_conv_small_ema.pth'

    # 路径：task_manifest 文件存在时直接读取任务清单，否则扫描 data_paths。单目标运行时设置 data_path（覆盖前两者），例如
    #   data_path = "/path/to/observations/source/date/"; save_base = "/path/to/observations/"; beam_filter = "M01"
    log_file      = './processing_log.txt'
    task_manifest = '/path/to/observations/CRAFTS/task_manifest.json'
    data_path     = None
    data_paths    = ['/path/to/CRAFTS/']
    save_base     = '/path/to/observations/CRAFTS/'
    beam_filter   = 'all'
    bad_fits_log  = os.path.splitext(log_file)[0] + '_bad_fits.log'
    if data_path is not None: data_paths, task_manifest = [data_path], None

    # 任务：log_file 中已记录的 identifier 视为完成并跳过；没有待处理任务时不加载模型。
    completed = set(Path(log_file).read_text(encoding='utf-8').splitlines()) if os.path.exists(log_file) else set()
    if task_manifest and os.path.exists(task_manifest):
        print(f'Loading file lists from manifest: {task_manifest}')
        all_file_lists = load_file_lists_from_manifest(task_manifest)
    else:
        print(f'Organizing file lists from {data_paths}')
        all_file_lists = organize_file_lists_from_roots(data_paths, beam_filter)
    section_file_lists = distribute_file_lists(all_file_lists, process_config.section_num, section, process_config)
    pending            = [task for task in section_file_lists if task[0] not in completed]
    print(f'Section {section}: {len(section_file_lists)} of {len(all_file_lists)} file lists, {len(pending)} pending')
    for identifier, fits_list, _ in section_file_lists:
        print(f"  [{'COMPLETED' if identifier in completed else 'PENDING'}] {identifier}: {len(fits_list)} files")
    if not pending: sys.exit(0)

    model, decode_fn = load_detector(detector_type, detector_ckpt)
    class_model      = load_binary_classifier(classifier_ckpt, model_name=classifier_name)
    print(f'[Model] detector={detector_type} ckpt={detector_ckpt}; classifier={classifier_name} ckpt={classifier_ckpt}')

    failures = []
    for identifier, fits_list, info in pending:
        print(f"\n{'=' * 60}\nProcessing: {identifier}\nFiles: {len(fits_list)}\n{'=' * 60}")
        save_path = Path(save_base, info['source'], 'CentData', info['date'], info['beam'])
        try:
            # 整个 beam 一次处理时先清掉旧结果；section 切片任务（有 n_search_files）多段共用输出目录，不能清理。
            if info.get('n_search_files') is None and save_path.is_dir():
                print(f'Cleaning previous beam outputs: {save_path}')
                shutil.rmtree(save_path)
            process_fits_list(fits_list, save_path, model, class_model, process_config, decode_fn=decode_fn,
                              n_search_files=info.get('n_search_files'), task_identifier=identifier,
                              task_info=info, bad_fits_log=bad_fits_log)
            print(f'Successfully processed {identifier}')
            with open(log_file, 'a', encoding='utf-8') as stream:
                stream.write(f'{identifier}\n')
        except Exception as exc:  # 单个任务失败不中断其余任务；失败原因已随 traceback 打印
            print(f'Error processing {identifier}: {exc}')
            traceback.print_exc()
            failures.append(identifier)

    # 有失败任务时 sys.exit 把失败列表写到 stderr 并以状态 1 退出，s-pbsspt.py 据此把该 section 计为失败。
    if failures: sys.exit(f'Failed tasks ({len(failures)}): {", ".join(failures)}')
# fmt: on
