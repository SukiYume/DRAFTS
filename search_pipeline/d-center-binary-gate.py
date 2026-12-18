# fmt: off

# 两阶段搜索入口：读取配置 -> 聚合 / 分配任务 -> 加载模型 -> 调用 core -> 记录完成状态。
#   1. 从任务清单或观测目录收集 source/date/beam；多个任务按文件数均衡分配给各 section。
#   2. 单个直接含 FITS 的观测按连续文件切段，前后补读负 / 正 DM 的色散余量。
#   3. 当前 section 的待处理任务共用一组 CenterNet 与 binary 模型；处理成功后追加 identifier 到日志。
# core 负责原始分辨率消色散、RFI 掩码和两阶段推理；结果写入 save_base/source/CentData/date/beam/。
# 运行：CUDA_VISIBLE_DEVICES=0 python d-center-binary-gate.py 0；PBS 提交器按底部 section_num 分配全部 section。

import os, re, sys, json, shutil, traceback, importlib.util
from pathlib import Path

import torch
torch.set_num_threads(4)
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


if __name__ == '__main__':

    # 1. 配置：section 编号由提交器传入，默认执行第 0 段
    section = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    # 盲搜默认区间 [0, 4096) pc cm^-3：4096 个 trial，每个频带对应 4 张 DM-time 图。
    # s-pbsspt.py 用正则读取这里唯一的字面量 "section_num = N,"，修改时保持该写法
    config = ProcessConfig(
        dm_min                = 0,      # DM 起点 (pc cm^-3)
        dm_range              = 4096,   # DM 区间宽度；上界为 dm_min + dm_range
        dm_step               = 1,      # 相邻 trial 的 DM 间隔
        dm_threshold          = 10,     # 保留 DM 高于该值的候选
        block_size            = 4096,   # 每张检测图对应的搜索采样数，取 512 的整数倍
        det_prob              = 0.45,   # CenterNet 检测置信度阈值
        section_num           = 32,     # 提交器分配的逻辑任务段数
        time_factor           = 8,      # 搜索时间分辨率 = 49.152 us × time_factor
        fits_prefetch_workers = 2,      # FITS 读取线程数兼窗口外预读深度
        rfi_filter            = True,   # 启用 core 的 RFI 过滤
        rfi_zero_dm_filter    = False,  # 零 DM 时间掩码开关
    )

    # 模型：v10 CenterNet ConvNeXt Tiny detector + ConvNeXt Small binary 分类器
    detector_type   = 'centernet_conv_tiny'
    detector_ckpt   = './models/object_best_model_centernet_conv_tiny_ema_v10.pth'
    classifier_name = 'convnext_small'
    classifier_ckpt = './models/binary_best_model_conv_small_ema.pth'

    # 数据入口优先级：data_path -> 已存在的 task_manifest -> data_paths。
    # beam_filter 用于目录扫描；任务清单中的 beam 范围由生成清单时确定
    log_file      = './processing_log.txt'
    task_manifest = '/path/to/observations/CRAFTS/task_manifest.json'
    data_path     = None
    data_paths    = ['/path/to/CRAFTS/']
    save_base     = '/path/to/observations/CRAFTS/'
    beam_filter   = 'all'
    if data_path is not None: data_paths, task_manifest = [data_path], None

    # 2. 收集任务并过滤完成日志；待处理列表为空时直接结束
    completed = set(Path(log_file).read_text(encoding='utf-8').splitlines()) if os.path.exists(log_file) else set()
    if task_manifest and os.path.exists(task_manifest):
        print(f'Loading file lists from manifest: {task_manifest}')
        # 清单支持 {"tasks": [...]} 和直接任务列表两种格式
        with open(task_manifest, encoding='utf-8') as stream:
            tasks = json.load(stream)
        if isinstance(tasks, dict): tasks = tasks['tasks']
        all_file_lists = [(task['identifier'], task['files'], task['info']) for task in tasks]
    else:
        print(f'Organizing file lists from {data_paths}')
        all_file_lists = organize_file_lists_from_roots(data_paths, beam_filter)
    section_file_lists = distribute_file_lists(all_file_lists, config.section_num, section, config)
    pending            = [task for task in section_file_lists if task[0] not in completed]
    print(f'Section {section}: {len(section_file_lists)} of {len(all_file_lists)} file lists, {len(pending)} pending')
    for identifier, fits_list, _ in section_file_lists:
        print(f"  [{'COMPLETED' if identifier in completed else 'PENDING'}] {identifier}: {len(fits_list)} files")
    if not pending: sys.exit(0)

    # 3. 加载一次模型，供当前 section 的全部待处理任务复用
    model, decode_fn = load_detector(detector_type, detector_ckpt)
    class_model      = load_binary_classifier(classifier_ckpt, model_name=classifier_name)
    print(f'[Model] detector={detector_type} ckpt={detector_ckpt}; classifier={classifier_name} ckpt={classifier_ckpt}')

    # 4. 逐任务执行；完成日志只追加成功任务，失败任务留待下次重试
    failures = []
    for identifier, fits_list, info in pending:
        print(f"\n{'=' * 60}\nProcessing: {identifier}\nFiles: {len(fits_list)}\n{'=' * 60}")
        save_path = Path(save_base, info['source'], 'CentData', info['date'], info['beam'])
        try:
            # 整个 beam 一次处理时先清掉旧结果；section 切片任务（有 n_search_files）多段共用输出目录，不能清理
            if info.get('n_search_files') is None and save_path.is_dir():
                print(f'Cleaning previous beam outputs: {save_path}')
                shutil.rmtree(save_path)
            process_fits_list(
                fits_list, save_path, model, class_model, config, decode_fn=decode_fn,
                n_search_files=info.get('n_search_files'), task_identifier=identifier, task_info=info,
                bad_fits_log=os.path.splitext(log_file)[0] + '_bad_fits.log',
            )
            print(f'Successfully processed {identifier}')
            with open(log_file, 'a', encoding='utf-8') as stream:
                stream.write(f'{identifier}\n')
        except Exception as exc:  # 单个任务失败不中断其余任务；失败原因已随 traceback 打印
            print(f'Error processing {identifier}: {exc}')
            traceback.print_exc()
            failures.append(identifier)

    # 有失败任务时 sys.exit 把失败列表写到 stderr 并以状态 1 退出，s-pbsspt.py 据此把该 section 计为失败
    if failures: sys.exit(f'Failed tasks ({len(failures)}): {", ".join(failures)}')

# fmt: on
