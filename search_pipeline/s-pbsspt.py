# fmt: off

# gate 与 d-dm-time 的 PBS 提交器：读取入口脚本的 section_num，把全部 section 均匀分给 GPU 作业并提交。
#   1. 每个 PBS 作业申请一块 GPU，按 --workers-per-gpu 的上限并发执行分到的 section；默认 1，即逐个执行。
#   2. 入口脚本按 python <script> <section> 调用。作业内经本脚本的 --run-section 模式运行，入口脚本捕获的处理异常（Error processing / Traceback）同样把该 section 记为失败。
#   3. -d 只生成 PBS 文件不提交，-S 显示当前用户的 PBS 作业。
# 输出：运行目录下 pbsspt/{job}-node-NN-section-TAG.pbs，作业日志为同目录的 {job}-jobTAG.log。
# 运行：python s-pbsspt.py -s d-center-binary-gate.py -n 1:8 -j gate -d；去掉 -d 即提交，-w 4 表示每块 GPU 并发 4 个 section。

import os, re, sys, time, shlex, argparse, subprocess
from pathlib import Path

# 命令行参数的缺省值
DEFAULT_CONDA_ENV       = 'pytorch'
DEFAULT_THREADS         = 8
DEFAULT_WORKERS_PER_GPU = 1
DEFAULT_SUBMIT_DELAY_S  = 2.0


# --run-section 模式：运行入口脚本的一个 section，输出逐行加 [section N] 前缀转发（stderr 并入 stdout），返回退出码。
# 入口脚本捕获单个任务的异常后继续执行，退出码仍可能为 0；输出中出现 Error processing 或 Traceback 时返回 1。
# 子进程被信号终止时返回 128 + 信号编号
def run_section(script_path, section):

    try:
        process = subprocess.Popen(
            [sys.executable, '-u', script_path, section],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace',
        )
    except OSError as exc:
        print(f'[section {section}] Launch failed: {exc}', flush=True)
        return 1
    failed = False
    with process.stdout:
        for line in process.stdout:
            print(f'[section {section}] {line.rstrip()}', flush=True)
            if re.match(r'\s*(Error processing\b|Traceback \(most recent call last\):)', line): failed = True
    exit_code = process.wait()
    if exit_code == 0 and failed:
        print(f'[section {section}] Processing error detected; marking section failed', flush=True)
        return 1

    return exit_code if exit_code >= 0 else 128 - exit_code


# PBS 文件名与作业名中的 section 标签：单个 section 为它的编号，多个为 首-末，编号按 width 位补零
def section_tag(sections, width):

    if len(sections) == 1: return f'{sections[0]:0{width}d}'

    return f'{sections[0]:0{width}d}-{sections[-1]:0{width}d}'


# 生成一个 PBS 脚本：申请节点 gpuNN 上的一块 GPU，按 workers_per_gpu 的并发上限执行 sections，
# 每个 section 经本脚本的 --run-section 模式运行；任一 section 失败时作业以状态 1 结束
def render_pbs_script(root_path, script_path, pbs_dir, node, sections, section_width, job_name, conda_env, threads, workers_per_gpu):

    tag           = section_tag(sections, section_width)
    sections_bash = ' '.join(map(str, sections))
    root_shell    = shlex.quote(str(root_path))
    script_shell  = shlex.quote(str(script_path))
    runner_shell  = shlex.quote(str(Path(__file__).resolve()))
    env_shell     = shlex.quote(conda_env)

    return f"""#!/bin/bash
#PBS -N {job_name}-{tag}
#PBS -o {pbs_dir}/{job_name}-job{tag}.log
#PBS -j oe
#PBS -q gpu
#PBS -l nodes=gpu{node:02d}
#PBS -W x=GRES:gpu@1

SHELL_INIT="${{SHELL_INIT:-${{HOME}}/.bashrc}}"
source "$SHELL_INIT" || exit 1
conda activate {env_shell} || exit 1
if command -v nomps >/dev/null 2>&1; then
    nomps
fi

export OMP_NUM_THREADS={threads}
export MKL_NUM_THREADS={threads}
export OPENBLAS_NUM_THREADS={threads}
export NUMEXPR_NUM_THREADS={threads}
export VECLIB_MAXIMUM_THREADS={threads}
export BLIS_NUM_THREADS={threads}

ROOT_PATH={root_shell}
SCRIPT_PATH={script_shell}
RUNNER_PATH={runner_shell}
PYTHON_BIN="${{PYTHON_BIN:-python}}"
sections=({sections_bash})
workers_per_gpu={workers_per_gpu}

cd "$ROOT_PATH" || exit 1
echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "Sections: ${{sections[*]}}"
echo "Workers per GPU: $workers_per_gpu"
nvidia-smi

status=0
pids=()
batch_sections=()
successful_sections=()
failed_sections=()

run_section() {{
    local section="$1" exit_code
    echo "Starting section $section"

    "$PYTHON_BIN" -u "$RUNNER_PATH" --run-section "$SCRIPT_PATH" "$section"
    exit_code=$?
    if (( exit_code == 0 )); then
        echo "Section $section finished successfully"
    else
        echo "Section $section failed with exit code $exit_code"
    fi
    return "$exit_code"
}}

wait_batch() {{
    local index
    for index in "${{!pids[@]}}"; do
        if wait "${{pids[$index]}}"; then
            successful_sections+=("${{batch_sections[$index]}}")
        else
            status=1
            failed_sections+=("${{batch_sections[$index]}}")
        fi
    done
    pids=()
    batch_sections=()
}}

for section in "${{sections[@]}}"; do
    run_section "$section" &
    pids+=("$!")
    batch_sections+=("$section")
    if (( ${{#pids[@]}} >= workers_per_gpu )); then
        wait_batch
    fi
done

wait_batch
echo "Successful sections (${{#successful_sections[@]}}): ${{successful_sections[*]}}"
echo "Failed sections (${{#failed_sections[@]}}): ${{failed_sections[*]}}"
echo "Job exit status: $status"
echo "Job finished at: $(date)"
exit "$status"
"""


if __name__ == '__main__':

    # 1. --run-section 模式：PBS 作业内由本脚本代为执行一个 section
    argv = sys.argv[1:]
    if argv and argv[0] == '--run-section':
        if len(argv) != 3:
            print('--run-section requires SCRIPT_PATH SECTION', file=sys.stderr)
            sys.exit(2)
        sys.exit(run_section(argv[1], argv[2]))

    # 2. 参数
    parser = argparse.ArgumentParser(description='为 gate 或 d-dm-time 生成并提交单 GPU PBS 作业。')
    parser.add_argument('-s', '--script', required=True, help='入口脚本文件名')
    parser.add_argument('-n', '--nodes', required=True, help='节点及 GPU 作业数，例如 1:8,2:8')
    parser.add_argument('-j', '--job-name', required=True, help='PBS 作业名前缀')
    parser.add_argument('-r', '--root', type=Path, default=Path(__file__).resolve().parent, help='搜索代码运行目录')
    parser.add_argument('-e', '--conda-env', default=DEFAULT_CONDA_ENV, help='PBS 作业使用的 conda 环境')
    parser.add_argument('-t', '--threads', type=int, default=DEFAULT_THREADS, help='每个搜索进程允许使用的 CPU 线程数')
    parser.add_argument('-w', '--workers-per-gpu', type=int, default=DEFAULT_WORKERS_PER_GPU, help='每块 GPU 同时运行的搜索进程上限')
    parser.add_argument('-p', '--submit-delay', type=float, default=DEFAULT_SUBMIT_DELAY_S, help='两次 qsub 之间的秒数')
    mode   = parser.add_mutually_exclusive_group()
    mode.add_argument('-d', '--dry-run', action='store_true', help='生成 PBS 文件并跳过 qsub')
    mode.add_argument('-S', '--status', action='store_true', help='显示当前用户的 PBS 作业')
    args   = parser.parse_args(argv)

    # 3. -S：显示当前用户的 PBS 作业后结束
    if args.status:
        user = os.environ.get('USER') or os.environ.get('USERNAME')
        try:
            sys.exit(subprocess.run(['qstat', '-u', user] if user else ['qstat']).returncode)
        except FileNotFoundError:
            print('[ERROR] 找不到 qstat', file=sys.stderr)
            sys.exit(127)
    if args.submit_delay < 0:
        print('[ERROR] submit-delay 必须大于等于 0', file=sys.stderr)
        sys.exit(2)

    # 4. 解析配置并生成 PBS 文件；配置错误统一报 [ERROR]、以状态 2 退出
    try:
        # 4.1 节点配置：1:8,2:8 -> {1: 8, 2: 8}
        node_config = {}
        for item in args.nodes.split(','):
            item = item.strip()
            if not item: continue
            try:
                node_text, count_text = item.split(':', 1)
                node, count           = int(node_text), int(count_text)
            except ValueError as exc:
                raise ValueError(f'节点配置 {item!r} 无效；格式应为 1:8,2:8') from exc
            if node <= 0 or count <= 0: raise ValueError(f'节点号和 GPU 数必须为正整数：{item!r}')
            if node in node_config: raise ValueError(f'节点 gpu{node:02d} 重复出现')
            node_config[node] = count
        if not node_config: raise ValueError('至少需要配置一个 GPU 节点')

        # 4.2 入口脚本须位于运行目录内
        root_path = Path(args.root).expanduser().resolve()
        entry     = (root_path / args.script).resolve()
        try:
            entry.relative_to(root_path)
        except ValueError as exc:
            raise ValueError(f'入口脚本必须位于运行目录内：{entry}') from exc
        if not entry.is_file(): raise FileNotFoundError(f'搜索入口不存在：{entry}')

        # 4.3 入口脚本主配置中唯一的字面量 section_num
        matches = re.findall(r'^\s*section_num\s*=\s*(\d+)\s*,', entry.read_text(encoding='utf-8'), re.M)
        if len(matches) != 1: raise ValueError(f'{entry} 需要且只能包含一个字面量 section_num，实际找到 {len(matches)} 个')
        section_num = int(matches[0])
        if section_num <= 0: raise ValueError(f'section_num 必须为正整数，实际为 {section_num}')

        # 4.4 作业参数
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', args.job_name): raise ValueError('job_name 只能包含字母、数字、点、下划线和短横线')
        if args.threads <= 0: raise ValueError('threads 必须为正整数')
        if args.workers_per_gpu <= 0: raise ValueError('workers_per_gpu 必须为正整数')

        # 4.5 全部 section 连续、均匀地分给 GPU 作业：每个节点按 GPU 数占若干个槽位，槽位多于 section 时只用前 section_num 个；
        # 逐作业写出 PBS 文件，jobs 记录 (节点, sections, PBS 路径)
        pbs_dir       = root_path / 'pbsspt'
        pbs_dir.mkdir(parents=True, exist_ok=True)
        section_width = max(2, len(str(section_num - 1)))
        gpu_slots     = [node for node, count in node_config.items() for _ in range(count)][:section_num]
        base, extra   = divmod(section_num, len(gpu_slots))
        jobs, first   = [], 0
        for slot_index, node in enumerate(gpu_slots):
            sections = tuple(range(first, first + base + int(slot_index < extra)))
            first   += len(sections)
            pbs_path = pbs_dir / f'{args.job_name}-node-{node:02d}-section-{section_tag(sections, section_width)}.pbs'
            pbs_path.write_text(
                render_pbs_script(
                    root_path, entry, pbs_dir,
                    node, sections, section_width,
                    args.job_name, args.conda_env, args.threads, args.workers_per_gpu,
                ),
                encoding='utf-8', newline='\n',
            )
            jobs.append((node, sections, pbs_path))
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr)
        sys.exit(2)

    print(f'[PLAN] script={entry.name} section_num={section_num} jobs={len(jobs)} workers_per_gpu={args.workers_per_gpu}')
    for node, sections, pbs_path in jobs:
        print(f'[CREATE] gpu{node:02d} sections={list(sections)} pbs={pbs_path.name}')
    if args.dry_run:
        print('[DRY-RUN] PBS 文件生成完成')
        sys.exit(0)

    # 5. 逐个 qsub，两次提交之间等待 submit_delay 秒；找不到 qsub 时停止提交
    failure_count = 0
    for index, (node, sections, pbs_path) in enumerate(jobs):
        try:
            result = subprocess.run(['qsub', str(pbs_path)], capture_output=True, text=True)
        except FileNotFoundError:
            failure_count += 1
            print('[ERROR] 找不到 qsub', file=sys.stderr)
            break
        if result.returncode == 0:
            print(f'[SUBMIT] gpu{node:02d} sections={list(sections)} job_id={result.stdout.strip()}')
        else:
            failure_count += 1
            print(f'[ERROR] sections={list(sections)} {result.stderr.strip() or result.stdout.strip()}', file=sys.stderr)
        if index + 1 < len(jobs) and args.submit_delay > 0: time.sleep(args.submit_delay)
    if failure_count:
        print(f'[SUMMARY] {failure_count} 个作业提交失败', file=sys.stderr)
        sys.exit(1)
    print(f'[SUMMARY] {len(jobs)} 个作业提交成功')

# fmt: on
