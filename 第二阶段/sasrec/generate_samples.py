"""SASRec 基线样本生成模块。从第 5 天冻结训练位置生成监督样本，支持按原位置复核。"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryFile

from sample_inputs import iter_training_inputs
from sample_rules import NO_ALTERNATIVE, load_candidate_sets, sample_target

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DEFAULT_INPUT = PROJECT / "第二阶段/预处理数据/v2-week2-from-raw-20261207-01"
sys.path.insert(0, str(PROJECT / "第二阶段/数据处理"))
from common import fingerprint, now, write_json

INPUTS = (
    "day5/training_positions.csv.gz",
    "features/target_features.csv.gz",
    "features/history_events.csv.gz",
    "candidates/target_candidates.csv",
    "candidates/candidate_sets.csv",
)


def write_row(stream, fields):
    """将记录字段 fields 编码为一行 JSON 写入文本流 stream，无返回值。"""
    stream.write(json.dumps(fields, ensure_ascii=False, separators=(",", ":")) + "\n")


def generate(root, positions, seed, samples, skipped):
    """从冻结预处理目录 root 生成监督样本并统计跳过的位置。

    positions 是指定的原位置集合，传 None 时读取全部训练位置。seed 控制对照抽样。
    samples 和 skipped 分别是写入有效样本和无对照记录的 JSONL 文本流。
    返回有效样本数和跳过数。关联失败时抛错，由调用方放弃本次输出。
    """
    pools = load_candidate_sets(root / "candidates/candidate_sets.csv")
    sample_count = skip_count = 0
    for position, _, target, history in iter_training_inputs(root, positions):
        identity = {
            "source_id": position["source_id"],
            "data_row_1based": int(position["data_row_1based"]),
        }
        positive, contrast = sample_target(target, pools, seed)
        if contrast is None:
            write_row(skipped, {**identity, "reason": NO_ALTERNATIVE})
            skip_count += 1
            continue
        write_row(samples, {
            **identity,
            "history_query_indices": history.queries,
            "history_mask": history.mask,
            "target_query_index": positive,
            "contrast_query_index": contrast,
        })
        sample_count += 1
    return sample_count, skip_count


def position_key(text):
    """解析命令行原位置字符串 text（如 F1/7），返回来源标识和从 1 起算的整数行号。"""
    source, slash, number = text.partition("/")
    if not source or not slash or not number.isascii() or not number.isdecimal() or int(number) < 1:
        raise argparse.ArgumentTypeError(f"原位置须形如 F1/7，收到 {text!r}")
    return source, int(number)


def git_revision(*args):
    """在项目根目录运行 args 指定的 Git 子命令及参数，返回去除首尾空白的输出，失败时返回 None。"""
    try:
        result = subprocess.run(["git", *args], cwd=PROJECT,
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(root, positions, seed, output):
    """生成样本、跳过记录和运行收据，写入新目录 output。

    root 是冻结输入目录，positions 是原位置集合或表示全量的 None，seed 是对照抽样种子。
    返回收据字典，含输入、代码和输出的指纹、运行范围及样本计数。
    """
    if output.exists():
        raise FileExistsError(f"输出目录已存在，请指定新的目录：{output}")
    started = now()
    inputs = {name: fingerprint(root / name) for name in INPUTS}
    code_files = [HERE / name for name in ("generate_samples.py", "sample_inputs.py", "sample_rules.py")]
    code_files.append(PROJECT / "第二阶段/数据处理/common.py")
    code_sha = {p.relative_to(PROJECT).as_posix(): fingerprint(p)["sha256"] for p in code_files}
    baseline = git_revision("rev-parse", "HEAD")
    design = "第一阶段/项目详细技术方案_2026-11-30.md"
    design_revision = git_revision("log", "-1", "--format=%H", "--", design)

    # 先在临时文件中完成回查。数据关联错误时，目标目录里不会留下半次运行的样本。
    with TemporaryFile("w+t", encoding="utf-8", newline="\n") as samples, \
            TemporaryFile("w+t", encoding="utf-8", newline="\n") as skipped:
        accepted, omitted = generate(root, positions, seed, samples, skipped)
        for name, before in inputs.items():
            stat = (root / name).stat()
            if (stat.st_size, stat.st_mtime_ns) != (before["size_bytes"], before["mtime_ns"]):
                raise ValueError(f"生成期间输入文件发生变化：{name}")
        output.mkdir(parents=True, exist_ok=False)
        for stream, name in ((samples, "samples.jsonl"), (skipped, "skipped.jsonl")):
            stream.seek(0)
            with (output / name).open("x", encoding="utf-8", newline="\n") as out:
                shutil.copyfileobj(stream, out, length=1024 * 1024)
    # 收据最后写入，指纹标识本次实跑的工作树代码（含未提交改动）。
    receipt = {
        "started_at_beijing": started, "finished_at_beijing": now(),
        "design": {"path": design, "last_commit": design_revision},
        "repository_head_at_start": baseline, "worktree_code_sha256": code_sha,
        "python_version": sys.version.split()[0],
        "input_root": str(root.resolve()), "inputs": inputs, "seed": seed,
        "positions": "all" if positions is None else [f"{s}/{n}" for s, n in sorted(positions)],
        "processed_training_positions": accepted + omitted,
        "sample_count": accepted, "skipped_no_contrast": omitted,
        "output_sha256": {name: fingerprint(output / name)["sha256"]
                          for name in ("samples.jsonl", "skipped.jsonl")},
    }
    write_json(output / "run.json", receipt)
    return receipt


def main():
    """无函数参数。从命令行读取输入、输出、范围与种子，生成样本并打印计数和收据路径，无返回值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="冻结预处理产物目录")
    parser.add_argument("--output", required=True, type=Path, help="本次运行的新目录")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--position", action="append", type=position_key, help="如 F1/7，可重复指定")
    scope.add_argument("--all", action="store_true", help="读取全部冻结训练位置")
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    positions = set(args.position) if args.position else None
    if positions is not None and len(positions) != len(args.position):
        parser.error("重复指定了同一训练位置")
    receipt = run(args.input, positions, args.seed, args.output)
    print(f"有效样本 {receipt['sample_count']}，无对照跳过 {receipt['skipped_no_contrast']}。"
          f"运行记录 {args.output / 'run.json'}")


if __name__ == "__main__":
    main()
