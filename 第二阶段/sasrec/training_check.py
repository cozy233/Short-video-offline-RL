"""SASRec 基线训练核验模块，用冻结训练清单的前几个批次检查损失、梯度和 Adam 更新。"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from generate_samples import DEFAULT_INPUT, HERE, INPUTS, PROJECT, git_revision
from common import fingerprint, load_json, now, write_json
from debug_inputs import prepare_debug_inputs
from model import SASRec
from sample_rules import NO_ALTERNATIVE
from training_step import train_batch


FORWARD_RECORD = HERE / "verification/2026-12-09/forward.json"
SAMPLING_SEED = 20261209


def adam_step_number(optimizer, weight):
    """返回参数 weight 在 Adam 优化器 optimizer 中累计的更新步数，尚无状态时返回 0。"""
    return int(optimizer.state.get(weight, {}).get("step", 0))


def check_skipped_batch(model, optimizer, batch_size):
    """用 batch_size 条跳过记录检查模型 model 的参数和优化器 optimizer 的 Adam 步数。

    返回有效及跳过位置数、损失、更新前后步数和模型参数比较结果。
    """
    weight = model.video_embedding.weight
    steps_before = adam_step_number(optimizer, weight)
    before = [p.detach().clone() for p in model.parameters()]
    rows = [{"source_id": "constructed", "data_row_1based": i + 1, "reason": NO_ALTERNATIVE}
            for i in range(batch_size)]
    result = train_batch(model, optimizer, rows)
    steps_after = adam_step_number(optimizer, weight)
    unchanged = all(torch.equal(p, old) for p, old in zip(model.parameters(), before))
    if result["updated"] or result["loss"] is not None or steps_after != steps_before or not unchanged:
        raise RuntimeError("整批无有效对照时发生了损失计算或参数更新")
    return {"constructed_positions": batch_size, "valid_count": result["valid_count"],
            "skipped_count": result["skipped_count"], "loss": result["loss"],
            "adam_step_before": steps_before, "adam_step_after": steps_after,
            "all_parameters_unchanged": unchanged}


def run(num_batches, batch_size, learning_rate):
    """用冻结样本连续训练同一模型，返回逐批输入抽查、梯度、参数差值、跳过核验和运行条件。

    num_batches 是抽取的批数，batch_size 是每批训练位置数，learning_rate 是 Adam 学习率。
    """
    if num_batches < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("批数、批大小和学习率均须为正，且学习率须为有限值")
    started = now()
    inputs = {name: fingerprint(DEFAULT_INPUT / name) for name in INPUTS}
    forward = load_json(FORWARD_RECORD)
    config, seed = forward["model_config"], forward["initialization_seed"]
    rows, spot_checks = prepare_debug_inputs(DEFAULT_INPUT, batch_size, num_batches, SAMPLING_SEED)
    if len(rows) != num_batches * batch_size or len(spot_checks) != num_batches:
        raise ValueError("调试位置或逐批抽查数与请求范围不符")

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = SASRec(**config).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    weight = model.video_embedding.weight
    batches = []
    for i, spot_check in enumerate(spot_checks):
        batch = rows[i * batch_size:(i + 1) * batch_size]
        steps_before = adam_step_number(optimizer, weight)
        report = train_batch(model, optimizer, batch)
        steps_after = adam_step_number(optimizer, weight)
        if steps_after - steps_before != int(report["valid_count"] > 0):
            raise RuntimeError(f"第 {i + 1} 批的 Adam 步数与有效位置数不符")
        has_history = any(any(row.get("history_mask", [])) for row in batch if "reason" not in row)
        if has_history and not (report["grad_max_abs"] > 0 and report["parameter_delta_max_abs"] > 0):
            raise RuntimeError(f"第 {i + 1} 批未观察到同一参数的非零梯度和更新")
        batches.append({
            "batch": i + 1, "positions": [f"{r['source_id']}/{r['data_row_1based']}" for r in batch],
            "source_spot_check": spot_check, "adam_step_before": steps_before,
            "adam_step_after": steps_after, **report,
        })
    steps = adam_step_number(optimizer, weight)
    skipped_case = check_skipped_batch(model, optimizer, batch_size)

    for name, snapshot in inputs.items():
        st = (DEFAULT_INPUT / name).stat()
        if (st.st_size, st.st_mtime_ns) != (snapshot["size_bytes"], snapshot["mtime_ns"]):
            raise ValueError(f"运行期间输入发生变化：{name}")
    code = [HERE / n for n in ("training_check.py", "training_step.py", "debug_inputs.py",
                               "generate_samples.py", "sample_inputs.py", "sample_rules.py", "model.py")]
    code.append(PROJECT / "第二阶段/数据处理/common.py")
    design = "第一阶段/项目详细技术方案_2026-11-30.md"
    return {
        "started_at_beijing": started, "finished_at_beijing": now(),
        "design": {"path": design, "last_commit": git_revision("log", "-1", "--format=%H", "--", design)},
        "repository_head": git_revision("rev-parse", "HEAD"),
        "worktree_code_sha256": {p.relative_to(PROJECT).as_posix(): fingerprint(p)["sha256"] for p in code},
        "frozen_inputs": inputs, "model_config_source": fingerprint(FORWARD_RECORD),
        "python": sys.version.split()[0], "python_executable": sys.executable, "torch": torch.__version__,
        "device": str(weight.device), "dtype": str(weight.dtype), "cpu_threads": torch.get_num_threads(),
        "selection": "first training positions in frozen list order", "sampling_seed": SAMPLING_SEED,
        "model_config": config, "initialization_seed": seed, "num_batches": num_batches, "batch_size": batch_size,
        "optimizer": {"name": "Adam", "learning_rate": learning_rate, "betas": optimizer.defaults["betas"],
                      "eps": optimizer.defaults["eps"], "weight_decay": optimizer.defaults["weight_decay"]},
        "loss": {"name": "BCEWithLogitsLoss", "target_label": 1, "contrast_label": 0,
                 "reduction": "mean over the 2 * valid_count raw logits"},
        "real_optimizer_steps": steps, "real_valid_positions": sum(b["valid_count"] for b in batches),
        "real_skipped_positions": sum(b["skipped_count"] for b in batches), "batches": batches,
        "constructed_no_contrast_batch": skipped_case,
    }


def main():
    """从命令行读取批数、批大小和学习率，将核验记录打印或写入指定文件。无函数参数，无返回值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--output", type=Path, help="新 JSON 文件；省略时打印结果")
    args = parser.parse_args()
    record = run(args.batches, args.batch_size, args.lr)
    if args.output is None:
        print(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, record)
        print(args.output)


if __name__ == "__main__":
    main()
