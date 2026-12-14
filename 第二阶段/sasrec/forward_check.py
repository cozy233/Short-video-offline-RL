"""SASRec 基线前向检查模块，对第二步 JSONL 样本及一个全填充构造样本执行 CPU 打分。"""

import argparse
import json
import sys
from itertools import islice
from pathlib import Path

import torch

from generate_samples import DEFAULT_INPUT, PROJECT, git_revision
from common import fingerprint, load_json, now, write_json
from model import SASRec


HERE = Path(__file__).resolve().parent
DEFAULT_SAMPLES = HERE / "verification/2026-12-09/real_samples/samples.jsonl"
TOKENS = DEFAULT_INPUT / "library/special_tokens.json"


def score_rows(model, rows):
    """使用 SASRec 模型 model 为有序样本字典列表 rows 打分。

    按输入顺序返回字典列表，每项包含该行目标与对照视频的查询索引和点积分数。
    """
    fields = ("history_query_indices", "history_mask", "target_query_index", "contrast_query_index")
    for row in rows:
        if len(row["history_query_indices"]) != model.position_embedding.num_embeddings:
            raise ValueError(f"Expected a full left-padded history at {row['source_id']}/{row['data_row_1based']}")
    # Preserve source dtypes so a fractional query index cannot silently be truncated.
    inputs = [torch.as_tensor([row[key] for row in rows]) for key in fields]
    with torch.inference_mode():
        target, contrast = model(*inputs)
    if target.shape != (len(rows),) or contrast.shape != target.shape:
        raise ValueError("Expected one target logit and one contrast logit per position")
    if not torch.isfinite(target).all() or not torch.isfinite(contrast).all():
        raise ValueError("Non-finite score in forward check")
    return [
        {
            "target_query_index": row["target_query_index"],
            "contrast_query_index": row["contrast_query_index"],
            "target_logit": target_score,
            "contrast_logit": contrast_score,
        }
        for row, target_score, contrast_score in zip(rows, target.tolist(), contrast.tolist())
    ]


def run(samples, limit, seed):
    """读取 samples 指向的 JSONL 文件中的前 limit 个位置，用随机种子 seed 初始化 CPU 模型。

    返回运行记录字典，包含真实位置与一个全填充样本的得分、输入和代码指纹以及运行配置。
    """
    started = now()
    if limit < 1:
        raise ValueError("--limit must be positive")
    with samples.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in islice(stream, limit)]
    if not rows:
        raise ValueError(f"No supervised samples in {samples}")

    tokens = load_json(TOKENS)
    if tokens["PAD"]["query_index"] != 0 or tokens["UNK"]["query_index"] != tokens["query_count"] - 1:
        raise ValueError("Incompatible frozen PAD/UNK encoding")
    config = dict(query_count=tokens["query_count"], max_len=10, embedding_dim=32,
                  num_heads=2, num_layers=1, ffn_dim=64, dropout=0.0)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = SASRec(**config).eval()
    scores = score_rows(model, rows)
    real = [
        {"source_id": row["source_id"], "data_row_1based": row["data_row_1based"],
         "real_history_length": sum(row["history_mask"]), **score}
        for row, score in zip(rows, scores)
    ]
    # Reuse two valid video queries; the synthetic history has no source position.
    empty = dict(rows[0], history_query_indices=[0] * config["max_len"],
                 history_mask=[0] * config["max_len"])
    empty_score, = score_rows(model, [empty])
    design = "第一阶段/项目详细技术方案_2026-11-30.md"
    code = (HERE / "model.py", HERE / "forward_check.py", HERE / "generate_samples.py",
            PROJECT / "第二阶段/数据处理/common.py")
    return {
        "started_at_beijing": started, "finished_at_beijing": now(),
        "repository_head": git_revision("rev-parse", "HEAD"),
        "design": {"path": design, "last_commit": git_revision("log", "-1", "--format=%H", "--", design)},
        "worktree_code_sha256": {p.relative_to(PROJECT).as_posix(): fingerprint(p)["sha256"] for p in code},
        "inputs": {"samples": fingerprint(samples), "special_tokens": fingerprint(TOKENS)},
        "runtime": {"python": sys.version.split()[0], "executable": sys.executable,
                    "torch": torch.__version__, "device": str(model.video_embedding.weight.device),
                    "dtype": str(model.video_embedding.weight.dtype), "cpu_threads": torch.get_num_threads()},
        "model_config": config, "initialization_seed": seed, "learning_rate": None,
        "optimizer_steps": 0, "mode": "eval / inference_mode", "sample_limit": limit,
        "real_positions": real,
        "constructed_all_pad": {"real_history_length": 0, **empty_score},
    }


def main():
    """读取命令行选项并运行前向检查，将记录打印或写入指定 JSON 文件。无函数参数，无返回值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output", type=Path, help="New JSON run record; otherwise print to stdout")
    args = parser.parse_args()
    record = run(args.samples, args.limit, args.seed)
    if args.output is None:
        print(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, record)
        print(args.output)


if __name__ == "__main__":
    main()
