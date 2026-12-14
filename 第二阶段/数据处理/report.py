"""第二阶段数据处理的统计报告环节，依据独立核对通过的阶段记录生成统计摘要和历史长度阈值记录。"""
import argparse
from decimal import Decimal
from pathlib import Path

from common import fingerprint, load_json, now, require, write_json


def load_verified(folder):
    """读取运行目录 folder 中的核对记录并校验前序阶段记录的摘要，返回核对记录和按阶段名索引的结果字典。"""
    check = load_json(folder / "check.stage.json")
    require(check["status"] == check["result"]["status"] == "PASS", "独立核对尚未通过")
    results = {}
    for name, item in check["previous_stage_records"].items():
        path = folder / f"{name}.stage.json"
        require(fingerprint(path)["sha256"] == item["sha256"], f"核对后的阶段记录变化: {name}")
        results[name] = load_json(path)["result"]
    return check, results


def main():
    """从命令行读取运行目录、正历史长度百分位、选择理由及输出路径，写出 Markdown 报告和阈值 JSON，返回 None。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--percentile", type=int, choices=(1, 5, 10, 25, 50), required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--threshold-json", type=Path, required=True)
    args = parser.parse_args()
    require(not args.markdown.exists() and not args.threshold_json.exists(), "拒绝覆盖旧报告")
    check, stages = load_verified(args.folder)
    freq = stages["frequency"]
    hist = freq["training_h_distribution"]
    selected = hist["positive_h_quantiles"][str(args.percentile)]
    distribution = fingerprint(args.folder / "training_h_distribution.csv")
    expected = next(item["sha256"] for item in load_json(args.folder / "history.stage.json")["outputs"]
                    if Path(item["path"]).name == "training_h_distribution.csv")
    require(distribution["sha256"] == expected, "训练 h 分布已变化")
    decision = {
        "run_id": check["run_id"], "rule_version": check["rule_version"],
        "h_sparse": selected["h"], "positive_h_percentile": args.percentile,
        "selection_reason": args.reason, "sparse_positions_in_training": selected["positions"],
        "distribution_scope": "新版低频前训练交集，每个保留代表交互一次",
        "training_h_denominator": freq["train_records"],
        "positive_h_denominator": hist["positive_h_positions"],
        "zero_h_positions": hist["zero_h_positions"],
        "candidate_quantiles_nearest_rank": hist["positive_h_quantiles"],
        "distribution_file": distribution, "decided_at_beijing": now(),
    }
    labels = ("原始全量", "v2 质量后全量", "v2 筛选前训练交集", "v2 筛选后训练交集")
    with args.markdown.open("x", encoding="utf-8", newline="\n") as f:
        f.write(f"# v2 全量统计 {check['run_id']}\n\n")
        f.write(f"独立核对完成于 {check['finished_at_beijing']}。\n\n")
        f.write("| 范围 | 用户 | 视频 | 观看记录 | 不同用户–视频组合 | 稀疏度 | 用户序列长度中位数 |\n")
        f.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for label, scope in zip(labels, ("raw_full", "quality_full", "quality_train", "filtered_train")):
            d = stages["stats"]["results"][scope]
            sparse = d["sparsity"]["percent"]
            percent = "不可计算" if sparse is None else f"{Decimal(sparse):.4f}%"
            f.write(f"| {label} | {d['users']:,} | {d['videos']:,} | {d['records']:,} | "
                    f"{d['sparsity']['P']:,} | {percent} | {d['sequence_lengths']['median']} |\n")
        f.write(f"\n`h_sparse={selected['h']}`。{args.reason}\n")
    write_json(args.threshold_json, decision)


if __name__ == "__main__":
    main()
