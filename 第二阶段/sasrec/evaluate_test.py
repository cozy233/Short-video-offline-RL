"""对验证集选定的 SASRec 配置 B 第 4 轮做一次冻结测试集评估。

输入为配置 B、训练收据、最佳权重和冻结数据表。加载时保留全部测试位置及
固定用户的覆盖分母，仅把合法且可评分的测试位置交给模型。正式基线和按相同
种子重建的初始参照各走两条评估路径，两条路径都按当日全部合法候选排序并
按用户等权汇总。输出 JSON 及其逐字节副本记录成绩、覆盖范围和指标限制。
"""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
import json
from math import floor
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from checkpoints import load_checkpoint
from initial_gap_check import score_positions, state_sha256, summarize
from model import SASRec
from sample_inputs import _key, _PositionRows, _rows
from sample_rules import load_candidate_sets, parse_history
from validation import ValidationData, ValidationDay, evaluate
# initial_gap_check 按冻结训练代码的约定把数据处理目录加入模块路径。
from common import fingerprint, load_json, now


FREQ2_TEST_COVERAGE = {
    "original_positions": 235846, "scoreable_positions": 58524,
    "fixed_users": 669, "scoreable_users": 651,
    "no_target_users": 17, "users_with_original_targets": 652,
}
HISTORY_GROUPS = ("zero", "sparse", "other", "unknown")


def _fixed_test_users(rows):
    """读取固定用户表的行迭代器，返回测试用户到其原始及可评分位置数的映射。"""
    fixed = {}
    for row in rows:
        if row["partition"] == "test":
            user = row["user_id_normalized"]
            if not user or user in fixed:
                raise ValueError(f"测试用户标识为空或重复，user={user!r}")
            fixed[user] = (int(row["all"]), int(row["scoreable"]))
    return fixed


def _test_date(position):
    """按冻结候选规则读取位置的精确 Unix 秒时间戳，返回其北京时间 ISO 日期。"""
    try:
        epoch_day = (floor(Decimal(position["timestamp_exact"])) + 8 * 3600) // 86400
        return (date(1970, 1, 1) + timedelta(days=epoch_day)).isoformat()
    except (InvalidOperation, OverflowError, ValueError) as error:
        raise ValueError(f"{_key(position)} 的精确时间戳无法确定测试日期") from error


def _test_slot(key, position, feature, candidate, day, pool):
    """输入原始位置键、位置、特征、目标候选、日期及候选池，核对身份后返回目标槽位。"""
    for row, flag in ((feature, "retained"), (candidate, "trace_retained")):
        if (row["target_partition"] != "test" or row.get("fixed_user_group", "test") != "test" or row[flag] != "1"
                or row["representative_position"] != position["data_row_1based"]):
            raise ValueError(f"{key} 未关联到保留的测试代表位置")
        for field in ("user_id_normalized", "timestamp_exact", "video_id_normalized"):
            if row[field] != position[field]:
                raise ValueError(f"{key} 的 {field} 与原始测试位置不一致")
    if (position["representative_position"] != position["data_row_1based"]
            or candidate["recommendation_date"] != day or position["candidate_legal"] != "1"
            or candidate["target_legal"] != "1" or candidate["target_in_library"] != "1"
            or int(candidate["candidate_count"]) != len(pool.queries)):
        raise ValueError(f"{key} 的代表位置、日期、目标合法性或当日候选数不一致")
    slot = pool.slot_by_action.get(int(candidate["target_action_index"]))
    if (slot is None or pool.queries[slot] != int(candidate["target_query_index"])
            or pool.videos[slot] != position["video_id_normalized"]):
        raise ValueError(f"{key} 的目标视频、动作及查询索引无法对应到当日合法候选池")
    return slot


def load_test(root: Path, expected_coverage=FREQ2_TEST_COVERAGE):
    """从数据根目录读取测试集并校验六个冻结分母。

    root 是含 day5、features、candidates 的目录，expected_coverage 指定预期的六个
    位置及用户计数，默认使用正式测试分母。返回三元组：双路径共用的 ValidationData、
    含分母与每日明细的覆盖字典、四个历史组各自的原始与可评分计数。所有原始测试
    位置计入分母；仅可评分位置读取模型特征。默认分母还须匹配冻结日期及历史组。
    """
    root = Path(root)
    pools = load_candidate_sets(root / "candidates/candidate_sets.csv")
    originals, scoreable = Counter(), Counter()
    original_groups, scoreable_groups = Counter(), Counter()
    day_originals = Counter()
    records = defaultdict(list)
    with ExitStack() as stack:
        fixed = _fixed_test_users(_rows(stack, root / "day5/users.csv"))
        user_index = {user: i for i, user in enumerate(fixed)}
        features = _PositionRows(stack, root / "features/target_features.csv.gz")
        candidates = _PositionRows(stack, root / "candidates/target_candidates.csv")
        previous = None
        for position in _rows(stack, root / "day5/positions.csv.gz"):
            if position["partition"] != "test":
                continue
            key = _key(position)
            if previous is not None and key <= previous:
                raise ValueError(f"{key} 的测试位置重复或顺序异常，前一位置为 {previous}")
            previous = key
            user = position["user_id_normalized"]
            group = position["history_group"]
            if user not in fixed or position["scoreable"] not in ("0", "1") or group not in HISTORY_GROUPS:
                raise ValueError(f"{key} 的固定测试用户、可评分标记或历史组无效")
            day = _test_date(position)
            if day not in pools:
                raise ValueError(f"{key} 缺少 {day} 的冻结候选池")
            originals[user] += 1
            original_groups[group] += 1
            day_originals[day] += 1
            if position["scoreable"] == "0":
                continue
            feature = features.take([key])[key]
            candidate = candidates.take([key])[key]
            slot = _test_slot(key, position, feature, candidate, day, pools[day])
            history = parse_history(feature)
            records[day].append((history.queries, slot, user_index[user]))
            scoreable[user] += 1
            scoreable_groups[group] += 1

    for user, expected in fixed.items():
        if expected != (originals[user], scoreable[user]):
            raise ValueError(f"用户 {user} 的原始或可评分位置计数与冻结用户表不符")
    counts = {
        "original_positions": originals.total(), "scoreable_positions": scoreable.total(),
        "fixed_users": len(fixed), "scoreable_users": len(scoreable),
        "no_target_users": len(fixed) - len(originals), "users_with_original_targets": len(originals),
    }
    if counts != expected_coverage:
        raise ValueError(f"测试覆盖分母不一致，实测 {counts}，预期 {expected_coverage}")

    days, daily = [], {}
    for day in sorted(day_originals):
        entries = records[day]
        pool = pools[day]
        daily[day] = {"candidate_count": len(pool.queries), "original_positions": day_originals[day],
                      "scoreable_positions": len(entries)}
        if entries:
            histories, slots, users = zip(*entries)
            days.append(ValidationDay(torch.tensor(pool.queries), torch.tensor(histories),
                                      torch.tensor(slots), torch.tensor(users)))
    dates = list(daily)
    coverage = {
        **counts,
        "position_coverage": scoreable.total() / originals.total() if originals else None,
        "user_coverage": len(scoreable) / len(fixed) if fixed else None,
        "test_days": len(dates), "first_date": dates[0] if dates else None,
        "last_date": dates[-1] if dates else None, "daily": daily,
    }
    summary = {}
    for group in HISTORY_GROUPS:
        original, scored = original_groups[group], scoreable_groups[group]
        summary[group] = {
            "original_positions": original, "scoreable_positions": scored,
            "position_coverage": scored / original if original else None,
            "status": "可计算位置覆盖率" if original else "0/0 不可计算",
        }
    if expected_coverage == FREQ2_TEST_COVERAGE:
        if (len(dates), coverage["first_date"], coverage["last_date"]) != (8, "2020-08-29", "2020-09-05"):
            raise ValueError(f"测试日期与冻结的八天不符，实测 {dates}")
        if (original_groups["other"], scoreable_groups["other"]) != (235846, 58524):
            raise ValueError(f"测试历史组计数与冻结结果不符，实测 {summary}")
    return ValidationData(days, counts), coverage, summary


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN_DIR = ROOT / "output/sasrec/2026-12-13-freq2-emb64"
EVIDENCE = HERE / "verification/2026-12-13"
CONFIG = HERE / "tuning_ge2_emb64_config.json"
CHECKPOINT = RUN_DIR / "train/best.pt"
PRIMARY = RUN_DIR / "test/test_evaluation.json"
COPY = EVIDENCE / "test_evaluation.json"

SELECTION_SHA256 = "a782c52d19bc6627c764d0051da050ed8844474f48606cfc05ff89203761b014"
CHECKPOINT_SHA256 = "719a21253101268cbcc7d379d5eb13d549a14a775d1ad39612f4579be86cd7f0"
INITIAL_SHA256 = "dac7e247b5fa9f7f766947b70e35674522e03cbe6bffc39638d8932d906d559f"
BATCH_SIZE = 256


def relative(path):
    """输入项目内文件路径，返回用于证据索引的项目相对路径。"""
    return path.relative_to(ROOT).as_posix()


def checked_sha256(path, expected):
    """输入文件路径与冻结指纹，返回实测 SHA-256；不一致时给出路径与实测值。"""
    actual = fingerprint(path)["sha256"]
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {actual}")
    return actual


def verify_provenance():
    """校验第②步选型证据、B 训练收据、检查点、配置、源码和输入；无参数，返回收据与指纹字典。"""
    selection_path = EVIDENCE / "initial_vs_trained.json"
    verified_receipt = EVIDENCE / "training_emb64_5epochs.json"
    run_path = RUN_DIR / "train/run.json"
    selection_digest = checked_sha256(selection_path, SELECTION_SHA256)
    selection = load_json(selection_path)
    chosen = selection["selected_trained_baseline"]
    if (selection["partition"] != "validation" or chosen["config"] != "B" or chosen["epoch"] != 4
            or selection["weights"]["initial_dim64"]["state_sha256"] != INITIAL_SHA256):
        raise ValueError("第②步记录与冻结的配置 B、第 4 轮或初始参照不一致")

    receipt_digest = selection["receipt_sha256"][relative(verified_receipt)]
    receipts = {relative(selection_path): selection_digest,
                relative(verified_receipt): checked_sha256(verified_receipt, receipt_digest),
                relative(run_path): checked_sha256(run_path, receipt_digest)}
    run = load_json(run_path)
    config_digest = checked_sha256(CONFIG, run["identity"]["config"])
    config = load_json(CONFIG)
    if (run["status"] != "complete" or run["best_epoch"] != 4 or config != run["config"]
            or run["best_ndcg_at_10"] != chosen["ndcg_at_10"]
            or run["checkpoints"]["best"]["sha256"] != CHECKPOINT_SHA256
            or config["training"]["initialization_seed"] != 20261209):
        raise ValueError("训练收据与冻结配置、检查点或验证选型记录不符")
    checkpoint_digest = checked_sha256(CHECKPOINT, CHECKPOINT_SHA256)

    code = {name: checked_sha256(ROOT / name, digest)
            for name, digest in run["identity"]["code"].items()}
    data_root = ROOT / config["data"]["root"]
    frozen = {name: checked_sha256(data_root / name, digest)
              for name, digest in config["data"]["frozen_input_sha256"].items()}
    if len(code) != 9 or len(frozen) != 8:
        raise ValueError("冻结训练清单应含 9 份源码和 8 份输入")
    replay_code = HERE / "initial_gap_check.py"
    code[relative(replay_code)] = checked_sha256(replay_code, selection["code_sha256"][relative(replay_code)])
    for path in (Path(__file__).resolve(), HERE / "test_evaluate_test.py"):
        code[relative(path)] = fingerprint(path)["sha256"]
    return run, {
        "code_sha256": code, "config_sha256": {relative(CONFIG): config_digest},
        "receipt_sha256": receipts, "checkpoint_sha256": {relative(CHECKPOINT): checkpoint_digest},
        "frozen_input_root": relative(data_root), "frozen_input_sha256": frozen,
    }


def frozen_models(run, device):
    """输入已核验的 B 训练收据和设备，返回第 4 轮与初始参照各自的模型、角色及来源。"""
    config = run["config"]
    seed = config["training"]["initialization_seed"]
    torch.manual_seed(seed)
    initial = SASRec(**config["model_config"]).to(device)
    digest = state_sha256(initial)
    if digest != INITIAL_SHA256:
        raise ValueError(f"64 维初始权重指纹不符: {digest}")
    baseline = SASRec(**config["model_config"]).to(device)
    optimizer = torch.optim.Adam(baseline.parameters())
    checkpoint = load_checkpoint(CHECKPOINT, baseline, optimizer, config=config, restore_rng=False)
    progress = checkpoint["progress"]
    if (checkpoint["epoch"] != 4 or progress["best_epoch"] != 4 or progress["identity"] != run["identity"]
            or progress["epochs"] != run["epochs"][:4]
            or progress["epochs"][-1]["cumulative_adam_steps"] != 208896):
        raise ValueError("选定检查点与第 4 轮的 208896 步训练记录不符")
    return {
        "selected_baseline": (baseline, {"role": "selected_baseline", "config": "B", "epoch": 4,
                                         "cumulative_adam_steps": 208896, "checkpoint": relative(CHECKPOINT)}),
        "initial_dim64_reference": (initial, {"role": "reference_only_not_for_selection", "config": "B",
                                              "epoch": 0, "initialization_seed": seed, "state_sha256": digest}),
    }


def evaluate_weights(model, data):
    """输入一组冻结权重及可评分测试位置，返回正式指标、逐位置分析和两个独立路径的绝对差。"""
    official = evaluate(model, data, batch_size=BATCH_SIZE)
    detail = summarize(data.coverage, *score_positions(model, data, batch_size=BATCH_SIZE))
    recall_diff = abs(official["recall_at_10"] - detail["recall_at_10"])
    ndcg_diff = abs(official["ndcg_at_10"] - detail["ndcg_at_10"])
    if recall_diff != 0.0 or ndcg_diff != 0.0:
        raise ValueError(f"双路径不一致: abs_recall_diff={recall_diff}, abs_ndcg_diff={ndcg_diff}")
    return {
        **detail, "short_pool_positions": official["short_pool_positions"],
        "official_metrics": {key: official[key] for key in ("recall_at_10", "ndcg_at_10", "short_pool_positions")},
        "abs_recall_diff": recall_diff, "abs_ndcg_diff": ndcg_diff,
    }


@contextmanager
def open_result(path, overwrite):
    """输入结果路径及覆盖许可，返回二进制流；默认独占创建，仅清理本次失败留下的空文件。"""
    if overwrite and path.exists():
        with path.open("r+b") as stream:
            yield stream
        return
    stream = path.open("x+b")
    try:
        with stream:
            yield stream
    except BaseException:
        if path.stat().st_size == 0:
            path.unlink()
        raise


def main():
    """从命令行读取可选的 --overwrite，完成单次测试及双路径复核，生成两份相同的 JSON；无返回值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="显式允许重新评估并覆盖两份测试收据")
    args = parser.parse_args()
    for path in (PRIMARY, COPY):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"结果已存在，默认拒绝再次评估: {path}")
    if Path(sys.prefix).name != "9517_fuxian" or not torch.cuda.is_available():
        raise RuntimeError("正式测试需要 9517_fuxian 环境及 CUDA GPU")
    device = torch.device("cuda")
    run, provenance = verify_provenance()
    models = frozen_models(run, device)
    print("Verified config B, epoch 4 (208896 steps), initial state, 9 frozen sources and 8 inputs.", flush=True)
    config = run["config"]
    data, coverage, groups = load_test(ROOT / config["data"]["root"])
    print(f"Loaded {coverage['scoreable_positions']}/{coverage['original_positions']} test positions.", flush=True)
    report = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "data_version": config["data"]["version"], "partition": "test", "evaluation_batch_size": BATCH_SIZE,
        "ranking": "每个可评分位置按当日全部合法候选的分数降序排序，同分按固定动作索引升序。",
        "aggregation": "先在每个用户的可评分位置内平均，再对有可评分位置的用户等权平均。",
        "device": {"device": str(device), "gpu": torch.cuda.get_device_name(device),
                   "environment": Path(sys.prefix).name, "python_executable": sys.executable,
                   "pytorch": str(torch.__version__), "cuda": torch.version.cuda},
        "provenance": provenance, "coverage": coverage, "history_group_summary": groups,
        "metrics_limitations": {
            "position_coverage": {"description": (
                f"{coverage['scoreable_positions']:,} / {coverage['original_positions']:,} = "
                f"{coverage['position_coverage']:.4%}，排序结果仅代表可评分范围。")},
            "cold_start_sparse_history": {"status": "不可计算", "description": (
                "zero 与 sparse 的原始位置和可评分位置均为 0，0/0 不可计算，不可填 0 分。"
                "本次测试无法验证冷启动或稀疏历史的泛化能力。")},
            "ctr": {"status": "暂不可计算", "reason": "缺少可匹配的逐次曝光与点击记录。"},
        },
        "evaluations": {},
    }
    PRIMARY.parent.mkdir(parents=True, exist_ok=True)
    COPY.parent.mkdir(parents=True, exist_ok=True)
    # 在打分前占用两个文件名，避免两个默认进程同时发布或重复评估。
    with open_result(PRIMARY, args.overwrite) as primary, open_result(COPY, args.overwrite) as copy:
        for label, (model, origin) in models.items():
            result = evaluate_weights(model, data)
            report["evaluations"][label] = {**origin, **result}
            print(f"{label}: Recall@10={result['recall_at_10']} NDCG@10={result['ndcg_at_10']} "
                  f"abs_recall_diff={result['abs_recall_diff']} abs_ndcg_diff={result['abs_ndcg_diff']}",
                  flush=True)
        report["recorded_at_beijing"] = now()
        payload = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        primary.write(payload)
        primary.truncate()
        primary.seek(0)
        shutil.copyfileobj(primary, copy)
        copy.truncate()
        copy.seek(0)
        if copy.read() != payload:
            raise IOError("验收副本与正式结果逐字节不符")
    digest = fingerprint(PRIMARY)["sha256"]
    checked_sha256(COPY, digest)
    print(f"Both JSON files verified: SHA-256 {digest}", flush=True)


if __name__ == "__main__":
    main()
