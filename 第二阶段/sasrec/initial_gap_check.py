"""在冻结验证集上复评五组 SASRec 权重，并按目标与最近十条真实历史的关系汇总排名。"""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import torch

from checkpoints import load_checkpoint
from model import SASRec
from validation import load_validation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA_CODE = ROOT / "第二阶段/数据处理"
sys.path.insert(0, str(DATA_CODE))
from common import fingerprint, load_json, now

OUTPUT = ROOT / "output/sasrec"
OLD = OUTPUT / "2026-12-10-freq2"
EVIDENCE = HERE / "verification/2026-12-13"
GROUPS = (
    "target_equals_last_history",
    "target_in_earlier_history_2_to_10",
    "target_not_in_recent_10_history",
)


def rank_at_slots(scores, queries, slots):
    """对每行的指定候选求排名。输入为分数矩阵、候选查询索引和各行槽位，返回从 1 起的排名。"""
    selected = scores.gather(1, slots[:, None])
    # 在冻结候选映射中 query = action + 1，所以两者的升序完全相同。
    tied_first = (scores == selected) & (queries < queries[slots, None])
    return 1 + ((scores > selected) | tied_first).sum(dim=1)


@torch.inference_mode()
def score_positions(model, data, batch_size=256):
    """逐日对合法候选打分。输入为模型、验证数据及批量大小，返回用户、目标排名、分组及合法末条排名。"""
    device = model.video_embedding.weight.device
    model.eval()
    users, ranks, groups, last_ranks = [], [], [], []
    for day in data.days:
        queries = day.candidate_queries.to(device)
        candidates = model.video_embedding(queries)
        # 查询索引由冻结视频表分配，PAD、UNK 和当天缺席的视频均保留 -1。
        slot_by_query = torch.full((model.video_embedding.num_embeddings,), -1, device=device)
        slot_by_query[queries] = torch.arange(len(queries), device=device)
        histories = day.histories.to(device)
        targets = day.target_slots.to(device)
        users.append(day.users)
        day_ranks, day_groups, day_last = [], [], []
        for history, slots in zip(histories.split(batch_size), targets.split(batch_size)):
            states = model.encode_history(history, history.ne(0))
            scores = states @ candidates.T
            if not torch.isfinite(scores).all():
                raise ValueError("Non-finite validation candidate scores")
            day_ranks.append(rank_at_slots(scores, queries, slots))
            # parse_history 已校验左侧补零。空历史末槽为 PAD，合法目标始终是库内真实 ID。
            matches = history.eq(queries[slots, None])
            group = torch.where(matches[:, -1], 0, torch.where(matches[:, :-1].any(dim=1), 1, 2))
            day_groups.append(group)
            last_slots = slot_by_query[history[:, -1]]
            legal = last_slots >= 0
            # 对缺席项临时用槽 0 取值，随即剔除，保留与目标完全相同的分数矩阵及同分规则。
            day_last.append(rank_at_slots(scores, queries, last_slots.clamp_min(0))[legal])
        ranks.append(torch.cat(day_ranks).cpu())
        groups.append(torch.cat(day_groups).cpu())
        last_ranks.append(torch.cat(day_last).cpu())
    return torch.cat(users), torch.cat(ranks), torch.cat(groups), torch.cat(last_ranks)


def median(ranks):
    """求位置排名的通常中位数。输入为一维排名张量，返回中位数（偶数取中间两数均值）或空值。"""
    return torch.quantile(ranks.double(), 0.5).item() if ranks.numel() else None


def user_mean(users, values, counts):
    """计算分组对整体验证指标的贡献。输入为组内用户及数值、全体用户位置数，返回用户等权均值。"""
    totals = torch.bincount(users, weights=values, minlength=len(counts))
    active = counts > 0
    return (totals[active] / counts[active]).mean().item()


def summarize(coverage, users, ranks, groups, last_ranks):
    """用冻结分母汇总逐位置结果。输入为覆盖数、用户、目标排名、组号及合法末条排名，返回指标字典。"""
    counts = torch.bincount(users, minlength=coverage["fixed_users"])
    if (len(ranks) != coverage["scoreable_positions"]
            or int((counts > 0).sum()) != coverage["scoreable_users"]):
        raise ValueError("Scored validation positions or users differ from frozen coverage")
    hits = (ranks <= 10).double()
    gains = hits / torch.log2(1.0 + ranks.double())
    overall = {
        "recall_at_10": user_mean(users, hits, counts),
        "ndcg_at_10": user_mean(users, gains, counts),
        "positions_hit_at_10": int(hits.sum()),
        "positions_hit_at_1": int((ranks == 1).sum()),
        "users_with_hit_at_10": users[hits.bool()].unique().numel(),
    }
    masks = {label: groups == i for i, label in enumerate(GROUPS)}
    masks["target_in_recent_10_history"] = (groups == 0) | (groups == 1)
    by_history = {}
    for label, mask in masks.items():
        selected = ranks[mask]
        by_history[label] = {
            "positions": selected.numel(),
            "positions_hit_at_10": int(hits[mask].sum()),
            "positions_hit_at_1": int((selected == 1).sum()),
            "recall_at_10_contribution": user_mean(users[mask], hits[mask], counts),
            "ndcg_at_10_contribution": user_mean(users[mask], gains[mask], counts),
            "median_target_rank": median(selected),
        }
    for key, expected in (("positions", len(ranks)), ("positions_hit_at_10", overall["positions_hit_at_10"]),
                          ("positions_hit_at_1", overall["positions_hit_at_1"])):
        if sum(by_history[g][key] for g in GROUPS) != expected:
            raise ValueError(f"Group count mismatch: {key}")
    for key in ("recall_at_10", "ndcg_at_10"):
        total = math.fsum(by_history[g][key + "_contribution"] for g in GROUPS)
        if not math.isclose(total, overall[key], rel_tol=0.0, abs_tol=1e-15):
            raise ValueError(f"Group contribution mismatch: {key}")
    return {
        **overall, "history_groups": by_history,
        "last_history_in_legal_candidates": {
            "positions": last_ranks.numel(),
            "mean_rank": last_ranks.double().mean().item() if last_ranks.numel() else None,
            "median_rank": median(last_ranks),
            "positions_hit_at_1": int((last_ranks == 1).sum()),
        },
    }


def state_sha256(model):
    """为重建的初始状态生成可复核指纹。输入为模型，返回依次拼接排序后的参数名和张量原始字节的 SHA-256。"""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def sha256_files(paths):
    """计算输入文件指纹。输入为项目内路径序列，返回相对路径到 SHA-256 的映射。"""
    return {p.relative_to(ROOT).as_posix(): fingerprint(p)["sha256"] for p in paths}


def metric_differences(result, reference):
    """对照运行记录。输入为复评指标和原始指标，返回两个全精度绝对差。"""
    return {"abs_recall_diff": abs(result["recall_at_10"] - reference["recall_at_10"]),
            "abs_ndcg_diff": abs(result["ndcg_at_10"] - reference["ndcg_at_10"])}


def main():
    """依次复评任务指定的五组权重。无参数，生成验证证据 JSON，若复评不一致则抛出异常。"""
    receipts = {
        "A": HERE / "verification/2026-12-10/training_5epochs.json",
        "B": EVIDENCE / "training_emb64_5epochs.json",
        "C": EVIDENCE / "training_lr0005_5epochs.json",
    }
    missing = [path.name for path in receipts.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing completed training receipts: " + ", ".join(missing))
    if Path(sys.prefix).name != "9517_fuxian" or not torch.cuda.is_available():
        raise RuntimeError("This validation run requires CUDA in 9517_fuxian")
    device = torch.device("cuda")
    runs = {name: load_json(path) for name, path in receipts.items()}
    configs = {
        "A": HERE / "baseline_ge2_config.json",
        "B": HERE / "tuning_ge2_emb64_config.json",
        "C": HERE / "tuning_ge2_lr0005_config.json",
    }
    train_dirs = {
        "A": OLD / "train_to5", "B": OUTPUT / "2026-12-13-freq2-emb64/train",
        "C": OUTPUT / "2026-12-13-freq2-lr0005/train",
    }
    initial32 = OLD / "train/initial_reference.pt"
    replay = HERE / "verification/2026-12-10/checkpoint_replay.json"
    initial32_hash = next(c["sha256"] for c in load_json(replay)["checkpoints"]
                          if c["path"] == initial32.relative_to(ROOT).as_posix())
    if fingerprint(initial32)["sha256"] != initial32_hash:
        raise ValueError("32-dimensional initial checkpoint hash mismatch")
    base = load_json(configs["A"])
    best_epochs = {}
    for name, run in runs.items():
        if run["status"] != "complete" or [e["epoch"] for e in run["epochs"]] != list(range(1, 6)):
            raise ValueError(f"Incomplete five-epoch run: {name}")
        best = max(run["epochs"], key=lambda e: e["validation"]["ndcg_at_10"])
        if run["best_epoch"] != best["epoch"] or run["best_ndcg_at_10"] != best["validation"]["ndcg_at_10"]:
            raise ValueError(f"Best epoch mismatch: {name}")
        best_epochs[name] = best
        run_dir = train_dirs[name]
        if (fingerprint(configs[name])["sha256"] != run["identity"]["config"]
                or fingerprint(run_dir / "run.json")["sha256"] != fingerprint(receipts[name])["sha256"]
                or fingerprint(run_dir / "best.pt")["sha256"] != run["checkpoints"]["best"]["sha256"]
                or run["config"]["data"] != base["data"]):
            raise ValueError(f"Training inputs, receipt or checkpoint mismatch: {name}")
    code_paths = [ROOT / path for path in runs["A"]["identity"]["code"]]
    code_hashes = sha256_files(code_paths)
    if any(run["identity"]["code"] != code_hashes for run in runs.values()):
        raise ValueError("Source files do not match the three training runs")
    data = load_validation(ROOT / base["data"]["root"])
    report = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "partition": "validation", "data_version": base["data"]["version"], "coverage": data.coverage,
        "device": {"device": str(device), "gpu": torch.cuda.get_device_name(device),
                   "python_executable": sys.executable, "pytorch": str(torch.__version__), "cuda": torch.version.cuda},
        "validation_batch_size": 256,
        "code_sha256": {**code_hashes, **sha256_files([Path(__file__).resolve()])},
        "config_sha256": sha256_files([*configs.values(), train_dirs["A"] / "config.json"]),
        "receipt_sha256": sha256_files([*receipts.values(), replay]),
        "checkpoint_sha256": sha256_files([initial32, *(d / "best.pt" for d in train_dirs.values())]),
        "weights": {},
    }
    for label, name, initial in (("initial_dim32", "A", True), ("config_A_best", "A", False),
                                 ("initial_dim64", "B", True), ("config_B_best", "B", False),
                                 ("config_C_best", "C", False)):
        run = runs[name]
        cfg = base if label == "initial_dim32" else run["config"]
        seed = cfg["training"]["initialization_seed"]
        torch.manual_seed(seed)
        model = SASRec(**cfg["model_config"]).to(device)
        epoch = 0 if initial else best_epochs[name]["epoch"]
        origin = {"epoch": epoch}
        if label == "initial_dim64":
            origin.update(initialization_seed=seed, state_sha256=state_sha256(model))
        else:
            checkpoint = initial32 if initial else train_dirs[name] / "best.pt"
            optimizer = torch.optim.Adam(model.parameters())
            info = load_checkpoint(checkpoint, model, optimizer, config=cfg, restore_rng=False)
            if info["epoch"] != epoch:
                raise ValueError(f"Checkpoint epoch mismatch: {label}")
            origin["checkpoint"] = checkpoint.relative_to(ROOT).as_posix()
            del optimizer
        result = summarize(data.coverage, *score_positions(model, data, report["validation_batch_size"]))
        reference = run["initial_validation"] if initial else best_epochs[name]["validation"]
        differences = metric_differences(result, reference)
        report["weights"][label] = {**origin, **result, **differences}
        if label == "initial_dim32":
            report["weights"][label]["config_C_initial_comparison"] = metric_differences(
                result, runs["C"]["initial_validation"])
        print(label, json.dumps(differences), flush=True)
    # 字典顺序 A、B、C 保证 NDCG 相同时选用任务单规定的首个配置。
    winner = max(best_epochs, key=lambda name: best_epochs[name]["validation"]["ndcg_at_10"])
    report["selected_trained_baseline"] = {"config": winner, "epoch": best_epochs[winner]["epoch"],
                                           "ndcg_at_10": best_epochs[winner]["validation"]["ndcg_at_10"]}
    report["recorded_at_beijing"] = now()
    destination = EVIDENCE / "initial_vs_trained.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    comparisons = [*report["weights"].values(), report["weights"]["initial_dim32"]["config_C_initial_comparison"]]
    if any(c["abs_recall_diff"] != 0.0 or c["abs_ndcg_diff"] != 0.0 for c in comparisons):
        raise ValueError(f"Validation reproduction differences recorded in {destination}")
    print(f"Complete: {destination}", flush=True)


if __name__ == "__main__":
    main()
