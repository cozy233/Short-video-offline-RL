"""SASRec 基线验证模块，在冻结验证位置上对当日全部合法候选打分，按用户等权汇总指标。"""

from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch

from sample_inputs import _key, _PositionRows, _rows
from sample_rules import load_candidate_sets, parse_history


FREQ2_COVERAGE = {
    "original_positions": 137817, "scoreable_positions": 82087,
    "fixed_users": 760, "scoreable_users": 745,
}


@dataclass
class ValidationDay:
    """保存一天的候选池与可打分位置。

    candidate_queries 是当日候选视频的查询索引。histories 是各位置的历史查询索引序列，
    target_slots 和 users 分别是与每行历史对应的目标候选槽位和固定验证用户编号。
    """

    candidate_queries: torch.Tensor
    histories: torch.Tensor
    target_slots: torch.Tensor
    users: torch.Tensor


@dataclass
class ValidationData:
    """保存分日验证输入 days 和覆盖计数 coverage（原始与可打分位置数、固定与可打分用户数）。"""

    days: list[ValidationDay]
    coverage: dict


def _checked_slot(key, position, feature, candidate, pools):
    """核对同一验证位置的记录，返回（推荐日期，目标在当日候选池中的槽位）。

    key 为来源和行号组成的位置键，position 为冻结位置记录，feature 和 candidate 分别为
    对应的特征行与目标候选行，pools 按推荐日期提供合法候选池。
    """
    for row, retained in ((feature, "retained"), (candidate, "trace_retained")):
        if (row["target_partition"] != "validation" or row[retained] != "1"
                or row["representative_position"] != position["data_row_1based"]):
            raise ValueError(f"{key}: expected retained validation representative")
        for field in ("user_id_normalized", "timestamp_exact", "video_id_normalized"):
            if row[field] != position[field]:
                raise ValueError(f"{key}: mismatched {field} in validation inputs")
    day = candidate["recommendation_date"]
    pool = pools[day]
    if (position["candidate_legal"] != "1" or candidate["target_legal"] != "1"
            or candidate["target_in_library"] != "1"
            or int(candidate["candidate_count"]) != len(pool.queries)):
        raise ValueError(f"{key}: scoreable target and daily candidate pool disagree")
    slot = pool.slot_by_action.get(int(candidate["target_action_index"]))
    if (slot is None or pool.queries[slot] != int(candidate["target_query_index"])
            or pool.videos[slot] != position["video_id_normalized"]):
        raise ValueError(f"{key}: logged target missing from its legal candidate pool")
    return day, slot


def load_validation(root: Path, expected_coverage=FREQ2_COVERAGE) -> ValidationData:
    """读取冻结表、核对覆盖计数，返回按日分组的可打分位置与覆盖计数（ValidationData）。

    root 为冻结输入根目录，expected_coverage 给出预期的原始位置数、可打分位置数、
    固定用户数和可打分用户数。
    """
    root = Path(root)
    pools = load_candidate_sets(root / "candidates/candidate_sets.csv")
    groups = defaultdict(list)
    originals, scoreable = Counter(), Counter()
    with ExitStack() as stack:
        fixed = {}
        for row in _rows(stack, root / "day5/users.csv"):
            if row["partition"] == "validation":
                user = row["user_id_normalized"]
                if user in fixed:
                    raise ValueError(f"Duplicate fixed validation user {user}")
                fixed[user] = (int(row["all"]), int(row["scoreable"]))
        user_index = {user: i for i, user in enumerate(fixed)}
        features = _PositionRows(stack, root / "features/target_features.csv.gz")
        candidates = _PositionRows(stack, root / "candidates/target_candidates.csv")
        previous = None
        for position in _rows(stack, root / "day5/positions.csv.gz"):
            if position["partition"] != "validation":
                continue
            key = _key(position)
            if previous is not None and key <= previous:
                raise ValueError(f"{key}: repeated or out-of-order validation position")
            previous = key
            user = position["user_id_normalized"]
            if user not in fixed or position["scoreable"] not in ("0", "1"):
                raise ValueError(f"{key}: invalid fixed user or scoreable flag")
            originals[user] += 1
            if position["scoreable"] == "0":
                continue
            feature = features.take([key])[key]
            candidate = candidates.take([key])[key]
            day, slot = _checked_slot(key, position, feature, candidate, pools)
            history = parse_history(feature)
            groups[day].append((history.queries, slot, user_index[user]))
            scoreable[user] += 1

    for user, counts in fixed.items():
        if counts != (originals[user], scoreable[user]):
            raise ValueError(f"{user}: validation position counts differ from frozen user table")
    coverage = dict(original_positions=originals.total(), scoreable_positions=scoreable.total(),
                    fixed_users=len(fixed), scoreable_users=len(scoreable))
    if coverage != expected_coverage:
        raise ValueError(f"Validation coverage differs: observed {coverage}, expected {expected_coverage}")

    days = []
    for day, records in sorted(groups.items()):
        histories, slots, users = zip(*records)
        days.append(ValidationDay(torch.tensor(pools[day].queries), torch.tensor(histories),
                                  torch.tensor(slots), torch.tensor(users)))
    return ValidationData(days, coverage)


@torch.inference_mode()
def evaluate(model, data: ValidationData, batch_size=256) -> dict:
    """对当日全部候选按得分降序排名，同分按固定动作索引升序，先在用户内平均再对用户等权平均。

    model 提供历史编码与候选视频嵌入，data 包含分日验证输入与覆盖计数，
    batch_size 为每批最多处理的位置数。返回包含覆盖计数、候选不足十个的位置数、
    Recall@10 和 NDCG@10 的字典；无可打分位置时两项指标为 None。
    """
    if batch_size < 1:
        raise ValueError("Validation batch size must be positive")
    previous_mode = model.training
    device = model.video_embedding.weight.device
    model.eval()
    users, ranks = [], []
    short_pool_positions = 0
    try:
        for day in data.days:
            queries = day.candidate_queries.to(device)
            candidates = model.video_embedding(queries)
            histories = day.histories.to(device)
            targets = day.target_slots.to(device)
            day_ranks = []
            for history, slots in zip(histories.split(batch_size), targets.split(batch_size)):
                states = model.encode_history(history, history.ne(0))
                scores = states @ candidates.T
                if not torch.isfinite(scores).all():
                    raise ValueError("Non-finite validation candidate scores")
                # Gather from the same score matrix, including at exact ties.
                target_scores = scores.gather(1, slots[:, None])
                tied_first = (scores == target_scores) & (queries < queries[slots, None])
                day_ranks.append(1 + ((scores > target_scores) | tied_first).sum(dim=1))
            users.append(day.users)
            ranks.append(torch.cat(day_ranks).cpu())
            if len(queries) < 10:
                short_pool_positions += len(day.users)
    finally:
        model.train(previous_mode)

    recall = ndcg = None
    if ranks:
        users = torch.cat(users)
        ranks = torch.cat(ranks)
        counts = torch.bincount(users, minlength=data.coverage["fixed_users"])
        active = counts > 0
        if len(ranks) != data.coverage["scoreable_positions"] or int(active.sum()) != data.coverage["scoreable_users"]:
            raise ValueError("Scored positions or users differ from validation coverage")
        hits = (ranks <= 10).double()
        gain = hits / torch.log2(1.0 + ranks.double())
        recall_totals = torch.bincount(users, weights=hits, minlength=len(counts))
        ndcg_totals = torch.bincount(users, weights=gain, minlength=len(counts))
        recall = (recall_totals[active] / counts[active]).mean().item()
        ndcg = (ndcg_totals[active] / counts[active]).mean().item()
    return {**data.coverage, "short_pool_positions": short_pool_positions,
            "recall_at_10": recall, "ndcg_at_10": ndcg}
