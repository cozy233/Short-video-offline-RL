"""第二阶段数据处理模块的单步 CQL 覆盖核查环节。基于第五天冻结记录逐用户判定可用转移，并统计相对完整会话新增的步骤和用户。"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from itertools import groupby
import json
from pathlib import Path
import subprocess
import time

from candidates import recommendation_day
from common import ROOT, fingerprint, load_json, now, require, write_json
from day5_completion import DATA, KEY, UserStream, declared_output, projected_rows, verify_input
from schema import PARTITIONS


BASELINE = DATA / "v2-week2-from-raw-20261207-01" / "day5" / "run.json"
TRACE = KEY + ("video_id_normalized", "timestamp_exact", "fixed_user_group", "target_partition",
               "representative_position", "exclusion_reasons", "retained")
EVENTS = KEY + ("timestamp_exact", "video_id", "watch_ratio_usable", "watch_ratio")
FATES = KEY + ("video_id_normalized", "retained")
SESSION = ("user_id_normalized", "partition", "session_id", "original_first_timestamp", "original_last_timestamp",
           "observed_first_timestamp", "observed_last_timestamp", "right_status", "right_evidence_position",
           "original_targets", "representative_steps", "eligible")
COUNTS = ("original_targets", "representative_positions", "observed_sessions", "complete_sessions", "complete_steps",
          "single_steps", "added_steps", "continuing_steps", "terminal_steps", "next_logged_target_outside_candidates")
ACCEPTED = {"continuing", "terminal"}


@dataclass
class TimeGroup:
    """单个用户同一精确时刻的轨迹组。timestamp 为时间戳，rows 是该时刻的全部原行，representatives 是对应代表行元组，order_known 表示顺序能否确认。"""
    timestamp: Decimal
    rows: list
    representatives: tuple
    order_known: bool

    @property
    def in_window(self):
        """返回该时间组是否属于用户的目标时间窗，依据组内一致的 target_partition 字段判定。"""
        return bool(self.rows[0]["target_partition"])


def group_trace(rows):
    """将一个用户的轨迹行列表 rows 按精确时间分组并解析各行的代表位置，返回按时间升序排列的 TimeGroup 列表。"""
    by_position = {int(row["data_row_1based"]): row for row in rows}
    require(len(by_position) == len(rows), "Duplicate trace position")
    stamped = [(Decimal(row["timestamp_exact"]), row) for row in rows]
    stamped.sort(key=lambda pair: pair[0])
    groups = []
    for timestamp, items in groupby(stamped, key=lambda pair: pair[0]):
        batch = [row for _, row in items]
        positions = {int(row["representative_position"]) for row in batch}
        representatives = tuple(by_position[position] for position in sorted(positions))
        require(all(row["target_partition"] == batch[0]["target_partition"] for row in batch), "Mixed exact-time window")
        require(all(row["data_row_1based"] == row["representative_position"] and Decimal(row["timestamp_exact"]) == timestamp
                    for row in representatives), "Alias representative identity or time differs")
        order_known = len(representatives) == 1 and not any(row["exclusion_reasons"] for row in batch)
        groups.append(TimeGroup(timestamp, batch, representatives, order_known))
    return groups


def valid_watch(event):
    """检查历史事件记录 event 的观看比可用标志与数值。记录存在且观看比可用、有限且非负时返回 True。"""
    if event is None or event["watch_ratio_usable"] != "1":
        return False
    try:
        value = Decimal(event["watch_ratio"])
    except InvalidOperation:
        return False
    return value.is_finite() and value >= 0


def judge(current, row, following, pool, next_pool, events, fates, partition, gap):
    """判断一个代表位置是否可作为单步转移，返回（判定状态，下一条日志目标是否在下一候选池外）。

    current 和 following 是当前及紧随其后的时间组，row 是当前代表行。pool 和 next_pool 分别为两组的候选视频集合，未知时为 None。
    events、fates 按原位置分别索引历史事件和训练去向，partition 是当前分区，gap 是划分会话的时间差上限（秒）。
    状态为 continuing、terminal 或首个未通过的原因。仅能继续的转移会检查下一日志目标，其他状态的第二项为 False。
    """
    position = int(row["data_row_1based"])
    if not current.order_known or row["retained"] != "1":
        return "CURRENT_ORDER_OR_RETENTION_UNAVAILABLE", False
    if not valid_watch(events.get(position)):
        return "CURRENT_WATCH_RATIO_UNAVAILABLE", False
    if pool is None:
        return "CURRENT_POOL_UNKNOWN", False
    if not pool:
        return "CURRENT_POOL_EMPTY", False
    if row["video_id_normalized"] not in pool:
        return "CURRENT_TARGET_NOT_LEGAL", False
    if partition == "train" and (position not in fates or fates[position]["retained"] != "1"):
        return "CURRENT_TRAINING_FILTER_REJECTED", False
    if following is None:
        return "RIGHT_OBSERVATION_EDGE", False
    new_session = following.timestamp - current.timestamp > gap
    if not following.in_window:
        return ("RIGHT_EVIDENCE_OUTSIDE_WINDOW" if new_session else "RIGHT_WINDOW_TRUNCATED"), False
    if not following.order_known:
        return "NEXT_ORDER_UNAVAILABLE", False
    if new_session:
        return "terminal", False
    next_row = following.representatives[0]
    if next_row["retained"] != "1" or int(next_row["data_row_1based"]) not in events:
        return "NEXT_STATE_UNAVAILABLE", False
    if next_pool is None:
        return "NEXT_POOL_UNKNOWN", False
    if not next_pool:
        return "NEXT_POOL_EMPTY", False
    return "continuing", next_row["video_id_normalized"] not in next_pool


def decisions(groups, events, fates, pools, partition, gap):
    """逐个判定时间组序列 groups 中位于窗口内的各代表位置。

    events、fates 分别按原位置保存历史事件与训练去向，pools 按推荐日保存候选视频集合，partition 为分区，gap 为会话时间差上限（秒）。
    每次产出时间组索引及该组判定列表，每项含原位置、判定状态和下一日志目标是否在下一候选池外。
    """
    pools_at_time = [pools.get(recommendation_day(group.timestamp).value) if group.in_window else None for group in groups]
    for index, current in enumerate(groups):
        if not current.in_window:
            continue
        following = groups[index + 1] if index + 1 < len(groups) else None
        next_pool = pools_at_time[index + 1] if following is not None else None
        yield index, [(int(row["data_row_1based"]), *judge(current, row, following, pools_at_time[index], next_pool,
                        events, fates, partition, gap)) for row in current.representatives]


def ranges(groups, gap):
    """在按时间排序的 groups 中，以相邻时间差严格大于 gap 秒为界，逐个产出原会话的索引区间（含起点、不含终点）。"""
    first = 0
    for index in range(1, len(groups)):
        if groups[index].timestamp - groups[index - 1].timestamp > gap:
            yield first, index
            first = index
    if groups:
        yield first, len(groups)


def right_boundary(groups, last, end):
    """根据按时间排序的 groups 核对右边界。last 是最后一个已观测时间组的索引，end 是原会话的右端索引（不含）。

    返回右边界状态和相邻证据的代表行号字符串。无相邻组时证据为空串。
    """
    neighbor = last + 1
    if neighbor == len(groups):
        return "unknown", ""
    evidence = groups[neighbor]
    position = str(min(int(row["data_row_1based"]) for row in evidence.representatives))
    if neighbor < end:
        return "truncated", position
    if evidence.in_window and evidence.order_known and groups[last].order_known:
        return "confirmed", position
    return "unknown", position


def assess_user(rows, events, fates, sessions, training, pools, partition, gap, user):
    """重建用户 user 的原会话和单步判定，并与冻结的会话边界、分母及训练位置核对。

    rows 为该用户轨迹行，events 和 fates 按原位置保存历史事件与训练去向。sessions 为该用户的冻结会话记录序列，training 为按位置索引的冻结训练记录。
    pools 按推荐日提供候选集，partition 为用户分区，gap 为会话时间差上限（秒）。返回步骤及会话计数器、被排除步骤的首因计数器。
    """
    groups = group_trace(rows)
    observed = dict(decisions(groups, events, fates, pools, partition, gap))
    remaining_sessions = iter(sessions)
    counts = Counter(dict.fromkeys(COUNTS, 0))
    reasons = Counter()
    baseline_training = {}
    for session_id, (first, end) in enumerate(ranges(groups, gap), 1):
        indices = [index for index in range(first, end) if index in observed]
        if not indices:
            continue
        first_observed, last_observed = indices[0], indices[-1]
        steps = [step for index in indices for step in observed[index]]
        original_count = sum(len(groups[index].rows) for index in indices)
        session = next(remaining_sessions, None)
        require(session is not None and (session["partition"], int(session["session_id"])) == (partition, session_id),
                f"Frozen observed segment missing or different: user {user}, session {session_id}")
        require(tuple(Decimal(session[field]) for field in SESSION[3:7]) == tuple(
            groups[index].timestamp for index in (first, end - 1, first_observed, last_observed))
            and (session["right_status"], session["right_evidence_position"]) == right_boundary(groups, last_observed, end)
            and int(session["original_targets"]) == original_count and int(session["representative_steps"]) == len(steps),
            f"Rebuilt boundaries or denominators differ: user {user}, session {session_id}")
        counts.update(original_targets=original_count, representative_positions=len(steps), observed_sessions=1)
        complete = session["eligible"] == "1"
        if complete:
            counts.update(complete_sessions=1, complete_steps=len(steps))
        for position, status, next_outside in steps:
            if status in ACCEPTED:
                counts.update({"single_steps": 1, status + "_steps": 1, "added_steps": int(not complete),
                               "next_logged_target_outside_candidates": int(next_outside)})
            else:
                reasons[status] += 1
            require(not complete or status in ACCEPTED,
                    f"Complete-session step lost: user {user}, position {position}: {status}")
            if complete and partition == "train":
                baseline_training[position] = str(session_id)
    require(next(remaining_sessions, None) is None, f"Unused frozen sessions for user {user}")
    require(baseline_training == {position: row["session_id"] for position, row in training.items()},
            f"Frozen train representative positions differ for user {user}")
    require(counts["complete_steps"] + counts["added_steps"] == counts["single_steps"]
            and counts["continuing_steps"] + counts["terminal_steps"] == counts["single_steps"]
            and counts["single_steps"] + reasons.total() == counts["representative_positions"],
            f"Step accounting does not reconcile for user {user}")
    return counts, reasons


def candidate_sets_record(manifest):
    """从第五天运行清单 manifest 返回 candidate_sets.csv 的登记记录。清单未直接登记时，先核验候选运行清单再查找其输出。"""
    inputs = manifest["inputs"]
    if "candidate_sets" in inputs:
        return inputs["candidate_sets"]
    run = inputs["candidate_run"]
    verify_input(Path(run["path"]), run)
    return declared_output(load_json(run["path"]), "candidate_sets.csv")


def input_records(manifest_path, manifest):
    """为路径 manifest_path 的第五天运行清单 manifest 整理审计输入，返回按名称索引的清单指纹和已核验的数据文件指纹。"""
    declared = {name: manifest["inputs"][name] for name in ("trace", "events", "fates")}
    declared["candidate_sets"] = candidate_sets_record(manifest)
    for name in ("sessions.csv.gz", "training_positions.csv.gz", "users.csv"):
        declared[name] = declared_output(manifest, name)
    return {"day5_manifest": fingerprint(manifest_path), **{
        key: verify_input(Path(entry["path"]), entry) for key, entry in declared.items()}}


def load_pools(stack, path):
    """从候选集 CSV 路径 path 按日读取并核对候选数、成员唯一性。stack 管理文件读取流。返回推荐日到视频 ID 冻结集合的映射。"""
    pools = {}
    for row in projected_rows(stack, path, ("recommendation_date", "candidate_count", "video_ids_json")):
        day = row["recommendation_date"]
        items = json.loads(row["video_ids_json"])
        members = frozenset(map(str, items))
        require(day not in pools and len(members) == len(items) == int(row["candidate_count"]),
                f"Frozen candidate pool does not reconcile for {day}")
        pools[day] = members
    return pools


def verify_user_sources(rows, events, fates, user, group, start, end, trace_count):
    """核对一个用户的原位置、时间窗归属、历史事件及训练去向。

    rows 为用户轨迹，events 和 fates 分别按原位置索引历史事件及训练去向。user 用于标识被核对用户，group 是其固定分区。
    start、end 为验证窗的起止切点，trace_count 为读取此用户前累计的原行数，用于检查行号连续。通过时无返回值。
    """
    retained = set()
    train_targets = set()
    for position, row in enumerate(rows, trace_count + 1):
        require(row["data_row_1based"] == str(position) and row["source_id"] == "F1"
                and row["fixed_user_group"] == group, f"Frozen trace identity differs for {user}, {position}")
        timestamp = Decimal(row["timestamp_exact"])
        period = "train" if timestamp < start else "validation" if timestamp < end else "test"
        require(row["target_partition"] == (period if period == group else ""), f"Wrong target window: {position}")
        if row["retained"] == "1":
            retained.add(position)
            event = events.get(position)
            require(event is not None and event["video_id"] == row["video_id_normalized"]
                    and Decimal(event["timestamp_exact"]) == timestamp, f"History event differs: {position}")
            if row["target_partition"] == "train":
                train_targets.add(position)
                require(position in fates and fates[position]["video_id_normalized"] == row["video_id_normalized"],
                        f"Training fate differs: {position}")
    require(retained == events.keys() and train_targets == fates.keys(), f"Input membership differs for {user}")


def scan(records, manifest, smoke_limit):
    """扫描已核验输入 records，按用户核对记录并统计完整会话和单步覆盖。

    manifest 为第五天运行清单，给出分区切点、会话间隔和预期分母。smoke_limit 为抽查时每个分区的用户上限，0 表示全量。
    返回逐用户统计行、各分区排除首因计数器及实际扫描的轨迹行数。
    """
    parameters = manifest["parameters"]
    start, end = Decimal(parameters["T1"]), Decimal(parameters["T2"])
    gap = parameters["session_gap_seconds"]
    seen = set()
    trace_count = 0
    last_progress = time.monotonic()
    output = []
    reason_totals = {part: Counter() for part in PARTITIONS}
    selected = Counter()
    with ExitStack() as stack:
        def rows(key, fields):
            """按 key 在已核验输入中定位文件，返回只读取 fields 所列字段的行迭代器。每行是以字段名为键的字典。"""
            return projected_rows(stack, records[key]["path"], fields)

        pools = load_pools(stack, records["candidate_sets"]["path"])
        fixed = {row["user_id_normalized"]: row for row in rows("users.csv", ("user_id_normalized", "partition", "all"))}
        require(Counter(row["partition"] for row in fixed.values()) == parameters["expected_fixed_users"],
                "Fixed users differ from Day 5")
        sessions = iter(groupby(rows("sessions.csv.gz", SESSION), key=lambda row: row["user_id_normalized"]))
        pending = next(sessions, None)
        event_stream = UserStream(rows("events", EVENTS), "history_events")
        fate_stream = UserStream(rows("fates", FATES), "training_fates")
        training_stream = UserStream(rows("training_positions.csv.gz", KEY + ("session_id",)), "training_positions")
        for user, trace in groupby(rows("trace", TRACE), key=lambda row: row["user_id_normalized"]):
            require(user not in seen and user in fixed, f"Repeated or unknown fixed user: {user}")
            seen.add(user)
            block = list(trace)
            group = fixed[user]["partition"]
            events, fates, training = (stream.take(user) for stream in (event_stream, fate_stream, training_stream))
            user_sessions = []
            if pending is not None and pending[0] == user:
                user_sessions = list(pending[1])
                pending = next(sessions, None)
            verify_user_sources(block, events, fates, user, group, start, end, trace_count)
            trace_count += len(block)
            if not smoke_limit or selected[group] < smoke_limit:
                counts, reasons = assess_user(block, events, fates, user_sessions, training, pools, group, gap, user)
                require(counts["original_targets"] == int(fixed[user]["all"]), f"Fixed target count differs for {user}")
                output.append({"user_id_normalized": user, "partition": group, **counts})
                reason_totals[group].update(reasons)
                selected[group] += 1
            if smoke_limit and all(selected[part] >= smoke_limit for part in PARTITIONS):
                break
            if time.monotonic() - last_progress >= 25:
                print(f"Scanned {len(seen):,} users and {trace_count:,} trace positions", flush=True)
                last_progress = time.monotonic()
        if smoke_limit:
            require(all(selected[part] == smoke_limit for part in PARTITIONS), "Missing partition smoke coverage")
        else:
            require(seen == fixed.keys() and pending is None and all(stream.current is None for stream in
                    (event_stream, fate_stream, training_stream)), "Full inputs not exhausted")
            require((trace_count, event_stream.rows, fate_stream.rows) == (parameters["expected_trace_positions"],
                    parameters["expected_history_events"], parameters["expected_fate_records"]), "Full stream counts differ")
    return output, reason_totals, trace_count


def summarize(output, reason_totals, manifest, smoke_limit):
    """按分区汇总逐用户计数行 output 和各分区排除首因计数 reason_totals，返回含步骤数、覆盖用户数及新增量的字典。

    smoke_limit 是每分区的抽查用户上限。为 0 时，另与第五天运行清单 manifest 核对完整会话基线及原分母。
    """
    summary = {}
    for part in PARTITIONS:
        users = [row for row in output if row["partition"] == part]
        totals = {key: sum(row[key] for row in users) for key in COUNTS}
        base_users = sum(row["complete_steps"] > 0 for row in users)
        new_users = sum(row["single_steps"] > 0 for row in users)
        summary[part] = {**totals, "fixed_users": len(users),
                         "no_target_users": sum(not row["original_targets"] for row in users),
                         "complete_covered_users": base_users, "single_covered_users": new_users,
                         "added_users": new_users - base_users,
                         "excluded_representative_positions_first_reason": dict(sorted(reason_totals[part].items()))}
        if not smoke_limit:
            old = manifest["result"]["by_partition"][part]
            expected = (old["position_denominator"], old["fixed_user_denominator"], old["no_target_users"],
                        *(old["sessions"][key] for key in ("denominator", "eligible", "representative_steps", "eligible_steps")))
            actual = (totals["original_targets"], len(users), summary[part]["no_target_users"],
                      *(totals[key] for key in ("observed_sessions", "complete_sessions", "representative_positions", "complete_steps")))
            require(actual == expected, f"Full original baseline and denominators differ for {part}")
    return summary


def main():
    """读取命令行指定的冻结基线、输出目录和每分区抽查人数，核验输入后写入用户明细及按分区汇总的单步覆盖报告。无返回值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-users-per-partition", type=int, default=0)
    args = parser.parse_args()
    require(args.smoke_users_per_partition >= 0 and not args.out.exists(), "Use a new output path and nonnegative sample size")
    started = now()
    manifest = load_json(args.baseline)
    require(manifest["status"] == "PASS", "Day 5 frozen baseline must have passed")
    records = input_records(args.baseline, manifest)
    print("Input SHA-256 values match the Day 5 run", flush=True)
    output, reasons, trace_count = scan(records, manifest, args.smoke_users_per_partition)
    summary = summarize(output, reasons, manifest, args.smoke_users_per_partition)
    for record in records.values():
        stat = Path(record["path"]).stat()
        require((stat.st_size, stat.st_mtime_ns) == (record["size_bytes"], record["mtime_ns"]),
                f"Input changed while reading: {record['path']}")
    args.out.mkdir(parents=True, exist_ok=False)
    users_path = args.out / "users.csv"
    with users_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("user_id_normalized", "partition", *COUNTS))
        writer.writeheader()
        writer.writerows(output)
    code_paths = [Path(__file__).with_name(name) for name in (Path(__file__).name, "day5_completion.py", "candidates.py",
                                                            "common.py", "schema.py")]
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        head = None
    result = {"status": "PASS", "scope": "exploratory_coverage_only", "started_at_beijing": started,
              "finished_at_beijing": now(), "smoke_users_per_partition": args.smoke_users_per_partition,
              "day5_run_id": manifest.get("run_id", args.baseline.parent.parent.name), "head_at_run": head,
              "trial_code_commit": None, "trace_rows_read": trace_count,
              "parameters": {key: manifest["parameters"][key] for key in ("T1", "T2", "session_gap_seconds")},
              "reward": "valid original watch_ratio; immediate only; no session bonus",
              "inputs": records, "code": [fingerprint(path) for path in code_paths],
              "per_user_output": fingerprint(users_path), "by_partition": summary}
    write_json(args.out / "summary.json", result)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
