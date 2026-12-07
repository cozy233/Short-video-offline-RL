"""Exploratory one-step CQL coverage, separate from the Day 5 pipeline."""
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


BASELINE = DATA / "v2-day5-completion-2026-12-07-01" / "run.json"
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
    timestamp: Decimal
    rows: list
    representatives: tuple
    order_known: bool

    @property
    def in_window(self):
        return bool(self.rows[0]["target_partition"])


def group_trace(rows):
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
    if event is None or event["watch_ratio_usable"] != "1":
        return False
    try:
        value = Decimal(event["watch_ratio"])
    except InvalidOperation:
        return False
    return value.is_finite() and value >= 0


def judge(current, row, following, pool, next_pool, events, fates, partition, gap):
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
    pools_at_time = [pools.get(recommendation_day(group.timestamp).value) if group.in_window else None for group in groups]
    for index, current in enumerate(groups):
        if not current.in_window:
            continue
        following = groups[index + 1] if index + 1 < len(groups) else None
        next_pool = pools_at_time[index + 1] if following is not None else None
        yield index, [(int(row["data_row_1based"]), *judge(current, row, following, pools_at_time[index], next_pool,
                        events, fates, partition, gap)) for row in current.representatives]


def ranges(groups, gap):
    first = 0
    for index in range(1, len(groups)):
        if groups[index].timestamp - groups[index - 1].timestamp > gap:
            yield first, index
            first = index
    if groups:
        yield first, len(groups)


def right_boundary(groups, last, end):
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


def input_records(manifest_path, manifest):
    declared = {name: manifest["inputs"][name] for name in ("trace", "events", "fates", "candidate_sets")}
    for name in ("sessions.csv.gz", "training_positions.csv.gz", "users.csv"):
        declared[name] = declared_output(manifest, name)
    return {"day5_manifest": fingerprint(manifest_path), **{
        key: verify_input(Path(entry["path"]), entry) for key, entry in declared.items()}}


def load_pools(stack, path):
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
    result = {"status": "PASS", "scope": "exploratory_coverage_only", "started_at_beijing": started,
              "finished_at_beijing": now(), "smoke_users_per_partition": args.smoke_users_per_partition,
              "day5_run_id": manifest["run_id"], "head_at_run": subprocess.check_output(
                  ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "trial_code_commit": None, "trace_rows_read": trace_count,
              "parameters": {key: manifest["parameters"][key] for key in ("T1", "T2", "session_gap_seconds")},
              "reward": "valid original watch_ratio; immediate only; no session bonus",
              "inputs": records, "code": [fingerprint(path) for path in code_paths],
              "per_user_output": fingerprint(users_path), "by_partition": summary}
    write_json(args.out / "summary.json", result)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
