"""Independently replay the Day 5 eligibility and coverage ledgers.

Uses source records plus accepted event, state, and candidate artifacts.
Does not import the Day 5 production code.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from bisect import bisect_left
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, localcontext
from functools import lru_cache
from itertools import groupby, pairwise
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "第二阶段/预处理数据"
STANDALONE = DATA / "v2-2026-12-06-standalone"
FEATURES = DATA / "v2-user-features-2026-12-07-01"
CANDIDATES = DATA / "v2-full-candidates-2026-12-07-01"
REGISTRY = DATA / "原归属与原目标位置_2026-12-06"
POSITIONS = {"train": 6_998_305, "validation": 137_817, "test": 235_846}
USERS = {"train": 5_747, "validation": 760, "test": 669}
NO_TARGET = {"train": 0, "validation": 13, "test": 17}
COHORTS = ("zero", "sparse", "other", "unknown")
T1, T2, H_SPARSE = Decimal("1597015523.53"), Decimal("1598650255.457"), 12
BEIJING = timezone(timedelta(hours=8))

KEYS = ("source_id", "data_row_1based", "user_id_normalized")
IDENTITY = KEYS + ("video_id_normalized", "timestamp_exact")
ASSIGNMENT = IDENTITY + ("fixed_user_group", "target_partition")
TRACE = ASSIGNMENT + ("date", "representative_position", "merge_reason", "exclusion_reasons", "retained")
HISTORY = TRACE + ("h", "h_status", "h_reason")
STATE = HISTORY + ("sequence_real_count", "sequence_order_available", "session_id", "at_exclusion_break")
CANDIDATE = ASSIGNMENT + ("representative_position", "merge_reason", "exclusion_reasons", "trace_retained",
                          "recommendation_date", "candidate_count", "target_legal", "timestamp_status", "target_in_library",
                          "target_action_index", "candidate_reasons_json")
EVENT = KEYS + ("video_id", "timestamp_exact", "watch_ratio_usable", "play_duration_usable", "play_duration_seconds")
FATE = KEYS + ("video_id_normalized", "retained", "reason")
POSITION_RESULT = ("source_id", "data_row_1based", "user_id_normalized", "partition", "video_id_normalized",
                   "timestamp_exact", "representative_position", "h", "h_status", "h_reason", "history_group",
                   "candidate_legal", "scoreable", "reasons")
SESSION_RESULT = ("user_id_normalized", "partition", "session_id", "original_first_timestamp",
                  "original_last_timestamp", "observed_first_timestamp", "observed_last_timestamp",
                  "observed_first_position", "observed_last_position", "left_status", "right_status",
                  "left_evidence_position", "right_evidence_position", "original_targets",
                  "representative_steps", "play_seconds_sum", "eligible", "reasons")
TRAINING_RESULT = ("source_id", "data_row_1based", "user_id_normalized", "session_id")
USER_RESULT = ("user_id_normalized", "partition", "all", "candidate_legal", "scoreable") + tuple(
    f"{cohort}_{measure}" for cohort in COHORTS for measure in ("all", "scoreable")
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(BEIJING).isoformat()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def fingerprint(path):
    path = Path(path).resolve()
    before = path.stat()
    with path.open("rb") as source:
        sha = hashlib.file_digest(source, "sha256").hexdigest()
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), f"File changed while hashing: {path}")
    return {"path": path.as_posix(), "sha256": sha, "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def projected(stack, path, fields, exact=False):
    """Read CSV width while holding only the selected columns."""
    path = Path(path)
    if path.suffix == ".gz":
        stream = stack.enter_context(gzip.open(path, "rt", encoding="utf-8-sig", newline=""))
    else:
        stream = stack.enter_context(path.open(encoding="utf-8-sig", newline="", buffering=1024 * 1024))
    reader = csv.reader(stream, strict=True)
    header = next(reader)
    require(len(set(header)) == len(header), f"Repeated column: {path}")
    if exact:
        require(tuple(header) == fields, f"Output columns differ: {path}")
    indices = tuple(header.index(field) for field in fields)
    width = len(header)
    for row in reader:
        require(len(row) == width, f"CSV width differs: {path}:{reader.line_num}")
        yield dict(zip(fields, (row[index] for index in indices)))


def user_groups(rows):
    return ((user, list(group)) for user, group in groupby(rows, key=lambda row: row["user_id_normalized"]))


class Cursor:
    def __init__(self, rows):
        self.rows = iter(user_groups(rows))
        self.current = next(self.rows, None)

    def take(self, user):
        if self.current is None or self.current[0] != user:
            return []
        result = self.current[1]
        self.current = next(self.rows, None)
        return result


def indices(rows):
    result = {int(row["data_row_1based"]): row for row in rows}
    require(len(result) == len(rows), "Repeated source position in a user block")
    return result


def time_partition(t):
    if t < T1:
        return "train"
    if t < T2:
        return "validation"
    return "test"


def valid_decimal(value):
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def history_group(h):
    if h == "":
        return "unknown"
    count = int(h)
    require(count >= 0, "Negative registered history length")
    if count == 0:
        return "zero"
    return "sparse" if count <= H_SPARSE else "other"


def check_same(actual, expected, fields, label):
    if any(actual[k] != expected[k] for k in fields):
        bad = [k for k in fields if actual[k] != expected[k]]
        raise ValueError(f"{label}: mismatched fields {bad} at {actual.get('data_row_1based', actual.get('user_id_normalized'))}")


def source_user(user, partition, trace, original, histories, states, events, candidates, fates):
    """Verify accepted data joins against both the source trace and original registries."""
    source = indices(trace)
    original = indices(original)
    histories = indices(histories)
    states = indices(states)
    events = indices(events)
    candidates = indices(candidates)
    fates = indices(fates)
    timestamps = {pos: Decimal(row["timestamp_exact"]) for pos, row in source.items()}
    target_keys = []
    kept = set()
    for position, row in source.items():
        require(row["source_id"] == "F1" and row["fixed_user_group"] == partition,
                f"Trace identity or assignment mismatch {user}/{position}")
        target = partition if time_partition(timestamps[position]) == partition else ""
        require(row["target_partition"] == target, f"Trace timestamp window differs {user}/{position}")
        if target:
            target_keys.append(position)
        if row["retained"] == "1":
            kept.add(position)
    require(tuple(original) == tuple(histories) == tuple(states) == tuple(candidates) == tuple(target_keys),
            f"Original target coverage or ordering differs: {user}")
    require(kept == events.keys(), f"Retained source and event membership differ: {user}")
    expected_fates = (kept.intersection(target_keys) if partition == "train" else set())
    require(expected_fates == fates.keys(), f"Training fate membership differs: {user}")
    for position, event in events.items():
        row = source[position]
        check_same(event, row, KEYS + ("timestamp_exact",), "Event key")
        require(event["video_id"] == row["video_id_normalized"], f"Event video differs: {position}")
    for position, fate in fates.items():
        check_same(fate, source[position], KEYS + ("video_id_normalized",), "Fate key")
    prior_times = sorted(timestamps[position] for position in kept)
    require(len(prior_times) == len(set(prior_times)), f"Unresolved retained time tie: {user}")
    for position in target_keys:
        row = source[position]
        h = histories[position]
        state = states[position]
        candidate = candidates[position]
        check_same(original[position], row, ASSIGNMENT, "Original target identity")
        check_same(h, row, TRACE, "Target h source trace")
        check_same(state, h, HISTORY, "State target identity and h")
        check_same(candidate, row, ASSIGNMENT + ("representative_position", "merge_reason", "exclusion_reasons"),
                   "Candidate target identity and trace disposition")
        require(candidate["trace_retained"] == row["retained"], f"Candidate retained marker differs: {position}")
        known = bisect_left(prior_times, timestamps[position])
        if h["h"] != "":
            require(int(h["h"]) == known, f"History prefix differs: {position}")
        require(state["sequence_real_count"] == str(min(10, known)) and state["sequence_order_available"] == "1",
                f"Accepted sequence shape differs: {position}")
    return source, timestamps, target_keys, histories, states, events, candidates, fates


@lru_cache(maxsize=256)
def date_for_epoch_day(day):
    return (datetime(1970, 1, 1) + timedelta(days=day)).date().isoformat()


def included(candidate, t, pools):
    # Locked timestamps are positive. Integer second flooring preserves the
    # exact side of a Beijing-midnight boundary.
    day = date_for_epoch_day((int(t) + 8 * 3600) // 86400)
    require(candidate["timestamp_status"] == "known" and candidate["recommendation_date"] == day,
            f"Candidate recommendation date differs at {candidate['data_row_1based']}")
    actions = pools[day]
    require(int(candidate["candidate_count"]) == len(actions),
            f"Candidate pool count differs at {candidate['data_row_1based']}")
    action = actions.get(candidate["video_id_normalized"])
    require(candidate["target_legal"] == str(int(action is not None)),
            f"Candidate pool membership differs at {candidate['data_row_1based']}")
    if action is not None:
        require(candidate["target_in_library"] == "1" and candidate["target_action_index"] == action,
                f"Candidate action code differs at {candidate['data_row_1based']}")
    return action is not None


def load_pools(stack, path):
    fields = ("recommendation_date", "candidate_count", "video_ids_json", "action_indices_json")
    pools = {}
    for row in projected(stack, path, fields):
        videos = json.loads(row["video_ids_json"])
        actions = json.loads(row["action_indices_json"])
        lookup = {str(video): str(action) for video, action in zip(videos, actions, strict=True)}
        require(len(lookup) == len(videos) == int(row["candidate_count"]), "Malformed daily candidate membership")
        require(row["recommendation_date"] not in pools, "Duplicated candidate date")
        pools[row["recommendation_date"]] = lookup
    require(len(pools) == 47, "Candidate day count differs")
    return pools


def original_sessions(source, timestamps):
    """Find gap indices from the independently sorted exact-time sequence."""
    chronology = sorted(source, key=timestamps.__getitem__)
    batches = [list(batch) for _, batch in groupby(chronology, key=timestamps.__getitem__)]
    times = [timestamps[batch[0]] for batch in batches]
    cuts = [0] + [i for i, (a, b) in enumerate(pairwise(times), 1) if b - a > 3600] + [len(batches)]
    return batches, times, list(pairwise(cuts))


def compare_row(rows, expected, decimal_fields=()):
    actual = next(rows, None)
    require(actual is not None, f"Output ended before expected row {expected}")
    for field, value in expected.items():
        text = "" if value is None else str(value)
        if field in decimal_fields and text and actual[field]:
            matches = Decimal(text) == Decimal(actual[field])
        else:
            matches = actual[field] == text
        require(matches, f"Output differs at {field}: expected {expected}, found {actual}")


def as_reasons(value):
    return {reason for reason in value.split("|") if reason}


def expected_sessions(user, partition, source, timestamps, states, events, candidates, fates, legality):
    batches, times, intervals = original_sessions(source, timestamps)
    representatives = [sorted({int(source[pos]["representative_position"]) for pos in batch}) for batch in batches]
    excluded = [{code for pos in batch for code in as_reasons(source[pos]["exclusion_reasons"])} for batch in batches]
    disordered = [len(rep) > 1 or bool(bad) for rep, bad in zip(representatives, excluded, strict=True)]
    cut1, cut2 = bisect_left(times, T1), bisect_left(times, T2)
    window_start, window_stop = {"train": (0, cut1), "validation": (cut1, cut2), "test": (cut2, len(times))}[partition]

    for session_id, (start, stop) in enumerate(intervals, 1):
        lo, hi = max(start, window_start), min(stop, window_stop)
        if lo >= hi:
            continue
        reasons = set()

        def boundary(side, edge, neighbor, truncated):
            if truncated:
                reasons.add(f"{side}_WINDOW_TRUNCATED")
                return "truncated", representatives[neighbor][0]
            if not 0 <= neighbor < len(times):
                why = "OBSERVATION_EDGE"
            elif not window_start <= neighbor < window_stop:
                why = "EVIDENCE_OUTSIDE_WINDOW"
            elif disordered[edge] or disordered[neighbor]:
                why = "EVIDENCE_ORDER_CONFLICT"
            else:
                return "confirmed", representatives[neighbor][0]
            reasons.update((f"{side}_BOUNDARY_UNKNOWN", f"{side}_{why}"))
            evidence = representatives[neighbor][0] if 0 <= neighbor < len(times) else ""
            return "unknown", evidence

        left, left_evidence = boundary("LEFT", lo, lo - 1, lo != start)
        right, right_evidence = boundary("RIGHT", hi - 1, hi, hi != stop)
        all_positions = [position for batch in batches[lo:hi] for position in batch]
        rep_steps = [pos for group in representatives[lo:hi] for pos in group]
        require(len(set(rep_steps)) == len(rep_steps), f"Representative crosses a timestamp group: {user}/{session_id}")
        for pos in all_positions:
            require(states[pos]["session_id"] == str(session_id),
                    f"Source gap session differs from accepted state: {user}/{pos}")
        for index in range(lo, hi):
            reasons.update("TRACE_EXCLUDED:" + code for code in excluded[index])
            if len(representatives[index]) > 1:
                reasons.add("SAME_TIME_ORDER_CONFLICT")
        played = []
        for pos in rep_steps:
            if source[pos]["retained"] != "1":
                reasons.add("REPRESENTATIVE_NOT_RETAINED")
            else:
                event = events.get(pos)
                if event is None:
                    reasons.add("HISTORY_EVENT_MISSING")
                else:
                    if event["watch_ratio_usable"] != "1":
                        reasons.add("WATCH_RATIO_UNAVAILABLE")
                    play = valid_decimal(event["play_duration_seconds"])
                    if event["play_duration_usable"] == "1" and play is not None and play >= 0:
                        played.append(play)
                    else:
                        reasons.add("PLAY_DURATION_UNAVAILABLE")
            if not legality[pos]:
                reasons.add("TARGET_NOT_LEGAL")
            if candidates[pos]["candidate_count"] == "0":
                reasons.add("EMPTY_CANDIDATE_POOL")
            if partition == "train":
                fate = fates.get(pos)
                if fate is None:
                    reasons.add("TRAINING_FATE_MISSING")
                elif fate["retained"] != "1":
                    reasons.add("TRAINING_FILTER_REJECTED")
                    reasons.update("TRAINING_FILTER:" + code for code in as_reasons(fate["reason"]))
        eligible = not reasons
        play_seconds = ""
        if left == right == "confirmed" and not any(disordered[lo:hi]) and len(played) == len(rep_steps):
            play_seconds = sum(played, Decimal(0))
        row = {
            "user_id_normalized": user, "partition": partition, "session_id": session_id,
            "original_first_timestamp": times[start], "original_last_timestamp": times[stop - 1],
            "observed_first_timestamp": times[lo], "observed_last_timestamp": times[hi - 1],
            "observed_first_position": min(batches[lo]), "observed_last_position": max(batches[hi - 1]),
            "left_status": left, "right_status": right,
            "left_evidence_position": left_evidence, "right_evidence_position": right_evidence,
            "original_targets": len(all_positions), "representative_steps": len(rep_steps),
            "play_seconds_sum": play_seconds, "eligible": int(eligible), "reasons": "|".join(sorted(reasons)),
        }
        yield row, rep_steps if eligible and partition == "train" else ()


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "ratio": numerator / denominator if denominator else None}


def expected_target(row, history, candidate, legal, exclusion_break):
    h = history["h"]
    group = history_group(h) if history["h_status"] in ("project_assumption", "known") else "unknown"
    reasons = as_reasons(row["exclusion_reasons"])
    if reasons:
        reasons.add("UPSTREAM_EXCLUDED")
    if exclusion_break:
        reasons.add("AT_EXCLUSION_BREAK")
    alias = row["data_row_1based"] != row["representative_position"] or bool(row["merge_reason"])
    if alias:
        reasons.add("MERGED_ALIAS")
    if not alias and not row["exclusion_reasons"] and row["retained"] != "1":
        reasons.add("REPRESENTATIVE_NOT_RETAINED")
    if group == "unknown":
        reasons.add("HISTORY_UNKNOWN")
        if history["h_reason"]:
            reasons.add("HISTORY_REASON:" + history["h_reason"])
    if not legal:
        reasons.update(json.loads(candidate["candidate_reasons_json"]))
        reasons.add("TARGET_NOT_LEGAL")
        if not int(candidate["candidate_count"]):
            reasons.add("EMPTY_CANDIDATE_POOL")
        if candidate["target_in_library"] != "1":
            reasons.add("TARGET_OUTSIDE_LIBRARY")
        elif not re.fullmatch(r"[0-9]+", candidate["target_action_index"]):
            reasons.add("TARGET_ACTION_UNKNOWN")
    return {
        **{name: row[name] for name in IDENTITY},
        "partition": row["target_partition"], "representative_position": row["representative_position"],
        "h": h, "h_status": history["h_status"], "h_reason": history["h_reason"], "history_group": group,
        "candidate_legal": int(legal), "scoreable": int(legal and not reasons), "reasons": "|".join(sorted(reasons)),
    }


def expected_partitions(user_counts, session_counts, ranking_reasons, session_reasons):
    result = {}
    for part in POSITIONS:
        rows = [row for row in user_counts.values() if row["partition"] == part]
        targets = sum(row["all"] for row in rows)
        scoreable = sum(row["scoreable"] for row in rows)
        covered = sum(row["scoreable"] > 0 for row in rows)
        candidate_legal = sum(row["candidate_legal"] for row in rows)
        candidate_users = sum(row["candidate_legal"] > 0 for row in rows)
        no_targets = sum(row["all"] == 0 for row in rows)
        require((targets, len(rows), no_targets) == (POSITIONS[part], USERS[part], NO_TARGET[part]),
                f"Original denominators or no-target users differ: {part}")
        cohorts = {}
        for name in COHORTS:
            all_key = name + "_all"
            score_key = name + "_scoreable"
            original = sum(row[all_key] for row in rows)
            accepted = sum(row[score_key] for row in rows)
            users = sum(row[all_key] > 0 for row in rows)
            accepted_users = sum(row[score_key] > 0 for row in rows)
            cohorts[name] = {
                "original_positions": original, "scoreable_positions": accepted,
                "positions_share_of_original": ratio(original, targets),
                "position_coverage_within_group": ratio(accepted, original),
                "users_with_group": users, "scoreable_users": accepted_users,
                "users_share_of_fixed": ratio(users, len(rows)),
                "user_coverage_within_group": ratio(accepted_users, users),
            }
        require(sum(group["original_positions"] for group in cohorts.values()) == targets,
                f"History cohorts do not partition original targets: {part}")
        session = session_counts[part]
        result[part] = {
            "position_denominator": targets, "candidate_legal_positions": candidate_legal,
            "scoreable_positions": scoreable, "position_coverage": ratio(scoreable, targets),
            "candidate_position_coverage": ratio(candidate_legal, targets),
            "fixed_user_denominator": len(rows), "no_target_users": no_targets,
            "users_with_original_targets": len(rows) - no_targets,
            "candidate_covered_users": candidate_users, "scoreable_users": covered,
            "user_coverage": ratio(covered, len(rows)), "candidate_user_coverage": ratio(candidate_users, len(rows)),
            "history_groups": cohorts,
            "sessions": {"denominator": session["denominator"], "eligible": session["eligible"],
                         "rate": ratio(session["eligible"], session["denominator"])["ratio"],
                         "reason_counts": dict(session_reasons[part]),
                         "representative_steps": session["representative_steps"],
                         "eligible_steps": session["eligible_steps"]},
            "position_reason_counts": dict(ranking_reasons[part]),
        }
    return result


def compare_summary(actual, expected, label="summary"):
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"Missing summary object: {label}")
        if label.endswith("reason_counts"):
            actual = {reason: n for reason, n in actual.items() if n}
        require(expected.keys() <= actual.keys(), f"Missing summary keys: {label}/{expected.keys() - actual.keys()}")
        if label.endswith("reason_counts"):
            require(actual.keys() == expected.keys(), f"Extra nonzero reason counts: {label}")
        for key in expected:
            compare_summary(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(expected, float):
        require(type(actual) in (int, float) and math.isclose(actual, expected, abs_tol=1e-15, rel_tol=1e-14),
                f"Summary ratio differs: {label}: {actual!r} != {expected!r}")
    else:
        require(actual == expected, f"Summary differs: {label}: {actual!r} != {expected!r}")


def fixed_registry(rows):
    result = {}
    for row in rows:
        user = row["user_id_normalized"]
        observed = row["fixed_user_group"]
        bucket = int(hashlib.sha256(f"split_v1|42|{user}".encode()).hexdigest(), 16) % 100
        partition = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
        require(user not in result and row["user_hash_bucket"] == str(bucket) and observed == partition,
                f"Fixed user hash/group differs: {user}")
        result[user] = partition
    require(dict(Counter(result.values())) == USERS, "Fixed user registry denominators differ")
    return result


def replay(inputs, directory):
    with ExitStack() as stack, localcontext() as context:
        context.prec = 80

        def get_input(name, fields):
            return projected(stack, inputs[name]["path"], fields)

        def get_output(name, fields):
            return projected(stack, directory / name, fields, exact=True)

        fixed = fixed_registry(get_input("fixed_users", ("user_id_normalized", "user_hash_bucket", "fixed_user_group")))
        excluded_users = list(get_input("no_target_users", ("user_id_normalized", "fixed_user_group")))
        registry_no_target = {r["user_id_normalized"]: r["fixed_user_group"] for r in excluded_users}
        require(len(registry_no_target) == len(excluded_users), "No-target users duplicated")
        pools = load_pools(stack, inputs["candidate_sets"]["path"])
        streams = {
            name: Cursor(get_input(name, fields)) for name, fields in
            (("original_targets", ASSIGNMENT), ("target_h", HISTORY), ("features", STATE),
             ("events", EVENT), ("candidates", CANDIDATE), ("fates", FATE))
        }
        output_positions = get_output("positions.csv.gz", POSITION_RESULT)
        output_sessions = get_output("sessions.csv.gz", SESSION_RESULT)
        output_training = get_output("training_positions.csv.gz", TRAINING_RESULT)
        output_users = get_output("users.csv", USER_RESULT)
        counts_by_user = {}
        sessions_by_part = {part: Counter() for part in POSITIONS}
        session_reasons = {part: Counter() for part in POSITIONS}
        rank_reasons = {part: Counter() for part in POSITIONS}
        scope = Counter()
        session_numeric_fields = ("original_first_timestamp", "original_last_timestamp", "observed_first_timestamp",
                                  "observed_last_timestamp", "play_seconds_sum")
        for user, trace in user_groups(get_input("trace", TRACE)):
            require(user in fixed and user not in counts_by_user, f"Unexpected or noncontiguous source user: {user}")
            part = fixed[user]
            user_counts = dict.fromkeys(USER_RESULT[2:], 0)
            user_counts.update(user_id_normalized=user, partition=part)
            counts_by_user[user] = user_counts
            for trace_row in trace:
                scope["trace_positions"] += 1
                require(trace_row["data_row_1based"] == str(scope["trace_positions"]), "Original trace key is not contiguous")
            source, timestamps, targets, histories, states, events, candidates, fates = source_user(
                user, part, trace, *(cursor.take(user) for cursor in streams.values())
            )
            scope["history_events"] += len(events)
            scope["training_fate_records"] += len(fates)
            scope["original_targets"] += len(targets)
            flagged_times = {timestamps[pos] for pos, row in source.items() if row["exclusion_reasons"]}
            legality = {}
            for pos in targets:
                scope["candidate_pool_membership_checks"] += 1
                is_legal = included(candidates[pos], timestamps[pos], pools)
                legality[pos] = is_legal
                at_break = timestamps[pos] in flagged_times
                require(int(states[pos]["at_exclusion_break"]) == at_break,
                        f"Published state anomaly flag differs from original timestamp group at {pos}")
                row = expected_target(source[pos], histories[pos], candidates[pos], is_legal, at_break)
                compare_row(output_positions, row)
                group = row["history_group"]
                user_counts["all"] += 1
                user_counts["scoreable"] += row["scoreable"]
                user_counts["candidate_legal"] += int(is_legal)
                user_counts[group + "_all"] += 1
                user_counts[group + "_scoreable"] += row["scoreable"]
                rank_reasons[part].update(as_reasons(row["reasons"]))
            segment_targets = 0
            for row, steps in expected_sessions(user, part, source, timestamps, states, events, candidates, fates, legality):
                compare_row(output_sessions, row, session_numeric_fields)
                segment_targets += row["original_targets"]
                session = sessions_by_part[part]
                session["denominator"] += 1
                session["eligible"] += row["eligible"]
                session["representative_steps"] += row["representative_steps"]
                session["eligible_steps"] += row["eligible"] * row["representative_steps"]
                session_reasons[part].update(as_reasons(row["reasons"]))
                scope["observed_session_segments"] += 1
                for pos in steps:
                    compare_row(output_training, {"source_id": source[pos]["source_id"], "data_row_1based": pos,
                                                  "user_id_normalized": user, "session_id": row["session_id"]})
                    scope["qualified_training_positions"] += 1
            require(segment_targets == len(targets), f"Observations do not partition original targets: {user}")
            if len(counts_by_user) % 500 == 0:
                print(f"Independent replay: {len(counts_by_user):,} users, {scope['original_targets']:,} target rows.", flush=True)
        require(counts_by_user.keys() == fixed.keys(), "Source and fixed user ledger differ")
        require(all(cursor.current is None for cursor in streams.values()), "A source file has unmatched user rows")
        require({user: row["partition"] for user, row in counts_by_user.items() if not row["all"]} == registry_no_target,
                "No-target membership differs from original registry")
        for user in sorted(fixed, key=int):
            compare_row(output_users, counts_by_user[user])
        for output in (output_positions, output_sessions, output_training, output_users):
            require(next(output, None) is None, "Extra output rows after independent replay")
    scope["fixed_users"] = len(fixed)
    require((scope["trace_positions"], scope["history_events"], scope["training_fate_records"]) ==
            (12_530_806, 11_562_780, 6_497_365), "Full source trace/event/fate denominator differs")
    parts = expected_partitions(counts_by_user, sessions_by_part, rank_reasons, session_reasons)
    require(scope["qualified_training_positions"] == parts["train"]["sessions"]["eligible_steps"],
            "Training member count does not equal complete-session step count")
    return dict(scope), {"by_partition": parts, "trace_positions": scope["trace_positions"],
                         "history_events": scope["history_events"]}


def verify_manifests(run, directory):
    config = run["parameters"]
    require(run["status"] == "PASS" and run["protected_inputs_unchanged"] is True, "Day 5 production did not pass")
    require((config["T1"], config["T2"], config["h_sparse"], config["session_gap_seconds"]) ==
            (str(T1), str(T2), H_SPARSE, 3600), "Execution used different window/history parameters")
    expected_sources = {
        "trace": STANDALONE / "trace.csv", "target_h": STANDALONE / "target_h.csv",
        "training_h_distribution": STANDALONE / "training_h_distribution.csv", "fates": STANDALONE / "training_fates.csv",
        "events": FEATURES / "history_events.csv.gz", "features": FEATURES / "target_features.csv.gz",
        "candidates": CANDIDATES / "target_candidates.csv", "candidate_sets": CANDIDATES / "candidate_sets.csv",
        "fixed_users": REGISTRY / "固定用户组登记.csv", "original_targets": REGISTRY / "原目标位置登记.csv",
        "no_target_users": REGISTRY / "无目标用户登记.csv",
    }
    records = {}

    def verify(record, path=None):
        target = Path(record["path"]).resolve()
        require(path is None or target == path.resolve(), f"Unapproved input or output path: {target}")
        observed = records.get(target)
        if observed is None:
            observed = records[target] = fingerprint(target)
        require((record["sha256"], record["size_bytes"]) == (observed["sha256"], observed["size_bytes"]),
                f"Registered content changed: {target}")

    for name, manifest in run["inputs"].items():
        verify(manifest, expected_sources.get(name))
    require(expected_sources.keys() <= run["inputs"].keys(), "Missing locked input binding")
    outputs = {Path(record["path"]).name: record for record in run["outputs"]}
    require(set(outputs) == {"positions.csv.gz", "sessions.csv.gz", "training_positions.csv.gz",
                             "users.csv", "summary.json", "boundary_tests.json"}, "Output manifest incomplete")
    for name, manifest in outputs.items():
        verify(manifest, directory / name)
    for record in run["snapshots"]:
        path = Path(record["path"]).resolve()
        require(path.is_relative_to(directory / "snapshots"), "Snapshot recorded outside run directory")
        verify(record)
    verify(run["boundary_tests"], directory / "boundary_tests.json")
    boundary = load_json(directory / "boundary_tests.json")
    require(boundary["status"] == "PASS" and boundary["returncode"] == 0, "Boundary tests failed")
    require(datetime.fromisoformat(boundary["finished_at_beijing"]) <= datetime.fromisoformat(run["full_started_at_beijing"]),
            "Full generation began before boundary tests passed")
    match = re.search(r"Ran (\d+) tests?", boundary.get("stderr", "") + boundary.get("stdout", ""))
    require(match is not None and int(match.group(1)) > 0, "Boundary test count missing")
    return records, int(match.group(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    require(not args.evidence.exists(), f"Independent evidence already exists: {args.evidence}")
    started = now()
    directory = args.run_dir.resolve()
    run = load_json(directory / "run.json")
    require(run["run_id"] == directory.name, "Run directory and recorded identity differ")
    files, boundary_count = verify_manifests(run, directory)
    print(f"Independent immutable evidence checks PASS ({len(files)} files). Replaying all records.", flush=True)
    scope, result = replay(run["inputs"], directory)
    summary = load_json(directory / "summary.json")
    require(summary == run["result"], "Run result and stand-alone summary disagree")
    compare_summary(summary, result)
    for path, identity in files.items():
        current = path.stat()
        require((current.st_size, current.st_mtime_ns) == (identity["size_bytes"], identity["mtime_ns"]),
                f"A verified file changed during replay: {path}")
    evidence = {
        "status": "PASS", "run_id": run["run_id"], "started_at_beijing": started, "finished_at_beijing": now(),
        "production_run": fingerprint(directory / "run.json"), "checker": fingerprint(__file__),
        "boundary_tests_passed_before_full_run": boundary_count, "verified_files": len(files),
        "scope": scope, "independently_recomputed_summary": result,
        "method": [
            "Independently reconcile fixed users and original target identities, full trace, retained events, "
            "training fates, accepted features, exact-time history prefixes, and all candidate pool memberships.",
            "Replay source-time gap indices and partition-window intersection, and compare all session boundaries, "
            "reason sets, complete play totals, eligibility, and qualified training representative locations.",
            "Recalculate ranking eligibility and overlapping user cohorts, compare each table row and every "
            "count, reason incidence and coverage fraction at all three fixed denominators.",
        ],
    }
    with args.evidence.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(evidence, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "PASS", "scope": scope, "evidence": args.evidence.as_posix()}, ensure_ascii=False),
          flush=True)


if __name__ == "__main__":
    main()
