"""Original-position ranking eligibility and fixed-user history coverage.

This module evaluates data eligibility only. It never computes model scores,
fits thresholds, removes original positions or changes frozen user membership.
"""
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
import re

from schema import PARTITIONS


POSITION_COLUMNS = (
    "source_id", "data_row_1based", "user_id_normalized", "partition",
    "video_id_normalized", "timestamp_exact", "representative_position",
    "h", "h_status", "h_reason", "history_group", "candidate_legal", "scoreable", "reasons",
)
HISTORY_GROUPS = ("zero", "sparse", "other", "unknown")
USER_COLUMNS = ("user_id_normalized", "partition", "all", "candidate_legal", "scoreable",
                "zero_all", "zero_scoreable", "sparse_all", "sparse_scoreable",
                "other_all", "other_scoreable", "unknown_all", "unknown_scoreable")
KNOWN_H_STATUSES = {"project_assumption", "known"}
DIGITS = re.compile(r"[0-9]+\Z")


def integer(value):
    """Return a nonnegative integer, or None; missing is never zero."""
    text = str(value).strip() if value is not None else ""
    return int(text) if DIGITS.fullmatch(text) else None


def finite_time(value):
    try:
        return Decimal(str(value)).is_finite()
    except (InvalidOperation, ValueError, TypeError):
        return False


def history_group(h, status, h_sparse):
    threshold = integer(h_sparse)
    if threshold is None or threshold < 1:
        raise ValueError("h_sparse must be a positive frozen integer")
    value = integer(h)
    if value is None or status not in KNOWN_H_STATUSES:
        return "unknown"
    return "zero" if value == 0 else "sparse" if value <= threshold else "other"


def assess_target(trace, feature, candidate, h_sparse):
    """Assess one original target; aliases stay registered and are unscoreable.

    Missingness masks, zero history, out-of-library history and incomplete
    sessions do not by themselves disqualify a target. Reasons are sorted,
    unique and pipe-separated.
    """
    reasons = set()
    for key in ("source_id", "data_row_1based", "user_id_normalized", "video_id_normalized",
                "timestamp_exact", "target_partition", "representative_position"):
        if key in feature and str(feature[key]) != str(trace[key]):
            raise ValueError(f"Feature and trace identify different original targets: {key}")
        if key in candidate and str(candidate[key]) != str(trace[key]):
            raise ValueError(f"Candidate and trace identify different original targets: {key}")
    source = trace.get("source_id", "")
    position = integer(trace.get("data_row_1based"))
    user = trace.get("user_id_normalized", "")
    video = trace.get("video_id_normalized", "")
    partition = trace.get("target_partition", "")
    if not source or position is None or position == 0 or integer(user) is None or integer(video) is None:
        reasons.add("IDENTITY_INVALID")
    if partition not in PARTITIONS or trace.get("fixed_user_group") != partition:
        reasons.add("PARTITION_INVALID")
    if not finite_time(trace.get("timestamp_exact")):
        reasons.add("TIMESTAMP_INVALID")
    h_text, h_status, h_reason = (feature.get(name, "") for name in ("h", "h_status", "h_reason"))
    group = history_group(h_text, h_status, h_sparse)
    h = integer(h_text)
    if group == "unknown":
        reasons.add("HISTORY_UNKNOWN")
        if h_reason:
            reasons.add("HISTORY_REASON:" + h_reason)
    if h is not None and group != "unknown" and integer(feature.get("sequence_real_count")) != min(10, h):
        reasons.add("STATE_HISTORY_COUNT_MISMATCH")
    if str(feature.get("sequence_order_available", "")) != "1":
        reasons.add("STATE_ORDER_UNAVAILABLE")
    representative = integer(trace.get("representative_position"))
    alias = bool(trace.get("merge_reason")) or (position is not None and representative != position)
    if alias:
        reasons.add("MERGED_ALIAS")
    excluded = set(filter(None, trace.get("exclusion_reasons", "").split("|")))
    if excluded:
        reasons.update(excluded)
        reasons.add("UPSTREAM_EXCLUDED")
    if str(feature.get("at_exclusion_break", "0")) == "1":
        reasons.add("AT_EXCLUSION_BREAK")
    if not alias and not excluded and str(trace.get("retained", "")) != "1":
        reasons.add("REPRESENTATIVE_NOT_RETAINED")
    try:
        candidate_reasons = json.loads(candidate.get("candidate_reasons_json", "[]"))
    except (TypeError, ValueError) as error:
        raise ValueError("Candidate reason list is not JSON") from error
    if not isinstance(candidate_reasons, list) or any(not isinstance(reason, str) for reason in candidate_reasons):
        raise ValueError("Candidate reasons must be a JSON list of strings")
    count = integer(candidate.get("candidate_count"))
    timestamp_known = candidate.get("timestamp_status") == "known"
    target_legal = str(candidate.get("target_legal", "")) == "1"
    in_library = str(candidate.get("target_in_library", "")) == "1"
    action_known = integer(candidate.get("target_action_index")) is not None
    candidate_legal = int(timestamp_known and count is not None and count > 0 and target_legal and in_library and action_known)
    if not candidate_legal:
        reasons.update(candidate_reasons)
        if not timestamp_known:
            reasons.add("CANDIDATE_TIME_UNKNOWN")
        if count is None:
            reasons.add("CANDIDATE_POOL_UNKNOWN")
        elif count == 0:
            reasons.add("EMPTY_CANDIDATE_POOL")
        if not target_legal:
            reasons.add("TARGET_NOT_LEGAL")
        if not in_library:
            reasons.add("TARGET_OUTSIDE_LIBRARY")
        if in_library and not action_known:
            reasons.add("TARGET_ACTION_UNKNOWN")
    scoreable = int(not reasons and bool(candidate_legal))
    return (source, trace.get("data_row_1based", ""), user, partition, video,
            trace.get("timestamp_exact", ""), trace.get("representative_position", ""),
            h_text, h_status, h_reason, group, candidate_legal, scoreable, "|".join(sorted(reasons)))


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "ratio": numerator / denominator if denominator else None}


class Coverage:
    """Keep every fixed user, accumulating only O(users) counts in memory.

    add() accepts an assessment tuple or dictionary. Position numbers must
    increase per user to reject duplicates without retaining all position keys.
    """
    def __init__(self, fixed_users=None):
        self.users = {}
        self._last_position = {}
        if fixed_users is not None:
            for row in fixed_users:
                self.register_user(row)

    def register(self, user_id, partition):
        identity = str(user_id)
        if integer(identity) is None or partition not in PARTITIONS:
            raise ValueError("Invalid fixed user identity or partition")
        if identity in self.users:
            raise ValueError(f"Fixed user registered more than once: {identity}")
        self.users[identity] = {"partition": partition, "counts": Counter()}

    def register_user(self, row):
        self.register(row["user_id_normalized"], row.get("fixed_user_group", row.get("partition")))

    def add(self, position):
        if not isinstance(position, dict):
            if len(position) != len(POSITION_COLUMNS):
                raise ValueError("Position tuple has wrong column count")
            position = dict(zip(POSITION_COLUMNS, position))
        user = str(position["user_id_normalized"])
        if user not in self.users:
            raise ValueError(f"Target user absent from fixed registry: {user}")
        registered = self.users[user]
        if position["partition"] != registered["partition"]:
            raise ValueError(f"Target partition changed for fixed user: {user}")
        row_number = integer(position["data_row_1based"])
        if row_number is None or row_number == 0 or row_number <= self._last_position.get(user, 0):
            raise ValueError("Repeated or non-increasing original target position")
        group = position["history_group"]
        if group not in HISTORY_GROUPS:
            raise ValueError("Unknown history group name")
        legal, scoreable = int(position["candidate_legal"]), int(position["scoreable"])
        if legal not in (0, 1) or scoreable not in (0, 1) or scoreable > legal:
            raise ValueError("Scoreability or candidate flag is inconsistent")
        self._last_position[user] = row_number
        counts = registered["counts"]
        counts["all"] += 1
        counts["candidate_legal"] += legal
        counts["scoreable"] += scoreable
        counts[group + "_all"] += 1
        counts[group + "_scoreable"] += scoreable

    def user_rows(self):
        for user, registered in sorted(self.users.items(), key=lambda item: int(item[0])):
            counts = registered["counts"]
            yield (user, registered["partition"], *(counts[column] for column in USER_COLUMNS[2:]))

    def summary(self):
        partitions = {}
        for partition in PARTITIONS:
            rows = [row for row in self.users.values() if row["partition"] == partition]
            totals = Counter()
            for row in rows:
                totals.update(row["counts"])
            fixed = len(rows)
            candidate_users = sum(row["counts"]["candidate_legal"] > 0 for row in rows)
            scoreable_users = sum(row["counts"]["scoreable"] > 0 for row in rows)
            groups = {}
            for group in HISTORY_GROUPS:
                all_positions, qualified = totals[group + "_all"], totals[group + "_scoreable"]
                group_users = sum(row["counts"][group + "_all"] > 0 for row in rows)
                qualified_users = sum(row["counts"][group + "_scoreable"] > 0 for row in rows)
                groups[group] = {
                    "original_positions": all_positions, "scoreable_positions": qualified,
                    "positions_share_of_original": ratio(all_positions, totals["all"]),
                    "position_coverage_within_group": ratio(qualified, all_positions),
                    "users_with_group": group_users, "scoreable_users": qualified_users,
                    "users_share_of_fixed": ratio(group_users, fixed),
                    "user_coverage_within_group": ratio(qualified_users, group_users),
                }
            partitions[partition] = {
                "position_denominator": totals["all"], "candidate_legal_positions": totals["candidate_legal"],
                "scoreable_positions": totals["scoreable"],
                "position_coverage": ratio(totals["scoreable"], totals["all"]),
                "candidate_position_coverage": ratio(totals["candidate_legal"], totals["all"]),
                "fixed_user_denominator": fixed, "no_target_users": sum(row["counts"]["all"] == 0 for row in rows),
                "users_with_original_targets": sum(row["counts"]["all"] > 0 for row in rows),
                "candidate_covered_users": candidate_users, "scoreable_users": scoreable_users,
                "user_coverage": ratio(scoreable_users, fixed),
                "candidate_user_coverage": ratio(candidate_users, fixed), "history_groups": groups,
            }
        return {"by_partition": partitions, "history_groups": list(HISTORY_GROUPS),
                "user_history_group_membership_can_overlap": True,
                "scope": "original-position eligibility and fixed-user coverage; no model scores",
                "unknown_history_is_not_zero": True}
