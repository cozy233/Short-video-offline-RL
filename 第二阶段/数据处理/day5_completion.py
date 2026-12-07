"""Assemble Day 5 eligibility and coverage from previously verified artifacts."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import ExitStack
import csv
from decimal import Decimal
import gzip
from itertools import groupby
import io
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from common import HERE, ROOT, fingerprint, load_json, now, require, write_json
from day5_ranking import Coverage, POSITION_COLUMNS, USER_COLUMNS, assess_target
from day5_sessions import SESSION_COLUMNS, assess_sessions
from schema import FATE, PARTITIONS, TARGET_HISTORY, TRACE


DATA = ROOT / "第二阶段/预处理数据"
KEY = ("source_id", "data_row_1based", "user_id_normalized")
EVENT_FIELDS = KEY + ("timestamp_exact", "video_id", "watch_ratio_usable", "play_duration_usable", "play_duration_seconds")
FEATURE_FIELDS = TARGET_HISTORY + ("sequence_real_count", "sequence_order_available", "at_exclusion_break", "session_id")
CANDIDATE_FIELDS = TRACE[:11] + ("trace_retained", "target_legal", "candidate_count", "timestamp_status",
                                  "target_in_library", "target_action_index", "candidate_reasons_json")
USER_FIELDS = ("user_id_normalized", "fixed_user_group")
TRAINING_FIELDS = ("source_id", "data_row_1based", "user_id_normalized", "session_id")
TEST_PATTERN = "test_day5*.py"


def projected_rows(stack, path, fields):
    """Parse CSV correctly while retaining only the fields needed by the stage."""
    path = Path(path)
    if path.suffix == ".gz":
        file = stack.enter_context(gzip.open(path, "rt", encoding="utf-8-sig", newline=""))
    else:
        file = stack.enter_context(path.open(encoding="utf-8-sig", newline="", buffering=1024 * 1024))
    reader = csv.reader(file, strict=True)
    header = next(reader)
    require(len(header) == len(set(header)) and set(fields) <= set(header), f"输入字段不匹配: {path}")
    indices = [header.index(name) for name in fields]
    for row in reader:
        require(len(row) == len(header), f"CSV列数不符: {path}")
        yield dict(zip(fields, (row[i] for i in indices)))


class UserStream:
    """Bound memory by a user while enforcing coverage and order at the join."""

    def __init__(self, rows, label):
        self.groups = groupby(rows, key=lambda row: row["user_id_normalized"])
        self.label = label
        self.current = next(self.groups, None)
        self.last_position = 0
        self.rows = 0

    def take(self, user):
        if self.current is None or self.current[0] != user:
            return {}
        block = {}
        for row in self.current[1]:
            position = int(row["data_row_1based"])
            require(row["source_id"] == "F1" and position > self.last_position,
                    f"{self.label} 原位置源或顺序不符: {position}")
            self.last_position = position
            block[position] = row
        self.current = next(self.groups, None)
        self.rows += len(block)
        return block


def csv_output(stack, path, columns):
    if path.suffix == ".gz":
        raw = stack.enter_context(path.open("xb", buffering=1024 * 1024))
        zipped = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0))
        stream = stack.enter_context(io.TextIOWrapper(zipped, encoding="utf-8", newline=""))
    else:
        stream = stack.enter_context(path.open("x", encoding="utf-8", newline=""))
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    return writer


def declared_output(manifest, name):
    matches = [entry for entry in manifest["outputs"] if Path(entry["path"]).name == name]
    require(len(matches) == 1, f"既有运行未唯一登记文件: {name}")
    return matches[0]


def verify_input(path, declared=None):
    actual = fingerprint(path)
    if declared is not None:
        require((actual["sha256"], actual["size_bytes"]) == (declared["sha256"], declared["size_bytes"]),
                f"既有运行指纹不匹配: {path}")
    return actual


def locked_inputs(parameters):
    base = DATA / parameters["standalone"]
    features = DATA / parameters["features"]
    candidates = DATA / parameters["candidates"]
    records = {name: base / f"{name}.stage.json" for name in ("split", "clean", "history", "frequency", "check")}
    records.update(feature_run=features / "run.json", candidate_run=candidates / "run.json")
    manifests = {key: load_json(path) for key, path in records.items()}
    for key, manifest in manifests.items():
        expected = parameters[{"feature_run": "features", "candidate_run": "candidates"}.get(key, "standalone")]
        require(manifest["status"] == "PASS" and manifest["run_id"] == expected, f"上游运行身份不符: {key}")
    inputs = {name: verify_input(path) for name, path in records.items()}
    sources = {
        "trace": (base, "trace.csv", "clean"),
        "target_h": (base, "target_h.csv", "history"),
        "training_h_distribution": (base, "training_h_distribution.csv", "history"),
        "fates": (base, "training_fates.csv", "frequency"),
        "events": (features, "history_events.csv.gz", "feature_run"),
        "features": (features, "target_features.csv.gz", "feature_run"),
        "candidates": (candidates, "target_candidates.csv", "candidate_run"),
        "candidate_sets": (candidates, "candidate_sets.csv", "candidate_run"),
    }
    for name, (folder, filename, stage) in sources.items():
        inputs[name] = verify_input(folder / filename, declared_output(manifests[stage], filename))
    for name, source_name in (("fixed_users", "fixed_users"), ("original_targets", "targets"), ("no_target_users", "no_target_users")):
        recorded = manifests["split"]["inputs"][source_name]
        inputs[name] = verify_input(recorded["path"], recorded)
    for name, path in {
        "upstream_config": base / "snapshots/config.json",
        "threshold": HERE.parent / "统计依据/v2稀疏历史阈值_2026-12-06.json",
        "features_independent_evidence": HERE.parent / "统计依据/用户特征独立核对_2026-12-07.json",
        "feature_acceptance": ROOT / "版本记录/用户侧特征运行_2026-12-07.json",
    }.items():
        inputs[name] = verify_input(path)
    config = load_json(inputs["upstream_config"]["path"])
    require(inputs["upstream_config"]["sha256"] == manifests["history"]["parameters_sha256"], "standalone划分配置SHA不符")
    require(tuple(config[k] for k in ("T1", "T2")) == tuple(parameters[k] for k in ("T1", "T2")), "冻结时间切点不符")
    threshold = load_json(inputs["threshold"]["path"])
    require(threshold["h_sparse"] == parameters["h_sparse"] and
            threshold["distribution_file"]["sha256"] == inputs["training_h_distribution"]["sha256"], "训练h阈值来源不符")
    accepted = load_json(inputs["feature_acceptance"]["path"])
    evidence = load_json(inputs["features_independent_evidence"]["path"])
    require(accepted["status"] == "COMPLETED_AND_INDEPENDENTLY_VERIFIED"
            and accepted["production_record"]["sha256"] == inputs["feature_run"]["sha256"]
            and accepted["independent_evidence"]["sha256"] == inputs["features_independent_evidence"]["sha256"]
            and evidence["status"] == "PASS", "用户特征正式验收证据不匹配")
    return inputs


def reconcile(trace, targets, features, candidates, events, fates):
    """Cross-check original keys, identities, lineage and frozen h at the join."""
    positions = {int(row["data_row_1based"]): row for row in trace}
    original = [position for position, row in positions.items() if row["target_partition"]]
    retained = [position for position, row in positions.items() if row["retained"] == "1"]
    require(list(targets) == list(features) == list(candidates) == original, "原目标位置或顺序不符")
    require(list(events) == retained, "保留事件位置或顺序不符")
    require(list(fates) == [position for position in retained if positions[position]["target_partition"] == "train"],
            "训练去向未完整覆盖训练目标的保留代表位置")
    for position in retained:
        original_event, event = positions[position], events[position]
        require((event["user_id_normalized"], event["video_id"], event["timestamp_exact"]) ==
                (original_event["user_id_normalized"], original_event["video_id_normalized"], original_event["timestamp_exact"]),
                f"历史事件身份/时间不匹配: {position}")
    for position in original:
        source = positions[position]
        registry, feature, candidate = targets[position], features[position], candidates[position]
        require(all(registry[k] == source[k] == feature[k] == candidate[k] for k in TRACE[:-1])
                and source["retained"] == registry["retained"] == feature["retained"] == candidate["trace_retained"],
                f"原目标来源/身份/分区/去向不符: {position}")
        require(all(registry[k] == feature[k] for k in ("h", "h_status", "h_reason")),
                f"原目标h登记不符: {position}")
    for position, fate in fates.items():
        require(fate["video_id_normalized"] == positions[position]["video_id_normalized"], "训练去向视频身份不符")
    return original, positions


def generate(parameters, inputs, directory):
    start, end = Decimal(parameters["T1"]), Decimal(parameters["T2"])
    coverage = Coverage()
    position_reasons = {part: Counter() for part in PARTITIONS}
    session_reasons = {part: Counter() for part in PARTITIONS}
    session_counts = {part: Counter(dict.fromkeys(("denominator", "eligible", "representative_steps", "eligible_steps"), 0))
                      for part in PARTITIONS}
    total_trace_positions = 0
    last_progress = time.monotonic()
    seen_users = set()
    read_keys = (("target_h", TARGET_HISTORY), ("features", FEATURE_FIELDS), ("candidates", CANDIDATE_FIELDS),
                 ("events", EVENT_FIELDS), ("fates", FATE))
    with ExitStack() as stack:
        fixed = {}
        for row in projected_rows(stack, inputs["fixed_users"]["path"], USER_FIELDS):
            user, group = row["user_id_normalized"], row["fixed_user_group"]
            require(user not in fixed, f"固定用户登记重复: {user}")
            fixed[user] = group
            coverage.register(user, group)
        require({p: sum(group == p for group in fixed.values()) for p in PARTITIONS} == parameters["expected_fixed_users"],
                "固定用户组分母变化")
        trace = projected_rows(stack, inputs["trace"]["path"], TRACE)
        streams = {k: UserStream(projected_rows(stack, inputs[k]["path"], fields), k) for k, fields in read_keys}
        out_positions = csv_output(stack, directory / "positions.csv.gz", POSITION_COLUMNS)
        out_sessions = csv_output(stack, directory / "sessions.csv.gz", SESSION_COLUMNS)
        out_training = csv_output(stack, directory / "training_positions.csv.gz", TRAINING_FIELDS)
        out_users = csv_output(stack, directory / "users.csv", USER_COLUMNS)
        session_column = {name: idx for idx, name in enumerate(SESSION_COLUMNS)}
        for user, rows in groupby(trace, key=lambda row: row["user_id_normalized"]):
            block = list(rows)
            require(user in fixed and user not in seen_users, "trace用户不在固定登记或不连续")
            group = fixed[user]
            seen_users.add(user)
            for row in block:
                total_trace_positions += 1
                require(row["source_id"] == "F1" and row["data_row_1based"] == str(total_trace_positions)
                        and row["fixed_user_group"] == group, "原trace位置/归属不符")
                stamp = Decimal(row["timestamp_exact"])
                part = "train" if stamp < start else "validation" if stamp < end else "test"
                require(row["target_partition"] == (part if part == group else ""), "原目标的固定分组/时间窗不符")
            targets, features, candidates, events, fates = (streams[k].take(user) for k, _ in read_keys)
            original, positions = reconcile(block, targets, features, candidates, events, fates)
            sessions, training = assess_sessions(block, events, candidates, fates, group, start, end)
            require(sum(int(row[session_column["original_targets"]]) for row in sessions) == len(original),
                    f"会话段未穷尽原目标: {user}")
            segment_start = [Decimal(row[session_column["observed_first_timestamp"]]) for row in sessions]
            for row in sessions:
                out_sessions.writerow(row)
                counts = session_counts[group]
                counts["denominator"] += 1
                eligible = int(row[session_column["eligible"]])
                members = int(row[session_column["representative_steps"]])
                counts["eligible"] += eligible
                counts["representative_steps"] += members
                counts["eligible_steps"] += eligible * members
                session_reasons[group].update(filter(None, row[session_column["reasons"]].split("|")))
            for sid, position in training:
                require(group == "train" and position in fates and fates[position]["retained"] == "1",
                        "共同训练位置没有通过冻结去向")
                out_training.writerow(("F1", position, user, sid))
            for position in original:
                feature = features[position]
                idx = bisect_right(segment_start, Decimal(feature["timestamp_exact"])) - 1
                require(idx >= 0 and int(feature["session_id"]) == int(sessions[idx][session_column["session_id"]]),
                        f"原会话编号与已验收边界不符: {position}")
                out = assess_target(positions[position], feature, candidates[position], parameters["h_sparse"])
                out_positions.writerow(out)
                coverage.add(out)
                position_reasons[group].update(filter(None, out[-1].split("|")))
            if time.monotonic() - last_progress >= 25:
                print(f"Day 5 produced {len(seen_users):,} users, {total_trace_positions:,} original trace rows", flush=True)
                last_progress = time.monotonic()
        require(seen_users == set(fixed), "原日志与固定用户不匹配")
        require(all(stream.current is None for stream in streams.values()), "存在没有归属trace用户的输入")
        out_users.writerows(coverage.user_rows())
    require(total_trace_positions == parameters["expected_trace_positions"]
            and streams["events"].rows == parameters["expected_history_events"]
            and streams["fates"].rows == parameters["expected_fate_records"], "总输入分母不匹配")
    summary = coverage.summary()
    summary.update(trace_positions=total_trace_positions, history_events=streams["events"].rows)
    for part, details in summary["by_partition"].items():
        require(details["position_denominator"] == parameters["expected_original_targets"][part]
                and details["fixed_user_denominator"] == parameters["expected_fixed_users"][part]
                and details["no_target_users"] == parameters["expected_no_target_users"][part], "原目标、用户或无目标分母不符")
        counts = session_counts[part]
        n = counts["denominator"]
        details["sessions"] = {**counts, "rate": counts["eligible"] / n if n else None,
                               "reason_counts": dict(sorted(session_reasons[part].items()))}
        details["position_reason_counts"] = dict(sorted(position_reasons[part].items()))
    return summary


def check_upstream_denominators(inputs, result, output):
    candidate_counts = load_json(inputs["candidate_run"]["path"])["result"]["partitions"]
    for part, details in result["by_partition"].items():
        require(details["candidate_legal_positions"] == candidate_counts[part]["candidate_legal"],
                f"冻结候选合法分子变化: {part}")
    with ExitStack() as stack:
        registered = {(row["user_id_normalized"], row["fixed_user_group"]) for row in
                      projected_rows(stack, inputs["no_target_users"]["path"], USER_FIELDS)}
        produced = {(row["user_id_normalized"], row["partition"]) for row in
                    projected_rows(stack, output / "users.csv", ("user_id_normalized", "partition", "all")) if row["all"] == "0"}
    require(produced == registered, "无目标用户身份与N3登记不匹配")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    require(re.fullmatch(r"v2-day5-[a-z0-9-]+", args.run_id), "非法run-id")
    config = HERE / "day5_completion_config.json"
    params = load_json(config)
    require(params["session_gap_seconds"] == 3600 and params["h_sparse"] == 12, "参数偏离已确认口径")
    output = DATA / args.run_id
    output.mkdir()  # Exclusive directory. Incomplete runs retain their evidence.
    started = now()
    sources = [config, Path(__file__), HERE / "common.py", HERE / "schema.py", HERE / "day5_sessions.py", HERE / "day5_ranking.py",
               *sorted((HERE / "tests").glob(TEST_PATTERN))]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, encoding="utf-8").strip()
    workspace = subprocess.check_output(["git", "--no-optional-locks", "-c", "core.quotepath=false", "status", "--short"],
                                        cwd=ROOT, encoding="utf-8")
    snapshot_dir = output / "snapshots"
    snapshot_dir.mkdir()
    snapshots = []
    for source in sources:
        target = snapshot_dir / source.relative_to(HERE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        snapshots.append(fingerprint(target))
    boundary_start = now()
    cmd = [sys.executable, "-X", "utf8", "-B", "-m", "unittest", "discover", "-s", str(HERE / "tests"), "-p", TEST_PATTERN, "-v"]
    checked = subprocess.run(cmd, capture_output=True, encoding="utf-8", cwd=ROOT)
    boundary = {"status": "PASS" if checked.returncode == 0 else "FAIL", "returncode": checked.returncode,
                "started_at_beijing": boundary_start, "finished_at_beijing": now(), "command": cmd,
                "stdout": checked.stdout, "stderr": checked.stderr}
    write_json(output / "boundary_tests.json", boundary)
    require(checked.returncode == 0, checked.stderr)
    full_started = now()
    print("Day 5 boundary tests PASS. Verifying locked input SHA-256.", flush=True)
    inputs = locked_inputs(params)
    result = generate(params, inputs, output)
    check_upstream_denominators(inputs, result, output)
    write_json(output / "summary.json", result)
    for original in inputs.values():
        verify_input(original["path"], original)
    filenames = ("positions.csv.gz", "sessions.csv.gz", "training_positions.csv.gz", "users.csv", "summary.json", "boundary_tests.json")
    record = {"run_id": args.run_id, "status": "PASS", "rule_version": params["rule_version"], "parameters": params,
              "started_at_beijing": started, "full_started_at_beijing": full_started, "finished_at_beijing": now(),
              "head_at_run": head, "plan_commit": None, "code_commit": None, "git_status_before_run": workspace,
              "version_note": "Uncommitted implementation captured with exact SHA snapshots. HEAD is contextual.",
              "inputs": inputs, "protected_inputs_unchanged": True, "outputs": [fingerprint(output / name) for name in filenames],
              "snapshots": snapshots, "boundary_tests": fingerprint(output / "boundary_tests.json"), "result": result}
    write_json(output / "run.json", record)
    print(f"Day 5 generation PASS: {output}", flush=True)


if __name__ == "__main__":
    main()
