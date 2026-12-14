"""第二阶段数据处理模块的用户特征生成环节。按原目标时点计算最近十次历史、反馈统计和五日类别偏好，分别保存历史事件及引用其原始位置的目标特征。"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from contextlib import ExitStack
import csv
from decimal import Decimal, InvalidOperation, localcontext
import gzip
from itertools import groupby
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from common import HERE, ROOT, fingerprint, load_json, now, require, write_json
from schema import TRACE, TARGET_HISTORY, PARTITIONS
from video_library import FrozenVideoLibrary, encode_categories, normalize_video_id, DATA_FILES

EVENT_COLUMNS = (
    "source_id", "data_row_1based", "user_id_normalized", "timestamp_exact", "h",
    "video_id", "original_video_id", "query_index", "category_ids_json", "category_bits_json",
    "category_usable", "category_reasons_json", "content_length_seconds", "content_length_usable",
    "video_duration_seconds", "video_duration_usable", "play_duration_seconds", "play_duration_usable",
    "watch_ratio", "watch_ratio_usable", "field_issue_codes_json",
)
STATE_COLUMNS = (
    "sequence_positions_json", "sequence_video_ids_json", "sequence_query_indices_json",
    "sequence_history_mask_json", "sequence_real_count", "sequence_order_available",
    "play_valid_count", "play_seconds_sum", "mean_play_seconds", "mean_play_available",
    "watch_ratio_valid_count", "watch_ratio_sum", "mean_watch_ratio", "mean_watch_ratio_available",
    "video_duration_valid_count", "duration_pair_valid_count", "reached_length_count",
    "reached_length_fraction", "reached_length_available", "sequence_category_valid_count", "sequence_oov_count",
    "preference_history_count", "preference_valid_count", "preference_weight_sum", "category_preference_json",
    "preference_available", "observation_start_limited", "session_id", "trajectory_segment_id",
    "trajectory_break_before", "at_exclusion_break", "feature_issue_codes_json",
)
TARGET_COLUMNS = TARGET_HISTORY + STATE_COLUMNS
QUALITY_NEEDED = (
    "source_id", "data_row_1based", "user_id_normalized", "video_id_normalized", "video_id", "timestamp_exact",
    "play_duration_seconds", "video_duration_seconds", "watch_ratio", "play_duration_usable",
    "video_duration_usable", "watch_ratio_usable", "quality_review_reasons",
)
JSON_FIELDS = {"sequence_positions", "sequence_video_ids", "sequence_query_indices", "sequence_history_mask",
               "category_preference", "feature_issue_codes"}


def packed(value):
    """将可序列化的值 value 转为紧凑的 JSON 字符串，保留中文字符，遇到非有限浮点值时报错。"""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def number(text, positive=False):
    """将字段 text 解析为非负有限 Decimal。positive 为真时要求严格大于零，解析失败或数值不符合要求时返回 None。"""
    try:
        value = Decimal(str(text))
    except (InvalidOperation, ValueError, TypeError):
        return None
    return value if value.is_finite() and (value > 0 if positive else value >= 0) else None


def build_history_event(row, attributes, library):
    """将质量表中的一条保留交互 row 转为历史事件字典。

    attributes 按规范视频 ID 提供来源属性，library 提供冻结查询索引。结果保留原视频 ID、原始反馈、各字段可用性及用于历史统计的解析值。
    """
    video = normalize_video_id(row["video_id_normalized"])
    attribute = attributes.get(video, {})
    category_available = str(attribute.get("category_usable", "0")) == "1"
    category_text = attribute.get("category_ids_json", "[]")
    try:
        labels = json.loads(category_text)
        if not isinstance(labels, list):
            labels = []
            category_available = False
        # JSON scalar labels only; their original meaning is not invented.
        labels = list({packed(label): label for label in labels}.values())
    except (ValueError, TypeError):
        labels, category_available = [], False
    bits, category_reasons = encode_categories(packed(labels), category_available)
    known = tuple(i for i in range(31) if bits[i])
    issues = []
    values = {}
    for key, column, flag, positive in (
        ("_play", "play_duration_seconds", "play_duration_usable", False),
        ("_duration", "video_duration_seconds", "video_duration_usable", True),
        ("_watch", "watch_ratio", "watch_ratio_usable", False),
    ):
        parsed = number(row.get(column, ""), positive)
        usable = str(row.get(flag, "0")) == "1" and parsed is not None
        values[key] = parsed if usable else None
        values[flag] = int(usable)
        if not usable:
            issues.append(column + ":unavailable")
        if str(row.get(flag, "0")) == "1" and parsed is None:
            issues.append(column + ":flag_value_mismatch")
    length = number(attribute.get("content_length_seconds", ""), True)
    length_available = str(attribute.get("content_length_usable", "0")) == "1" and length is not None
    event = {
        "source_id": row["source_id"], "data_row_1based": int(row["data_row_1based"]),
        "user_id_normalized": row["user_id_normalized"], "timestamp_exact": row["timestamp_exact"],
        "video_id": video, "original_video_id": row.get("video_id", video),
        "query_index": library.query_index(video), "category_ids": labels, "category_bits": list(bits),
        "category_usable": int(category_available and bool(known)), "category_reasons": list(category_reasons),
        "content_length_seconds": str(length) if length_available else "0",
        "content_length_usable": int(length_available),
        "play_duration_seconds": row.get("play_duration_seconds", ""),
        "video_duration_seconds": row.get("video_duration_seconds", ""),
        "watch_ratio": row.get("watch_ratio", ""), "field_issue_codes": issues,
        "_t": Decimal(row["timestamp_exact"]), "_known": known,
        "_oov": int(library.query_index(video) == library.M + 1), **values,
    }
    return event


class FeatureHistory:
    """为单个用户维护已加入事件总数、最近十次交互和五日窗口中的类别权重，供推荐前的目标位置取用。"""
    def __init__(self, observation_start):
        """以全局观察期起始时间戳 observation_start 初始化空历史、五日窗口和类别权重，无返回值。"""
        self.observation_start = Decimal(observation_start)
        self.short = deque(maxlen=10)
        self.window = deque()
        self.h = self.preference_valid = 0
        self.weight = Decimal(0)
        self.category_weights = [Decimal(0) for _ in range(31)]

    def add(self, event):
        """向当前用户的历史加入事件字典 event，把加入前的历史长度写入 event 的 h，并更新短序列和五日类别权重，无返回值。"""
        event["h"] = self.h
        self.h += 1
        self.short.append(event)
        self.window.append(event)
        w, categories = event["_watch"], event["_known"]
        if w is not None and categories:
            self.preference_valid += 1
            self.weight += w
            share = w / len(categories)
            for c in categories:
                self.category_weights[c] += share

    def snapshot(self, t):
        """返回目标时间戳 t 之前的用户特征字典，含左侧补齐的十个历史位置、反馈统计、五日类别偏好和可用标记。

        按 t 移出早于五日窗口下界的事件，并检查短序列中的事件均早于当前目标。
        """
        t = Decimal(t)
        lower = t - 432000
        while self.window and self.window[0]["_t"] < lower:
            expired = self.window.popleft()
            w, categories = expired["_watch"], expired["_known"]
            if w is not None and categories:
                self.preference_valid -= 1
                self.weight -= w
                for c in categories:
                    self.category_weights[c] -= w / len(categories)
        if self.preference_valid == 0:
            self.weight = Decimal(0)
            self.category_weights = [Decimal(0) for _ in range(31)]
        seq = list(self.short)
        require(all(e["_t"] < t for e in seq), "当前或未来反馈进入当前历史")
        pad = 10 - len(seq)
        play = [e["_play"] for e in seq if e["_play"] is not None]
        watch = [e["_watch"] for e in seq if e["_watch"] is not None]
        pairs = [e for e in seq if e["_play"] is not None and e["_duration"] is not None]
        play_sum, watch_sum = sum(play, Decimal(0)), sum(watch, Decimal(0))
        reached = sum(e["_play"] >= e["_duration"] for e in pairs)
        order_available = int(len({e["_t"] for e in seq}) == len(seq))
        preference_available = int(self.preference_valid > 0 and self.weight > 0)
        # Tiny rounding residue from repeated Decimal additions/removals is below
        # the declared 1e-12 comparison tolerance; raw feedback is never changed.
        pref = [float(max(Decimal(0), w) / self.weight) for w in self.category_weights] if preference_available else [0.0] * 31
        issues = []
        if not play:
            issues.append("NO_VALID_PLAY_DURATION")
        if not watch:
            issues.append("NO_VALID_WATCH_RATIO")
        if not pairs:
            issues.append("NO_VALID_DURATION_PAIR")
        if not self.preference_valid:
            issues.append("NO_VALID_CATEGORY_FEEDBACK_IN_5D")
        elif self.weight == 0:
            issues.append("ZERO_PREFERENCE_WEIGHT")
        if not order_available:
            issues.append("AMBIGUOUS_RETAINED_SAME_TIME")
        return {
            "h": self.h, "sequence_positions": [None] * pad + [e["data_row_1based"] for e in seq],
            "sequence_video_ids": [None] * pad + [e["video_id"] for e in seq],
            "sequence_query_indices": [0] * pad + [e["query_index"] for e in seq],
            "sequence_history_mask": [0] * pad + [1] * len(seq), "sequence_real_count": len(seq),
            "sequence_order_available": order_available,
            "play_valid_count": len(play), "play_seconds_sum": play_sum,
            "mean_play_seconds": play_sum / len(play) if play else Decimal(0), "mean_play_available": int(bool(play)),
            "watch_ratio_valid_count": len(watch), "watch_ratio_sum": watch_sum,
            "mean_watch_ratio": watch_sum / len(watch) if watch else Decimal(0), "mean_watch_ratio_available": int(bool(watch)),
            "video_duration_valid_count": sum(e["_duration"] is not None for e in seq),
            "duration_pair_valid_count": len(pairs), "reached_length_count": reached,
            "reached_length_fraction": Decimal(reached) / len(pairs) if pairs else Decimal(0),
            "reached_length_available": int(bool(pairs)),
            "sequence_category_valid_count": sum(e["category_usable"] for e in seq),
            "sequence_oov_count": sum(e["_oov"] for e in seq),
            "preference_history_count": len(self.window), "preference_valid_count": self.preference_valid,
            "preference_weight_sum": self.weight, "category_preference": pref,
            "preference_available": preference_available, "observation_start_limited": int(lower < self.observation_start),
            "feature_issue_codes": issues,
        }


def _process(trace_rows, quality_rows, attributes, library, observation_start, strict_unique=False):
    """按时间分组，先为同一时刻的目标取历史，再纳入该时刻保留的交互。

    trace_rows 是单用户的原始位置追踪行，quality_rows 是对应保留行，attributes 按视频 ID 提供属性，library 提供冻结查询索引。
    observation_start 是观察期起点，strict_unique 控制是否拒绝同一时刻多条保留交互。
    返回按原输入顺序排列的目标特征列表，以及按原始数据行号索引的保留事件字典。
    """
    events = {int(row["data_row_1based"]): build_history_event(row, attributes, library) for row in quality_rows}
    require(len(events) == len(quality_rows), "保留历史原位置重复")
    expected = {int(row["data_row_1based"]) for row in trace_rows if row["retained"] == "1"}
    require(set(events) == expected, "quality与trace保留成员不符")
    history = FeatureHistory(observation_start)
    targets = {}
    session_id = segment_id = 1
    previous_time, pending_break = None, False
    ordered = sorted(trace_rows, key=lambda r: Decimal(r["timestamp_exact"]))
    for t, grouped in groupby(ordered, key=lambda r: Decimal(r["timestamp_exact"])):
        batch = list(grouped)
        new_session = previous_time is not None and t - previous_time > 3600
        if new_session:
            session_id += 1
        bad = any(row["exclusion_reasons"] for row in batch)
        break_before = previous_time is None or new_session or pending_break or bad
        if previous_time is not None and (new_session or pending_break) and not bad:
            segment_id += 1
        state = None
        for row in batch:
            if row["target_partition"]:
                if state is None:
                    state = history.snapshot(t)
                targets[int(row["data_row_1based"])] = {
                    **row, **state, "h_status": "project_assumption", "h_reason": "",
                    "session_id": session_id, "trajectory_segment_id": None if bad else segment_id,
                    "trajectory_break_before": int(break_before), "at_exclusion_break": int(bad),
                }
        additions = [events[int(row["data_row_1based"])] for row in batch if row["retained"] == "1"]
        require(not strict_unique or len(additions) <= 1, "上游仍有同用户同时间多个保留交互，不能凭原位置造顺序")
        for event in additions:
            row = next(r for r in batch if int(r["data_row_1based"]) == event["data_row_1based"])
            require(event["video_id"] == row["video_id_normalized"] and event["timestamp_exact"] == row["timestamp_exact"],
                    "保留历史身份/时间与trace不符")
            history.add(event)
        pending_break = bad
        previous_time = t
    return [targets[int(r["data_row_1based"])] for r in trace_rows if r["target_partition"]], events


def process_user(trace_rows, quality_rows, attributes, library, observation_start):
    """为小样例中的单个用户计算目标特征，按 trace_rows 中目标的原顺序返回列表。

    trace_rows 是该用户的追踪行，quality_rows 是保留交互，attributes 是按视频 ID 索引的属性，library 为冻结视频库，observation_start 为观察期起始时间戳。
    """
    with localcontext() as context:
        context.prec = 80
        return _process(trace_rows, quality_rows, attributes, library, observation_start)[0]


def restore_sequence(target, events_by_position):
    """按目标行 target 中的历史位置，从按原始行号索引的 events_by_position 还原事件列表。

    空位置生成带补齐掩码的记录，实际事件保留原视频 ID、反馈和有效性标记，列表顺序与目标行相同。
    """
    positions = target.get("sequence_positions")
    if positions is None:
        positions = json.loads(target["sequence_positions_json"])
    result = []
    for position in positions:
        if position is None:
            result.append({"video_id": None, "query_index": 0, "category_ids": [], "category_bits": [0] * 32,
                           "play_duration_seconds": "0", "video_duration_seconds": "0", "watch_ratio": "0",
                           "play_duration_usable": 0, "video_duration_usable": 0, "watch_ratio_usable": 0,
                           "category_usable": 0, "content_length_seconds": "0", "content_length_usable": 0, "history_mask": 0})
        else:
            event = events_by_position[int(position)]
            public = {k: v for k, v in event.items() if not k.startswith("_")}
            for name in ("category_ids", "category_bits", "category_reasons", "field_issue_codes"):
                if name + "_json" in public:
                    public[name] = json.loads(public.pop(name + "_json"))
            result.append({**public, "history_mask": 1})
    return result


def groups(stack, path, needed=None):
    """从输入 CSV 路径 path 按相邻的规范用户 ID 分组，用上下文栈 stack 管理打开的文件。

    needed 指定保留的列并须包含用户 ID，省略时保留全部列。返回迭代器，每次给出用户 ID 和该组的行字典列表。
    """
    stream = stack.enter_context(Path(path).open(encoding="utf-8-sig", newline="", buffering=1024 * 1024))
    rows = csv.reader(stream, strict=True)
    header = next(rows)
    require(len(header) == len(set(header)), f"重复输入列: {path}")
    fields = list(needed or header)
    require(set(fields) <= set(header), f"输入缺列: {path}")
    indices = [header.index(key) for key in fields]
    user_col = fields.index("user_id_normalized")
    selected = ([row[i] for i in indices] for row in rows)
    return ((user, [dict(zip(fields, row)) for row in block]) for user, block in groupby(selected, key=lambda r: r[user_col]))


def output_writer(stack, path, columns):
    # Exclusive output and deterministic gzip metadata. No previous run is overwritten.
    """在路径 path 新建 gzip 压缩的 CSV，写入表头 columns，返回可继续写入数据行的 CSV 写入器，由上下文栈 stack 管理各层流。"""
    binary = stack.enter_context(Path(path).open("xb", buffering=1024 * 1024))
    gz = stack.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=binary, compresslevel=1, mtime=0))
    import io
    text = stack.enter_context(io.TextIOWrapper(gz, encoding="utf-8", newline=""))
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(columns)
    return writer


def event_values(event):
    """将历史事件字典 event 转成按 EVENT_COLUMNS 排列的字段值列表，把相应数组和原因列表编码为 JSON 文本。"""
    return [packed(event[name[:-5]]) if name.endswith("_json") else event[name] for name in EVENT_COLUMNS]


def target_values(target):
    """将目标特征字典 target 转成按 TARGET_COLUMNS 排列的字段值列表，并将历史位置、偏好等复合字段编码为 JSON 文本。"""
    return [packed(target[name[:-5]]) if name.endswith("_json") else target[name] for name in TARGET_COLUMNS]


def trace_bounds(path):
    """扫描原始位置追踪 CSV 路径 path，核对 F1 来源、连续行号和有限时间戳，返回记录总数以及以文本表示的最早和最晚时间戳。"""
    low = high = None
    count = 0
    with Path(path).open(encoding="utf-8-sig", newline="", buffering=1024 * 1024) as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows)
        tcol = header.index("timestamp_exact")
        pcol = header.index("data_row_1based")
        scol = header.index("source_id")
        for count, row in enumerate(rows, 1):
            require(row[pcol] == str(count), "原trace位置不连续")
            require(row[scol] == "F1", "当前历史位置引用仅绑定锁定的F1来源")
            value = Decimal(row[tcol])
            require(value.is_finite(), "trace时间不是有限值")
            low = value if low is None or value < low else low
            high = value if high is None or value > high else high
    return {"records": count, "minimum_timestamp_exact": str(low), "maximum_timestamp_exact": str(high)}


def locked_inputs(config):
    """依据 config 中的上游处理、属性与视频库运行编号，核验阶段记录和输入文件，返回按文件名索引的指纹字典及已加载的冻结视频库。"""
    folder = ROOT / "第二阶段/预处理数据" / config["upstream_run_id"]
    attribute_folder = folder.parent / config["attribute_run_id"]
    library_folder = folder.parent / config["library_id"]
    stages = {name: load_json(folder / (name + ".stage.json")) for name in ("clean", "history", "check")}
    require(all(item["status"] == "PASS" for item in stages.values()), "standalone前序阶段未通过")
    require(all(item["run_id"] == config["upstream_run_id"] for item in stages.values()), "上游运行身份不符")
    declared = {Path(item["path"]).name: item for stage in stages.values() for item in stage.get("outputs", [])}
    attribute_run = load_json(attribute_folder / "run.json")
    require(attribute_run["status"] == "PASS" and attribute_run["upstream_run_id"] == config["upstream_run_id"], "属性运行来源不符")
    declared.update({Path(item["path"]).name: item for item in attribute_run["outputs"]})
    bindings = {name: folder / name for name in ("quality.csv", "trace.csv", "history_members.csv", "target_h.csv")}
    bindings["video_attributes_all.csv"] = attribute_folder / "video_attributes_all.csv"
    inputs = {}
    for name, path in bindings.items():
        actual = fingerprint(path)
        require(actual["sha256"] == declared[name]["sha256"], f"锁定输入SHA改变: {name}")
        inputs[name] = actual
    for name in ("clean", "history", "check"):
        inputs[name + ".stage.json"] = fingerprint(folder / (name + ".stage.json"))
    inputs["attribute_run.json"] = fingerprint(attribute_folder / "run.json")
    library = FrozenVideoLibrary(library_folder)
    inputs["library_manifest.json"] = fingerprint(library_folder / "library_manifest.json")
    for name in DATA_FILES:
        inputs[name] = fingerprint(library_folder / name)
    return inputs, library


def count_target(counts, reasons, target):
    """将一条目标特征记录 target 的历史数量、可用性和断点标记累加到分区计数器 counts，将该位置去重后的问题和排除原因累加到 reasons，无返回值。"""
    counts["original_positions"] += 1
    counters = {
        "history_zero": target["h"] == 0,
        "history_lt10": target["h"] < 10,
        "history_between1and9": 0 < target["h"] < 10,
        "play_unavailable": not target["mean_play_available"],
        "watch_ratio_unavailable": not target["mean_watch_ratio_available"],
        "duration_pair_unavailable": not target["reached_length_available"],
        "video_duration_unavailable": target["video_duration_valid_count"] == 0,
        "category_unavailable": target["sequence_category_valid_count"] == 0,
        "preference_unavailable": not target["preference_available"],
        "observation_start_limited": target["observation_start_limited"],
        "sequence_with_oov": target["sequence_oov_count"] > 0,
        "excluded_positions": bool(target["exclusion_reasons"]),
        "merged_positions": bool(target["merge_reason"]),
        "at_exclusion_break": target["at_exclusion_break"],
    }
    for key, value in counters.items():
        counts[key] += int(value)
    for key in ("sequence_real_count", "play_valid_count", "watch_ratio_valid_count", "video_duration_valid_count",
                "duration_pair_valid_count", "sequence_category_valid_count", "sequence_oov_count"):
        counts["sum_" + key] += target[key]
    codes = set(target["feature_issue_codes"])
    codes.update(filter(None, target["exclusion_reasons"].split("|")))
    for code in codes:
        reasons[code] += 1
    counts["positions_with_any_registered_reason"] += int(bool(codes))


def generate(config, inputs, library, output, bounds):
    """按用户生成历史事件和目标特征，写入两份压缩 CSV，返回全量计数和各分区的分母、比例及原因统计。

    config 提供计算精度及预期记录数，inputs 提供各输入文件的位置与指纹，library 是冻结视频库。
    output 是结果目录，bounds 是原始追踪记录的观察范围，用其中的最早时间判断五日窗口是否受到观察起点限制。
    """
    attribute_path = Path(inputs["video_attributes_all.csv"]["path"])
    with attribute_path.open(encoding="utf-8-sig", newline="") as stream:
        attributes = {r["video_id"]: r for r in csv.DictReader(stream)}
    counts = {p: Counter() for p in PARTITIONS}
    reasons = {p: Counter() for p in PARTITIONS}
    total_events = total_targets = user_count = 0
    last_progress = time.monotonic()
    seen_users = set()
    with ExitStack() as stack, localcontext() as context:
        context.prec = config["decimal_precision"]
        traces = groups(stack, inputs["trace.csv"]["path"], TRACE)
        qualities = iter(groups(stack, inputs["quality.csv"]["path"], QUALITY_NEEDED))
        members = iter(groups(stack, inputs["history_members.csv"]["path"]))
        originals = iter(groups(stack, inputs["target_h.csv"]["path"], TARGET_HISTORY))
        qgroup, mgroup, tgroup = next(qualities, None), next(members, None), next(originals, None)
        event_writer = output_writer(stack, output / "history_events.csv.gz", EVENT_COLUMNS)
        target_writer = output_writer(stack, output / "target_features.csv.gz", TARGET_COLUMNS)
        for user, trace in traces:
            require(user not in seen_users, "trace用户不连续")
            seen_users.add(user)
            quality = qgroup[1] if qgroup and qgroup[0] == user else []
            registered_members = mgroup[1] if mgroup and mgroup[0] == user else []
            original_targets = tgroup[1] if tgroup and tgroup[0] == user else []
            if quality:
                qgroup = next(qualities, None)
            if registered_members:
                mgroup = next(members, None)
            if original_targets:
                tgroup = next(originals, None)
            targets, events = _process(trace, quality, attributes, library, Decimal(bounds["minimum_timestamp_exact"]), True)
            require(len(targets) == len(original_targets), f"原目标数不符: {user}")
            require(len(events) == len(registered_members), f"历史成员数不符: {user}")
            for row in registered_members:
                event = events[int(row["data_row_1based"])]
                require(event["user_id_normalized"] == row["user_id_normalized"]
                        and event["timestamp_exact"] == row["timestamp_exact"] and event["h"] == int(row["h"]), "历史成员/h登记不符")
            for row in quality:
                event_writer.writerow(event_values(events[int(row["data_row_1based"])]))
            for target, original in zip(targets, original_targets):
                for field in TARGET_HISTORY:
                    require(str(target[field]) == original[field], f"原目标原值/h不符: {target['data_row_1based']}/{field}")
                target_writer.writerow(target_values(target))
                count_target(counts[target["target_partition"]], reasons[target["target_partition"]], target)
            user_count += 1
            total_events += len(events)
            total_targets += len(targets)
            if time.monotonic() - last_progress >= 20:
                print(f"features: users={user_count:,} history={total_events:,} targets={total_targets:,}", flush=True)
                last_progress = time.monotonic()
        require(qgroup is None and mgroup is None and tgroup is None, "存在未消费的输入用户")
    require(total_events == config["expected_history_members"], "全量历史成员数不符")
    require({p: counts[p]["original_positions"] for p in PARTITIONS} == config["expected_original_targets"], "三原目标分母不符")
    result = {
        "users": user_count, "history_events": total_events, "original_targets": total_targets,
        "by_partition": {}, "observation_bounds": bounds,
        "scope": "user features and session/break boundaries only; complete-session eligibility not assessed",
        "reason_counts_can_overlap": True,
    }
    for p in PARTITIONS:
        n = counts[p]["original_positions"]
        result["by_partition"][p] = {
            **dict(counts[p]),
            "position_denominator": n,
            "position_ratios": {key: {"numerator": counts[p][key], "denominator": n, "ratio": counts[p][key] / n if n else None}
                                for key in ("history_zero", "history_lt10", "history_between1and9", "play_unavailable",
                                            "watch_ratio_unavailable", "video_duration_unavailable", "category_unavailable",
                                            "duration_pair_unavailable", "preference_unavailable",
                                            "observation_start_limited", "sequence_with_oov", "excluded_positions", "merged_positions")},
            "reason_counts": dict(reasons[p]),
            "reason_denominator": n,
            "history_slot_denominator": counts[p]["sum_sequence_real_count"],
            "field_unavailable_history_slots": {
                field: {"numerator": counts[p]["sum_sequence_real_count"] - counts[p]["sum_" + valid_count],
                        "denominator": counts[p]["sum_sequence_real_count"],
                        "ratio": ((counts[p]["sum_sequence_real_count"] - counts[p]["sum_" + valid_count])
                                  / counts[p]["sum_sequence_real_count"] if counts[p]["sum_sequence_real_count"] else None)}
                for field, valid_count in (("play_duration", "play_valid_count"), ("watch_ratio", "watch_ratio_valid_count"),
                                            ("video_duration", "video_duration_valid_count"),
                                            ("duration_pair", "duration_pair_valid_count"),
                                            ("category", "sequence_category_valid_count"))},
        }
    return result


def main():
    """从命令行读取运行编号和配置，在新目录保存运行快照，通过小样例测试并核验输入后生成全量特征，写入统计和运行记录，无返回值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", type=Path, default=HERE / "user_features_config.json")
    args = parser.parse_args()
    require(args.run_id and Path(args.run_id).name == args.run_id and args.run_id.startswith("v2-"), "非法run-id")
    config = load_json(args.config)
    require((config["history_limit"], config["preference_window_seconds"], config["session_gap_seconds"],
             config["decimal_precision"], config["sequence_padding"]) == (10, 432000, 3600, 80, "left"), "参数与已确认口径不符")
    output = ROOT / "第二阶段/预处理数据" / args.run_id
    require(not output.exists(), "运行目录已存在，拒绝覆盖；失败现场保留，另用新run-id")
    output.mkdir()
    snapshots = output / "snapshots"
    snapshots.mkdir()
    started = now()
    test_path = HERE / "tests/test_user_features.py"
    files = [Path(__file__), args.config, HERE / "common.py", HERE / "schema.py", HERE / "video_library.py", test_path]
    files += [path for path in (HERE / "checks/check_user_features.py", HERE / "用户特征字段与运行说明.md") if path.exists()]
    snapshot_records = []
    for path in files:
        destination = snapshots / path.relative_to(HERE) if path.is_relative_to(HERE) else snapshots / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        snapshot_records.append(fingerprint(destination))
    status = subprocess.check_output(["git", "-c", "core.quotepath=false", "status", "--short"], cwd=ROOT, text=True, encoding="utf-8")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    test_started = now()
    completed = subprocess.run([sys.executable, "-X", "utf8", "-B", str(test_path)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    boundary = {"started_at_beijing": test_started, "finished_at_beijing": now(), "returncode": completed.returncode,
                "status": "PASS" if completed.returncode == 0 else "FAIL", "stdout": completed.stdout, "stderr": completed.stderr,
                "test_source": fingerprint(test_path), "scope": "hand-specified synthetic expectations; test cases listed in stderr"}
    write_json(output / "boundary_tests.json", boundary)
    require(completed.returncode == 0, "小样例未通过，未开始全量处理")
    full_started = now()
    print("Small examples PASS; validating locked input SHA-256.", flush=True)
    inputs, library = locked_inputs(config)
    print("Locked inputs PASS; determining original observation bounds.", flush=True)
    bounds = trace_bounds(inputs["trace.csv"]["path"])
    require(bounds["records"] == config["expected_original_rows"], "全原位置数不符")
    result = generate(config, inputs, library, output, bounds)
    write_json(output / "summary.json", result)
    print("Generated features; rechecking protected input SHA-256.", flush=True)
    for name, before in inputs.items():
        require(fingerprint(before["path"])["sha256"] == before["sha256"], f"输入在运行期间变化: {name}")
    outputs = [fingerprint(output / name) for name in ("history_events.csv.gz", "target_features.csv.gz", "summary.json", "boundary_tests.json")]
    record = {"run_id": args.run_id, "rule_version": config["rule_version"], "status": "PASS",
              "started_at_beijing": started, "full_started_at_beijing": full_started, "finished_at_beijing": now(),
              "head_at_run": head, "plan_commit": None, "code_commit": None, "git_status_before_run": status,
              "version_note": "uncommitted implementation; exact code/config/test snapshots provided; HEAD is not the implementation commit",
              "parameters": config, "parameter_file": fingerprint(args.config), "inputs": inputs, "protected_inputs_unchanged": True,
              "observation_start_exact": bounds["minimum_timestamp_exact"], "boundary_tests": fingerprint(output / "boundary_tests.json"),
              "snapshots": snapshot_records, "outputs": outputs, "result": result,
              "feedback_visibility_assumption": config["feedback_visibility"],
              "gaps": {"real_app_dwell": "missing app entry/exit or foreground/background duration events",
                       "personal_interaction_rate": "missing personal event labels and matched denominator; video daily totals are not personal events",
                       "static_profiles": "existing fields lack historical snapshot evidence and are not model inputs",
                       "complete_session_eligibility": "not assessed by this feature run", "model_training": "not performed"}}
    write_json(output / "run.json", record)
    print(packed({"status": "PASS", "run_id": args.run_id, "history_events": result["history_events"],
                  "original_targets": result["original_targets"], "output": output.as_posix()}), flush=True)


if __name__ == "__main__":
    main()
