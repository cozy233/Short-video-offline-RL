"""One experimental candidate rule shared by training, validation and test."""
from __future__ import annotations
from bisect import bisect_left
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from math import floor
from pathlib import Path
import json
import re

from common import ROOT, fingerprint, load_json, require
from video_library import FrozenVideoLibrary, normalize_video_id, table

RULE_VERSION = "legal_candidates_v1_2026-12-07"
DEFAULT_LIBRARY = ROOT / "第二阶段/预处理数据/v2-video-library-2026-12-07-01"
DEFAULT_REGISTRATION = ROOT / "版本记录/训练视频库与编码冻结_2026-12-07.json"
BEIJING = timezone(timedelta(hours=8))
EPOCH = date(1970, 1, 1).toordinal()
MIN_TIMESTAMP = (date.min.toordinal() - EPOCH) * 86400 - 28800
MAX_TIMESTAMP_EXCLUSIVE = (date.max.toordinal() - EPOCH + 1) * 86400 - 28800
MISSING = {"", "na", "n/a", "null", "none", "<na>"}


@dataclass(frozen=True)
class RecommendationDay:
    value: str | None
    status: str


@dataclass(frozen=True)
class CandidateSnapshot:
    recommendation_date: str | None
    status: str
    video_ids: tuple[str, ...] | None
    action_indices: tuple[int, ...] | None
    query_indices: tuple[int, ...] | None

    @property
    def count(self):
        return None if self.action_indices is None else len(self.action_indices)


@dataclass(frozen=True)
class UploadInfo:
    raw_value: object
    ordinal: int | None
    reasons: tuple[str, ...]


def recommendation_day(timestamp):
    if timestamp is None or isinstance(timestamp, str) and timestamp.strip().lower() in MISSING:
        return RecommendationDay(None, "missing")
    if type(timestamp) not in (str, int, Decimal):
        return RecommendationDay(None, "invalid")
    try:
        value = timestamp if isinstance(timestamp, Decimal) else Decimal(timestamp)
    except (ValueError, InvalidOperation):
        return RecommendationDay(None, "invalid")
    if not value.is_finite():
        return RecommendationDay(None, "nonfinite")
    if value < MIN_TIMESTAMP or value >= MAX_TIMESTAMP_EXCLUSIVE:
        return RecommendationDay(None, "out_of_range")
    # Exact integer arithmetic after floor: do not round near-midnight decimals.
    offset = (floor(value) + 28800) // 86400
    return RecommendationDay(date.fromordinal(EPOCH + offset).isoformat(), "known")


def _parsed_upload(value):
    if value is None or isinstance(value, str) and value.strip().lower() in MISSING:
        return None, "missing"
    if not isinstance(value, str) or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None:
        return None, "invalid"
    try:
        return date.fromisoformat(value).toordinal(), "known"
    except ValueError:
        return None, "invalid"


def _upload_info(row):
    raw = row.get("upload_dt")
    ordinal, state = _parsed_upload(raw)
    try:
        counts = json.loads(row.get("upload_dt_row_status_counts_json", "{}"))
        variants = json.loads(row.get("upload_dt_valid_values_json", "[]"))
        require(isinstance(counts, dict) and isinstance(variants, list), "上传诊断格式异常")
        days = {_parsed_upload(value)[0] for value in variants}
        require(None not in days, "有效上传日期集合包含非法日期")
    except (ValueError, TypeError):
        return UploadInfo(raw, None, ("UPLOAD_INVALID",))
    status = row.get("upload_dt_status", "")
    if status == "conflict" or len(days) > 1 or ordinal is not None and days and ordinal not in days:
        return UploadInfo(raw, None, ("UPLOAD_CONFLICT",))
    reasons = []
    if state != "known" or str(row.get("upload_dt_usable", "0")) != "1" or status in {"source_absent", "no_valid_value"}:
        if state == "invalid" or counts.get("invalid", 0):
            reasons.append("UPLOAD_INVALID")
        if counts.get("missing", 0) or state == "missing" and not reasons:
            reasons.append("UPLOAD_MISSING")
        return UploadInfo(raw, None, tuple(reasons or ["UPLOAD_UNAVAILABLE"]))
    return UploadInfo(raw, ordinal, ())


def _diagnostics(source, day):
    # Diagnostic calendar dates never drive eligibility or replace timestamp.
    result = {}
    raw_date = source.get("date")
    parsed_date = None
    if isinstance(raw_date, str):
        try:
            if re.fullmatch(r"[0-9]{8}", raw_date):
                parsed_date = date(int(raw_date[:4]), int(raw_date[4:6]), int(raw_date[6:8])).isoformat()
            elif re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", raw_date):
                parsed_date = date.fromisoformat(raw_date).isoformat()
        except ValueError:
            pass
    parsed_time = None
    if isinstance(source.get("time"), str):
        try:
            value = datetime.fromisoformat(source["time"])
            # Naive source time already displays Beijing time; do not add 8h.
            parsed_time = (value.astimezone(BEIJING) if value.tzinfo else value).date().isoformat()
        except (ValueError, OverflowError):
            pass
    for name, value in (("source_date", parsed_date), ("source_time_date", parsed_time)):
        result[name] = value
        result[name + "_matches_recommendation_date"] = None if value is None or day.value is None else value == day.value
    result["time_check_scope"] = "calendar_date_only; original upstream precision diagnostics are preserved in source_record"
    return result


class CandidatePool:
    """Pure eligibility over one fixed library; no seen-item exclusion or fitting."""
    def __init__(self, rows, attributes=None, library_id="synthetic"):
        rows = [dict(row) for row in rows]
        require(bool(rows), "候选计算需要非空冻结库")
        records, actions = {}, {}
        for row in rows:
            video = normalize_video_id(row["video_id"])
            require(video not in records, "冻结库视频重复")
            action = int(normalize_video_id(row["action_index"]))
            query = int(normalize_video_id(row["query_index"]))
            require(action not in actions and query == action + 1, "动作/查询索引重复或不一致")
            records[video], actions[action] = row, video
        require(set(actions) == set(range(len(rows))), "动作索引不连续或混入特殊符号")
        self.library_id, self.M = library_id, len(rows)
        self._video_by_action = tuple(actions[j] for j in range(self.M))
        self._actions = {video: action for action, video in actions.items()}
        metadata = {video: dict(row) for video, row in records.items()}
        seen_metadata = set()
        for key, row in (attributes or {}).items():
            video = normalize_video_id(key)
            require(video not in seen_metadata, "源属性规范视频ID重复")
            seen_metadata.add(video)
            metadata.setdefault(video, {}).update(dict(row))
        self._uploads = {video: _upload_info(row) for video, row in metadata.items()}
        self._eligible = sorted((self._uploads[video].ordinal, action)
                                for video, action in self._actions.items()
                                if self._uploads[video].ordinal is not None)
        self._upload_days = tuple(day for day, _ in self._eligible)
        self._cache = {}
        self.provenance = {"rule_version": RULE_VERSION, "library_id": library_id, "M": self.M,
                           "source": "synthetic rows; production uses from_frozen()"}

    @classmethod
    def from_frozen(cls, folder=DEFAULT_LIBRARY, registration=DEFAULT_REGISTRATION):
        folder, registration = Path(folder), Path(registration)
        registered = load_json(registration)
        require(registered["status"] == "FROZEN_AND_VERIFIED", "正式冻结登记未验收")
        manifest_fp = fingerprint(folder / "library_manifest.json")
        require(manifest_fp["sha256"] == registered["frozen_manifest"]["sha256"], "正式冻结清单指纹不符")
        production_fp = fingerprint(folder / "run.json")
        require(production_fp["sha256"] == registered["production_run"]["sha256"], "正式建库运行记录不符")
        library = FrozenVideoLibrary(folder)
        require(library.M == registered["M"] and library.manifest["library_id"] == registered["run_id"], "正式库身份不符")
        production = load_json(folder / "run.json")
        attr_ref = production["attribute_run"]
        require(fingerprint(attr_ref["path"])["sha256"] == attr_ref["sha256"], "上游属性运行记录变化")
        attr_run = load_json(attr_ref["path"])
        audit_ref = production["attribute_audit"]
        require(fingerprint(audit_ref["path"])["sha256"] == audit_ref["sha256"], "属性独立核对变化")
        audit = load_json(audit_ref["path"])
        require(attr_run["status"] == audit["status"] == "PASS"
                and audit["production_run"]["sha256"] == attr_ref["sha256"], "属性上游未通过独立核对")
        all_attr_ref = next(item for item in attr_run["outputs"] if Path(item["path"]).name == "video_attributes_all.csv")
        all_attr_fp = fingerprint(all_attr_ref["path"])
        require(all_attr_fp["sha256"] == all_attr_ref["sha256"], "全源视频属性指纹变化")
        attributes = {}
        for row in table(all_attr_ref["path"]):
            video = normalize_video_id(row["video_id"])
            require(video not in attributes, "全源属性视频重复")
            attributes[video] = row
        for row in library.rows:
            attr = attributes.get(row["video_id"])
            require(attr is not None and all(row[k] == attr[k] for k in ("upload_dt", "upload_dt_usable")),
                    "冻结库上传属性与来源不一致")
        result = cls(library.rows, attributes, library.manifest["library_id"])
        result.provenance = {"rule_version": RULE_VERSION, "library_id": result.library_id, "M": result.M,
                             "registration": fingerprint(registration), "frozen_manifest": manifest_fp,
                             "production_run": production_fp, "attribute_run": fingerprint(attr_ref["path"]),
                             "full_video_attributes": all_attr_fp, "full_attributes_expand_membership": False}
        return result

    def at(self, timestamp):
        day = recommendation_day(timestamp)
        if day.status != "known":
            return CandidateSnapshot(None, day.status, None, None, None)
        if day.value not in self._cache:
            ordinal = date.fromisoformat(day.value).toordinal()
            stop = bisect_left(self._upload_days, ordinal)
            actions = tuple(sorted(action for _, action in self._eligible[:stop]))
            self._cache[day.value] = CandidateSnapshot(day.value, "known",
                                                     tuple(self._video_by_action[action] for action in actions),
                                                     actions, tuple(action + 1 for action in actions))
        return self._cache[day.value]

    def assess_target(self, timestamp, target_video_id, *, partition, source_record=None):
        require(partition in {"train", "validation", "test"}, "未知训练/评价分区")
        source = deepcopy(dict(source_record or {}))
        day = recommendation_day(timestamp)
        snapshot = self.at(timestamp)
        reasons, normalized, action, in_library = [], None, None, None
        if day.status != "known":
            reasons.append("TIMESTAMP_" + day.status.upper())
        if target_video_id is None or isinstance(target_video_id, str) and not target_video_id:
            reasons.append("TARGET_MISSING")
        else:
            try:
                normalized = normalize_video_id(target_video_id)
            except ValueError:
                reasons.append("TARGET_ID_INVALID")
        info = None
        if normalized is not None:
            action = self._actions.get(normalized)
            in_library = action is not None
            if not in_library:
                reasons.append("TARGET_OUTSIDE_LIBRARY")
            info = self._uploads.get(normalized, UploadInfo(None, None, ("UPLOAD_UNAVAILABLE",)))
            reasons.extend(info.reasons)
            if info.ordinal is not None and day.status == "known":
                ordinal = date.fromisoformat(day.value).toordinal()
                if info.ordinal == ordinal:
                    reasons.append("UPLOADED_SAME_DAY")
                elif info.ordinal > ordinal:
                    reasons.append("UPLOADED_AFTER_DAY")
        if normalized is None or not in_library or info.ordinal is None:
            legal = False
        elif day.status != "known":
            legal = None
        else:
            legal = info.ordinal < date.fromisoformat(day.value).toordinal()
        return {"rule_version": RULE_VERSION, "library_id": self.library_id, "partition": partition,
                "original_target_video_id": deepcopy(target_video_id), "normalized_target_video_id": normalized,
                "target_action_index": action, "target_in_library": in_library, "target_legal": legal,
                "recommendation_date": day.value, "timestamp_status": day.status,
                "candidate_count": snapshot.count, "target_upload_dt": None if info is None else info.raw_value,
                "reasons": tuple(dict.fromkeys(reasons)), "source_record": source,
                "diagnostics": _diagnostics(source, day)}
