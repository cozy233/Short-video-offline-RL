"""Metrics, denominators and output tables for the four v2 data scopes."""

import csv
import hashlib
import io
import re
from collections import Counter
from contextlib import ExitStack
from decimal import Decimal, InvalidOperation, localcontext

from common import fingerprint, require, write_csv

SCOPE_NAMES = ("raw_full", "quality_full", "quality_train", "filtered_train")
SEQUENCE_BINS = ((1, 99), (100, 499), (500, 999), (1000, 1999),
                 (2000, 4999), (5000, 9999), (10000, None))
MISSING_IDS = {"", "na", "n/a", "nan", "null", "none", "<na>"}
INDIVIDUAL_EVENT_TYPES = ("exposure", "click", "like", "independently_recorded_completion")


class HashingReader(io.RawIOBase):
    """Hash an input as it is read for statistics."""

    def __init__(self, raw):
        self.raw = raw
        self.digest = hashlib.sha256()
        self.byte_count = 0

    def readable(self):
        return True

    def readinto(self, target):
        size = self.raw.readinto(target)
        if size:
            self.digest.update(memoryview(target)[:size])
            self.byte_count += size
        return size


def open_hashed_csv(stack, path):
    raw = stack.enter_context(path.open("rb"))
    hashed = HashingReader(raw)
    text = stack.enter_context(io.TextIOWrapper(
        io.BufferedReader(hashed, buffer_size=1024 * 1024), encoding="utf-8-sig", newline=""
    ))
    return csv.reader(text, strict=True), hashed


def exact_timestamp(raw):
    try:
        value = Decimal(raw)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("Unparseable timestamp in verified Q1") from exc
    require(value.is_finite(), "Nonfinite timestamp in verified Q1")
    return value


def identity(raw):
    if raw.strip().lower() in MISSING_IDS:
        return None, "missing", False
    if re.fullmatch(r"[0-9]+", raw) is None:
        return None, "invalid_nonmissing", False
    value = raw.lstrip("0") or "0"
    exceeds_int64 = len(value) > 19 or (len(value) == 19 and value > "9223372036854775807")
    return value, "valid", exceeds_int64


def ratio(numerator, denominator, scale=1):
    value = None
    status = "not_computable_zero_denominator"
    if denominator:
        with localcontext() as ctx:
            ctx.prec = 50
            value = format(Decimal(numerator) / Decimal(denominator) * Decimal(scale), "f")
        status = "computable"
    return {"numerator": numerator, "denominator": denominator, "value": value, "status": status}


def scope_sparsity(users, videos, distinct_pairs):
    denominator = users * videos
    require(distinct_pairs <= denominator, "Pair count exceeds same-scope grid")
    unoccupied = denominator - distinct_pairs
    fraction = ratio(unoccupied, denominator)
    return {
        "U": users, "I": videos, "P": distinct_pairs, "denominator": denominator,
        "numerator": unoccupied, "fraction": fraction["value"],
        "percent": ratio(unoccupied, denominator, 100)["value"], "status": fraction["status"],
    }


def sequence_lengths(user_lengths, valid_records):
    lengths = sorted(user_lengths.values())
    users = len(lengths)
    exact = Counter(lengths)
    bins = []
    for lower, upper in SEQUENCE_BINS:
        count = sum(lower <= length and (upper is None or length <= upper) for length in lengths)
        share = ratio(count, users, 100)
        bins.append({
            "lower_inclusive": lower, "upper_inclusive": upper,
            "user_count": count, "denominator_users": users,
            "percent": share["value"], "status": share["status"],
        })
    records = sum(lengths)
    require(records == valid_records, "Sequence record conservation failed")
    require(sum(item["user_count"] for item in bins) == users, "Sequence user conservation failed")
    exact_distribution = []
    for length, count in sorted(exact.items()):
        share = ratio(count, users, 100)
        exact_distribution.append({
            "length": length, "user_count": count, "denominator_users": users,
            "percent": share["value"], "status": share["status"],
        })
    median = ratio(lengths[(users - 1) // 2] + lengths[users // 2], 2)["value"] if users else None
    return {
        "participating_users": users, "included_records": records,
        "minimum_length": lengths[0] if lengths else None,
        "maximum_length": lengths[-1] if lengths else None,
        "median": median, "mean": ratio(records, users)["value"],
        "mean_numerator": records, "mean_denominator": users,
        "binned_distribution": bins, "exact_length_distribution": exact_distribution,
    }


class ScopeAccumulator:
    def __init__(self, scope):
        self.scope = scope
        self.counts = Counter()
        self.user_lengths = Counter()
        self.videos = set()
        self.rui_users = set()
        self.video_indices = {}
        self.pair_bits = {}
        self.pairs = 0

    def add_identities(self, user_identity, video_identity):
        user, user_status, user_exceeds_int64 = user_identity
        video, video_status, video_exceeds_int64 = video_identity
        self.counts["records"] += 1
        self.counts[f"user_id_{user_status}_records"] += 1
        self.counts[f"video_id_{video_status}_records"] += 1
        self.counts["user_id_current_valid_but_legacy_int64_invalid_records"] += user_exceeds_int64
        self.counts["video_id_current_valid_but_legacy_int64_invalid_records"] += video_exceeds_int64
        if user is not None:
            self.user_lengths[user] += 1
        if video is not None:
            self.videos.add(video)
        if user is None or video is None:
            return
        self.counts["both_ids_valid_records"] += 1
        self.rui_users.add(user)
        # Store one bit per observed pair, with a dense index for each video.
        index = self.video_indices.setdefault(video, len(self.video_indices))
        byte, bit = divmod(index, 8)
        mask = 1 << bit
        bits = self.pair_bits.get(user)
        if bits is None:
            bits = self.pair_bits[user] = bytearray(byte + 1)
        elif len(bits) <= byte:
            bits.extend(b"\0" * (byte + 1 - len(bits)))
        if not bits[byte] & mask:
            bits[byte] |= mask
            self.pairs += 1

    def finalize(self):
        users = len(self.user_lengths)
        videos = len(self.videos)
        rui_users = len(self.rui_users)
        rui_videos = len(self.video_indices)
        counts = {key: self.counts[key] for key in (
            "records", "user_id_valid_records", "user_id_missing_records", "user_id_invalid_nonmissing_records",
            "video_id_valid_records", "video_id_missing_records", "video_id_invalid_nonmissing_records",
            "both_ids_valid_records", "user_id_current_valid_but_legacy_int64_invalid_records",
            "video_id_current_valid_but_legacy_int64_invalid_records",
        )}
        records = counts["records"]
        valid_users = counts["user_id_valid_records"]
        return {
            "scope": self.scope, "records": records, "users": users, "videos": videos, "counts": counts,
            "population_scopes": {
                "R0": {"records": records},
                "RU": {"records": valid_users, "distinct_users": users},
                "RI": {"records": counts["video_id_valid_records"], "distinct_videos": videos},
                "RUI": {"records": counts["both_ids_valid_records"], "distinct_users": rui_users,
                        "distinct_videos": rui_videos},
            },
            "sparsity": scope_sparsity(rui_users, rui_videos, self.pairs),
            "sequence_lengths": sequence_lengths(self.user_lengths, valid_users),
            "observable_interactions": {
                "main_watching_records": records,
                "within_observed_main_record_percent": ratio(records, records, 100),
                "individual_type_percentages_computed": False,
                "percentage_interpretation": "share within observed watching records, not all real actions",
                "missing_individual_types": {
                    event: {"count": None, "percent": None, "status": "unavailable_missing_individual_labels"}
                    for event in INDIVIDUAL_EVENT_TYPES
                },
                "daily_aggregates_merged_into_events": False,
            },
        }


def count_change(comparison, metric, before, after):
    if before is None or after is None:
        change = retention = percent = None
        status = "unavailable_source_value"
    else:
        with localcontext() as ctx:
            ctx.prec = 50
            baseline, current = Decimal(before), Decimal(after)
            change = format(current - baseline, "f")
            retention = format(current / baseline, "f") if baseline else None
            percent = format(current / baseline * 100, "f") if baseline else None
        status = "computable" if baseline else "not_computable_zero_denominator"
    return {
        "comparison": comparison, "metric": metric, "before": before, "after": after, "change": change,
        "retention_ratio": retention, "retention_percent": percent, "retention_denominator": before,
        "status": status,
    }


def percentage_change(comparison, metric, before_n, before_d, after_n, after_d):
    before = ratio(before_n, before_d, 100)["value"]
    after = ratio(after_n, after_d, 100)["value"]
    change = None
    if before is not None and after is not None:
        with localcontext() as ctx:
            ctx.prec = 50
            change = format(Decimal(after) - Decimal(before), "f")
    return {
        "comparison": comparison, "metric": metric, "before_percent": before, "after_percent": after,
        "percentage_point_change": change, "before_numerator": before_n, "before_denominator": before_d,
        "after_numerator": after_n, "after_denominator": after_d,
        "status": "computable" if change is not None else "not_computable_zero_denominator",
    }


def compare_scopes(results):
    count_changes = []
    distribution_changes = []
    pairs = [["raw_full", "quality_full"], ["quality_train", "filtered_train"]]
    for before_name, after_name in pairs:
        comparison = f"{before_name}__to__{after_name}"
        before, after = results[before_name], results[after_name]
        metrics = {key: (before[key], after[key]) for key in ("users", "videos", "records")}
        for key in ("U", "I", "P", "denominator"):
            metrics[f"RUI_{key}"] = (before["sparsity"][key], after["sparsity"][key])
        for key in ("RU", "RI", "RUI"):
            metrics[f"{key}_records"] = (
                before["population_scopes"][key]["records"], after["population_scopes"][key]["records"]
            )
        before_seq, after_seq = before["sequence_lengths"], after["sequence_lengths"]
        for key in ("participating_users", "included_records", "minimum_length", "maximum_length", "median", "mean"):
            metrics[f"sequence_{key}"] = (before_seq[key], after_seq[key])
        metrics["observed_watching_records"] = (before["records"], after["records"])
        count_changes.extend(
            count_change(comparison, metric, start, end) for metric, (start, end) in metrics.items()
        )
        for start, end in zip(before_seq["binned_distribution"], after_seq["binned_distribution"], strict=True):
            metric = f"sequence_bin_{start['lower_inclusive']}_{start['upper_inclusive']}"
            count_changes.append(count_change(comparison, metric + "_users", start["user_count"], end["user_count"]))
            distribution_changes.append(percentage_change(
                comparison, metric, start["user_count"], start["denominator_users"],
                end["user_count"], end["denominator_users"],
            ))
        before_exact = {item["length"]: item["user_count"] for item in before_seq["exact_length_distribution"]}
        after_exact = {item["length"]: item["user_count"] for item in after_seq["exact_length_distribution"]}
        for length in sorted(before_exact.keys() | after_exact.keys()):
            metric = f"sequence_exact_{length}"
            start, end = before_exact.get(length, 0), after_exact.get(length, 0)
            count_changes.append(count_change(comparison, metric + "_users", start, end))
            distribution_changes.append(percentage_change(
                comparison, metric, start, before["users"], end, after["users"],
            ))
        distribution_changes.append(percentage_change(
            comparison, "sparsity", before["sparsity"]["numerator"], before["sparsity"]["denominator"],
            after["sparsity"]["numerator"], after["sparsity"]["denominator"],
        ))
        distribution_changes.append(percentage_change(
            comparison, "within_observed_main_watching_share", before["records"], before["records"],
            after["records"], after["records"],
        ))
    return {
        "count_changes": count_changes, "distribution_changes": distribution_changes,
        "comparison_pairs": pairs, "scope_selection_is_not_cleaning_loss": True,
    }


SUMMARY_COLUMNS = (
    "scope", "users_RU", "videos_RI", "records_R0", "records_RU", "records_RI", "records_RUI",
    "sparsity_U", "sparsity_I", "distinct_user_video_pairs_P", "grid_denominator",
    "sparsity_fraction", "sparsity_percent", "sparsity_status",
    "sequence_minimum", "sequence_maximum", "sequence_median", "sequence_mean",
)
COUNT_CHANGE_COLUMNS = (
    "comparison", "metric", "before", "after", "change",
    "retention_ratio", "retention_percent", "retention_denominator", "status",
)
DISTRIBUTION_CHANGE_COLUMNS = (
    "comparison", "metric", "before_percent", "after_percent", "percentage_point_change",
    "before_numerator", "before_denominator", "after_numerator", "after_denominator", "status",
)
BIN_COLUMNS = ("scope", "lower_inclusive", "upper_inclusive", "user_count", "denominator_users", "percent", "status")
EXACT_COLUMNS = ("scope", "length", "user_count", "denominator_users", "percent", "status")
PER_USER_COLUMNS = ("scope", "user_id_normalized", "record_count")
OBSERVABLE_COLUMNS = ("scope", "event_type", "count", "denominator_observed_main_records",
                      "percent", "status", "interpretation")
COVERAGE_COLUMNS = ("scope", "source", "valid_source_videos", "scope_RI_videos", "covered_scope_videos",
                    "missing_scope_videos", "coverage_percent", "status")


def write_table(path, columns, rows):
    count = 0
    with ExitStack() as stack:
        writer = write_csv(stack, path, columns)
        for row in rows:
            writer.writerow(row)
            count += 1
    file = fingerprint(path)
    return {"path": str(path.resolve()), "sha256": file["sha256"], "size_bytes": file["size_bytes"],
            "records": count}


def summary_rows(results):
    for name, result in results.items():
        population = result["population_scopes"]
        sparsity = result["sparsity"]
        sequence = result["sequence_lengths"]
        yield (name, result["users"], result["videos"], result["records"],
               *(population[key]["records"] for key in ("RU", "RI", "RUI")),
               *(sparsity[key] for key in ("U", "I", "P", "denominator", "fraction", "percent", "status")),
               *(sequence[key] for key in ("minimum_length", "maximum_length", "median", "mean")))


def observable_rows(results):
    for name, result in results.items():
        records = result["records"]
        share = result["observable_interactions"]["within_observed_main_record_percent"]
        yield (name, "observed_watching_record", records, records, share["value"], share["status"],
               "only actual main log kind; not all real actions")
        for event in result["observable_interactions"]["missing_individual_types"]:
            yield (name, event, None, None, None, "unavailable_missing_individual_labels",
                   "not observed individually; daily aggregate is not an event")


def coverage_rows(accumulators, results, category_ids):
    for name, accumulator in accumulators.items():
        videos = accumulator.videos
        covered = len(videos & category_ids)
        share = ratio(covered, len(videos), 100)
        coverage = {
            "source": "A3 item_categories", "valid_source_videos": len(category_ids),
            "scope_RI_videos": len(videos), "covered_scope_videos": covered,
            "missing_scope_videos": len(videos) - covered, "percent": share["value"], "status": share["status"],
        }
        results[name]["attribute_coverage"] = coverage
        yield (name, *coverage.values())


def write_outputs(folder, accumulators, results, changes, category_ids):
    output = {"summary": write_table(folder / "metrics_summary.csv", SUMMARY_COLUMNS, summary_rows(results))}
    for name, columns in (("count_changes", COUNT_CHANGE_COLUMNS),
                          ("distribution_changes", DISTRIBUTION_CHANGE_COLUMNS)):
        output[name] = write_table(
            folder / f"{name}.csv", columns, ([item[key] for key in columns] for item in changes[name]),
        )
    for name, key, columns in (("sequence_bins", "binned_distribution", BIN_COLUMNS),
                               ("sequence_exact", "exact_length_distribution", EXACT_COLUMNS)):
        output[name] = write_table(
            folder / f"{name}.csv", columns,
            ([scope, *(item[column] for column in columns[1:])]
             for scope, result in results.items() for item in result["sequence_lengths"][key]),
        )
    output["sequence_per_user"] = write_table(
        folder / "sequence_per_user.csv", PER_USER_COLUMNS,
        ((scope, user, acc.user_lengths[user]) for scope, acc in accumulators.items()
         for user in sorted(acc.user_lengths, key=lambda value: (len(value), value))),
    )
    output["observables"] = write_table(
        folder / "observable_interactions.csv", OBSERVABLE_COLUMNS, observable_rows(results),
    )
    output["attribute_coverage"] = write_table(
        folder / "attribute_coverage.csv", COVERAGE_COLUMNS, coverage_rows(accumulators, results, category_ids),
    )
    return output


def read_categories(path):
    found = set()
    with ExitStack() as stack:
        reader, hashed = open_hashed_csv(stack, path)
        header = next(reader, None)
        require(header is not None and "video_id" in header, "Missing category video key")
        index = header.index("video_id")
        for row in reader:
            require(len(row) == len(header), "Invalid category row width")
            video, status, _ = identity(row[index])
            require(status == "valid" and video not in found, "Invalid/duplicate category key")
            found.add(video)
    return found, {"path": str(path.resolve()), "sha256": hashed.digest.hexdigest(),
                   "size_bytes": hashed.byte_count, "records": len(found)}
