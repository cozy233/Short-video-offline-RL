"""Independently verify v2 lineage, time boundaries and aggregate results."""

from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import date, timedelta
from decimal import Decimal, ROUND_FLOOR, localcontext
from functools import lru_cache
from itertools import groupby
from operator import itemgetter
from statistics import median

from common import ROOT, read_csv


PARTITIONS = ("train", "validation", "test")
TRACE_HEADER = [
    "source_id", "data_row_1based", "user_id_normalized", "video_id_normalized",
    "timestamp_exact", "fixed_user_group", "target_partition", "date",
    "representative_position", "merge_reason", "exclusion_reasons", "retained",
]
QUALITY_EXTRA = [
    "recommendation_date", "play_duration_seconds", "video_duration_seconds",
    "daily_content_length_seconds", "daily_content_length_usable",
]
FATE_HEADER = TRACE_HEADER[:4] + ["f_user", "f_video", "retained", "reason"]
SCOPE_NAMES = ("raw_full", "quality_full", "quality_train", "filtered_train")


def expect(actual, expected, detail):
    if actual != expected:
        raise ValueError(f"{detail}: expected {expected!r}, received {actual!r}")


def match_next(reader, expected, label, position):
    actual = next(reader, None)
    if actual != expected:
        raise ValueError(f"{label} mismatch at original position {position}: "
                         f"expected {expected!r}, received {actual!r}")


def read_counts(stack, path, header, key_type=str):
    reader = read_csv(stack, path)
    expect(next(reader, None), header, path.name)
    result = Counter()
    for raw_key, raw_count in reader:
        key, count = key_type(raw_key), int(raw_count)
        if key in result or count <= 0:
            raise ValueError(f"{path.name}: duplicate key or nonpositive frequency for {key!r}")
        result[key] = count
    return result


def dispositions(rows, col, video_ids, timestamps):
    """Derive both representative levels using sorted seven-field groups."""
    keys = [tuple(row[:5] + row[6:8]) for row in rows]
    ordered = sorted(range(len(rows)), key=keys.__getitem__)
    representative = [0] * len(rows)
    merge_codes = [""] * len(rows)
    canonical = []
    for _, members in groupby(ordered, key=keys.__getitem__):
        indices = list(members)
        first = indices[0]
        canonical.append(first)
        dates_seen = set()
        for index in indices:
            raw_date = rows[index][col["date"]]
            representative[index] = first
            if raw_date in dates_seen:
                merge_codes[index] = "EXACT_ORIGINAL_8"
            elif index != first:
                merge_codes[index] = "DATE_ONLY_DIFFERENCE"
            dates_seen.add(raw_date)

    # Evaluate both reasons on the common, fully merged population.
    groups = defaultdict(list)
    timestamp_videos = defaultdict(set)
    for index in canonical:
        timestamp, video_id = timestamps[index], video_ids[index]
        groups[timestamp, video_id].append(index)
        timestamp_videos[timestamp].add(video_id)
    feedback_conflicts = set()
    for key, indices in groups.items():
        if len(indices) < 2:
            continue
        values = {
            tuple(Decimal(rows[index][col[field]]) if rows[index][col[field + "_usable"]] == "1"
                  else rows[index][col[field]] for field in ("play_duration", "watch_ratio"))
            for index in indices
        }
        if len(values) > 1:
            feedback_conflicts.add(key)
    ambiguous_times = {t for t, videos in timestamp_videos.items() if len(videos) > 1}
    exclusions = {}
    for index in canonical:
        timestamp = timestamps[index]
        causes = []
        if (timestamp, video_ids[index]) in feedback_conflicts:
            causes.append("FEEDBACK_CONFLICT")
        if timestamp in ambiguous_times:
            causes.append("SAME_TIME_DIFFERENT_VIDEO")
        if causes:
            exclusions[index] = "|".join(causes)
    return representative, merge_codes, exclusions, canonical, (
        len(feedback_conflicts), len(ambiguous_times)
    )


@lru_cache(maxsize=256)
def beijing_day(unix_day):
    return (date(1970, 1, 1) + timedelta(days=unix_day)).isoformat()


@lru_cache(maxsize=100_000)
def converted_seconds(milliseconds, seconds):
    value = Decimal(seconds)
    with localcontext() as context:
        context.prec = max(context.prec, len(value.as_tuple().digits))
        return value * 1000 == Decimal(milliseconds)


def verify_quality(row, quality, timestamp, col, position):
    if quality is None or quality[:-5] != row:
        raise ValueError(f"Retained Q1 fields or source order differ at position {position}")
    day, play, length, daily_length, daily_mask = quality[-5:]
    unix_day = (int(timestamp.to_integral_value(rounding=ROUND_FLOOR)) + 28800) // 86400
    expect(day, beijing_day(unix_day), position)
    for field, seconds in (("play_duration", play), ("video_duration", length)):
        usable = row[col[field + "_usable"]] == "1"
        if (usable and (not seconds or not converted_seconds(row[col[field]], seconds))
                or not usable and seconds):
            raise ValueError(f"{field} seconds mismatch at position {position}")
    available = row[col["daily_length_status"]] == "valid_unique"
    if available:
        if daily_mask != "1" or not converted_seconds(row[col["daily_content_length_ms"]], daily_length):
            raise ValueError(f"Valid daily content length mismatch at position {position}")
    elif daily_mask != "0" or Decimal(daily_length) != 0:
        raise ValueError(f"Missing/conflicting daily length mask mismatch at position {position}")


class ScopeCounts:
    def __init__(self):
        self.lengths = {}
        self.videos = set()
        self.pairs = 0

    def add_user(self, user, videos):
        if videos:
            item_set = set(videos)
            self.lengths[user] = len(videos)
            self.pairs += len(item_set)
            self.videos.update(item_set)

    def totals(self):
        return {
            "users": len(self.lengths), "videos": len(self.videos),
            "records": sum(self.lengths.values()), "pairs": self.pairs,
        }


def summary_rows(folder, stack, filename):
    reader = read_csv(stack, folder / filename)
    header = next(reader)
    return (dict(zip(header, row, strict=True)) for row in reader)


def decimal_close(actual, expected, detail):
    a, b = Decimal(actual), Decimal(expected)
    if abs(a - b) > Decimal("1e-22"):
        raise ValueError(f"{detail}: expected {b}, received {a}")


def compare_six_statistics(config, folder, stack, scopes):
    totals = {name: scope.totals() for name, scope in scopes.items()}
    seen = set()
    for row in summary_rows(folder, stack, "metrics_summary.csv"):
        name = row["scope"]
        values = totals[name]
        actual = tuple(int(row[key]) for key in (
            "users_RU", "videos_RI", "records_R0", "distinct_user_video_pairs_P",
        ))
        expect(actual, tuple(values.values()), name)
        records = values["records"]
        for key in ("records_RU", "records_RI", "records_RUI"):
            expect(int(row[key]), records, f"{name} {key}")
        expect(int(row["sparsity_U"]), values["users"], f"{name} sparse U")
        expect(int(row["sparsity_I"]), values["videos"], f"{name} sparse I")
        grid = values["users"] * values["videos"]
        expect(int(row["grid_denominator"]), grid, f"{name} sparse grid")
        sequences = scopes[name].lengths.values()
        if grid:
            fraction = Decimal(grid - values["pairs"]) / grid
            decimal_close(row["sparsity_fraction"], fraction, f"{name} sparsity")
            decimal_close(row["sparsity_percent"], 100 * fraction, f"{name} sparsity percent")
            expect(row["sparsity_status"], "computable", name)
        else:
            expect((row["sparsity_fraction"], row["sparsity_percent"]), ("", ""), name)
        if sequences:
            expect(int(row["sequence_minimum"]), min(sequences), name)
            expect(int(row["sequence_maximum"]), max(sequences), name)
            decimal_close(row["sequence_median"], median(sequences), name)
            decimal_close(row["sequence_mean"], Decimal(records) / len(sequences), name)
        if name in seen:
            raise ValueError(f"Repeated statistics scope: {name}")
        seen.add(name)
    expect(seen, set(scopes), "statistics scopes")

    by_user = defaultdict(dict)
    for row in summary_rows(folder, stack, "sequence_per_user.csv"):
        values = by_user[row["scope"]]
        if row["user_id_normalized"] in values:
            raise ValueError("Repeated per-scope user sequence")
        values[row["user_id_normalized"]] = int(row["record_count"])
    expect(dict(by_user), {name: scope.lengths for name, scope in scopes.items() if scope.lengths},
           "whole user sequence distribution")

    for filename, binned in (("sequence_exact.csv", False), ("sequence_bins.csv", True)):
        followed_users = Counter()
        intervals = defaultdict(set)
        exact = {name: Counter(scope.lengths.values()) for name, scope in scopes.items()}
        for row in summary_rows(folder, stack, filename):
            name = row["scope"]
            users = totals[name]["users"]
            expect(int(row["denominator_users"]), users, f"{filename} {name}")
            if binned:
                lo = int(row["lower_inclusive"])
                hi = int(row["upper_inclusive"]) if row["upper_inclusive"] else float("inf")
            else:
                lo = hi = int(row["length"])
            if (lo, hi) in intervals[name]:
                raise ValueError(f"{filename}: repeated group {(lo, hi)} for {name}")
            intervals[name].add((lo, hi))
            count = (sum(n for length, n in exact[name].items() if lo <= length <= hi)
                     if binned else exact[name][lo])
            expect(int(row["user_count"]), count, f"{filename} {name} {lo}:{hi}")
            followed_users[name] += count
            if users:
                decimal_close(row["percent"], 100 * Decimal(count) / users, f"{filename} {name}")
        expect({name: followed_users[name] for name in totals}, {name: d["users"] for name, d in totals.items()},
               f"{filename} total")

    observed = {}
    for row in summary_rows(folder, stack, "observable_interactions.csv"):
        name, event = row["scope"], row["event_type"]
        if event == "observed_watching_record":
            if name in observed:
                raise ValueError(f"Duplicate observed event aggregate for {name}")
            records = totals[name]["records"]
            expect(int(row["count"]), records, name)
            expect(int(row["denominator_observed_main_records"]), records, name)
            observed[name] = records
        else:
            expect(row["count"], "", f"{name} unobserved {event}")
    expect(observed, {name: d["records"] for name, d in totals.items()}, "observed event scopes")

    category_file = ROOT / config["inputs"]["category"]["path"]
    category_reader = read_csv(stack, category_file)
    category_column = next(category_reader).index("video_id")
    categories = {str(int(row[category_column])) for row in category_reader
                  if row[category_column].isascii() and row[category_column].isdecimal()}
    covered = set()
    for row in summary_rows(folder, stack, "attribute_coverage.csv"):
        name = row["scope"]
        videos = scopes[name].videos
        expect(int(row["scope_RI_videos"]), len(videos), name)
        expect(int(row["valid_source_videos"]), len(categories), name)
        expect(int(row["covered_scope_videos"]), len(categories & videos), name)
        expect(int(row["missing_scope_videos"]), len(videos - categories), name)
        if name in covered:
            raise ValueError(f"Repeated attribute coverage scope: {name}")
        covered.add(name)
    expect(covered, set(scopes), "attribute coverage scopes")
    compare_changes(folder, stack, totals)
    return totals


def compare_changes(folder, stack, totals):
    """Reconcile before/after rows and verify their declared denominators."""
    pairs = (("raw_full", "quality_full"), ("quality_train", "filtered_train"))
    pair_keys = {f"{before}__to__{after}": (before, after) for before, after in pairs}
    count_seen, distribution_seen = set(), set()
    for row in summary_rows(folder, stack, "count_changes.csv"):
        pair, metric = row["comparison"], row["metric"]
        before_scope, after_scope = pair_keys[pair]
        before, after = row["before"], row["after"]
        metric_key = {"users": "users", "videos": "videos", "records": "records",
                      "RUI_P": "pairs", "observed_watching_records": "records"}.get(metric)
        if metric_key is not None:
            expect(int(before), totals[before_scope][metric_key], f"{pair} {metric} before")
            expect(int(after), totals[after_scope][metric_key], f"{pair} {metric} after")
        if before and after:
            before_value, after_value = Decimal(before), Decimal(after)
            decimal_close(row["change"], after_value - before_value, f"{pair} {metric} change")
            if before_value:
                decimal_close(row["retention_percent"], 100 * after_value / before_value,
                              f"{pair} {metric} retention")
                decimal_close(row["retention_denominator"], before_value, f"{pair} {metric} denominator")
            else:
                expect(row["retention_percent"], "", f"{pair} {metric} zero denominator")
        if (pair, metric) in count_seen:
            raise ValueError(f"Repeated quantity comparison: {pair} {metric}")
        count_seen.add((pair, metric))
    essentials = {"users", "videos", "records", "RUI_P", "observed_watching_records"}
    if not {(pair, metric) for pair in pair_keys for metric in essentials} <= count_seen:
        raise ValueError("Missing required count comparisons")
    for row in summary_rows(folder, stack, "distribution_changes.csv"):
        pair, metric = row["comparison"], row["metric"]
        sides = pair_keys[pair]
        percentages = {}
        for prefix, scope in zip(("before", "after"), sides):
            numerator, denominator = (int(row[f"{prefix}_{term}"]) for term in ("numerator", "denominator"))
            totals_row = totals[scope]
            grid = totals_row["users"] * totals_row["videos"]
            if metric == "sparsity":
                expect((numerator, denominator), (grid - totals_row["pairs"], grid), scope)
            elif metric == "within_observed_main_watching_share":
                expect((numerator, denominator), (totals_row["records"], totals_row["records"]), scope)
            elif metric.startswith("sequence_"):
                expect(denominator, totals_row["users"], scope)
            if denominator:
                percentages[prefix] = 100 * Decimal(numerator) / denominator
                decimal_close(row[prefix + "_percent"], percentages[prefix], metric)
            else:
                expect(row[prefix + "_percent"], "", metric)
        if len(percentages) == 2:
            decimal_close(row["percentage_point_change"], percentages["after"] - percentages["before"], metric)
        else:
            expect(row["percentage_point_change"], "", metric)
        if (pair, metric) in distribution_seen:
            raise ValueError(f"Repeated distribution comparison: {pair} {metric}")
        distribution_seen.add((pair, metric))
    essentials = {"sparsity", "within_observed_main_watching_share"}
    if not {(pair, metric) for pair in pair_keys for metric in essentials} <= distribution_seen:
        raise ValueError("Missing required distribution comparisons")


def run(config, folder):
    """Verify row-level outcomes against the pinned input before accepting totals."""
    params = config["training"]
    cutoff = Decimal(config["T1"])
    scopes = {name: ScopeCounts() for name in SCOPE_NAMES}
    candidate_frequencies = {"user": Counter(), "video": Counter()}
    h_distribution = Counter()
    target_counts, target_zeros = Counter(), Counter()
    dispositions_count, reasons_count, groups_count = Counter(), Counter(), Counter()
    original_rows = 0
    history_members = 0
    with ExitStack() as stack:
        unit_path = ROOT / config["inputs"]["quality_v1"]["path"]
        inputs = read_csv(stack, unit_path)
        input_header = next(inputs)
        col = {name: index for index, name in enumerate(input_header)}
        projected_cols = [col[name] for name in TRACE_HEADER[:8]]
        position_col, time_col, video_col, user_col = (col[key] for key in (
            "data_row_1based", "timestamp_exact", "video_id_normalized", "user_id_normalized"
        ))
        originals = read_csv(stack, ROOT / config["inputs"]["targets"]["path"])
        original_cols = next(originals)
        original_indices = [original_cols.index(name) for name in TRACE_HEADER[:7]]
        readers = {}
        for name, columns in (
            ("trace", TRACE_HEADER),
            ("merge_mapping", TRACE_HEADER),
            ("quality", input_header + QUALITY_EXTRA),
            ("target_h", TRACE_HEADER + ["h", "h_status", "h_reason"]),
            ("history_members", ["user_id_normalized", "timestamp_exact", "data_row_1based", "h"]),
            ("training_fates", FATE_HEADER),
            ("filtered_train", input_header + QUALITY_EXTRA),
        ):
            readers[name] = read_csv(stack, folder / (name + ".csv"))
            expect(next(readers[name], None), columns, name + " header")
        reported_counts = {
            kind: read_counts(stack, folder / (kind + "_frequency.csv"),
                              [kind + "_id_normalized", "frequency"])
            for kind in candidate_frequencies
        }
        seen_users = set()
        threshold = (params["min_user_frequency"], params["min_video_frequency"])
        for user, entries in groupby(inputs, key=itemgetter(user_col)):
            if user in seen_users:
                raise ValueError(f"Source user is not contiguous: {user}")
            seen_users.add(user)
            rows = list(entries)
            video_ids = [row[video_col] for row in rows]
            timestamps = [Decimal(row[time_col]) for row in rows]
            reps, merges, exclusions, canonical, groups = dispositions(rows, col, video_ids, timestamps)
            groups_count["FEEDBACK_CONFLICT"] += groups[0]
            groups_count["SAME_TIME_DIFFERENT_VIDEO"] += groups[1]
            reasons_count.update(code for reason in exclusions.values() for code in reason.split("|"))
            dispositions_count["excluded_union"] += len(exclusions)
            dispositions_count["excluded_overlap"] += sum("|" in values for values in exclusions.values())
            dispositions_count.update(reason for reason in merges if reason)
            retained = set(canonical) - exclusions.keys()
            in_time_order = sorted(retained, key=lambda index: (timestamps[index], index))
            retained_times = [timestamps[index] for index in in_time_order]
            h_cache = {
                timestamp: bisect_left(retained_times, timestamp)
                for timestamp in set(timestamps)
            }
            for index in in_time_order:
                item = rows[index]
                match_next(readers["history_members"], [user, item[time_col], item[position_col],
                           str(h_cache[timestamps[index]])], "history member", item[position_col])
            history_members += len(retained)
            videos_full, videos_train, videos_filtered = [], [], []
            for index, row in enumerate(rows):
                original_rows += 1
                position = row[position_col]
                expect(position, str(original_rows), "Q1 source position")
                kept = index in retained
                expected = ([row[column] for column in projected_cols]
                            + [rows[reps[index]][position_col], merges[index], exclusions.get(reps[index], ""),
                               "1" if kept else "0"])
                match_next(readers["trace"], expected, "trace", position)
                if merges[index]:
                    match_next(readers["merge_mapping"], expected, "merge mapping", position)
                partition = expected[6]
                h = h_cache[timestamps[index]]
                if partition:
                    if partition not in PARTITIONS:
                        raise ValueError(f"Unexpected target partition {partition!r} at {position}")
                    registered = next(originals, None)
                    if registered is None or [registered[i] for i in original_indices] != expected[:7]:
                        raise ValueError(f"Original target registration differs at {position}")
                    target_counts[partition] += 1
                    target_zeros[partition] += h == 0
                    match_next(readers["target_h"], expected + [str(h), "project_assumption", ""],
                               "target h", position)
                if not kept:
                    continue
                actual = next(readers["quality"], None)
                verify_quality(row, actual, timestamps[index], col, position)
                video = video_ids[index]
                videos_full.append(video)
                training = expected[5] == "train" and timestamps[index] < cutoff
                if training != (partition == "train"):
                    raise ValueError(f"Training window and fixed partition disagree at {position}")
                if not training:
                    continue
                videos_train.append(video)
                candidate_frequencies["user"][user] += 1
                candidate_frequencies["video"][video] += 1
                h_distribution[h] += 1
                uc, vc = reported_counts["user"][user], reported_counts["video"][video]
                fails = (uc < threshold[0], vc < threshold[1])
                rejected = sum(fails)
                if rejected == 0:
                    reason = ""
                    match_next(readers["filtered_train"], actual, "filtered training data", position)
                    videos_filtered.append(video)
                elif rejected == 2:
                    reason = "user_and_video_low_frequency"
                else:
                    reason = "user_low_frequency" if fails[0] else "video_low_frequency"
                match_next(readers["training_fates"], expected[:4] + [str(uc), str(vc),
                           "0" if rejected else "1", reason], "training fate", position)
            for name, source in zip(SCOPE_NAMES, (video_ids, videos_full, videos_train, videos_filtered)):
                scopes[name].add_user(user, source)
            if original_rows % 1_000_000 < len(rows):
                print(f"independent checks: {original_rows:,} original rows", flush=True)
        for name, reader in readers.items():
            if next(reader, None) is not None:
                raise ValueError(f"Unexpected extra records in {name}")
        expect(next(originals, None), None, "original target row count")

        expect(reported_counts, candidate_frequencies, "complete training frequency tables")
        total_training = sum(candidate_frequencies["user"].values())
        expect(sum(candidate_frequencies["video"].values()), total_training, "training video frequency sum")
        tail = read_counts(stack, folder / "long_tail.csv", ["video_id_normalized", "frequency"])
        expected_tail = {key: value for key, value in candidate_frequencies["video"].items()
                         if value <= params["long_tail_max_frequency"]}
        expect(dict(tail), expected_tail, "long-tail members")
        h_reported = read_counts(stack, folder / "training_h_distribution.csv", ["h", "positions"], int)
        expect(h_reported, h_distribution, "prefilter training h distribution")
        expect(sum(h_distribution.values()), total_training, "training h denominator")
        totals = compare_six_statistics(config, folder, stack, scopes)
    expect(original_rows, history_members + dispositions_count["EXACT_ORIGINAL_8"]
           + dispositions_count["DATE_ONLY_DIFFERENCE"] + dispositions_count["excluded_union"],
           "original row conservation")
    return {
        "status": "PASS", "original_rows": original_rows, "history_members": history_members,
        "merges_and_exclusions": dict(dispositions_count), "exclusion_reason_counts": dict(reasons_count),
        "exclusion_group_counts": dict(groups_count), "original_targets": dict(target_counts),
        "original_targets_h_zero": dict(target_zeros), "prefilter_training_records": total_training,
        "train_user_and_video_frequency_sum": total_training,
        "train_h_known": h_distribution.total(), "long_tail_videos": len(tail),
        "four_scopes": totals,
        "methods": {
            "merges": "stable sorting by the seven non-date raw fields, then first original date occurrence",
            "exclusions": "grouped separately by timestamp/video and by timestamp, both on merged input",
            "history": "binary search over independently selected retained timestamps for each user",
            "frequency_and_statistics": "original row scan with per-user distinct sets and ordered output comparisons",
        },
    }
