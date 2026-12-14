"""第二阶段数据处理模块的六项统计入口。按原始全量、质量处理后全量、质量处理后训练范围和低频过滤后训练范围核算指标。"""

from collections import Counter
from contextlib import ExitStack
from decimal import Decimal
import json
from pathlib import Path
import time

import common
import stats_metrics as metrics
from schema import Q1_COLUMNS, RAW_COLUMNS


def input_path(config, name):
    """从 config 的输入清单中按名称 name 取路径，以项目根目录为基准返回解析后的绝对路径。"""
    return (common.ROOT / config["inputs"][name]["path"]).resolve()


def read_daily_reference(config):
    """读取 config 登记的日表独立统计证据，校验其通过状态，返回带证据路径与重算标记的参考数据。未配置该输入时返回 None。"""
    if "daily_evidence" not in config["inputs"]:
        return None
    path = input_path(config, "daily_evidence")
    evidence = json.loads(path.read_text(encoding="utf-8-sig"))
    if evidence["status"] != "PASS":
        raise ValueError(f"Daily reference did not pass source checks: {path}")
    reference = evidence["daily_independent_reference"]
    return {
        **reference,
        "recomputed_in_v2": reference.get("statistics_recomputed_in_this_auxiliary_run", False),
        "reference_evidence": str(path),
    }


def assert_subscope_order(candidate, previous, label, row_index):
    """检查派生记录 candidate 的原始行号是否严格大于上一行号 previous。

    row_index 是原始行号的列下标，label 标识报错的处理范围。无候选行或检查通过时返回 None，行号无效或逆序时抛出异常。
    """
    if candidate is None:
        return
    if len(candidate) <= row_index or not candidate[row_index].isdecimal():
        raise ValueError(f"{label}: invalid original position")
    position = int(candidate[row_index])
    if position <= previous:
        raise ValueError(f"{label}: repeated or out-of-order original position {position}")


def read_scopes(raw_path, quality_path, filtered_path, cutoff):
    """按原始行号对齐三份 CSV，同时累计四个范围的数据。

    raw_path、quality_path 和 filtered_path 分别指向原始交互、质量处理结果和低频过滤后的训练记录。cutoff 是训练时间上界 T1（不含）。
    返回各范围的累加器、未纳入训练范围的分类计数，以及三份输入的路径、指纹、字节数和记录数。
    """
    scopes = {name: metrics.ScopeAccumulator(name) for name in metrics.SCOPE_NAMES}
    excluded_from_train = Counter()
    user_cache = {}
    video_cache = {}
    paths = {"raw": raw_path, "quality": quality_path, "filtered": filtered_path}
    timer = time.monotonic()
    with ExitStack() as stack:
        readers, hashes = {}, {}
        for name, path in paths.items():
            readers[name], hashes[name] = metrics.open_hashed_csv(stack, path)
        if next(readers["raw"], None) != list(RAW_COLUMNS):
            raise ValueError("Unexpected raw interaction header")
        quality_header = next(readers["quality"], None)
        if (
            quality_header is None
            or tuple(quality_header[:len(Q1_COLUMNS)]) != Q1_COLUMNS
            or len(set(quality_header)) != len(quality_header)
        ):
            raise ValueError("Unexpected v2 quality header. The original Q1 columns must remain first.")
        if next(readers["filtered"], None) != quality_header:
            raise ValueError("Filtered and quality columns differ")

        source, locator, user, video, timestamp, group, target = (
            quality_header.index(name)
            for name in (
                "source_id", "data_row_1based", "user_id_normalized", "video_id_normalized",
                "timestamp_exact", "fixed_user_group", "target_partition",
            )
        )
        width = len(quality_header)
        quality = next(readers["quality"], None)
        filtered = next(readers["filtered"], None)
        assert_subscope_order(quality, 0, "quality", locator)
        assert_subscope_order(filtered, 0, "filtered", locator)
        quality_pos = int(quality[locator]) if quality is not None else None
        filtered_pos = int(filtered[locator]) if filtered is not None else None

        for position, raw in enumerate(readers["raw"], 1):
            if len(raw) != len(RAW_COLUMNS):
                raise ValueError(f"Unexpected raw row width at position {position}")
            if raw[0] not in user_cache:
                user_cache[raw[0]] = metrics.identity(raw[0])
            if raw[1] not in video_cache:
                video_cache[raw[1]] = metrics.identity(raw[1])
            user_info, video_info = user_cache[raw[0]], video_cache[raw[1]]
            scopes["raw_full"].add_identities(user_info, video_info)

            if position == filtered_pos and position != quality_pos:
                raise ValueError(f"Filtered row {position} is absent from the quality scope")
            if position == quality_pos:
                if len(quality) != width or quality[source] != "F1" or quality[:len(RAW_COLUMNS)] != raw:
                    raise ValueError(f"Quality row {position} does not match its original record")
                if quality[user] != (user_info[0] or "") or quality[video] != (video_info[0] or ""):
                    raise ValueError(f"Normalized identity changed at position {position}")
                scopes["quality_full"].add_identities(user_info, video_info)

                is_training_user = quality[group] == "train"
                is_training = is_training_user and metrics.exact_timestamp(quality[timestamp]) < cutoff
                if is_training != (quality[target] == "train"):
                    raise ValueError(f"Fixed training assignment does not match exact time at {position}")
                if is_training:
                    scopes["quality_train"].add_identities(user_info, video_info)
                elif is_training_user:
                    excluded_from_train["training_user_at_or_after_T1_records"] += 1
                else:
                    excluded_from_train["non_training_user_records"] += 1
                if position == filtered_pos:
                    if not is_training or filtered != quality:
                        raise ValueError(f"Filtered row {position} is not an unchanged training record")
                    scopes["filtered_train"].add_identities(user_info, video_info)
                    filtered = next(readers["filtered"], None)
                    assert_subscope_order(filtered, position, "filtered", locator)
                    filtered_pos = int(filtered[locator]) if filtered is not None else None
                quality = next(readers["quality"], None)
                assert_subscope_order(quality, position, "quality", locator)
                quality_pos = int(quality[locator]) if quality is not None else None

            if position % 2_000_000 == 0:
                print(json.dumps({
                    "stage": "stats", "raw_records": position,
                    "elapsed_seconds": round(time.monotonic() - timer, 1),
                }), flush=True)

        if quality is not None or filtered is not None:
            raise ValueError("A derived record points beyond the raw file")
        source_scopes = {"raw": "raw_full", "quality": "quality_full", "filtered": "filtered_train"}
        input_hashes = {
            name: {
                "path": str(path), "sha256": hashes[name].digest.hexdigest(),
                "size_bytes": hashes[name].byte_count,
                "records": scopes[source_scopes[name]].counts["records"],
            }
            for name, path in paths.items()
        }

    if any(input_hashes[name]["size_bytes"] != path.stat().st_size for name, path in paths.items()):
        raise ValueError("A statistics input was not consumed in full")
    if scopes["quality_full"].counts["records"] != (
        scopes["quality_train"].counts["records"] + sum(excluded_from_train.values())
    ):
        raise ValueError("Training selection counts do not reconcile")
    return scopes, dict(excluded_from_train), input_hashes


def run(config, folder):
    """核算六项统计和两组前后变化，将明细写入 folder，并返回含输出文件指纹的精简统计字典。

    config 提供原始输入、可选参考证据和训练截止时间 T1，folder 是已有质量与过滤结果所在的运行目录。精简统计省略逐个序列长度的分布。
    """
    folder = Path(folder).resolve()
    cutoff = Decimal(str(config["T1"]))
    sources, excluded_from_train, input_hashes = read_scopes(
        input_path(config, "raw"), folder / "quality.csv",
        folder / "filtered_train.csv", cutoff,
    )
    expected_sha = config["inputs"]["raw"].get("sha256")
    if expected_sha is not None and input_hashes["raw"]["sha256"] != expected_sha:
        raise ValueError("Raw interaction file fingerprint differs from configuration")
    category_ids, category_input = metrics.read_categories(input_path(config, "category"))
    expected_category_sha = config["inputs"]["category"].get("sha256")
    if expected_category_sha is not None and category_input["sha256"] != expected_category_sha:
        raise ValueError("Category source fingerprint differs from configuration")
    results = {name: accumulator.finalize() for name, accumulator in sources.items()}
    comparisons = metrics.compare_scopes(results)
    daily = read_daily_reference(config)
    output_paths = metrics.write_outputs(folder, sources, results, comparisons, category_ids)
    checks = {
        "quality_original_positions_and_raw_values_match": True,
        "filtered_is_unchanged_subset_of_exact_training_range": True,
        "same_scope_identity_and_distinct_pair_denominators": True,
        "training_scope_selection_separate_from_cleaning": True,
        "personal_event_gaps_and_zero_denominators_are_null": True,
    }
    summary = {
        "T1": str(cutoff),
        "results": results,
        "training_scope_selection": {
            "from_scope": "quality_full",
            "to_scope": "quality_train",
            "counts": excluded_from_train,
            "excluded_from_scope_records": sum(excluded_from_train.values()),
            "cleaning_deletion": False,
        },
        "source_files": input_hashes,
        "attribute_source": category_input,
        "daily_independent_reference": daily,
        "checks": checks,
    }
    detail_path = folder / "六项统计结果.json"
    common.write_json(detail_path, {**summary, "comparisons": comparisons, "outputs": output_paths})
    detail_fingerprint = common.fingerprint(detail_path)
    output_paths["results"] = {
        **detail_fingerprint, "path": str(detail_path), "mtime_ns": str(detail_fingerprint["mtime_ns"]),
    }

    # Keep exact-length and paired-comparison details in the dedicated files.
    compact_results = {
        name: {
            **result,
            "sequence_lengths": {
                key: value for key, value in result["sequence_lengths"].items()
                if key != "exact_length_distribution"
            },
        }
        for name, result in results.items()
    }
    return {**summary, "results": compact_results, "outputs": output_paths}
