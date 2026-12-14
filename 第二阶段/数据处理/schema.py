"""第二阶段数据处理的公共表结构，定义原始交互、质量表、追溯表、历史表和训练筛选去向表的列顺序及分区名。"""
RAW_COLUMNS = (
    "user_id", "video_id", "play_duration", "video_duration",
    "time", "date", "timestamp", "watch_ratio",
)
# The audited quality input retains the original fields and diagnostic columns.
Q1_COLUMNS = RAW_COLUMNS + (
    "source_id", "data_row_1based", "user_id_normalized", "user_id_status",
    "video_id_normalized", "video_id_status", "timestamp_exact", "timestamp_status",
    "timestamp_window", "identity_time_valid", "user_hash_bucket", "fixed_user_group",
    "target_partition", "target_assignment_status",
    "play_duration_quality_status", "play_duration_usable", "video_duration_quality_status",
    "video_duration_usable", "watch_ratio_quality_status", "watch_ratio_usable",
    "time_quality_status", "date_quality_status", "time_timestamp_relation", "date_time_relation",
    "duration_recomputed_ratio", "watch_ratio_recomputed_abs_difference",
    "watch_ratio_recomputed_relation", "full_duplicate_candidate_count",
    "full_duplicate_candidate_first_data_row", "user_video_time_candidate_count",
    "user_video_time_candidate_first_data_row", "user_time_candidate_count",
    "user_time_candidate_first_data_row", "cross_date_other_fields_count",
    "cross_date_other_fields_date_variants", "cross_date_other_fields_first_data_row",
    "daily_length_status", "daily_content_length_ms", "main_daily_length_relation",
    "quality_review_reasons", "quality_impact_codes", "feedback_visibility_status",
    "session_linkage_status", "quality_record_disposition",
)
TRACE = (
    "source_id", "data_row_1based", "user_id_normalized", "video_id_normalized",
    "timestamp_exact", "fixed_user_group", "target_partition", "date",
    "representative_position", "merge_reason", "exclusion_reasons", "retained",
)
TARGET_HISTORY = TRACE + ("h", "h_status", "h_reason")
HISTORY_MEMBERS = ("user_id_normalized", "timestamp_exact", "data_row_1based", "h")
PARTITIONS = ("train", "validation", "test")
FATE = ("source_id", "data_row_1based", "user_id_normalized", "video_id_normalized",
        "f_user", "f_video", "retained", "reason")
