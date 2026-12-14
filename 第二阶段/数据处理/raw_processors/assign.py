# Computational helpers migrated from the local archive; historical CLI omitted.
"""第二阶段数据处理模块的固定分组与目标归属环节（第 2 天第 2 步）。为有效用户固定分组，按时间窗判定各原始位置的目标归属，输出全量交互和用户映射。"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path


BEIJING = timezone(timedelta(hours=8))
SOURCE_COLUMNS = [
    'user_id', 'video_id', 'play_duration', 'video_duration', 'time', 'date',
    'timestamp', 'watch_ratio', 'source_id', 'data_row_1based',
    'user_id_normalized', 'user_id_status', 'video_id_normalized',
    'video_id_status', 'timestamp_exact', 'timestamp_status',
    'timestamp_window', 'identity_time_valid',
]
ADDED_COLUMNS = [
    'user_hash_bucket', 'fixed_user_group', 'target_partition',
    'target_assignment_status',
]
USER_COLUMNS = ['user_id_normalized', 'user_hash_bucket', 'fixed_user_group']
GROUPS = ('train', 'validation', 'test')
WINDOWS = ('before_T1', 'T1_to_T2', 'from_T2')
STATUSES = ('assigned', 'outside_group_time_window', 'invalid_user_id', 'invalid_timestamp')
NULL_TOKENS = {'na', 'n/a', 'nan', 'null', 'none', '<na>'}
DEFAULT_T1, DEFAULT_T2 = Decimal('1597015523.53'), Decimal('1598650255.457')
ID_PATTERN = re.compile(r'[0-9]+')


def canonical_user(text):
    """将非负 ASCII 整数文本 text 转为去前导零的用户 ID 字符串（零保留为 '0'），格式无效时返回 None。"""
    if ID_PATTERN.fullmatch(text) is None:
        return None
    return text.lstrip('0') or '0'


def fixed_user_group(user_id):
    """根据十进制用户 ID 文本 user_id 的规范值计算 SHA-256 分桶，返回整数桶号（0 至 99）与对应的训练、验证或测试组名。"""
    if not isinstance(user_id, str):
        raise ValueError('User ID must be decimal text')
    canonical = canonical_user(user_id)
    if canonical is None:
        raise ValueError('User ID must be a nonnegative ASCII decimal integer')
    bucket = int(hashlib.sha256(('split_v1|42|' + canonical).encode('ascii')).hexdigest(), 16) % 100
    return bucket, 'train' if bucket < 80 else 'validation' if bucket < 90 else 'test'


def parse_timestamp(text):
    """将时间戳文本 text 解析为有限 Decimal 秒数，缺失、无法解析或非有限时返回 None。"""
    stripped = text.strip()
    if not stripped or stripped.lower() in NULL_TOKENS:
        return None
    try:
        value = Decimal(stripped)
    except (InvalidOperation, ValueError):
        return None
    return value if value.is_finite() else None


def assign_target(group, timestamp, *, t1=DEFAULT_T1, t2=DEFAULT_T2):
    """按固定用户组 group 和精确时间戳 timestamp 判定原位置的目标归属。

    t1 是验证时间窗的含端点下界，t2 是测试时间窗的含端点下界。返回目标分区名与归属状态，未分配目标时分区名为空串。
    """
    if group not in GROUPS:
        return '', 'invalid_user_id'
    if timestamp is None or not timestamp.is_finite():
        return '', 'invalid_timestamp'
    corresponding_group = 'train' if timestamp < t1 else 'validation' if timestamp < t2 else 'test'
    if group == corresponding_group:
        return group, 'assigned'
    return '', 'outside_group_time_window'


class HashingRaw(io.RawIOBase):
    """包装二进制输入流，在读取数据的同时累计已读字节数和 SHA-256 摘要。"""
    def __init__(self, raw):
        """以可读二进制流 raw 初始化读取器，将摘要和已读字节数置为初始状态，返回 None。"""
        self.raw, self.digest, self.byte_count = raw, hashlib.sha256(), 0

    def readable(self):
        """返回 True，表示该包装流支持读取。"""
        return True

    def readinto(self, target):
        """从底层流向可写缓冲区 target 读取数据，更新实际已读字节的摘要与计数，返回底层流报告的读取长度。"""
        size = self.raw.readinto(target)
        if size:
            self.digest.update(memoryview(target)[:size])
            self.byte_count += size
        return size


class HashingTextWriter:
    """将文本编码后写入二进制流，同时记录写入字节的 SHA-256 摘要和总数。"""
    def __init__(self, raw):
        """以可写二进制流 raw 初始化写入器，将摘要和写入字节数置为初始状态，返回 None。"""
        self.raw, self.digest, self.byte_count = raw, hashlib.sha256(), 0

    def write(self, text):
        """将字符串 text 编为 UTF-8 并完整写入底层流，更新字节摘要和计数，返回写入的字符数。"""
        data = text.encode('utf-8')
        if self.raw.write(data) != len(data):
            raise OSError('Incomplete output write')
        self.digest.update(data)
        self.byte_count += len(data)
        return len(text)


def signature(stat):
    """从文件状态 stat 提取设备号、inode、字节数及纳秒修改时间，按此顺序返回元组以核对文件是否变化。"""
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def require(condition, message):
    """检查条件 condition，成立时返回 None，失败时以 message 为错误说明抛出 ValueError。"""
    if not condition:
        raise ValueError(message)


def process_csv(source, output, users, *, t1=DEFAULT_T1, t2=DEFAULT_T2, progress_every=2_000_000):
    """读取身份与时间处理后的 CSV 路径 source，保留原行序，将带分组和目标归属的全量记录写到 output，唯一用户映射写到 users。

    t1、t2 为验证和测试时间窗的起点，progress_every 为打印进度的记录间隔（0 关闭）。返回输入输出指纹、分组与目标统计、时间窗交叉计数和核查结果。
    """
    source, output, users = (Path(path).resolve() for path in (source, output, users))
    require(len({source, output, users}) == 3, 'Source and outputs must be distinct')
    if output.exists() or users.exists():
        raise FileExistsError('Refusing to overwrite existing output or user map')
    require(isinstance(t1, Decimal) and isinstance(t2, Decimal)
            and t1.is_finite() and t2.is_finite() and t1 < t2,
            'Cutpoints must be finite exact Decimal values with T1 < T2')
    before, started = source.stat(), time.monotonic()
    for path in (output, users):
        path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter({key: 0 for key in (
        'raw_records', 'output_records', 'valid_user_id_records',
        'finite_timestamp_records', 'valid_user_timestamp_records',
        'assigned_target_records', 'non_target_records', 'valid_users',
        'user_map_records',
    )})
    counts.update({'target_assignment_status_' + status: 0 for status in STATUSES})
    counts.update({'target_' + group + '_records': 0 for group in GROUPS})
    matrix = {group: {window: 0 for window in WINDOWS} for group in GROUPS}
    target_records = {group: 0 for group in GROUPS}
    group_records = Counter({group: 0 for group in GROUPS})
    target_users = {group: set() for group in GROUPS}
    cached_groups = {}
    boundary_counts = Counter({'valid_user_time_at_' + cut: 0 for cut in ('T1', 'T2')})
    boundary_counts.update({'assigned_at_' + cut + '_' + group: 0
                            for cut in ('T1', 'T2') for group in GROUPS})

    with source.open('rb') as raw, output.open('xb', buffering=1024*1024) as main_raw, users.open('xb', buffering=1024*1024) as users_raw:
        hashed = HashingRaw(raw)
        main_hash, users_hash = HashingTextWriter(main_raw), HashingTextWriter(users_raw)
        writer = csv.writer(main_hash, lineterminator='\n')
        user_writer = csv.writer(users_hash, lineterminator='\n')
        writer.writerow(SOURCE_COLUMNS + ADDED_COLUMNS)
        user_writer.writerow(USER_COLUMNS)
        with io.TextIOWrapper(io.BufferedReader(hashed), encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream, strict=True)
            require(next(reader, None) == SOURCE_COLUMNS, 'Unexpected 18-column N1 header')
            for record, row in enumerate(reader, 1):
                require(len(row) == len(SOURCE_COLUMNS), f'Unexpected field count at record {record}')
                require(row[8] == 'F1' and row[9] == str(record), f'Unexpected source/record locator at record {record}')
                canonical, stamp = canonical_user(row[0]), parse_timestamp(row[6])
                bucket, group = '', ''
                counts['raw_records'] += 1
                counts['finite_timestamp_records'] += int(stamp is not None)
                if canonical is not None:
                    counts['valid_user_id_records'] += 1
                    if canonical not in cached_groups:
                        cached_groups[canonical] = fixed_user_group(canonical)
                    numeric_bucket, group = cached_groups[canonical]
                    bucket = str(numeric_bucket)
                    group_records[group] += 1
                    if stamp is not None:
                        counts['valid_user_timestamp_records'] += 1
                        window = 'before_T1' if stamp < t1 else 'T1_to_T2' if stamp < t2 else 'from_T2'
                        matrix[group][window] += 1
                        for cut_name, cut_value in (('T1', t1), ('T2', t2)):
                            if stamp == cut_value:
                                boundary_counts['valid_user_time_at_' + cut_name] += 1
                target, status = assign_target(group, stamp, t1=t1, t2=t2)
                counts['target_assignment_status_' + status] += 1
                if target:
                    target_records[target] += 1
                    target_users[target].add(canonical)
                    counts['assigned_target_records'] += 1
                    counts['target_' + target + '_records'] += 1
                    for cut_name, cut_value in (('T1', t1), ('T2', t2)):
                        if stamp == cut_value:
                            boundary_counts['assigned_at_' + cut_name + '_' + target] += 1
                else:
                    counts['non_target_records'] += 1
                writer.writerow(row + [bucket, group, target, status])
                counts['output_records'] += 1
                if progress_every and record % progress_every == 0:
                    print(json.dumps({'stage': 'write_user_group_targets', 'records': record,
                                      'elapsed_seconds': round(time.monotonic()-started, 1)}), flush=True)
        for canonical in sorted(cached_groups, key=lambda user: (len(user), user)):
            bucket, group = cached_groups[canonical]
            user_writer.writerow([canonical, str(bucket), group])
        source_hash, source_bytes = hashed.digest.hexdigest(), hashed.byte_count

    counts['valid_users'] = counts['user_map_records'] = len(cached_groups)
    group_users = {group: {user for user, (_, assigned) in cached_groups.items() if assigned == group}
                   for group in GROUPS}
    groups = {
        group: {'users': len(group_users[group]), 'records': group_records[group],
                'target_users': len(target_users[group]),
                'zero_target_users': len(group_users[group] - target_users[group]),
                'target_records': target_records[group],
                'zero_target_user_ids': sorted(group_users[group] - target_users[group],
                                               key=lambda user: (len(user), user))}
        for group in GROUPS
    }
    after = source.stat()
    checks = {
        'all_18_source_fields_and_order_preserved': counts['raw_records'] == counts['output_records'],
        'source_metadata_unchanged': signature(before) == signature(after),
        'source_stream_completely_consumed': source_bytes == before.st_size == after.st_size,
        'target_and_non_target_partition_reconciles': counts['assigned_target_records'] + counts['non_target_records'] == counts['raw_records'],
        'assignment_statuses_reconcile': sum(counts['target_assignment_status_' + status] for status in STATUSES) == counts['raw_records'],
        'assigned_target_counts_reconcile': sum(target_records.values()) == counts['assigned_target_records'] == counts['target_assignment_status_assigned'],
        'fixed_user_group_records_reconcile': sum(group_records.values()) == counts['valid_user_id_records'],
        'fixed_user_groups_mutually_exclusive': sum(len(group_users[group]) for group in GROUPS) == len(cached_groups)
            and all(group_users[first].isdisjoint(group_users[second])
                    for first, second in (('train', 'validation'), ('train', 'test'), ('validation', 'test'))),
        'matrix_reconciles': sum(sum(row.values()) for row in matrix.values()) == counts['valid_user_timestamp_records'],
        'target_users_and_zero_target_users_reconcile': all(groups[group]['target_users'] + groups[group]['zero_target_users'] == groups[group]['users'] for group in GROUPS),
        'cutpoint_targets_respect_half_open_boundaries': all(boundary_counts[key] == 0 for key in (
            'assigned_at_T1_train', 'assigned_at_T1_test', 'assigned_at_T2_train', 'assigned_at_T2_validation')),
    }
    require(all(checks.values()), 'Source changed or grouping/target counts do not reconcile')
    return {
        'source': {'path': str(source), 'sha256': source_hash, 'size_bytes': source_bytes,
                   'mtime_ns_before': str(before.st_mtime_ns), 'mtime_ns_after': str(after.st_mtime_ns)},
        'outputs': {
            'main': {'path': str(output), 'sha256': main_hash.digest.hexdigest(), 'size_bytes': main_hash.byte_count, 'records': counts['output_records']},
            'users': {'path': str(users), 'sha256': users_hash.digest.hexdigest(), 'size_bytes': users_hash.byte_count, 'records': len(cached_groups)},
        },
        'counts': dict(counts), 'groups': groups, 'target_records': target_records,
        'matrix': matrix, 'boundary_counts': dict(boundary_counts), 'checks': checks,
    }
