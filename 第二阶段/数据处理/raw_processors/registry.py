# Computational helpers migrated from the local archive; historical CLI omitted.
"""第二阶段数据处理模块的原目标登记环节（第 2 天第 3 步）。在低频筛选前登记固定用户组、原目标位置和无目标用户，并创建后续不可用原因登记表。"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path

BEIJING = timezone(timedelta(hours=8))
GROUPS = ('train', 'validation', 'test')
SOURCE_COLUMNS = [
    'user_id', 'video_id', 'play_duration', 'video_duration', 'time', 'date',
    'timestamp', 'watch_ratio', 'source_id', 'data_row_1based',
    'user_id_normalized', 'user_id_status', 'video_id_normalized',
    'video_id_status', 'timestamp_exact', 'timestamp_status',
    'timestamp_window', 'identity_time_valid', 'user_hash_bucket',
    'fixed_user_group', 'target_partition', 'target_assignment_status',
]
USER_COLUMNS = ['user_id_normalized', 'user_hash_bucket', 'fixed_user_group']
TARGET_COLUMNS = [
    'source_id', 'data_row_1based', 'user_id', 'user_id_normalized', 'video_id',
    'video_id_normalized', 'timestamp', 'timestamp_exact', 'user_hash_bucket',
    'fixed_user_group', 'target_partition',
]
ZERO_COLUMNS = USER_COLUMNS + ['no_target_reason']
REASON_COLUMNS = ['source_id', 'data_row_1based', 'target_partition', 'check_stage', 'reason', 'recorded_at']
TARGET_INDICES = tuple(SOURCE_COLUMNS.index(name) for name in TARGET_COLUMNS)
OUTPUT_NAMES = {
    'fixed_users': '固定用户组登记.csv', 'targets': '原目标位置登记.csv',
    'zero_target_users': '无目标用户登记.csv', 'reasons': '目标后续不可用原因登记.csv',
}
OUTPUT_COLUMNS = {'fixed_users': USER_COLUMNS, 'targets': TARGET_COLUMNS,
                  'zero_target_users': ZERO_COLUMNS, 'reasons': REASON_COLUMNS}
NO_TARGET_REASON = 'no_target_in_assigned_time_window'
ID_PATTERN = re.compile(r'[0-9]+')


def require(condition, message):
    """检查条件 condition，成立时返回 None，失败时以 message 为错误说明抛出 ValueError。"""
    if not condition:
        raise ValueError(message)


def canonical_user(raw):
    """规范化用户 ID 原始文本 raw，返回去前导零的非负数字串（零保留为 '0'），格式不符时返回 None。"""
    return (raw.lstrip('0') or '0') if ID_PATTERN.fullmatch(raw) is not None else None


def expected_group(user):
    """根据规范用户 ID 字符串 user 重算 SHA-256 分桶，返回十进制桶号字符串和对应的固定用户组名。"""
    bucket = int(hashlib.sha256(('split_v1|42|' + user).encode('ascii')).hexdigest(), 16) % 100
    return str(bucket), 'train' if bucket < 80 else 'validation' if bucket < 90 else 'test'


def numeric_order(user):
    """为规范用户 ID 字符串 user 返回按数值升序排序所用的键，即（字符串长度，字符串本身）。"""
    return len(user), user


def signature(stat):
    """从文件状态 stat 提取设备号、inode、字节数及纳秒修改时间，按此顺序返回元组以核对文件是否变化。"""
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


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
            raise OSError('Incomplete CSV output write')
        self.digest.update(data)
        self.byte_count += len(data)
        return len(text)


def read_fixed_users(path):
    """从 path 指定的固定用户映射 CSV 核对 ID 唯一性、规范形式和分组，返回用户到（桶号，组名）的映射以及源文件指纹。"""
    before, mapping = path.stat(), {}
    with path.open('rb') as raw:
        hashed = HashingRaw(raw)
        with io.TextIOWrapper(io.BufferedReader(hashed), encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream, strict=True)
            require(next(reader, None) == USER_COLUMNS, 'Unexpected fixed-user source header')
            for record, row in enumerate(reader, 1):
                require(len(row) == len(USER_COLUMNS), f'Unexpected fixed-user field count at record {record}')
                user, bucket, group = row
                require(canonical_user(user) == user, f'Noncanonical fixed-user ID at record {record}')
                require(user not in mapping, f'Duplicate fixed-user ID at record {record}')
                require((bucket, group) == expected_group(user), f'Incorrect fixed-user bucket/group at record {record}')
                mapping[user] = (bucket, group)
        digest, byte_count = hashed.digest.hexdigest(), hashed.byte_count
    after = path.stat()
    require(signature(before) == signature(after) and byte_count == before.st_size == after.st_size,
            'Fixed-user source changed or was not completely consumed')
    return mapping, {'path': str(path), 'sha256': digest, 'size_bytes': byte_count,
                     'mtime_ns_before': str(before.st_mtime_ns), 'mtime_ns_after': str(after.st_mtime_ns)}


def process_csv(source, fixed_users_source, output_dir, *, progress_every=2_000_000):
    """读取分组后的交互表 source 与固定用户映射表 fixed_users_source，在新目录 output_dir 写入固定成员、原目标、无目标用户登记和仅含表头的原因登记。

    progress_every 是打印进度的记录间隔（0 关闭）。返回输入输出指纹、登记数量、各分组统计与一致性核查结果。
    """
    source, fixed_users_source, output_dir = (Path(path).resolve() for path in (source, fixed_users_source, output_dir))
    require(source != fixed_users_source and output_dir not in (source, fixed_users_source),
            'Input files and output directory must differ')
    if output_dir.exists():
        raise FileExistsError('Refusing to overwrite an existing registration directory')
    mapping, fixed_evidence = read_fixed_users(fixed_users_source)
    before, started = source.stat(), time.monotonic()
    counts = Counter({'raw_records': 0, 'target_records': 0, 'fixed_users': len(mapping),
                      'zero_target_users': 0, 'non_target_records': 0, 'reasons': 0})
    group_members = {group: {user for user, (_, assigned) in mapping.items() if assigned == group}
                     for group in GROUPS}
    target_users = {group: set() for group in GROUPS}
    target_counts = Counter({group: 0 for group in GROUPS})
    seen_users = set()
    output_dir.mkdir(parents=True, exist_ok=False)
    paths = {key: output_dir / name for key, name in OUTPUT_NAMES.items()}
    hashes, writers = {}, {}
    with ExitStack() as stack:
        for key, path in paths.items():
            raw = stack.enter_context(path.open('xb', buffering=1024*1024))
            hashes[key] = HashingTextWriter(raw)
            writers[key] = csv.writer(hashes[key], lineterminator='\n')
            writers[key].writerow(OUTPUT_COLUMNS[key])
        raw = stack.enter_context(source.open('rb'))
        source_hash = HashingRaw(raw)
        stream = stack.enter_context(io.TextIOWrapper(io.BufferedReader(source_hash), encoding='utf-8-sig', newline=''))
        reader = csv.reader(stream, strict=True)
        require(next(reader, None) == SOURCE_COLUMNS, 'Unexpected 22-column N2 source header')
        for record, row in enumerate(reader, 1):
            require(len(row) == len(SOURCE_COLUMNS), f'Unexpected N2 field count at record {record}')
            require(row[8] == 'F1' and row[9] == str(record), f'Unexpected F1/record locator at record {record}')
            counts['raw_records'] += 1
            user = canonical_user(row[0])
            if user is not None:
                require(row[10] == user and row[11] == 'valid', f'User normalization differs at record {record}')
                require(user in mapping, f'Source user absent from fixed-user map at record {record}')
                require((row[18], row[19]) == mapping[user], f'Source group differs from fixed-user map at record {record}')
                seen_users.add(user)
            else:
                require(row[10] == row[18] == row[19] == '', f'Invalid user has fixed membership at record {record}')
            target = row[20]
            require(target in ('', *GROUPS), f'Unknown target partition at record {record}')
            if target:
                require(user is not None and target == row[19] and row[21] == 'assigned',
                        f'Target does not match fixed user group at record {record}')
                writers['targets'].writerow([row[index] for index in TARGET_INDICES])
                counts['target_records'] += 1
                target_counts[target] += 1
                target_users[target].add(user)
            else:
                counts['non_target_records'] += 1
                require(row[21] != 'assigned', f'Assigned status lacks a target at record {record}')
            if progress_every and record % progress_every == 0:
                print(json.dumps({'stage': 'register_original_members_targets', 'records': record,
                                  'target_records': counts['target_records'],
                                  'elapsed_seconds': round(time.monotonic()-started, 1)}), flush=True)
        require(seen_users == set(mapping), 'Fixed-user map does not match every valid user in complete N2 source')
        zero_target = set(mapping) - set().union(*target_users.values())
        for user in sorted(mapping, key=numeric_order):
            bucket, group = mapping[user]
            writers['fixed_users'].writerow([user, bucket, group])
            if user in zero_target:
                writers['zero_target_users'].writerow([user, bucket, group, NO_TARGET_REASON])
        counts['zero_target_users'] = len(zero_target)
        source_digest, source_bytes = source_hash.digest.hexdigest(), source_hash.byte_count
    after = source.stat()
    groups = {group: {'fixed_users': len(group_members[group]), 'target_users': len(target_users[group]),
                      'zero_target_users': len(group_members[group] - target_users[group]),
                      'target_records': target_counts[group]} for group in GROUPS}
    checks = {
        'complete_source_stream_and_metadata_unchanged': signature(before) == signature(after)
            and source_bytes == before.st_size == after.st_size,
        'fixed_user_map_canonical_unique_and_correct': True,
        'fixed_user_map_exactly_matches_all_valid_source_users': seen_users == set(mapping),
        'fixed_user_groups_mutually_exclusive': sum(len(users) for users in group_members.values()) == len(mapping),
        'all_original_target_positions_registered_once_in_source_order': True,
        'target_raw_fields_locators_and_precision_preserved': True,
        'target_partition_equals_fixed_group': True,
        'target_and_non_target_records_reconcile': counts['target_records'] + counts['non_target_records'] == counts['raw_records'],
        'target_group_counts_reconcile': sum(target_counts.values()) == counts['target_records'],
        'fixed_group_counts_reconcile': sum(group['fixed_users'] for group in groups.values()) == counts['fixed_users'],
        'zero_target_group_counts_reconcile': sum(group['zero_target_users'] for group in groups.values()) == counts['zero_target_users'],
        'target_and_zero_target_users_reconcile': all(group['target_users'] + group['zero_target_users'] == group['fixed_users'] for group in groups.values()),
        'reason_ledger_created_as_header_only_without_eligibility_decisions': counts['reasons'] == 0,
    }
    require(all(checks.values()), 'Source changed or registration checks do not reconcile')
    record_counts = {'fixed_users': counts['fixed_users'], 'targets': counts['target_records'],
                     'zero_target_users': counts['zero_target_users'], 'reasons': 0}
    outputs = {key: {'path': str(path), 'sha256': hashes[key].digest.hexdigest(),
                     'size_bytes': hashes[key].byte_count, 'records': record_counts[key]}
               for key, path in paths.items()}
    return {
        'source': {'path': str(source), 'sha256': source_digest, 'size_bytes': source_bytes,
                   'mtime_ns_before': str(before.st_mtime_ns), 'mtime_ns_after': str(after.st_mtime_ns)},
        'fixed_users_source': fixed_evidence, 'outputs': outputs,
        'counts': dict(counts), 'groups': groups, 'checks': checks,
    }
