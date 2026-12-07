# Computational helpers migrated from the local archive; historical CLI omitted.
"""第2天第1步：保留原字段，另列规范身份、时间检查与固定切点比较。"""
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

RAW_COLUMNS = ['user_id', 'video_id', 'play_duration', 'video_duration', 'time', 'date', 'timestamp', 'watch_ratio']
ADDED_COLUMNS = ['source_id', 'data_row_1based', 'user_id_normalized', 'user_id_status', 'video_id_normalized', 'video_id_status', 'timestamp_exact', 'timestamp_status', 'timestamp_window', 'identity_time_valid']
NULL_TOKENS = {'na', 'n/a', 'nan', 'null', 'none', '<na>'}
DEFAULT_T1, DEFAULT_T2 = Decimal('1597015523.53'), Decimal('1598650255.457')
BEIJING = timezone(timedelta(hours=8))


def normalize_id(text):
    stripped = text.strip()
    if not stripped or stripped.lower() in NULL_TOKENS:
        return None, 'missing'
    if re.fullmatch(r'[0-9]+', text) is None:
        return None, 'invalid_format'
    return text.lstrip('0') or '0', 'valid'


def parse_timestamp(text):
    stripped = text.strip()
    if not stripped or stripped.lower() in NULL_TOKENS:
        return None, 'missing'
    try:
        value = Decimal(stripped)
    except (InvalidOperation, ValueError):
        return None, 'unparseable'
    return (value, 'valid') if value.is_finite() else (None, 'nonfinite')


def classify_time(value, t1, t2):
    if value is None:
        return ''
    return 'before_T1' if value < t1 else 'T1_to_T2' if value < t2 else 'from_T2'


class HashingRaw(io.RawIOBase):
    def __init__(self, raw):
        self.raw, self.digest, self.byte_count = raw, hashlib.sha256(), 0

    def readable(self):
        return True

    def readinto(self, target):
        n = self.raw.readinto(target)
        if n:
            self.digest.update(memoryview(target)[:n])
            self.byte_count += n
        return n


class HashingTextWriter:
    def __init__(self, raw):
        self.raw, self.digest, self.byte_count = raw, hashlib.sha256(), 0

    def write(self, text):
        data = text.encode('utf-8')
        if self.raw.write(data) != len(data):
            raise OSError('Incomplete write')
        self.digest.update(data)
        self.byte_count += len(data)
        return len(text)


def process_csv(source, output, exceptions, *, t1=DEFAULT_T1, t2=DEFAULT_T2, source_id='F1', progress_every=2_000_000):
    source, output, exceptions = (Path(p).resolve() for p in (source, output, exceptions))
    if len({source, output, exceptions}) != 3:
        raise ValueError('Source and outputs must be distinct')
    if output.exists() or exceptions.exists():
        raise FileExistsError('Refusing to overwrite outputs')
    if not (t1.is_finite() and t2.is_finite() and t1 < t2):
        raise ValueError('Cutpoints must be finite and T1 < T2')
    for p in (output, exceptions):
        p.parent.mkdir(parents=True, exist_ok=True)
    before, started = source.stat(), time.monotonic()
    counts, examples, samples = Counter(), [], []
    reasons = {'user_id': ['valid', 'missing', 'invalid_format'], 'video_id': ['valid', 'missing', 'invalid_format'], 'timestamp': ['valid', 'missing', 'unparseable', 'nonfinite']}
    keys = ['raw_records', 'output_records', 'exception_records', 'both_ids_valid', 'both_ids_timestamp_valid', 'user_id_leading_zero_normalizations', 'video_id_leading_zero_normalizations', 'user_id_zero_records', 'video_id_zero_records', 'timestamp_equals_T1', 'timestamp_equals_T2', 'timestamp_max_fractional_digits', 'timestamp_window_before_T1', 'timestamp_window_T1_to_T2', 'timestamp_window_from_T2']
    counts.update({k: 0 for k in keys})
    for name, values in reasons.items():
        counts.update({name + '_' + r: 0 for r in values})
    low, high = None, None
    with source.open('rb') as raw, output.open('xb', buffering=1024*1024) as out_raw, exceptions.open('xb', buffering=1024*1024) as exc_raw:
        hashed = HashingRaw(raw)
        out_hash, exc_hash = HashingTextWriter(out_raw), HashingTextWriter(exc_raw)
        writer, exc_writer = (csv.writer(w, lineterminator='\n') for w in (out_hash, exc_hash))
        with io.TextIOWrapper(io.BufferedReader(hashed), encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader, None) != RAW_COLUMNS:
                raise ValueError('Unexpected source header')
            writer.writerow(RAW_COLUMNS + ADDED_COLUMNS)
            exc_writer.writerow(RAW_COLUMNS + ADDED_COLUMNS)
            for record, row in enumerate(reader, 1):
                if len(row) != len(RAW_COLUMNS):
                    raise ValueError(f'Unexpected field count at data record {record}')
                user, ur = normalize_id(row[0])
                video, vr = normalize_id(row[1])
                ts, tr = parse_timestamp(row[6])
                window = classify_time(ts, t1, t2)
                ids_ok, valid = ur == vr == 'valid', ur == vr == tr == 'valid'
                counts['raw_records'] += 1
                for name, reason in [('user_id', ur), ('video_id', vr), ('timestamp', tr)]:
                    counts[name + '_' + reason] += 1
                for name, canonical, original in [('user_id', user, row[0]), ('video_id', video, row[1])]:
                    if canonical is not None:
                        counts[name + '_leading_zero_normalizations'] += int(canonical != original)
                        counts[name + '_zero_records'] += int(canonical == '0')
                counts['both_ids_valid'] += int(ids_ok)
                counts['both_ids_timestamp_valid'] += int(valid)
                if ts is not None:
                    low, high = (ts if low is None or ts < low else low), (ts if high is None or ts > high else high)
                    counts['timestamp_window_' + window] += 1
                    counts['timestamp_equals_T1'] += int(ts == t1)
                    counts['timestamp_equals_T2'] += int(ts == t2)
                    counts['timestamp_max_fractional_digits'] = max(counts['timestamp_max_fractional_digits'], max(0, -ts.as_tuple().exponent))
                added = [source_id, str(record), user if user is not None else '', ur, video if video is not None else '', vr, str(ts) if ts is not None else '', tr, window, '1' if valid else '0']
                result_row = row + added
                writer.writerow(result_row)
                counts['output_records'] += 1
                if not valid:
                    exc_writer.writerow(result_row)
                    counts['exception_records'] += 1
                    if len(examples) < 10:
                        examples.append(dict(zip(RAW_COLUMNS + ADDED_COLUMNS, result_row)))
                if len(samples) < 2 or (ts in (t1, t2) and len(samples) < 5):
                    samples.append(dict(zip(RAW_COLUMNS + ADDED_COLUMNS, result_row)))
                if progress_every and record % progress_every == 0:
                    print(json.dumps({'stage': 'write_identity_time', 'records': record, 'elapsed_seconds': round(time.monotonic()-started, 1)}), flush=True)
        source_hash, source_bytes = hashed.digest.hexdigest(), hashed.byte_count
    after = source.stat()
    unchanged = before.st_size == after.st_size == source_bytes and before.st_mtime_ns == after.st_mtime_ns
    checks = {'all_records_preserved': counts['raw_records'] == counts['output_records'], 'exception_partition_reconciles': counts['exception_records'] + counts['both_ids_timestamp_valid'] == counts['raw_records'], 'timestamp_windows_reconcile': sum(counts['timestamp_window_'+k] for k in ['before_T1', 'T1_to_T2', 'from_T2']) == counts['timestamp_valid'], 'source_metadata_unchanged': unchanged}
    for name, values in reasons.items():
        checks[name + '_reasons_reconcile'] = sum(counts[name+'_'+r] for r in values) == counts['raw_records']
    if not all(checks.values()):
        raise RuntimeError('Source changed or counts do not reconcile')
    return {'source': {'path': str(source), 'sha256': source_hash, 'size_bytes': source_bytes, 'mtime_ns_before': str(before.st_mtime_ns), 'mtime_ns_after': str(after.st_mtime_ns)},
            'outputs': {'main': {'path': str(output), 'sha256': out_hash.digest.hexdigest(), 'size_bytes': out_hash.byte_count, 'records': counts['output_records']}, 'exceptions': {'path': str(exceptions), 'sha256': exc_hash.digest.hexdigest(), 'size_bytes': exc_hash.byte_count, 'records': counts['exception_records']}},
            'counts': dict(counts), 'checks': checks, 'timestamp_bounds_exact': [str(low) if low is not None else None, str(high) if high is not None else None], 'exception_examples': examples, 'sample_records': samples}


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()
