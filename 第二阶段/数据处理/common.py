"""Shared I/O for the staged preprocessing entry point."""
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BEIJING = timezone(timedelta(hours=8))


def now():
    return datetime.now(BEIJING).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def fingerprint(path):
    path = Path(path)
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            f"核验期间文件变化: {path}")
    return {"path": path.resolve().as_posix(), "sha256": digest,
            "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def read_csv(stack, path):
    return csv.reader(stack.enter_context(Path(path).open(
        encoding="utf-8-sig", newline="", buffering=1024 * 1024)), strict=True)


def write_csv(stack, path, columns):
    writer = csv.writer(stack.enter_context(Path(path).open(
        "x", encoding="utf-8", newline="", buffering=1024 * 1024)), lineterminator="\n")
    writer.writerow(columns)
    return writer
