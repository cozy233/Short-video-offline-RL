"""第二阶段数据处理的公共工具，供各环节读写 CSV 和 JSON、核验文件并记录北京时间。"""
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BEIJING = timezone(timedelta(hours=8))


def now():
    """返回当前北京时间的 ISO 8601 字符串，包含时区偏移。"""
    return datetime.now(BEIJING).isoformat()


def require(condition, message):
    """检查条件 condition；满足时返回 None，失败时以 message 为错误信息抛出 ValueError。"""
    if not condition:
        raise ValueError(message)


def load_json(path):
    """读取 path 指定的 UTF-8 JSON 文件，返回解析后的 Python 值。"""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    """在 path 新建 UTF-8 JSON 文件并写入可序列化的 value，成功时返回 None。"""
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def fingerprint(path):
    """核对 path 指定的文件在计算摘要前后的大小和修改时间，返回绝对路径、SHA-256、字节数和纳秒修改时间。"""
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
    """由上下文栈 stack 管理 path 指定的输入文件，返回逐行读取字符串列表的 CSV 读取器。"""
    return csv.reader(stack.enter_context(Path(path).open(
        encoding="utf-8-sig", newline="", buffering=1024 * 1024)), strict=True)


def write_csv(stack, path, columns):
    """在 path 新建 CSV，按 columns 的顺序写入表头，返回写入器；上下文栈 stack 负责关闭文件。"""
    writer = csv.writer(stack.enter_context(Path(path).open(
        "x", encoding="utf-8", newline="", buffering=1024 * 1024)), lineterminator="\n")
    writer.writerow(columns)
    return writer
