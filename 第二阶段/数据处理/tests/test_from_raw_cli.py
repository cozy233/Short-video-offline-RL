"""Run the delivered CLI on four small synthetic CSVs using the supplied F2/F4 headers."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys


CODE = Path(__file__).resolve().parents[1]
BEIJING = timezone(timedelta(hours=8))


def table(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def header(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return next(csv.reader(stream))


def create_fixture(schemas, data):
    data.mkdir()
    users = {}
    for user in range(1000):
        bucket = int(hashlib.sha256(f"split_v1|42|{user}".encode()).hexdigest(), 16) % 100
        users.setdefault("train" if bucket < 80 else "validation" if bucket < 90 else "test", user)
        if len(users) == 3:
            break
    interactions = []
    for group, start in (("train", 1596900000), ("validation", 1597100000), ("test", 1598700000)):
        for offset, video in ((0, 0), (5000, 1), (5005, 0), (12000, 1), (12004, 2)):
            stamp = start + offset
            day = datetime.fromtimestamp(stamp, BEIJING)
            row = dict(user_id=users[group], video_id=video, play_duration=2000,
                       video_duration=1000, time=day.strftime("%Y-%m-%d %H:%M:%S"),
                       date=day.strftime("%Y%m%d"), timestamp=stamp, watch_ratio="2")
            interactions.append(row)
            if group == "train" and offset == 0:
                interactions.append(row.copy())
    table(data / "big_matrix.csv", header(schemas / "big_matrix.csv"), interactions)
    table(data / "item_categories.csv", ["video_id", "feat"],
          [dict(video_id=i, feat=f"[{i}]") for i in range(3)])
    fields = header(schemas / "item_daily_features.csv")
    attributes = []
    for video in range(3):
        row = dict.fromkeys(fields, "0")
        row.update(video_id=video, date="20200810", upload_dt="2020-06-01", video_duration="1000",
                   video_tag_id="1", video_tag_name="sample")
        attributes.append(row)
    table(data / "item_daily_features.csv", fields, attributes)
    fields = header(schemas / "user_features.csv")
    table(data / "user_features.csv", fields, [dict(dict.fromkeys(fields, "0"), user_id=u)
                                               for u in users.values()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-headers", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=False)
    data = args.work_dir / "raw"
    out = args.work_dir / "output"
    create_fixture(args.source_headers, data)
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(CODE / "run.py"),
                    "--raw-dir", str(data), "--output-dir", str(out)], check=True)
    assert json.loads((out / "completed.json").read_text(encoding="utf-8"))["status"] == "PASS"
    with (out / "core/metrics_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        assert [int(r["records_R0"]) for r in csv.DictReader(f)] == [16, 15, 5, 4]
    with gzip.open(out / "features/target_features.csv.gz", "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 16 and rows[0]["h"] == rows[1]["h"] == "0"
    assert json.loads(rows[2]["sequence_video_ids_json"])[-1] == "0" and rows[2]["h"] == "1"
    with (out / "library/action_to_video.csv").open(encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.DictReader(f))) == 2
    summary = json.loads((out / "day5/summary.json").read_text(encoding="utf-8"))
    assert [summary["by_partition"][p]["position_denominator"] for p in ("train","validation","test")] == [6,5,5]
    assert summary["by_partition"]["train"]["sessions"]["eligible_steps"] == 2
    print("PASS: raw CLI, merge, split, history, filtered actions and complete session")


if __name__ == "__main__":
    main()
