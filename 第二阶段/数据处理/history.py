"""Count retained history strictly before the target time."""
from collections import Counter
from contextlib import ExitStack
from decimal import Decimal
from itertools import groupby

from common import ROOT, read_csv, require, write_csv
from schema import HISTORY_MEMBERS, PARTITIONS, TARGET_HISTORY, TRACE


def counts_before(block):
    ordered = sorted(((Decimal(row[4]), row) for row in block), key=lambda item: item[0])
    counts = {}
    members = []
    previous = 0
    for _, batch in groupby(ordered, key=lambda item: item[0]):
        added = 0
        for _, row in batch:
            counts[row[1]] = previous
            if row[11] == "1":
                members.append((row[2], row[4], row[1], previous))
                added += 1
        previous += added
    return counts, members


def run(config, folder):
    partitions, retained_targets, zero, train_h = (Counter() for _ in range(4))
    total = retained_total = 0
    with ExitStack() as stack:
        trace = read_csv(stack, folder / "trace.csv")
        require(tuple(next(trace)) == TRACE, "追溯表字段异常")
        originals = read_csv(stack, ROOT / config["inputs"]["targets"]["path"])
        original_columns = next(originals)
        original_idx = [original_columns.index(name) for name in TRACE[:7]]
        targets = write_csv(stack, folder / "target_h.csv", TARGET_HISTORY)
        members = write_csv(stack, folder / "history_members.csv", HISTORY_MEMBERS)
        seen = set()
        for user, rows in groupby(trace, key=lambda row: row[2]):
            require(user and user not in seen, f"追溯表用户缺失或不连续: {user}")
            seen.add(user)
            block = list(rows)
            h, available = counts_before(block)
            members.writerows(available)
            retained_total += len(available)
            for row in block:
                total += 1
                require(row[1] == str(total), f"原位置不连续: {row[1]}")
                part = row[6]
                if part:
                    frozen = next(originals, None)
                    require(frozen is not None and row[:7] == [frozen[j] for j in original_idx],
                            f"原目标登记不匹配: {row[1]}")
                    count = h[row[1]]
                    targets.writerow([*row, count, "project_assumption", ""])
                    partitions[part] += 1
                    if count == 0:
                        zero[part] += 1
                    if row[11] == "1":
                        retained_targets[part] += 1
                        if part == "train":
                            train_h[count] += 1
            if total % 1000000 < len(block):
                print(f"history: {total:,} original rows", flush=True)
        require(next(originals, None) is None, "存在未覆盖的原目标位置")
        write_csv(stack, folder / "training_h_distribution.csv", ("h", "positions")).writerows(
            sorted(train_h.items()))
    return {"original_rows": total, "history_members": retained_total,
            "original_targets": {p: partitions[p] for p in PARTITIONS},
            "retained_targets": {p: retained_targets[p] for p in PARTITIONS},
            "original_targets_h_zero": {p: zero[p] for p in PARTITIONS},
            "h_status": "project_assumption", "train_h_scope_records": sum(train_h.values())}
