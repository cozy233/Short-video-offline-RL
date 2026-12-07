"""Train-only counting, one-pass filtering and long-tail grouping."""
from bisect import bisect_left
from collections import Counter
from contextlib import ExitStack
from decimal import Decimal
from itertools import accumulate

from common import read_csv, require, write_csv
from schema import FATE


def training_rows(reader, idx, cutoff):
    for row in reader:
        train = row[idx["fixed_user_group"]] == "train" and Decimal(row[idx["timestamp_exact"]]) < cutoff
        require(train == (row[idx["target_partition"]] == "train"),
                f"训练交集和原归属不一致: {row[idx['data_row_1based']]}")
        if train:
            yield row


def history_quantiles(stack, folder, total):
    data = read_csv(stack, folder / "training_h_distribution.csv")
    require(next(data) == ["h", "positions"], "训练 h 分布表字段异常")
    counts = [(int(h), int(n)) for h, n in data]
    require(sum(n for _, n in counts) == total, "训练 h 与频次分母不一致")
    positive = [(h, n) for h, n in counts if h >= 1]
    cumulative = list(accumulate(n for _, n in positive))
    quantiles = {}
    if cumulative:
        for pct in (1, 5, 10, 25, 50):
            rank = (cumulative[-1] * pct + 99) // 100
            i = bisect_left(cumulative, rank)
            quantiles[str(pct)] = {"h": positive[i][0], "positions": cumulative[i]}
    return {"positive_h_positions": sum(n for _, n in positive),
            "zero_h_positions": sum(n for h, n in counts if h == 0), "positive_h_quantiles": quantiles}


def run(config, folder):
    cutoff = Decimal(config["T1"])
    params = config["training"]
    require(params["filtering_mode"] == "once", "此处理版本使用一次联合频次筛选")
    users, videos = Counter(), Counter()
    names = ("source_id", "data_row_1based", "user_id_normalized", "video_id_normalized",
             "timestamp_exact", "fixed_user_group", "target_partition")
    with ExitStack() as stack:
        source = read_csv(stack, folder / "quality.csv")
        columns = next(source)
        idx = {name: columns.index(name) for name in names}
        u, v = idx["user_id_normalized"], idx["video_id_normalized"]
        for row in training_rows(source, idx, cutoff):
            users[row[u]] += 1
            videos[row[v]] += 1
        total = users.total()
        require(total == videos.total(), "训练用户和视频频次总和不一致")
        order = lambda pair: (len(pair[0]), pair[0])
        write_csv(stack, folder / "user_frequency.csv", (names[2], "frequency")).writerows(
            sorted(users.items(), key=order))
        write_csv(stack, folder / "video_frequency.csv", (names[3], "frequency")).writerows(
            sorted(videos.items(), key=order))
        tail = {video: freq for video, freq in videos.items() if freq <= params["long_tail_max_frequency"]}
        write_csv(stack, folder / "long_tail.csv", (names[3], "frequency")).writerows(
            sorted(tail.items(), key=order))
        quantiles = history_quantiles(stack, folder, total)
    print(f"frequency: {total:,} prefilter training rows counted", flush=True)
    retained_users, retained_videos = set(), set()
    excluded = Counter()
    retained_count = tail_retained = 0
    with ExitStack() as stack:
        source = read_csv(stack, folder / "quality.csv")
        require(next(source) == columns, "质量表字段变化")
        results = write_csv(stack, folder / "filtered_train.csv", columns)
        fates = write_csv(stack, folder / "training_fates.csv", FATE)
        for row in training_rows(source, idx, cutoff):
            user, video = row[u], row[v]
            user_ok = users[user] >= params["min_user_frequency"]
            video_ok = videos[video] >= params["min_video_frequency"]
            keep = user_ok and video_ok
            reason = ("user_and_video_low_frequency" if not user_ok and not video_ok
                      else "user_low_frequency" if not user_ok else "video_low_frequency" if not video_ok else "")
            fates.writerow((row[idx["source_id"]], row[idx["data_row_1based"]], user, video,
                            users[user], videos[video], int(keep), reason))
            if keep:
                results.writerow(row)
                retained_users.add(user)
                retained_videos.add(video)
                tail_retained += video in tail
                retained_count += 1
            else:
                excluded[reason] += 1
    require(retained_count + excluded.total() == total, "低频筛选数量和去向不一致")
    return {"train_records": total, "train_users": len(users), "train_videos": len(videos),
            "user_frequency_sum": users.total(), "video_frequency_sum": videos.total(),
            "filtered_records": retained_count, "filtered_users": len(retained_users),
            "filtered_videos": len(retained_videos), "exclusions": dict(excluded),
            "long_tail_videos": len(tail), "long_tail_train_records": sum(tail.values()),
            "long_tail_retained_videos": len(retained_videos & tail.keys()),
            "long_tail_retained_records": tail_retained,
            "training_h_distribution": quantiles}
