"""第二阶段数据处理的分区核验环节，核对固定用户分组、无目标用户登记和时间切点，沿用原目标分母。"""
from collections import Counter
from contextlib import ExitStack
import hashlib

from common import ROOT, load_json, read_csv, require
from schema import PARTITIONS


def run(config, folder):
    """核对 config 中的登记文件、审计记录和时间切点，返回各分区的固定用户数、原目标记录数及无目标用户数。

    folder 是阶段接口统一传入的运行目录，本阶段直接读取配置列出的输入文件。
    """
    paths = {key: ROOT / config["inputs"][key]["path"]
             for key in ("fixed_users", "no_target_users", "registry_audit")}
    groups = {}
    no_target = Counter()
    with ExitStack() as stack:
        users = read_csv(stack, paths["fixed_users"])
        require(next(users) == ["user_id_normalized", "user_hash_bucket", "fixed_user_group"],
                "固定用户登记字段异常")
        for user, bucket, group in users:
            expected = int(hashlib.sha256(f"split_v1|42|{user}".encode()).hexdigest(), 16) % 100
            require(group == PARTITIONS[(expected >= 80) + (expected >= 90)]
                    and int(bucket) == expected and user not in groups,
                    f"固定用户分组异常: {user}")
            groups[user] = group
        missing = read_csv(stack, paths["no_target_users"])
        columns = next(missing)
        u, g = (columns.index(k) for k in ("user_id_normalized", "fixed_user_group"))
        seen = set()
        for row in missing:
            user, group = row[u], row[g]
            require(groups.get(user) == group and user not in seen, f"无目标登记异常: {user}")
            seen.add(user)
            no_target[group] += 1
    audit = load_json(paths["registry_audit"])
    denominators = {group: audit["groups"][group]["target_records"] for group in PARTITIONS}
    counts = Counter(groups.values())
    require(all(counts[g] == audit["groups"][g]["fixed_users"]
                and no_target[g] == audit["groups"][g]["zero_target_users"] for g in PARTITIONS),
            "固定登记数量与原基准不符")
    require(all(config[k] == audit["cutpoints"][k] for k in ("T1", "T2")), "切点与原基准不符")
    return {"fixed_users": dict(counts), "original_targets": denominators,
            "no_target_users": {g: no_target[g] for g in PARTITIONS}}
