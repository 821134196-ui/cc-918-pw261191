"""两种分片策略，作用于同一份记录集合。

range：按记录顺序连续切片，局部性好，依赖输入顺序。
hash ：sha256(record_id) % 分片数，与顺序无关，晚到分片独立到达时更稳。

两种策略最终必须覆盖完全相同的记录集合，合并阶段据此交叉校验。
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Sequence

from .input import InputRecord

SCHEMES = ("range", "hash")


def range_bounds(total: int, shard_count: int) -> list[tuple[int, int]]:
    """返回 [(起点, 终点), ...]，终点不含，尽量均分。"""
    if shard_count <= 0:
        raise ValueError("分片数必须为正整数")
    base, extra = divmod(total, shard_count)
    bounds = []
    start = 0
    for shard in range(shard_count):
        size = base + (1 if shard < extra else 0)
        bounds.append((start, start + size))
        start += size
    return bounds


def hash_bucket(record_id_value: str, shard_count: int) -> int:
    digest = hashlib.sha256(record_id_value.encode("utf-8")).hexdigest()
    return int(digest, 16) % shard_count


def build_plan(records: Sequence[InputRecord], scheme: str, shard_count: int) -> dict:
    """生成与 manifest 一起持久化的分片计划。

    结构：{"scheme", "shard_count", "shards": [{"shard", "record_ids"}]}
    计划在创建时固化，重跑永远按同一计划认领记录。
    """
    if scheme not in SCHEMES:
        raise ValueError(f"未知分片策略 {scheme!r}，可选：{', '.join(SCHEMES)}")
    ids = [r.record_id for r in records]
    shards: list[dict] = []

    if scheme == "range":
        for shard, (start, end) in enumerate(range_bounds(len(ids), shard_count)):
            shards.append(
                {"shard": f"range-{shard:03d}", "record_ids": ids[start:end]}
            )
    else:
        buckets: list[list[str]] = [[] for _ in range(shard_count)]
        for rid in ids:
            buckets[hash_bucket(rid, shard_count)].append(rid)
        for shard, bucket in enumerate(buckets):
            shards.append({"shard": f"hash-{shard:03d}", "record_ids": bucket})

    return {"scheme": scheme, "shard_count": shard_count, "shards": shards}


def parse_schemes(value: str) -> list[str]:
    schemes = [v.strip() for v in value.split(",") if v.strip()]
    bad = [s for s in schemes if s not in SCHEMES]
    if bad or not schemes:
        raise ValueError(f"非法分片策略 {bad}，可选：{', '.join(SCHEMES)}")
    return list(dict.fromkeys(schemes))  # 去重保序


def all_shard_names(plan: dict) -> Iterable[str]:
    return (s["shard"] for s in plan["shards"])
