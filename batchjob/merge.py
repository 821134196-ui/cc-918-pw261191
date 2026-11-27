"""合并与交叉校验。

合并严格按世代隔离：只读取本作业目录内、本世代的结果。
两种分片（range / hash）是同一世代下的两个兄弟作业，合并时逐记录
比对输出是否一致 —— 不一致直接列入 mismatch，不静默任选其一。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from .manifest import save_manifest
from .store import JobStore

EXPORT_NAME = "merged.jsonl"


@dataclass
class MergeReport:
    generation: str
    job_id: str
    scheme: str
    total: int
    merged: int
    missing: list[str] = field(default_factory=list)
    export_path: str | None = None
    consistent_with: str | None = None
    mismatches: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.missing and not self.mismatches


def _sorted_records(manifest):
    return sorted(manifest.records, key=lambda r: r.index)


def merge_job(store: JobStore, job_id: str) -> MergeReport:
    """导出单个作业的合并结果，缺项时拒绝产出 merged.jsonl。"""
    manifest = store.open_manifest(job_id)
    coverage = store.coverage(manifest)
    report = MergeReport(
        generation=manifest.generation,
        job_id=job_id,
        scheme=manifest.scheme,
        total=len(manifest.records),
        merged=coverage["valid"],
        missing=coverage["missing"],
    )
    if coverage["missing"]:
        return report

    rows = []
    for entry in _sorted_records(manifest):
        result = store.read_result(job_id, entry.record_id)
        if result is None:  # 理论上 coverage 已排除，防御性处理
            report.missing.append(entry.record_id)
            continue
        rows.append(
            {
                "record_id": entry.record_id,
                "index": entry.index,
                "input_hash": entry.input_hash,
                "text": entry.text,
                "payload": entry.payload,
                "output": result["output"],
                "model_id": result["model_id"],
                "model_version": result["model_version"],
                "generation": manifest.generation,
                "scheme": manifest.scheme,
            }
        )
    if report.missing:
        return report

    export_path = store.job_path(job_id, EXPORT_NAME)
    tmp_path = export_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, export_path)
    report.export_path = export_path
    return report


def compare_schemes(store: JobStore, job_a: str, job_b: str) -> MergeReport:
    """交叉校验同世代两种分片作业的输出。

    任一作业有缺项都不做比较；输出按 record_id 逐条比对，
    不一致的记录进 mismatches —— 两代/两份结果绝不自动拼接。
    """
    ma = store.open_manifest(job_a)
    mb = store.open_manifest(job_b)
    if ma.generation != mb.generation:
        raise ValueError(
            f"拒绝跨世代比较：{job_a} 属于 {ma.generation}，{job_b} 属于 {mb.generation}。"
            "两代模型结果不能拼成一份输出。"
        )
    if ma.scheme == mb.scheme:
        raise ValueError("交叉校验需要两个不同分片策略的作业")

    ca, cb = store.coverage(ma), store.coverage(mb)
    base = merge_job(store, job_a)  # 顺带导出（完整时）
    report = MergeReport(
        generation=ma.generation,
        job_id=job_a,
        scheme=f"{ma.scheme}+{mb.scheme}",
        total=len(ma.records),
        merged=min(ca["valid"], cb["valid"]),
        missing=sorted(set(ca["missing"]) | set(cb["missing"])),
        export_path=base.export_path,
        consistent_with=job_b,
    )
    if report.missing:
        return report

    for entry in _sorted_records(ma):
        ra = store.read_result(job_a, entry.record_id)
        rb = store.read_result(job_b, entry.record_id)
        if ra is None or rb is None:
            report.missing.append(entry.record_id)
        elif ra["output"] != rb["output"]:
            report.mismatches.append(entry.record_id)
    return report


def generation_overview(store: JobStore) -> list[dict]:
    """页面用：按世代聚合所有作业的合并状态。"""
    groups: dict[str, list] = {}
    for job_id in store.list_jobs():
        manifest = store.open_manifest(job_id)
        coverage = store.coverage(manifest)
        groups.setdefault(manifest.generation, []).append(
            {
                "job_id": job_id,
                "scheme": manifest.scheme,
                "model_id": manifest.model_id,
                "model_version": manifest.model_version,
                "status": manifest.status,
                "total": coverage["total"],
                "valid": coverage["valid"],
                "missing_count": coverage["missing_count"],
                "has_export": os.path.isfile(store.job_path(job_id, EXPORT_NAME)),
            }
        )
    out = []
    for generation, jobs in groups.items():
        schemes = {j["scheme"] for j in jobs}
        out.append(
            {
                "generation": generation,
                "jobs": sorted(jobs, key=lambda j: j["job_id"]),
                "schemes": sorted(schemes),
                "all_complete": all(j["status"] == "completed" for j in jobs),
            }
        )
    return sorted(out, key=lambda g: g["generation"], reverse=True)
