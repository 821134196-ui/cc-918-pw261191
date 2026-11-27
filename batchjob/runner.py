"""作业运行器：漂移检测、认领、推理、恢复重跑。

恢复语义：每次启动先扫描结果目录，有效结果跳过，损坏结果隔离后
重跑，缺失记录补跑。已完成的记录在任何情况下都不会被覆盖。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .input import hash_file
from .manifest import JobManifest, save_manifest
from .model import ModelBackend, get_backend
from .store import AlreadyFinished, JobStore


class DriftError(RuntimeError):
    """源输入或模型与作业创建时不一致。

    策略必须由调用方（CLI / 页面）显式选择，系统不替用户猜：
      lock-old：继续使用快照与清单里的旧模型身份完成本世代
      new-gen ：新建一次作业（新世代），两代结果永远分开存放
    """


@dataclass
class DriftReport:
    input_changed: bool
    source_hash_now: Optional[str]
    model_changed: bool
    model_available: bool
    detail: str

    @property
    def drifted(self) -> bool:
        return self.input_changed or self.model_changed


@dataclass
class RunReport:
    job_id: str
    generation: str
    scheme: str
    total: int
    skipped_valid: int = 0
    processed: int = 0
    quarantined: int = 0
    skipped_locked: int = 0
    errors: list[str] = field(default_factory=list)
    elapsed_ms: int = 0
    completed: bool = False

    def summary(self) -> str:
        return (
            f"{self.job_id}: 共 {self.total} 条，新处理 {self.processed}，"
            f"有效跳过 {self.skipped_valid}，隔离重跑 {self.quarantined}，"
            f"锁竞争跳过 {self.skipped_locked}，错误 {len(self.errors)}，"
            f"{'已完成' if self.completed else '仍有缺项'}（{self.elapsed_ms} ms）"
        )


def detect_drift(manifest: JobManifest, model_name: Optional[str] = None) -> DriftReport:
    """检查源输入与模型相对创建时是否漂移。模型未配置时只查输入。"""
    now_hash = hash_file(manifest.source_input_path)
    input_changed = now_hash is not None and now_hash != manifest.input_file_hash

    model_changed = False
    model_available = True
    detail_parts = []
    if input_changed:
        detail_parts.append(
            f"源输入已变化（创建时 {manifest.input_file_hash[:12]}…，现在 {str(now_hash)[:12]}…）"
        )
    elif now_hash is None:
        detail_parts.append("源输入已不存在（快照仍在，可锁定旧版本收尾）")

    if model_name is not None:
        try:
            backend = get_backend(model_name)
        except Exception as exc:  # noqa: BLE001
            model_available = False
            detail_parts.append(f"模型后端不可用：{exc}")
        else:
            if (
                backend.model_id != manifest.model_id
                or backend.model_version != manifest.model_version
            ):
                model_changed = True
                detail_parts.append(
                    f"模型已切换：{backend.model_id}/{backend.model_version} "
                    f"!= 清单 {manifest.model_id}/{manifest.model_version}"
                )

    return DriftReport(
        input_changed=input_changed,
        source_hash_now=now_hash,
        model_changed=model_changed,
        model_available=model_available,
        detail="；".join(detail_parts) if detail_parts else "无漂移",
    )


def run_job(
    store: JobStore,
    job_id: str,
    model_name: str,
    *,
    lock_old: bool = False,
    on_record: Optional[Callable[[str, str], None]] = None,
) -> RunReport:
    """执行（或恢复执行）一个作业。

    lock_old=True 表示用户显式选择“锁定旧版本”：源输入已替换也继续，
    因为记录文本来自创建时固化的清单与快照，不重新读取源文件。
    模型漂移没有 lock-old 余地 —— 旧模型不在就无法完成旧世代。
    """
    started = time.monotonic()
    manifest = store.open_manifest(job_id)
    drift = detect_drift(manifest, model_name)

    if drift.model_changed or not drift.model_available:
        raise DriftError(
            drift.detail
            + "。旧世代模型已不可用：不能锁定旧版本继续，请用新模型新建一次作业（new generation）。"
        )
    if drift.input_changed and not lock_old:
        raise DriftError(
            drift.detail
            + "。请显式选择：--lock-old 用快照完成旧世代，或新建作业（new generation）。"
        )

    backend: ModelBackend = get_backend(model_name)
    # 即便模型名碰巧可用，也复核身份，防止同名不同版本
    if (
        backend.model_id != manifest.model_id
        or backend.model_version != manifest.model_version
    ):
        raise DriftError(
            f"模型身份不匹配：{backend.model_id}/{backend.model_version} "
            f"!= {manifest.model_id}/{manifest.model_version}"
        )

    record_map = {r.record_id: r for r in manifest.records}

    # 1) 扫描：有效保留，损坏隔离
    scan = store.scan(manifest)
    report = RunReport(
        job_id=job_id,
        generation=manifest.generation,
        scheme=manifest.scheme,
        total=len(manifest.records),
        skipped_valid=len(scan.valid),
        quarantined=len(scan.invalid),
    )
    if scan.invalid:
        report.errors.extend(f"隔离 {rid}: {why}" for rid, why in scan.invalid)

    manifest.status = "running"
    manifest.runs += 1
    manifest.last_run_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest.last_error = None
    save_manifest(manifest, store.job_dir(job_id))

    # 2) 按分片计划顺序补跑缺失记录（计划固化，晚到分片处理同样的 ID 集合）
    for shard in manifest.plan["shards"]:
        for rid in shard["record_ids"]:
            if rid in scan.valid:
                continue
            entry = record_map[rid]
            try:
                with store.claim(job_id, rid):
                    # 双检：拿到锁后可能别的进程已完成（晚到分片场景）
                    if store.has_valid_result(job_id, rid, manifest):
                        report.skipped_valid += 1
                        continue
                    t0 = time.monotonic()
                    output = backend.generate(entry.text)
                    elapsed = int((time.monotonic() - t0) * 1000)
                    store.write_result(
                        job_id, rid, manifest, output, elapsed, manifest.runs
                    )
                    report.processed += 1
                    if on_record:
                        on_record(rid, output)
            except AlreadyFinished:
                # 锁被占用或文件已发布：晚到分片不覆盖，只跳过
                report.skipped_locked += 1
            except Exception as exc:  # noqa: BLE001 - 单条失败不拖垮整批
                report.errors.append(f"{rid}: {type(exc).__name__}: {exc}")

    # 3) 收尾：重新扫描得到权威状态
    final_scan = store.scan(manifest)
    report.completed = final_scan.ok
    manifest.status = "completed" if report.completed else "failed"
    manifest.last_error = (
        f"{len(report.errors)} 条错误" if report.errors else None
    )
    save_manifest(manifest, store.job_dir(job_id))
    report.elapsed_ms = int((time.monotonic() - started) * 1000)
    return report
