"""作业创建流程：解析输入 -> 快照 -> 计算世代 -> 固化清单与分片计划。"""
from __future__ import annotations

import hashlib
import os
import shutil
import time

from .ids import generation_id, job_id
from .input import read_input, snapshot_file
from .manifest import JobManifest, RecordEntry, save_manifest
from .model import get_backend
from .sharding import SCHEMES, build_plan
from .store import SNAPSHOT_NAME, JobStore


def create_generation_jobs(
    store: JobStore,
    input_path: str,
    model_name: str,
    schemes: list[str],
    shard_count: int,
) -> list[JobManifest]:
    """为同一 (输入, 模型) 世代创建一个或多个分片作业。

    世代 ID 在写任何目录之前算出；若该世代同策略作业已存在则拒绝，
    防止重复创建或把新输入误并进旧世代。
    """
    input_path = os.path.abspath(input_path)
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"输入文件不存在：{input_path}")
    bad = [s for s in schemes if s not in SCHEMES]
    if bad:
        raise ValueError(f"非法分片策略：{bad}")
    if shard_count <= 0:
        raise ValueError("分片数必须为正整数")

    backend = get_backend(model_name)  # 模型不可用时在这里快速失败
    records = read_input(input_path)
    input_file_hash = hashlib.sha256(_read_bytes(input_path)).hexdigest()
    generation = generation_id(
        input_file_hash, backend.model_id, backend.model_version
    )

    created: list[JobManifest] = []
    try:
        for scheme in schemes:
            jid = job_id(generation, scheme)
            if os.path.exists(store.job_dir(jid)):
                raise FileExistsError(
                    f"世代 {generation} 的 {scheme} 作业已存在：{jid}。"
                    "输入或模型未变化时应直接恢复该作业，而不是新建。"
                )
            store.create_job_dir(jid)
            snap_path = store.snapshot_path(jid)
            snap_hash = snapshot_file(input_path, snap_path)
            if snap_hash != input_file_hash:
                raise RuntimeError(
                    "创建过程中输入文件被替换，快照哈希与读取时不一致，已中止。"
                    "请确认文件稳定后重新创建。"
                )

            entries = [
                RecordEntry(
                    record_id=r.record_id,
                    index=r.index,
                    input_hash=r.input_hash,
                    text=r.text,
                    payload=r.payload,
                )
                for r in records
            ]
            manifest = JobManifest(
                manifest_version=1,
                job_id=jid,
                generation=generation,
                scheme=scheme,
                source_input_path=input_path,
                snapshot_path=snap_path,
                input_file_hash=input_file_hash,
                model_id=backend.model_id,
                model_version=backend.model_version,
                created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                records=entries,
                plan=build_plan(records, scheme, shard_count),
            )
            save_manifest(manifest, store.job_dir(jid))
            created.append(manifest)
    except Exception:
        # 半成品目录清理掉，不留半代作业
        for manifest in created:
            shutil.rmtree(store.job_dir(manifest.job_id), ignore_errors=True)
        raise

    return created


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()
