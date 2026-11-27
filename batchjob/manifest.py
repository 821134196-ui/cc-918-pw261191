"""作业清单（manifest）—— 作业的不可变身份与可变状态。

创建时固化的字段（输入快照哈希、模型身份、分片计划、记录目录）之后
绝不修改；runner 每次启动先拿这些字段做漂移检测，再决定是否运行。
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Optional

MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1


@dataclass
class RecordEntry:
    record_id: str
    index: int
    input_hash: str
    text: str
    payload: Optional[object] = None


@dataclass
class JobManifest:
    manifest_version: int
    job_id: str
    generation: str
    scheme: str
    source_input_path: str
    snapshot_path: str
    input_file_hash: str
    model_id: str
    model_version: str
    created_at: str
    records: list[RecordEntry]
    plan: dict
    # 状态字段可变，重跑时更新
    status: str = "pending"  # pending / running / completed / failed
    last_run_at: Optional[str] = None
    last_error: Optional[str] = None
    runs: int = 0

    @property
    def record_ids(self) -> list[str]:
        return [r.record_id for r in self.records]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "JobManifest":
        data = json.loads(raw)
        if data.get("manifest_version") != MANIFEST_VERSION:
            raise ValueError(
                f"manifest 版本 {data.get('manifest_version')} 与当前 {MANIFEST_VERSION} 不兼容"
            )
        data["records"] = [RecordEntry(**r) for r in data["records"]]
        return cls(**data)


def save_manifest(manifest: JobManifest, job_dir: str) -> None:
    """临时文件 + 原子 rename + 目录 fsync。"""
    path = os.path.join(job_dir, MANIFEST_NAME)
    fd, tmp = tempfile.mkstemp(prefix=".manifest.", suffix=".tmp", dir=job_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(manifest.to_json())
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        try:
            dfd = os.open(job_dir, os.O_RDONLY)
            os.fsync(dfd)
            os.close(dfd)
        except OSError:
            pass
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_manifest(job_dir: str) -> JobManifest:
    with open(os.path.join(job_dir, MANIFEST_NAME), "r", encoding="utf-8") as fh:
        return JobManifest.from_json(fh.read())
