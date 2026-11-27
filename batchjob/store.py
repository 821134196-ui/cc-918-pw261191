"""结果存储层：原子落盘、行级锁、校验、损坏隔离。

目录布局（每个作业独立目录，世代不同则目录不同）：

    <store>/jobs/<job_id>/
        manifest.json
        input.snapshot            世代创建时的输入快照（只读）
        results/<rid>.json        每条记录一个结果文件
        results/.lock/<rid>.lock  处理占位锁，flock 随进程死亡释放
        quarantine/<rid>.json.bad 校验失败的结果，连同原因另存
        runner.log                最近一次运行日志

为什么一条记录一个文件：晚到的分片无法覆盖已完成记录（O_EXCL），
崩溃重启只需扫描目录而不是解析一个大 JSON，损坏也只隔离单条。
"""
from __future__ import annotations

import errno
import fcntl
import json
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

from .ids import content_hash
from .manifest import JobManifest, load_manifest

RESULTS_DIR = "results"
LOCK_DIR = ".lock"
QUARANTINE_DIR = "quarantine"
SNAPSHOT_NAME = "input.snapshot"
LOG_NAME = "runner.log"


@dataclass
class ScanResult:
    valid: set[str]
    invalid: list[tuple[str, str]]  # (record_id, 原因) —— 已被隔离
    missing: set[str]

    @property
    def ok(self) -> bool:
        return not self.missing and not self.invalid


class AlreadyFinished(Exception):
    """有效结果已存在，晚到分片必须跳过而不是覆盖。"""


class JobStore:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        self.jobs_dir = os.path.join(self.root, "jobs")
        os.makedirs(self.jobs_dir, exist_ok=True)

    # ---------- 目录与作业 ----------

    def job_dir(self, job_id: str) -> str:
        return os.path.join(self.jobs_dir, job_id)

    def job_path(self, job_id: str, name: str) -> str:
        return os.path.join(self.job_dir(job_id), name)

    def results_dir(self, job_id: str) -> str:
        path = self.job_path(job_id, RESULTS_DIR)
        os.makedirs(path, exist_ok=True)
        return path

    def lock_dir(self, job_id: str) -> str:
        path = self.job_path(job_id, LOCK_DIR)
        os.makedirs(path, exist_ok=True)
        return path

    def quarantine_dir(self, job_id: str) -> str:
        path = self.job_path(job_id, QUARANTINE_DIR)
        os.makedirs(path, exist_ok=True)
        return path

    def snapshot_path(self, job_id: str) -> str:
        return self.job_path(job_id, SNAPSHOT_NAME)

    def create_job_dir(self, job_id: str) -> str:
        path = self.job_dir(job_id)
        try:
            os.makedirs(path)
        except FileExistsError:
            raise FileExistsError(f"作业目录已存在：{path}") from None
        os.makedirs(os.path.join(path, RESULTS_DIR))
        os.makedirs(os.path.join(path, LOCK_DIR))
        os.makedirs(os.path.join(path, QUARANTINE_DIR))
        return path

    def list_jobs(self) -> list[str]:
        if not os.path.isdir(self.jobs_dir):
            return []
        return sorted(
            name
            for name in os.listdir(self.jobs_dir)
            if os.path.isfile(os.path.join(self.jobs_dir, name, "manifest.json"))
        )

    def open_manifest(self, job_id: str) -> JobManifest:
        return load_manifest(self.job_dir(job_id))

    # ---------- 锁 ----------

    @contextmanager
    def claim(self, job_id: str, record_id: str) -> Iterator[None]:
        """非阻塞认领一条记录。

        锁文件本身不删除（避免锁文件竞争），flock 在进程退出/崩溃时
        由内核自动释放，所以陈旧锁不需要人工清理。
        """
        lock_path = os.path.join(self.lock_dir(job_id), record_id + ".lock")
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EACCES):
                    raise AlreadyFinished(f"记录 {record_id} 正被其他进程处理") from None
                raise
            yield
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    # ---------- 结果 ----------

    def result_path(self, job_id: str, record_id: str) -> str:
        return os.path.join(self.results_dir(job_id), record_id + ".json")

    def has_valid_result(self, job_id: str, record_id: str, manifest: JobManifest) -> bool:
        path = self.result_path(job_id, record_id)
        if not os.path.isfile(path):
            return False
        try:
            self._read_validated(path, record_id, manifest)
        except Exception:  # noqa: BLE001 - 任何异常都视为无效，交由 scan 隔离
            return False
        return True

    def write_result(
        self,
        job_id: str,
        record_id: str,
        manifest: JobManifest,
        output: str,
        elapsed_ms: int,
        run_seq: int,
    ) -> None:
        """原子落盘一条结果。

        先写临时文件再 os.link(O_EXCL) 到正式路径：正式文件一旦出现
        就永远不会被本进程或晚到分片改写；崩溃只可能留下 .tmp。
        """
        entry = next(r for r in manifest.records if r.record_id == record_id)
        payload = {
            "schema": "batchjob-result/v1",
            "record_id": record_id,
            "generation": manifest.generation,
            "job_id": manifest.job_id,
            "scheme": manifest.scheme,
            "model_id": manifest.model_id,
            "model_version": manifest.model_version,
            "input_hash": entry.input_hash,
            "text_hash": content_hash(entry.text),
            "output": output,
            "elapsed_ms": elapsed_ms,
            "run_seq": run_seq,
            "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        data = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        results = self.results_dir(job_id)
        final_path = os.path.join(results, record_id + ".json")

        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix=f".{record_id}.", suffix=".tmp", dir=results
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            try:
                os.link(tmp_path, final_path)  # 硬链接 = 原子的 O_EXCL 发布
            except FileExistsError:
                raise AlreadyFinished(f"结果已存在，拒绝覆盖：{record_id}") from None
            try:
                dfd = os.open(results, os.O_RDONLY)
                os.fsync(dfd)
                os.close(dfd)
            except OSError:
                pass
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def quarantine(self, job_id: str, record_id: str, reason: str) -> str:
        """把损坏结果移入 quarantine，保留现场并附原因文件。"""
        src = self.result_path(job_id, record_id)
        qdir = self.quarantine_dir(job_id)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dest = os.path.join(qdir, f"{record_id}.{stamp}.bad")
        if os.path.exists(src):
            os.replace(src, dest)
        with open(dest + ".reason", "w", encoding="utf-8") as fh:
            fh.write(reason)
        return dest

    def read_result(self, job_id: str, record_id: str) -> Optional[dict]:
        path = self.result_path(job_id, record_id)
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as fh:
            return json.loads(fh.read())

    # ---------- 校验 ----------

    def _read_validated(self, path: str, record_id: str, manifest: JobManifest) -> dict:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        if data.get("schema") != "batchjob-result/v1":
            raise ValueError("schema 不匹配")
        if data.get("record_id") != record_id:
            raise ValueError("record_id 与文件名不一致")
        if data.get("generation") != manifest.generation:
            raise ValueError("结果属于其他世代")
        if data.get("job_id") != manifest.job_id:
            raise ValueError("结果属于其他作业")
        if data.get("model_version") != manifest.model_version:
            raise ValueError("模型版本与清单不一致")
        entry = next((r for r in manifest.records if r.record_id == record_id), None)
        if entry is None:
            raise ValueError("记录 ID 不在清单中")
        if data.get("input_hash") != entry.input_hash:
            raise ValueError("输入哈希与清单不一致")
        if data.get("text_hash") != content_hash(entry.text):
            raise ValueError("文本哈希与清单不一致")
        if not isinstance(data.get("output"), str) or not data["output"]:
            raise ValueError("输出为空或类型错误")
        return data

    def scan(self, manifest: JobManifest) -> ScanResult:
        """扫描全部记录：有效的保留，损坏的隔离，其余列为缺失。

        这就是重启恢复的依据 —— 只重跑 missing 与被隔离的记录。
        """
        job_id = manifest.job_id
        valid: set[str] = set()
        invalid: list[tuple[str, str]] = []
        expected = set(manifest.record_ids)

        for name in os.listdir(self.results_dir(job_id)):
            if not name.endswith(".json"):
                continue  # 崩溃遗留的 .tmp 直接忽略
            rid = name[: -len(".json")]
            path = os.path.join(self.results_dir(job_id), name)
            try:
                self._read_validated(path, rid, manifest)
            except Exception as exc:  # noqa: BLE001
                reason = f"{type(exc).__name__}: {exc}"
                self.quarantine(job_id, rid, reason)
                invalid.append((rid, reason))
                continue
            valid.add(rid)

        # 目录里出现清单之外的 ID（理论上不该发生）也标记出来，不参与覆盖
        orphans = valid - expected
        for rid in sorted(orphans):
            self.quarantine(job_id, rid, "记录 ID 不在当前清单中")
            valid.discard(rid)
            invalid.append((rid, "orphan: 不在当前清单"))

        return ScanResult(valid=valid, invalid=invalid, missing=expected - valid)

    def coverage(self, manifest: JobManifest) -> dict:
        """供页面/状态命令使用的覆盖度视图，按分片聚合缺项。"""
        scan = self.scan(manifest)
        shard_view = []
        for shard in manifest.plan["shards"]:
            ids = set(shard["record_ids"])
            done = sorted(ids & scan.valid)
            miss = sorted(ids - scan.valid)
            shard_view.append(
                {
                    "shard": shard["shard"],
                    "total": len(ids),
                    "done": len(done),
                    "missing": miss,
                    "complete": not miss,
                }
            )
        return {
            "total": len(manifest.records),
            "valid": len(scan.valid),
            "missing_count": len(scan.missing),
            "missing": sorted(scan.missing),
            "invalid": [{"record_id": r, "reason": why} for r, why in scan.invalid],
            "shards": shard_view,
            "pass": scan.ok,
        }
