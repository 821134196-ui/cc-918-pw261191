"""网页控制台：纯标准库实现的 HTTP 服务。

页面职责对应用户需求：
  * 缺项视图 —— 每个作业按分片展示缺失/隔离记录
  * 合并状态 —— 按世代聚合，两种分片交叉校验结果
  * 抽查输出 —— 按 record_id 查看输入与输出，以及隔离现场

运行作业以后台子进程执行，日志落在作业目录的 runner.log，
页面轮询的权威状态始终来自文件（manifest + results 目录扫描）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from ..jobs import create_generation_jobs
from ..merge import EXPORT_NAME, compare_schemes, generation_overview, merge_job
from ..model import available_backends, get_backend
from ..runner import DriftError, detect_drift, run_job
from ..sharding import parse_schemes
from ..store import JobStore

_HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_HTML = os.path.join(_HERE, "index.html")
RUN_LOG = "runner.log"


class _AppState:
    def __init__(self, store: JobStore):
        self.store = store
        self.runs: dict[str, dict] = {}  # job_id -> 后台运行信息
        self.lock = threading.Lock()


def _job_detail(store: JobStore, job_id: str) -> dict:
    manifest = store.open_manifest(job_id)
    coverage = store.coverage(manifest)
    drift = detect_drift(manifest)
    quarantine = []
    qdir = store.quarantine_dir(job_id)
    if os.path.isdir(qdir):
        for name in sorted(os.listdir(qdir)):
            if name.endswith(".reason"):
                with open(os.path.join(qdir, name), encoding="utf-8") as fh:
                    quarantine.append({"file": name[: -len(".reason")], "reason": fh.read()})
    return {
        "job_id": manifest.job_id,
        "generation": manifest.generation,
        "scheme": manifest.scheme,
        "status": manifest.status,
        "runs": manifest.runs,
        "last_run_at": manifest.last_run_at,
        "last_error": manifest.last_error,
        "source_input_path": manifest.source_input_path,
        "input_file_hash": manifest.input_file_hash,
        "model_id": manifest.model_id,
        "model_version": manifest.model_version,
        "coverage": coverage,
        "drift": {
            "input_changed": drift.input_changed,
            "model_changed": drift.model_changed,
            "model_available": drift.model_available,
            "detail": drift.detail,
        },
        "quarantine": quarantine,
        "has_export": os.path.isfile(store.job_path(job_id, EXPORT_NAME)),
    }


def _start_run(state: _AppState, job_id: str, model_name: str, lock_old: bool) -> dict:
    store = state.store
    manifest = store.open_manifest(job_id)
    drift = detect_drift(manifest, model_name)
    if drift.model_changed or not drift.model_available:
        raise DriftError(drift.detail + "。旧模型不可用，只能新建世代。")
    if drift.input_changed and not lock_old:
        raise DriftError(drift.detail + "。请选择锁定旧版本或新建世代。")

    with state.lock:
        info = state.runs.get(job_id)
        if info and info["process"].poll() is None:
            raise RuntimeError("该作业已有运行中的后台任务")

        log_path = store.job_path(job_id, RUN_LOG)
        log_fh = open(log_path, "ab")
        cmd = [
            sys.executable,
            "-m",
            "batchjob.web.run_worker",
            store.root,
            job_id,
            model_name,
            "--lock-old" if lock_old else "--no-lock-old",
        ]
        proc = subprocess.Popen(  # noqa: S603 - 参数固定，不经 shell
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            cwd=os.getcwd(),
        )
        state.runs[job_id] = {"pid": proc.pid, "process": proc, "log": log_path}
        return {"pid": proc.pid, "log": log_path}


def _run_status(state: _AppState, job_id: str) -> dict:
    with state.lock:
        info = state.runs.get(job_id)
        if not info:
            return {"state": "never-run"}
        code = info["process"].poll()
        return {
            "state": "running" if code is None else "exited",
            "pid": info["pid"],
            "exit_code": code,
            "log": info["log"],
        }


class Handler(BaseHTTPRequestHandler):
    state: _AppState = None  # 由 serve() 注入到类属性

    # ---------- 基础工具 ----------

    def _send_json(self, payload, code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def log_message(self, fmt, *args):  # 安静一点
        sys.stderr.write("[web] " + fmt % args + "\n")

    # ---------- 路由 ----------

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path, qs = parsed.path, parse_qs(parsed.query)
        store = self.state.store
        try:
            if path in ("/", "/index.html"):
                with open(INDEX_HTML, "rb") as fh:
                    body = fh.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/generations":
                self._send_json(generation_overview(store))
            elif path == "/api/jobs":
                self._send_json(
                    [_job_detail(store, jid) for jid in store.list_jobs()]
                )
            elif path == "/api/job":
                self._send_json(_job_detail(store, qs["id"][0]))
            elif path == "/api/result":
                job_id, rid = qs["job_id"][0], qs["record_id"][0]
                self._send_json(
                    {
                        "result": store.read_result(job_id, rid),
                        "record": _record_payload(store, job_id, rid),
                    }
                )
            elif path == "/api/run-log":
                job_id = qs["id"][0]
                self._send_json(_run_status(self.state, job_id) | _tail_log(store, job_id))
            elif path == "/api/models":
                self._send_json({"backends": available_backends()})
            elif path == "/api/export":
                job_id = qs["id"][0]
                export = store.job_path(job_id, EXPORT_NAME)
                if not os.path.isfile(export):
                    self._send_json({"error": "尚无合并导出"}, 404)
                    return
                with open(export, "rb") as fh:
                    body = fh.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/jsonl; charset=utf-8")
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{job_id}.jsonl"'
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self._send_json({"error": "not found"}, 404)
        except FileNotFoundError as exc:
            self._send_json({"error": str(exc)}, 404)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        store = self.state.store
        try:
            if path == "/api/create":
                body = self._read_json()
                schemes = parse_schemes(body.get("schemes", "range,hash"))
                manifests = create_generation_jobs(
                    store,
                    body["input"],
                    body["model"],
                    schemes,
                    int(body.get("shards", 4)),
                )
                self._send_json(
                    {
                        "generation": manifests[0].generation,
                        "jobs": [m.job_id for m in manifests],
                    }
                )
            elif path == "/api/run":
                body = self._read_json()
                self._send_json(
                    _start_run(
                        self.state,
                        body["job_id"],
                        body["model"],
                        bool(body.get("lock_old", False)),
                    )
                )
            elif path == "/api/merge":
                body = self._read_json()
                other = body.get("with_job")
                report = (
                    compare_schemes(store, body["job_id"], other)
                    if other
                    else merge_job(store, body["job_id"])
                )
                self._send_json(_merge_to_json(report))
            else:
                self._send_json({"error": "not found"}, 404)
        except (DriftError,) as exc:
            self._send_json({"error": str(exc), "drift": True}, 409)
        except (FileNotFoundError, FileExistsError, ValueError, KeyError) as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def _record_payload(store: JobStore, job_id: str, record_id: str) -> dict:
    manifest = store.open_manifest(job_id)
    entry = next(r for r in manifest.records if r.record_id == record_id)
    return {
        "record_id": entry.record_id,
        "index": entry.index,
        "text": entry.text,
        "payload": entry.payload,
    }


def _tail_log(store: JobStore, job_id: str) -> dict:
    log_path = store.job_path(job_id, RUN_LOG)
    if not os.path.isfile(log_path):
        return {"log_tail": ""}
    with open(log_path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - 8192))
        return {"log_tail": fh.read().decode("utf-8", errors="replace")}


def _merge_to_json(report) -> dict:
    return {
        "generation": report.generation,
        "job_id": report.job_id,
        "scheme": report.scheme,
        "total": report.total,
        "merged": report.merged,
        "missing": report.missing,
        "mismatches": report.mismatches,
        "export_path": report.export_path,
        "complete": report.complete,
    }


def serve(store: JobStore, host: str = "127.0.0.1", port: int = 8765) -> None:
    Handler.state = _AppState(store)
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"batchjob 控制台：http://{host}:{port}  （存储 {store.root}）")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
