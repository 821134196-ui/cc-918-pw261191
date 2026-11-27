"""命令行入口。

典型流程：
  python -m batchjob.cli create --input data.txt --model stub-v1 \\
      --schemes range,hash --shards 4
  python -m batchjob.cli run job-range-<gen> --model stub-v1
  python -m batchjob.cli run job-hash-<gen>  --model stub-v1
  python -m batchjob.cli merge job-range-<gen> --with job-hash-<gen>
  python -m batchjob.cli web
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .jobs import create_generation_jobs
from .merge import EXPORT_NAME, compare_schemes, generation_overview, merge_job
from .model import available_backends
from .runner import DriftError, detect_drift, run_job
from .sharding import parse_schemes
from .store import JobStore

DEFAULT_STORE = os.path.join(os.getcwd(), ".batchjob-store")


def _store(args) -> JobStore:
    return JobStore(args.store or DEFAULT_STORE)


def cmd_create(args) -> int:
    store = _store(args)
    schemes = parse_schemes(args.schemes)
    manifests = create_generation_jobs(
        store, args.input, args.model, schemes, args.shards
    )
    print(f"世代 {manifests[0].generation}")
    print(f"  输入哈希 : {manifests[0].input_file_hash}")
    print(f"  模型     : {manifests[0].model_id} / {manifests[0].model_version}")
    print(f"  记录数   : {len(manifests[0].records)}")
    for m in manifests:
        print(
            f"  作业 {m.job_id}（{m.scheme}，{m.plan['shard_count']} 分片，"
            f"目录 {store.job_dir(m.job_id)}）"
        )
    return 0


def cmd_run(args) -> int:
    store = _store(args)
    try:
        report = run_job(
            store, args.job_id, args.model, lock_old=args.lock_old
        )
    except DriftError as exc:
        print(f"[漂移拦截] {exc}", file=sys.stderr)
        print(
            "处理方式二选一：\n"
            "  1) --lock-old 锁定旧版本（需要旧模型仍可用，按快照完成旧世代）\n"
            "  2) 用新输入/新模型执行 create，新开一次作业（新世代，结果分开存放）",
            file=sys.stderr,
        )
        return 2
    print(report.summary())
    for err in report.errors:
        print(f"  ! {err}", file=sys.stderr)
    return 0 if report.completed else 1


def cmd_status(args) -> int:
    store = _store(args)
    if args.job_id:
        manifest = store.open_manifest(args.job_id)
        coverage = store.coverage(manifest)
        drift = detect_drift(manifest)
        print(json.dumps(
            {
                "job_id": manifest.job_id,
                "generation": manifest.generation,
                "scheme": manifest.scheme,
                "status": manifest.status,
                "model": f"{manifest.model_id}/{manifest.model_version}",
                "coverage": {k: v for k, v in coverage.items() if k != "shards"},
                "drift": {
                    "input_changed": drift.input_changed,
                    "source_hash_now": drift.source_hash_now,
                    "detail": drift.detail,
                },
                "shards": coverage["shards"],
            },
            ensure_ascii=False,
            indent=2,
        ))
        return 0
    print(json.dumps(generation_overview(store), ensure_ascii=False, indent=2))
    return 0


def cmd_merge(args) -> int:
    store = _store(args)
    if args.with_job:
        report = compare_schemes(store, args.job_id, args.with_job)
        print(
            f"世代 {report.generation} 交叉校验（{report.scheme}）："
            f"{report.total} 条，缺项 {len(report.missing)}，不一致 {len(report.mismatches)}"
        )
        for rid in report.mismatches[:20]:
            print(f"  mismatch: {rid}")
        if report.export_path:
            print(f"  导出：{report.export_path}")
        return 0 if report.complete else 1
    report = merge_job(store, args.job_id)
    if report.missing:
        print(f"仍有 {len(report.missing)} 条缺项，拒绝合并导出", file=sys.stderr)
        for rid in report.missing[:20]:
            print(f"  missing: {rid}", file=sys.stderr)
        return 1
    print(f"合并完成：{report.merged}/{report.total} -> {report.export_path}")
    return 0


def cmd_models(_args) -> int:
    for name in available_backends():
        print(name)
    return 0


def cmd_web(args) -> int:
    from .web.app import serve

    serve(_store(args), host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="batchjob", description="本地文件批量推理作业系统（世代隔离 / 崩溃恢复）"
    )
    parser.add_argument("--store", help=f"作业存储目录（默认 {DEFAULT_STORE}）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("create", help="为输入与模型创建世代作业")
    p_create.add_argument("--input", required=True, help="输入文件（.jsonl 或纯文本）")
    p_create.add_argument("--model", required=True, help="模型名称，见 models 命令")
    p_create.add_argument(
        "--schemes", default="range,hash", help="分片策略，逗号分隔：range,hash"
    )
    p_create.add_argument("--shards", type=int, default=4, help="分片数（默认 4）")
    p_create.set_defaults(func=cmd_create)

    p_run = sub.add_parser("run", help="执行或恢复一个作业")
    p_run.add_argument("job_id")
    p_run.add_argument("--model", required=True, help="本次运行使用的模型名称")
    p_run.add_argument(
        "--lock-old",
        action="store_true",
        help="输入已替换时锁定旧版本：按快照与原模型完成旧世代",
    )
    p_run.set_defaults(func=cmd_run)

    p_status = sub.add_parser("status", help="查看作业或世代状态（含缺项与漂移）")
    p_status.add_argument("job_id", nargs="?")
    p_status.set_defaults(func=cmd_status)

    p_merge = sub.add_parser("merge", help="合并导出，或交叉校验两种分片")
    p_merge.add_argument("job_id")
    p_merge.add_argument("--with", dest="with_job", help="同世代另一个分片作业")
    p_merge.set_defaults(func=cmd_merge)

    p_models = sub.add_parser("models", help="列出可用模型后端")
    p_models.set_defaults(func=cmd_models)

    p_web = sub.add_parser("web", help="启动网页控制台")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8765)
    p_web.set_defaults(func=cmd_web)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, FileExistsError, ValueError, KeyError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
