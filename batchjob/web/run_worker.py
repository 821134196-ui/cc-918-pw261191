"""后台运行 worker：由网页控制台以子进程方式拉起。

独立进程意味着模型加载、单条崩溃都不会拖垮网页服务；
所有进度与结果仍只通过文件系统回传。
"""
from __future__ import annotations

import argparse
import traceback

from ..runner import run_job
from ..store import JobStore


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("store_root")
    parser.add_argument("job_id")
    parser.add_argument("model")
    lock = parser.add_mutually_exclusive_group(required=True)
    lock.add_argument("--lock-old", dest="lock_old", action="store_true")
    lock.add_argument("--no-lock-old", dest="lock_old", action="store_false")
    args = parser.parse_args()

    store = JobStore(args.store_root)
    try:
        report = run_job(
            store, args.job_id, args.model, lock_old=args.lock_old
        )
    except Exception:  # noqa: BLE001 - 打印到 runner.log 供页面展示
        traceback.print_exc()
        return 2
    print(report.summary(), flush=True)
    for err in report.errors:
        print(f"  ! {err}", flush=True)
    return 0 if report.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
