"""端到端测试 —— 覆盖题目中的每一项保证。

直接运行：python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest

from batchjob.input import read_input
from batchjob.jobs import create_generation_jobs
from batchjob.manifest import load_manifest
from batchjob.merge import compare_schemes, merge_job
from batchjob.model import StubModel
from batchjob.runner import DriftError, detect_drift, run_job
from batchjob.sharding import build_plan, hash_bucket, range_bounds
from batchjob.store import AlreadyFinished, JobStore


def write_file(path: str, lines: list[str]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


class IdAndShardingTests(unittest.TestCase):
    def test_record_ids_are_content_addressed_and_stable(self):
        d = tempfile.mkdtemp()
        try:
            src = os.path.join(d, "in.txt")
            write_file(src, ["苹果", "香蕉", "橙子"])
            first = read_input(src)
            second = read_input(src)  # 重新解析
            self.assertEqual([r.record_id for r in first], [r.record_id for r in second])
            # 替换中间一行后，只有受影响位置的身份变化
            write_file(src, ["苹果", "菠萝", "橙子"])
            after = read_input(src)
            self.assertEqual(first[0].record_id, after[0].record_id)
            self.assertNotEqual(first[1].record_id, after[1].record_id)
            self.assertEqual(first[2].record_id, after[2].record_id)
        finally:
            shutil.rmtree(d)

    def test_two_schemes_partition_identical_id_set(self):
        d = tempfile.mkdtemp()
        try:
            src = os.path.join(d, "in.txt")
            write_file(src, [f"第 {i} 条输入内容" for i in range(23)])
            records = read_input(src)
            ids = {r.record_id for r in records}
            for scheme in ("range", "hash"):
                plan = build_plan(records, scheme, 4)
                covered = {rid for s in plan["shards"] for rid in s["record_ids"]}
                self.assertEqual(covered, ids, f"{scheme} 分片覆盖集合必须与输入完全一致")
            # hash 分片稳定且落桶正确
            for r in records:
                self.assertIn(
                    r.record_id,
                    next(
                        s["record_ids"]
                        for s in build_plan(records, "hash", 4)["shards"]
                        if s["shard"].endswith(f"{hash_bucket(r.record_id, 4):03d}")
                    ),
                )
            # range 分片边界均分
            bounds = range_bounds(23, 4)
            self.assertEqual(sum(b - a for a, b in bounds), 23)
        finally:
            shutil.rmtree(d)


class JobLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = JobStore(os.path.join(self.tmp, "store"))
        self.src = os.path.join(self.tmp, "input.txt")
        write_file(self.src, [f"输入编号 {i} 的文本" for i in range(20)])

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _create(self, model="stub-v1", schemes=("range", "hash"), shards=4):
        return create_generation_jobs(self.store, self.src, model, list(schemes), shards)

    def test_full_run_both_schemes_and_cross_check(self):
        manifests = self._create()
        gen = manifests[0].generation
        range_job, hash_job = [m.job_id for m in manifests]
        r1 = run_job(self.store, range_job, "stub-v1")
        r2 = run_job(self.store, hash_job, "stub-v1")
        self.assertTrue(r1.completed and r2.completed)
        self.assertEqual(r1.processed + r2.processed, 40)

        # 再跑一次：全部有效跳过，零重算
        r1b = run_job(self.store, range_job, "stub-v1")
        self.assertEqual(r1b.processed, 0)
        self.assertEqual(r1b.skipped_valid, 20)

        # 合并导出与同世代交叉校验
        merged = merge_job(self.store, range_job)
        self.assertTrue(merged.complete)
        with open(merged.export_path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        self.assertEqual(len(rows), 20)
        self.assertTrue(all(row["generation"] == gen for row in rows))

        cross = compare_schemes(self.store, range_job, hash_job)
        self.assertEqual(cross.mismatches, [])
        self.assertTrue(cross.complete)

    def test_restart_only_reruns_missing_and_corrupt(self):
        manifests = self._create(schemes=("range",))
        job = manifests[0].job_id
        manifest = self.store.open_manifest(job)

        # 预置：10 条已完成的有效结果 + 1 条损坏结果 + 1 个崩溃遗留 tmp
        from batchjob.store import JobStore as _S
        model = StubModel("v1")
        entries = manifest.records
        for entry in entries[:10]:
            self.store.write_result(
                job, entry.record_id, manifest,
                model.generate(entry.text), 5, 1,
            )
        bad_id = entries[10].record_id
        self.store.write_result(job, bad_id, manifest, "临时结果", 5, 1)
        bad_path = self.store.result_path(job, bad_id)
        with open(bad_path, "wb") as fh:  # 截断成损坏 JSON
            fh.write(b"{not json")
        with open(os.path.join(self.store.results_dir(job), ".r000011.tmp"), "w") as fh:
            fh.write("crash leftover")

        report = run_job(self.store, job, "stub-v1")
        self.assertEqual(report.skipped_valid, 10)
        self.assertEqual(report.quarantined, 1)       # 损坏的被隔离
        self.assertEqual(report.processed, 10)        # 损坏 1 + 缺失 9
        self.assertTrue(report.completed)
        # 隔离区有现场与原因文件
        q = os.listdir(self.store.quarantine_dir(job))
        self.assertTrue(any(name.endswith(".bad") for name in q))
        self.assertTrue(any(name.endswith(".reason") for name in q))
        # 重跑后损坏记录的结果与正常推理一致
        result = self.store.read_result(job, bad_id)
        self.assertEqual(result["output"], model.generate(entries[10].text))

    def test_late_shard_cannot_overwrite_finished_result(self):
        manifests = self._create(schemes=("range",), shards=2)
        job = manifests[0].job_id
        manifest = self.store.open_manifest(job)
        rid = manifest.records[0].record_id
        self.store.write_result(job, rid, manifest, "先到分片的结果", 9, 1)

        # 晚到分片直接发布 -> 拒绝
        with self.assertRaises(AlreadyFinished):
            self.store.write_result(job, rid, manifest, "晚到分片想覆盖", 9, 2)
        self.assertEqual(self.store.read_result(job, rid)["output"], "先到分片的结果")

        # 晚到分片走完整 runner：认领后双检，跳过且不改写
        report = run_job(self.store, job, "stub-v1")
        self.assertEqual(self.store.read_result(job, rid)["output"], "先到分片的结果")
        self.assertEqual(report.processed, 19)

    def test_lock_prevents_concurrent_processing(self):
        manifests = self._create(schemes=("range",), shards=1)
        job = manifests[0].job_id
        rid = self.store.open_manifest(job).records[3].record_id
        with self.store.claim(job, rid):
            with self.assertRaises(AlreadyFinished):
                with self.store.claim(job, rid):
                    self.fail("不应能重复认领")

    def test_input_replacement_requires_explicit_policy(self):
        manifests = self._create(schemes=("range",))
        job = manifests[0].job_id
        old_manifest = load_manifest(self.store.job_dir(job))

        # 先跑一半
        for entry in old_manifest.records[:8]:
            self.store.write_result(
                job, entry.record_id, old_manifest,
                StubModel("v1").generate(entry.text), 5, 1,
            )

        # 源输入被替换（行数与内容都变）
        write_file(self.src, [f"全新一代输入 {i}" for i in range(15)])

        drift = detect_drift(old_manifest, "stub-v1")
        self.assertTrue(drift.input_changed)

        # 不声明策略 -> 拒绝运行
        with self.assertRaises(DriftError):
            run_job(self.store, job, "stub-v1")

        # 锁定旧版本：按快照/清单完成剩余 12 条，旧结果一条不动
        report = run_job(self.store, job, "stub-v1", lock_old=True)
        self.assertTrue(report.completed)
        self.assertEqual(report.skipped_valid, 8)
        self.assertEqual(report.processed, 12)
        coverage = self.store.coverage(old_manifest)
        self.assertEqual(coverage["total"], 20)  # 仍是旧世代的 20 条

        # 用新输入创建 -> 新世代，目录与结果完全分开
        new_manifests = create_generation_jobs(
            self.store, self.src, "stub-v1", ["range", "hash"], 4
        )
        self.assertNotEqual(new_manifests[0].generation, old_manifest.generation)
        self.assertEqual(len(new_manifests[0].records), 15)
        new_job = new_manifests[0].job_id
        run_job(self.store, new_job, "stub-v1")

        # 两个世代的导出各自独立，旧世代文件未被新世代触碰
        old_export = merge_job(self.store, job)
        new_export = merge_job(self.store, new_job)
        self.assertTrue(old_export.complete and new_export.complete)
        with open(old_export.export_path, encoding="utf-8") as fh:
            old_rows = [json.loads(x) for x in fh]
        self.assertEqual({r["generation"] for r in old_rows}, {old_manifest.generation})

    def test_model_switch_creates_separate_generation_and_blocks_merge(self):
        m1 = self._create(model="stub-v1", schemes=("range", "hash"))
        gen1 = m1[0].generation
        for m in m1:
            run_job(self.store, m.job_id, "stub-v1")

        # 切换模型代次后创建 -> 不同世代
        m2 = self._create(model="stub-v2", schemes=("range", "hash"))
        gen2 = m2[0].generation
        self.assertNotEqual(gen1, gen2)
        for m in m2:
            run_job(self.store, m.job_id, "stub-v2")

        # 用新模型去跑旧世代作业 -> 漂移拦截，且 lock-old 也救不了模型漂移
        old_job = m1[0].job_id
        with self.assertRaises(DriftError):
            run_job(self.store, old_job, "stub-v2")
        with self.assertRaises(DriftError):
            run_job(self.store, old_job, "stub-v2", lock_old=True)

        # 跨世代交叉校验被拒绝 —— 两代模型结果不能拼成一份
        with self.assertRaises(ValueError):
            compare_schemes(self.store, m1[0].job_id, m2[0].job_id)

        # 同世代两方案的输出各自一致；不同世代对同一文本输出不同
        cross1 = compare_schemes(self.store, m1[0].job_id, m1[1].job_id)
        cross2 = compare_schemes(self.store, m2[0].job_id, m2[1].job_id)
        self.assertTrue(cross1.complete and cross2.complete)
        rid = m1[0].records[0].record_id
        self.assertNotEqual(
            self.store.read_result(m1[0].job_id, rid)["output"],
            self.store.read_result(m2[0].job_id, rid)["output"],
        )

    def test_duplicate_creation_is_rejected(self):
        self._create(schemes=("range",))
        with self.assertRaises(FileExistsError):
            self._create(schemes=("range",))

    def test_jsonl_input_round_trips_payload(self):
        jsonl = os.path.join(self.tmp, "data.jsonl")
        with open(jsonl, "w", encoding="utf-8") as fh:
            for i in range(5):
                fh.write(json.dumps({"id": i, "text": f"JSONL 第 {i} 条"}, ensure_ascii=False) + "\n")
        manifests = create_generation_jobs(
            self.store, jsonl, "stub-v1", ["range"], 2
        )
        job = manifests[0].job_id
        run_job(self.store, job, "stub-v1")
        report = merge_job(self.store, job)
        with open(report.export_path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        self.assertEqual(rows[2]["payload"], {"id": 2, "text": "JSONL 第 2 条"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
