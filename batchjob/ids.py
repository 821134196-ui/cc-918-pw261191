"""内容寻址标识 —— 整个系统稳定性的根基。

所有标识都只取决于内容，不依赖时钟或随机数，因此同样的输入反复解析
永远得到同样的 ID，重启恢复与漂移检测才成为可能。
"""
from __future__ import annotations

import hashlib


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_hash(text: str) -> str:
    """单条输入文本的内容哈希。"""
    return sha256_hex(text.encode("utf-8"))


def record_id(index: int, input_hash: str) -> str:
    """单条记录的稳定 ID：原始行号 + 内容哈希。

    行号参与标识意味着“在同一位置放入不同内容”一定是不同记录；
    内容哈希参与标识意味着“不同位置的相同内容”也可区分。
    """
    digest = hashlib.sha256(f"{index}\n{input_hash}".encode("utf-8")).hexdigest()
    return f"r{index:06d}-{digest[:16]}"


def generation_id(input_file_hash: str, model_id: str, model_version: str) -> str:
    """作业世代 ID：输入快照哈希 × 模型身份 × 模型版本。

    三者任一变化都会得到不同世代。两代结果存放在不同目录，
    合并代码只扫描本世代目录，因此结构上不可能拼出混血结果。
    """
    material = "\n".join(
        ["batchjob-generation-v1", input_file_hash, model_id, model_version, ""]
    )
    return "gen-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def job_id(generation: str, scheme: str) -> str:
    return f"job-{scheme}-{generation}"
