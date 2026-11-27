"""输入文件读取与快照。

支持：
  * .jsonl —— 每行一个 JSON 对象，整体原样保留，抽取其中文本喂给模型
  * 其他   —— 每行一条纯文本

空行跳过，但编号使用**原始行号**，文件被替换后幸存行的身份不会因
增删行而静默错位（位置变了本来就该是新身份）。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

from .ids import content_hash, record_id, sha256_hex

_TEXT_FIELDS = ("text", "input", "prompt", "content")


@dataclass(frozen=True)
class InputRecord:
    index: int
    record_id: str
    input_hash: str
    text: str
    payload: Optional[object]


def payload_to_text(payload: object) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        for key in _TEXT_FIELDS:
            value = payload.get(key)
            if isinstance(value, str):
                return value
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def read_input(path: str) -> list[InputRecord]:
    """解析输入文件，给每条非空行分配稳定记录 ID。

    JSON 解析失败直接抛错 —— 不允许带着脏数据创建作业。
    """
    is_jsonl = os.path.basename(path).lower().endswith(".jsonl")
    records: list[InputRecord] = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for index, raw_line in enumerate(fh):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            if is_jsonl:
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path} 第 {index + 1} 行不是合法 JSON：{exc.msg}"
                    ) from exc
                text = payload_to_text(payload)
            else:
                payload = None
                text = line
            ihash = content_hash(text)
            records.append(
                InputRecord(index, record_id(index, ihash), ihash, text, payload)
            )
    if not records:
        raise ValueError(f"{path} 中没有任何可处理的非空行")
    return records


def snapshot_file(src: str, dest: str) -> str:
    """把输入文件原样复制为世代快照，返回文件哈希，带 fsync。

    作业之后只依赖快照运行，源文件被替换/删除都不影响旧世代收尾。
    临时文件 + 原子 rename，崩溃不会留下半个快照。
    """
    import hashlib

    hasher = hashlib.sha256()
    tmp = dest + ".tmp"
    with open(src, "rb") as fsrc, open(tmp, "wb") as fdst:
        while True:
            chunk = fsrc.read(1 << 20)
            if not chunk:
                break
            hasher.update(chunk)
            fdst.write(chunk)
        fdst.flush()
        os.fsync(fdst.fileno())
    os.replace(tmp, dest)
    _fsync_dir(os.path.dirname(dest))
    return hasher.hexdigest()


def hash_file(path: str) -> str:
    """计算现存文件的哈希；文件不存在时返回 None（由调用方解释）。"""
    try:
        h = hashlib_sha()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except FileNotFoundError:
        return None


def hashlib_sha():
    import hashlib

    return hashlib.sha256()


def _fsync_dir(dir_path: str) -> None:
    try:
        fd = os.open(dir_path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
