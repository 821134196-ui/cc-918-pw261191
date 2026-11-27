"""可插拔的本地模型后端。

内置两个确定性 stub 模型，使整套系统可以离线运行、测试可复现。
真实本地模型（Ollama / llama.cpp 等）只需实现 ModelBackend 协议并注册。

注意 model_version 是世代身份的一部分：换权重/换标签必须换版本号，
系统据此把新旧两代结果隔离到不同世代，而不是混在一份输出里。
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from typing import Callable, Dict, Protocol, runtime_checkable


@runtime_checkable
class ModelBackend(Protocol):
    model_id: str
    model_version: str

    def generate(self, text: str) -> str: ...


class StubModel:
    """确定性离线模型，两个 flavor 模拟两代不同模型。

    输出完全由 (模型版本, 输入文本) 决定，便于测试交叉校验。
    """

    model_id = "stub"

    def __init__(self, flavor: str):
        if flavor not in ("v1", "v2"):
            raise ValueError(f"未知 stub 模型代次：{flavor}")
        self.flavor = flavor
        self.model_version = f"stub-{flavor}-1.0"

    def generate(self, text: str) -> str:
        digest = hashlib.sha256(
            (self.model_version + "|" + text).encode("utf-8")
        ).hexdigest()[:12]
        if self.flavor == "v1":
            return f"[stub-v1:{digest}] {text[:40]}"
        return f"⟨stub-v2 {digest}⟩ {len(text)} 字 :: {text[:40]}"


class OllamaBackend:
    """通过本地 Ollama HTTP 接口调用的真实小模型。

    模型版本取 /api/show 返回的 digest，权重一变 digest 就变，
    世代身份随之变化，无需人工记得改版本号。
    """

    def __init__(self, model: str, host: str | None = None, timeout: float = 60.0):
        self.model = model
        self.host = host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        self.timeout = timeout
        self.model_id = f"ollama:{model}"
        self.model_version = self._read_version()

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.host + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _read_version(self) -> str:
        try:
            info = self._post("/api/show", {"model": self.model})
        except Exception as exc:  # noqa: BLE001 - 统一转成可读错误
            raise RuntimeError(
                f"无法连接本地 Ollama（{self.host}）读取模型 {self.model} 版本：{exc}"
            ) from exc
        digest = info.get("digest") or info.get("modified_at") or "unknown"
        return f"ollama-{digest[:24]}"

    def generate(self, text: str) -> str:
        result = self._post(
            "/api/generate", {"model": self.model, "prompt": text, "stream": False}
        )
        output = result.get("response")
        if not isinstance(output, str) or not output:
            raise RuntimeError(f"Ollama 返回了空输出：{result!r}")
        return output


# 名称 -> 工厂。stub 永远可用；ollama 在调用时才连接，注册不依赖服务在线。
_REGISTRY: Dict[str, Callable[..., ModelBackend]] = {
    "stub-v1": lambda **_: StubModel("v1"),
    "stub-v2": lambda **_: StubModel("v2"),
}


def register_backend(name: str, factory: Callable[..., ModelBackend]) -> None:
    _REGISTRY[name] = factory


def get_backend(name: str, **opts) -> ModelBackend:
    if name in _REGISTRY:
        return _REGISTRY[name](**opts)
    if name.startswith("ollama:"):
        return OllamaBackend(name.split(":", 1)[1], **opts)
    raise KeyError(
        f"未知模型 {name!r}，可选：{', '.join(available_backends())}（或 ollama:<模型名>）"
    )


def available_backends() -> list[str]:
    return sorted(_REGISTRY.keys()) + ["ollama:<模型名>"]
