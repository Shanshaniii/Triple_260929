#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""读取本目录的模型端点配置，调用 Ollama 或兼容接口并返回原文。

此模块只负责真实模型请求；实体、关系和证据的校验由后续模块处理。
"""

from __future__ import annotations

import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

try:
    import yaml  # PyYAML
except ImportError:  # pragma: no cover
    yaml = None

try:
    from json_repair import is_json_balanced
except ImportError:  # pragma: no cover
    def is_json_balanced(text: str) -> bool:  # type: ignore
        return False


DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "configs", "llm_endpoint.yaml"
)

# 与 10 家 FRZ 对齐的默认调用参数（46 号 A1 / prompt_v4 提示）
# F12: 默认 8000（Wave0 实测 2000→parse fail ~50%，8000→4.8%）；yaml 可覆盖
DEFAULT_NUM_PREDICT = 8000
DEFAULT_MAX_CHARS = 2000
DEFAULT_TIMEOUT_SEC = 600
DEFAULT_TEMPERATURE = 0.0
DEFAULT_RETRY_MAX = 3
# T1-7-01：截断专用重试的 num_predict 上限
NUM_PREDICT_TRUNCATION_CAP = 16000


@dataclass
class EndpointConfig:
    """configs/llm_endpoint.yaml 的强类型视图（46 号 A1 模板字段）。"""

    kind: str = "ollama"            # ollama | openai_compat
    base_url: str = ""              # 必填（方案 A）；方案 C 由执行方填写
    model: str = "qwen3.6:27b"
    api_key: str = ""
    num_predict: int = DEFAULT_NUM_PREDICT
    max_chars: int = DEFAULT_MAX_CHARS
    timeout_sec: int = DEFAULT_TIMEOUT_SEC
    temperature: float = DEFAULT_TEMPERATURE
    think: bool = False
    stream: bool = True
    retry_max: int = DEFAULT_RETRY_MAX
    raw: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.kind not in ("ollama", "openai_compat"):
            raise ValueError(f"kind 必须是 ollama|openai_compat，得到: {self.kind!r}")
        if not self.base_url:
            raise ValueError(
                "base_url 为空：请按 46 号 A1 方案 A 填写 configs/llm_endpoint.yaml，"
                "或由有 LLM 的执行方按方案 C 填入后运行。禁止用规则兜底代替 LLM。"
            )
        if not self.model:
            raise ValueError("model 不能为空")
        if self.kind == "openai_compat" and not self.api_key:
            raise ValueError("openai_compat 需要 api_key")


def _load_yaml(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("需要 PyYAML：pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件必须是 mapping: {path}")
    return data


def load_endpoint(path: Optional[str] = None) -> EndpointConfig:
    """读取 llm_endpoint.yaml → EndpointConfig（46 号 A1）。

    未提供的可选字段用 DEFAULT_*；未知字段保留在 cfg.raw。
    """
    cfg_path = path or os.environ.get("LLM_ENDPOINT_YAML") or DEFAULT_CONFIG_PATH
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"找不到 LLM 端点配置: {cfg_path}")
    data = _load_yaml(cfg_path)
    known = {
        "kind", "base_url", "model", "api_key",
        "num_predict", "max_chars", "timeout_sec", "temperature",
        "think", "stream", "retry_max",
    }
    cfg = EndpointConfig(
        kind=str(data.get("kind", "ollama")).strip() or "ollama",
        base_url=str(data.get("base_url", "") or "").strip(),
        model=str(data.get("model", "") or "").strip(),
        api_key=str(data.get("api_key", "") or "").strip(),
        num_predict=int(data.get("num_predict", DEFAULT_NUM_PREDICT)),
        max_chars=int(data.get("max_chars", DEFAULT_MAX_CHARS)),
        timeout_sec=int(data.get("timeout_sec", DEFAULT_TIMEOUT_SEC)),
        temperature=float(data.get("temperature", DEFAULT_TEMPERATURE)),
        think=bool(data.get("think", False)),
        stream=bool(data.get("stream", True)),
        retry_max=int(data.get("retry_max", DEFAULT_RETRY_MAX)),
        raw={k: v for k, v in data.items() if k not in known},
    )
    return cfg


class LLMClient:
    """真实 LLM 调用客户端。generate() 只返回模型原文字符串。

    - ollama:        POST {base_url}/api/generate
    - openai_compat: POST {base_url}/chat/completions
    失败重试 retry_max 次后抛出 RuntimeError；不返回占位文本。
    """

    def __init__(self, cfg: EndpointConfig):
        cfg.validate()
        self.cfg = cfg

    @classmethod
    def from_config(cls, cfg: EndpointConfig) -> "LLMClient":
        return cls(cfg)

    @classmethod
    def from_yaml(cls, path: Optional[str] = None) -> "LLMClient":
        return cls(load_endpoint(path))

    # ---- public ----

    def generate(
        self,
        prompt: str,
        num_predict_override: Optional[int] = None,
        temperature_override: Optional[float] = None,
    ) -> str:
        """同步调用一次生成，返回模型文本。禁止返回 mock 结果。

        num_predict_override：截断专用重试（T1-7-01），临时覆盖本次 num_predict。
        temperature_override：A1 短 body 特殊文本策略，临时覆盖 temperature。
        重试面覆盖网络错误 / IncompleteRead / JSON 解析失败 / 空响应。
        """
        if not prompt or not prompt.strip():
            raise ValueError("prompt 为空，拒绝调用")
        last_err: Optional[BaseException] = None
        for attempt in range(1, self.cfg.retry_max + 1):
            try:
                if self.cfg.kind == "ollama":
                    return self._generate_ollama(
                        prompt, num_predict_override, temperature_override
                    )
                return self._generate_openai_compat(
                    prompt, num_predict_override, temperature_override
                )
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                TimeoutError,
                OSError,
                http.client.IncompleteRead,
                json.JSONDecodeError,
                RuntimeError,  # 空响应 / openai 响应结构异常
            ) as e:
                last_err = e
                # 指数退避，避免打爆端点
                time.sleep(min(2 ** attempt, 15))
        raise RuntimeError(
            f"LLM 调用失败（kind={self.cfg.kind}, model={self.cfg.model}, "
            f"重试 {self.cfg.retry_max} 次）: {last_err}"
        )

    # ---- impl ----

    def _generate_ollama(
        self,
        prompt: str,
        num_predict_override: Optional[int] = None,
        temperature_override: Optional[float] = None,
    ) -> str:
        url = self.cfg.base_url.rstrip("/") + "/api/generate"
        num_predict = num_predict_override or self.cfg.num_predict
        temperature = (
            self.cfg.temperature
            if temperature_override is None
            else float(temperature_override)
        )
        payload = {
            "model": self.cfg.model,
            "prompt": prompt,
            "stream": self.cfg.stream,
            "think": self.cfg.think,
            "options": {
                "num_predict": num_predict,
                "temperature": temperature,
            },
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_sec) as resp:
            if self.cfg.stream:
                # C1 流式早停：按 NDJSON 行增量拼接；JSON 花括号平衡即停，
                # 不跑满 num_predict（根因是输出膨胀/复读，不是输入过长）。
                parts: list = []
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    obj = json.loads(line)  # JSONDecodeError → generate() 重试
                    parts.append(obj.get("response", ""))
                    if obj.get("done"):
                        break
                    joined = "".join(parts)
                    if is_json_balanced(joined):
                        break
                text = "".join(parts)
            else:
                raw = resp.read().decode("utf-8", errors="replace")
                obj = json.loads(raw)
                text = obj.get("response", "")
        if not (text or "").strip():
            raise RuntimeError("empty response")  # T1-7-01：空响应纳入重试
        return text

    def _generate_openai_compat(
        self,
        prompt: str,
        num_predict_override: Optional[int] = None,
        temperature_override: Optional[float] = None,
    ) -> str:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        num_predict = num_predict_override or self.cfg.num_predict
        temperature = (
            self.cfg.temperature
            if temperature_override is None
            else float(temperature_override)
        )
        payload = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": num_predict,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_sec) as resp:
            obj = json.loads(resp.read().decode("utf-8", errors="replace"))
        try:
            text = obj["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"openai_compat 响应结构异常: {e}; keys={list(obj)[:8]}") from e
        if not text.strip():
            raise RuntimeError("empty response")  # T1-7-01：空响应纳入重试
        return text


def main(argv=None) -> int:
    """CLI 自检：打印端点配置摘要，并可选发一条探活请求。"""
    import argparse

    ap = argparse.ArgumentParser(description="llm_client 端点配置加载 / 探活（46 号 A1）")
    ap.add_argument("--config", default=None, help="llm_endpoint.yaml 路径")
    ap.add_argument("--ping", action="store_true", help="发送最小探活 prompt（真实调用）")
    args = ap.parse_args(argv)

    cfg = load_endpoint(args.config)
    print(f"kind={cfg.kind} base_url={cfg.base_url!r} model={cfg.model!r} "
          f"num_predict={cfg.num_predict} max_chars={cfg.max_chars}")
    if not cfg.base_url:
        print("[A1] base_url 为空：方案 C 待执行方填写；方案 A 需总控/用户提供端点。", file=sys.stderr)
        return 2
    if args.ping:
        client = LLMClient.from_config(cfg)
        t0 = time.time()
        text = client.generate("只回复两个字：正常")
        print(f"[ping] elapsed={time.time()-t0:.2f}s chars={len(text)} reply={text[:80]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
