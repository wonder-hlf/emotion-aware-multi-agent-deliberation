"""OpenAI-compatible LLM client adapted from EnvScaler's API style."""

from __future__ import annotations

import os
import time
from typing import Optional

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

if load_dotenv is not None:
    load_dotenv()


DEFAULT_DEEPSEEK_BASE_URL = None


def _base_url(provider: str) -> str | None:
    if provider == "deepseek":
        value = (
            os.getenv("DEEPSEEK_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("OPENAI_API_BASE")
            or DEFAULT_DEEPSEEK_BASE_URL
        )
        return value.rstrip("/") if value else None
    return os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")


def _api_key(provider: str) -> str:
    if provider == "deepseek":
        return os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY") or "EMPTY"
    return os.getenv("OPENAI_API_KEY", "")


def is_llm_available(provider: str = "deepseek") -> tuple[bool, str]:
    if OpenAI is None:
        return False, "未安装 openai 包，请先运行 pip install -r requirements.txt"
    if not _api_key(provider) or _api_key(provider) == "EMPTY":
        key_name = "DEEPSEEK_API_KEY" if provider == "deepseek" else "OPENAI_API_KEY"
        return False, f"未配置 {key_name}"
    if not _base_url(provider) and provider != "openai":
        return False, "未配置模型服务 base_url"
    return True, "可用"


def llm_inference(
    messages: list[dict],
    provider: str = "deepseek",
    model: str = "deepseek-chat",
    temperature: Optional[float] = 0.7,
    max_tokens: Optional[int] = 800,
    stop_strs: Optional[list[str]] = None,
    max_retries: int = 3,
) -> str:
    """Call an OpenAI-compatible chat completion endpoint with retries.

    The default provider uses DeepSeek's OpenAI-compatible endpoint unless
    environment variables override it.
    """
    ok, reason = is_llm_available(provider)
    if not ok:
        raise RuntimeError(reason)

    timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "180"))
    client = OpenAI(api_key=_api_key(provider), base_url=_base_url(provider), timeout=timeout)

    kwargs = {}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if stop_strs is not None:
        kwargs["stop"] = stop_strs

    last_error: Exception | None = None
    for retry in range(max_retries):
        try:
            response = client.chat.completions.create(model=model, messages=messages, **kwargs)
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:  # pragma: no cover - network path
            last_error = exc
            time.sleep((retry + 1) * 2)

    raise RuntimeError(f"LLM API调用失败：{last_error}")
