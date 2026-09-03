"""Base data structures and utility helpers for model providers."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

LOCAL_PREFIXES = ("lm_studio/", "ollama/")


@dataclass
class GenerationResult:
    """Result and telemetry of an LLM generation call."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0  # Non-reasoning completion tokens.
    thinking_tokens: int = 0
    total_tokens: int = 0
    total_time_ms: float | None = None  # None for local models
    tokens_per_second: float | None = None  # None for local models
    cost_usd: float | None = None
    finish_reason: str | None = None
    attempts: int = 1
    params_dropped: list[str] | None = None
    params_adjusted: bool = False
    max_tokens_effective: int | None = None

    @property
    def is_truncated(self) -> bool:
        return self.finish_reason == "length"

    @property
    def output_ratio(self) -> float:
        if self.total_tokens == 0:
            return 0.0
        return self.output_tokens / self.total_tokens

    @property
    def thinking_ratio(self) -> float:
        if self.total_tokens == 0:
            return 0.0
        return self.thinking_tokens / self.total_tokens

    def to_dict(self) -> dict:
        d: dict = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "total_tokens": self.total_tokens,
            "output_ratio": round(self.output_ratio, 4),
        }
        if self.finish_reason:
            d["finish_reason"] = self.finish_reason
        if self.total_time_ms is not None:
            d["total_time_ms"] = round(self.total_time_ms, 1)
        if self.tokens_per_second is not None:
            d["tokens_per_second"] = round(self.tokens_per_second, 2)
        if self.cost_usd is not None:
            d["cost_usd"] = round(self.cost_usd, 6)
        if self.attempts > 1:
            d["attempts"] = self.attempts
        if self.params_dropped:
            d["params_dropped"] = list(self.params_dropped)
        if self.params_adjusted and self.max_tokens_effective is not None:
            d["max_tokens_effective"] = self.max_tokens_effective
        return d


def _is_local(model_id: str) -> bool:
    return model_id.startswith(LOCAL_PREFIXES)


def is_local_api_base(api_base: str | None) -> bool:
    """True for local OpenAI-compatible endpoints: loopback, port 1234, or private LAN."""
    if not api_base:
        return False
    try:
        parts = urlsplit(api_base if "//" in api_base else f"http://{api_base}")
    except ValueError:
        return False
    host = (parts.hostname or "").lower().strip("[]")
    if host in ("127.0.0.1", "localhost", "::1"):
        return True
    try:
        if parts.port == 1234:
            return True
    except ValueError:
        pass
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(addr.is_private or addr.is_loopback or addr.is_link_local)


def _map_reasoning_effort(effort: str) -> str:
    effort_lower = effort.strip().lower()
    if effort_lower in ("max", "xhigh", "ultracode", "high"):
        return "high"
    elif effort_lower in ("medium", "mid"):
        return "medium"
    elif effort_lower in ("low", "min"):
        return "low"
    return effort_lower


def _usage_field(usage: Any, name: str) -> int:
    """Read a token count from a Usage object or plain dict."""
    if usage is None:
        return 0
    val = getattr(usage, name, None)
    if val is None and isinstance(usage, dict):
        val = usage.get(name)
    try:
        return int(val or 0)
    except (TypeError, ValueError):
        return 0


def _usage_thinking(usage: Any) -> int:
    if usage is None:
        return 0
    # 1. completion_tokens_details.reasoning_tokens or thinking_tokens
    details = getattr(usage, "completion_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
    if details:
        val = _usage_field(details, "reasoning_tokens")
        if val > 0:
            return val
        val = _usage_field(details, "thinking_tokens")
        if val > 0:
            return val

    # 2. Direct top-level fields on usage object or dict
    for key in ("reasoning_tokens", "thinking_tokens"):
        val = _usage_field(usage, key)
        if val > 0:
            return val

    # 3. output_token_details / output_tokens_details
    for field in ("output_token_details", "output_tokens_details"):
        out_details = getattr(usage, field, None)
        if out_details is None and isinstance(usage, dict):
            out_details = usage.get(field)
        if out_details:
            for key in ("reasoning_tokens", "thinking_tokens"):
                val = _usage_field(out_details, key)
                if val > 0:
                    return val

    # 4. Implicit reasoning tokens (total_tokens > prompt_tokens + completion_tokens)
    tot = _usage_field(usage, "total_tokens")
    inp = _usage_field(usage, "prompt_tokens")
    out = _usage_field(usage, "completion_tokens")
    if tot > (inp + out):
        return tot - (inp + out)

    return 0
