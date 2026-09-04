"""JSON response parsing, config persistence, and model name normalization."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from ..logging_utils import get_logger
from .judge import (
    VerifierConfig,
    VerifierEndpointConfig,
)

log = get_logger("llm_verifier")

KNOWN_LITELLM_PROVIDERS = (
    "openai/",
    "anthropic/",
    "gemini/",
    "google/",
    "vertex_ai/",
    "azure/",
    "bedrock/",
    "ollama/",
    "lm_studio/",
    "together_ai/",
    "groq/",
    "mistral/",
    "cohere/",
    "perplexity/",
    "fireworks_ai/",
    "deepseek/",
    "openrouter/",
    "xai/",
    "cloudflare/",
    "anyscale/",
    "replicate/",
    "huggingface/",
    "vllm/",
    "sagemaker/",
    "watsonx/",
)


def _normalize_model_for_litellm(model_id: str, api_base: str | None = None) -> str:
    """Ensure custom OpenAI-compatible endpoints route cleanly in LiteLLM."""
    m = (model_id or "").strip()
    if not m:
        return m
    if m.startswith("openai/"):
        return m
    if api_base:
        return f"openai/{m}"
    if any(m.startswith(p) for p in KNOWN_LITELLM_PROVIDERS):
        return m
    return f"openai/{m}"


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "yes", "1"):
            return True
        if v in ("false", "no", "0", ""):
            return False
    return None


def _parse_judge_json(response_text: str) -> dict[str, Any] | None:
    """Extract and parse JSON payload from the LLM Judge's response."""
    text = response_text.strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, ValueError):
        pass

    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if m:
        try:
            data = json.loads(m.group(1).strip())
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, ValueError):
            pass

    depth = 0
    start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    snippet = text[start : i + 1]
                    try:
                        data = json.loads(snippet)
                        if isinstance(data, dict):
                            return data
                    except (json.JSONDecodeError, ValueError):
                        pass
                    start = None
    return None


def _get_path_cls() -> Any:
    mod = sys.modules.get("lite_bench.llm_verifier")
    if mod and hasattr(mod, "Path"):
        return mod.Path
    return Path


def load_saved_verifier_config(config_path: str | Path = "results/verifier_config.json") -> VerifierConfig:
    """Load saved verifier configuration from results directory if present."""
    p = _get_path_cls()(config_path)
    if p.exists():
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)

            def _endpoint(raw: dict, defaults: VerifierEndpointConfig) -> VerifierEndpointConfig:
                extra = raw.get("extra_params", {})

                def _num(value: Any, cast, fallback: Any) -> Any:
                    if value is None:
                        return fallback
                    try:
                        return cast(value)
                    except (TypeError, ValueError):
                        return fallback

                return VerifierEndpointConfig(
                    model=raw.get("model", defaults.model),
                    api_base=raw.get("api_base"),
                    api_key_env=raw.get("api_key_env", defaults.api_key_env),
                    temperature=_num(
                        raw.get("temperature", defaults.temperature), float, defaults.temperature
                    ),
                    max_tokens=_num(
                        raw.get("max_tokens", defaults.max_tokens), int, defaults.max_tokens
                    ),
                    thinking=(
                        raw.get("thinking", defaults.thinking)
                        if raw.get("thinking", defaults.thinking) is not None
                        else None
                    ),
                    extra_params=dict(extra) if isinstance(extra, dict) else {},
                )

            primary = _endpoint(data.get("primary", {}), VerifierEndpointConfig())
            fallback = None
            if data.get("fallback") and data["fallback"].get("model"):
                fallback = _endpoint(data["fallback"], VerifierEndpointConfig())
            try:
                max_retries = int(data.get("max_retries", VerifierConfig.max_retries))
            except (TypeError, ValueError):
                max_retries = VerifierConfig.max_retries
            try:
                timeout = int(data.get("timeout", VerifierConfig.timeout))
            except (TypeError, ValueError):
                timeout = VerifierConfig.timeout
            return VerifierConfig(
                primary=primary,
                fallback=fallback,
                timeout=timeout,
                max_retries=max(0, max_retries),
                enabled=bool(data.get("enabled", VerifierConfig.enabled)),
            )
        except Exception as e:
            log.warning(f"Failed to load saved verifier config from {p}: {e}")
    return VerifierConfig()


def save_verifier_config(config: VerifierConfig, config_path: str | Path = "results/verifier_config.json") -> None:
    """Persist judge endpoint metadata to disk."""
    p = Path(config_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    def _payload_endpoint(ep: VerifierEndpointConfig) -> dict[str, Any]:
        return {
            "model": ep.model,
            "api_base": ep.api_base,
            "api_key_env": ep.api_key_env,
            "temperature": ep.temperature,
            "max_tokens": ep.max_tokens,
            "thinking": ep.thinking,
            "extra_params": ep.extra_params,
        }

    payload = {
        "primary": _payload_endpoint(config.primary),
        "fallback": _payload_endpoint(config.fallback) if config.fallback and config.fallback.model else None,
        "timeout": config.timeout,
        "max_retries": config.max_retries,
        "enabled": config.enabled,
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(p)
