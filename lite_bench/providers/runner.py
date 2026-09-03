"""Unified model generation runner coordinating litellm with resilience fallbacks."""

from __future__ import annotations

import os
import time
import warnings
from collections.abc import Callable
from typing import Any

import litellm
from rich.console import Console

from ..config import ModelConfig, Settings
from ..logging_utils import get_logger, scrub
from .base import (
    GenerationResult,
    _is_local,
    _map_reasoning_effort,
    _usage_field,
    _usage_thinking,
)
from .effort import (
    _canonical_effort,
    _effort_lock,
    _effort_overrides,
)
from .resilience import (
    _is_midstream_cut,
    _redact_exception,
    _warned_keys_lock,
    _warned_missing_keys,
)
from .streaming import (
    _stream_first_lock,
    _stream_first_models,
    _streaming_completion_with_continue,
)
from .token_budget import (
    _completion_with_fallback,
    _max_tokens_lock,
    _max_tokens_overrides,
)

console = Console()
log = get_logger("providers")

litellm.suppress_debug_info = True
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")


def generate(
    model: ModelConfig | str,
    prompt: str,
    settings: Settings,
    on_token: Callable[..., None] | None = None,
) -> GenerationResult:
    """Call any LiteLLM-supported model with full telemetry and resilience."""
    if isinstance(model, ModelConfig):
        model_id = model.id
        thinking_effort = model.thinking_effort
        max_tokens = model.max_tokens or settings.max_tokens
        extra_params = model.extra_params
        api_base = model.api_base
        api_key_env = model.api_key_env
    else:
        model_id = model
        thinking_effort = None
        max_tokens = settings.max_tokens
        extra_params = {}
        api_base = None
        api_key_env = None

    local = _is_local(model_id)
    clean_base = api_base.strip().rstrip("/") if api_base else None
    from ..verifier import _normalize_model_for_litellm

    litellm_model = _normalize_model_for_litellm(model_id, clean_base)

    params_adjusted = False
    max_tokens_effective: int | None = None
    with _max_tokens_lock:
        if litellm_model in _max_tokens_overrides:
            max_tokens = _max_tokens_overrides[litellm_model]
            params_adjusted = True
            max_tokens_effective = max_tokens

    kwargs: dict[str, Any] = {
        "model": litellm_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": settings.temperature,
        "max_tokens": max_tokens,
        "timeout": settings.request_timeout,
        "num_retries": 0,
    }

    if local:
        # Benchmark-standard sampling for local models: greedy decoding
        # (temperature=0) exactly like lm-evaluation-harness / academic evals,
        # regardless of whatever temperature/top_p the LM Studio UI preset
        # has configured. Sending temperature=0 explicitly overrides the
        # app-side preset per OpenAI-compatible semantics.
        kwargs["temperature"] = 0.0
        kwargs["top_p"] = 1.0
        # No system message: benchmark prompts are self-contained user turns.
        # LM Studio only injects its own system prompt if the app-side
        # "default system prompt" preset is enabled AND the request contains
        # no explicit system message; sending an explicit empty system turn
        # suppresses that injection so nothing from the LM Studio UI leaks in.
        if not any(m.get("role") == "system" for m in kwargs["messages"]):
            kwargs["messages"] = [{"role": "system", "content": ""}] + kwargs["messages"]

    if clean_base:
        kwargs["api_base"] = clean_base

    api_key: str | None = None
    if api_key_env:
        api_key = os.environ.get(api_key_env, "").strip() or None
        if not api_key:
            warn_key = (model_id, api_key_env)
            with _warned_keys_lock:
                already_warned = warn_key in _warned_missing_keys
                if not already_warned:
                    _warned_missing_keys.add(warn_key)
            if not already_warned:
                console.print(
                    f"[yellow]Warning: '{api_key_env}' is not set. "
                    f"Set via PowerShell: $env:{api_key_env}='your_key'[/yellow]"
                )

    if local:
        kwargs["api_key"] = "dummy"
    elif api_key:
        kwargs["api_key"] = api_key

    if extra_params:
        for k, v in extra_params.items():
            if k not in ("model", "messages", "api_base", "api_key", "timeout", "concurrency"):
                kwargs[k] = v

    effort_pre_note: str | None = None
    with _effort_lock:
        effort_override = _effort_overrides.get(litellm_model)

    if effort_override is not None:
        if effort_override:
            kwargs["reasoning_effort"] = _map_reasoning_effort(effort_override)
            if thinking_effort and _canonical_effort(thinking_effort) != _canonical_effort(effort_override):
                effort_pre_note = (
                    f"reasoning_effort:{_canonical_effort(thinking_effort)}->"
                    f"{_canonical_effort(effort_override)}"
                )
        else:
            kwargs.pop("reasoning_effort", None)
            if thinking_effort:
                effort_pre_note = f"reasoning_effort:{_canonical_effort(thinking_effort)}->dropped"
    elif thinking_effort is not None:
        kwargs["reasoning_effort"] = _map_reasoning_effort(str(thinking_effort))
    else:
        # User invariant: always use max reasoning on all AIs
        kwargs["reasoning_effort"] = _map_reasoning_effort("max")

    with _stream_first_lock:
        stream_first = (
            litellm_model in _stream_first_models
            or ("concurrency" in extra_params and extra_params.get("stream") is True)
            or callable(on_token)
        )

    start = time.perf_counter()
    resp: Any = None
    stream_usage: dict[str, Any] | None = None
    dropped_params: list[str] = []
    attempts = 1
    text = ""
    finish_reason: str | None = None
    stream_continuations = 0

    if stream_first:
        text, finish_reason, stream_usage, stream_continuations = (
            _streaming_completion_with_continue(kwargs, on_token=on_token)
        )
        dropped_params = list(stream_usage.get("dropped") or [])
        attempts = 1 + stream_continuations
        with _stream_first_lock:
            _stream_first_models.add(litellm_model)
    else:
        try:
            resp, dropped_params, effective_max = _completion_with_fallback(kwargs)
            if effective_max is not None:
                params_adjusted = True
                max_tokens_effective = effective_max
        except Exception as e:
            if _is_midstream_cut(e):
                log.warning(
                    f"Model {litellm_model} cut mid-generation on non-streaming path "
                    f"({scrub(str(e))}); falling back to streaming recovery and marking "
                    f"stream-first for subsequent questions"
                )
                with _stream_first_lock:
                    _stream_first_models.add(litellm_model)
                text, finish_reason, stream_usage, stream_continuations = (
                    _streaming_completion_with_continue(kwargs, on_token=on_token)
                )
                dropped_params = list(stream_usage.get("dropped") or [])
                attempts = 1 + stream_continuations
            else:
                raise _redact_exception(e, str(kwargs.get("api_key") or "")) from None

        if resp is not None:
            choices = getattr(resp, "choices", None)
            if not choices:
                raise RuntimeError("LiteLLM returned no choices")
            choice = choices[0]
            message = getattr(choice, "message", None)
            content = getattr(message, "content", None)
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason is not None:
                finish_reason = str(finish_reason).lower()
            text = content or ""

    if not text.strip():
        if finish_reason == "length":
            double_max = max_tokens * 2
            log.warning(
                f"Model {litellm_model} returned empty content with finish_reason='length' "
                f"(thinking exhausted max_tokens={max_tokens}); retrying with max_tokens={double_max}"
            )
            retry_kwargs = dict(kwargs)
            if "max_tokens" in retry_kwargs:
                retry_kwargs["max_tokens"] = double_max
            else:
                retry_kwargs["max_completion_tokens"] = double_max
            try:
                if stream_first:
                    text2, finish2, usage2, segs2 = _streaming_completion_with_continue(
                        retry_kwargs, on_token=on_token
                    )
                    stream_usage = usage2
                    finish_reason = finish2
                    text = text2
                    attempts = 2 + segs2
                else:
                    resp2, dropped2, eff2 = _completion_with_fallback(retry_kwargs)
                    if eff2 is not None:
                        params_adjusted = True
                        max_tokens_effective = eff2
                    if dropped2:
                        dropped_params.extend(dropped2)
                    choice2 = resp2.choices[0]
                    text = getattr(choice2.message, "content", None) or ""
                    finish_reason = getattr(choice2, "finish_reason", None)
                    if finish_reason is not None:
                        finish_reason = str(finish_reason).lower()
                    resp = resp2
                    attempts = 2
            except Exception as e_retry:
                raise _redact_exception(e_retry, str(api_key) if api_key else "") from None

            if not text.strip() and finish_reason == "length":
                raise RuntimeError("truncated: no content generated")

        if not text.strip():
            reason = f" (finish_reason={finish_reason})" if finish_reason else ""
            raise RuntimeError(f"LiteLLM returned empty completion{reason}")

    elapsed_ms = (time.perf_counter() - start) * 1000.0

    if stream_usage is not None:
        input_tokens = int(stream_usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(stream_usage.get("completion_tokens", 0) or 0)
        thinking_tokens = int(stream_usage.get("reasoning_tokens", 0) or 0)
    else:
        usage = getattr(resp, "usage", None)
        input_tokens = int(_usage_field(usage, "prompt_tokens"))
        completion_tokens = int(_usage_field(usage, "completion_tokens"))
        thinking_tokens = int(_usage_thinking(usage))

    if thinking_tokens == 0 and "<think>" in text and "</think>" in text:
        think_part = text.split("</think>")[0].split("<think>")[-1]
        thinking_tokens = max(1, int(len(think_part.split()) * 1.33))

    if thinking_tokens and thinking_tokens <= completion_tokens:
        output_tokens = completion_tokens - thinking_tokens
    else:
        output_tokens = completion_tokens
    total_tokens = input_tokens + completion_tokens

    tps = round(completion_tokens / (elapsed_ms / 1000.0), 1) if elapsed_ms > 0 and completion_tokens > 0 else None
    cost: float | None = None
    if not local and resp is not None:
        try:
            raw_cost = litellm.completion_cost(completion_response=resp)
            cost = float(raw_cost) if raw_cost is not None else None
        except Exception:
            pass

    all_dropped = ([effort_pre_note] if effort_pre_note else []) + list(dropped_params or [])

    return GenerationResult(
        text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
        total_tokens=total_tokens,
        total_time_ms=elapsed_ms,
        tokens_per_second=tps,
        cost_usd=cost,
        finish_reason=finish_reason,
        attempts=attempts,
        params_dropped=all_dropped or None,
        params_adjusted=params_adjusted,
        max_tokens_effective=max_tokens_effective if params_adjusted else None,
    )
