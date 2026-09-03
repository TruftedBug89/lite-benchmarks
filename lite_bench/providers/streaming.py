"""Adaptive streaming generation, mid-stream cut recovery, and continuation."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import litellm

from ..logging_utils import get_logger
from .base import _usage_field, _usage_thinking
from .effort import _lower_effort_kwarg
from .resilience import (
    _PARAM_ERROR_HINTS,
    _log_dropped_params,
    _redact_exception,
)

log = get_logger("providers")

_stream_first_models: set[str] = set()
_stream_first_lock = threading.Lock()

_CONTINUE_PROMPT = (
    "Your previous response was cut off by a technical limit. Continue "
    "exactly where you left off: no preamble, no repetition, no apology — "
    "resume mid-sentence if that is where it stopped, and complete the "
    "response."
)

_MAX_STREAM_CONTINUATIONS = 3
_MIN_CONTINUE_BUDGET = 256


def _stream_once(
    kwargs: dict[str, Any],
    messages: list[dict[str, Any]],
    dropped_out: list[str],
    on_token: Callable[[str], None] | None = None,
) -> tuple[str, str | None, Any, bool]:
    """One streaming request. Returns (text, finish_reason, usage, was_cut)."""
    pieces: list[str] = []
    reasoning_pieces: list[str] = []
    finish: str | None = None
    usage: Any = None

    def _augment_usage_thinking() -> None:
        nonlocal usage
        approx = 0
        if reasoning_pieces:
            approx = max(1, int(len("".join(reasoning_pieces).split()) * 1.33))
        combined = "".join(pieces)
        if "<think>" in combined and "</think>" in combined:
            think_part = combined.split("</think>")[0].split("<think>")[-1]
            approx = max(approx, max(1, int(len(think_part.split()) * 1.33)))
        if approx > 0:
            if usage is None:
                usage = {"reasoning_tokens": approx}
            elif isinstance(usage, dict):
                cur = usage.get("reasoning_tokens") or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                if not cur:
                    usage["reasoning_tokens"] = approx
            else:
                det = getattr(usage, "completion_tokens_details", None)
                cur = getattr(det, "reasoning_tokens", None) or getattr(usage, "reasoning_tokens", None)
                if not cur:
                    try:
                        usage.reasoning_tokens = approx
                    except Exception:
                        pass

    def _consume(stream: Any) -> None:
        nonlocal finish, usage
        for chunk in stream:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is None and isinstance(chunk, dict):
                chunk_usage = chunk.get("usage")
            if chunk_usage:
                usage = chunk_usage
            choices = getattr(chunk, "choices", None)
            if choices is None and isinstance(chunk, dict):
                choices = chunk.get("choices")
            if not choices:
                continue
            choice = choices[0]
            delta = getattr(choice, "delta", None)
            if delta is None and isinstance(choice, dict):
                delta = choice.get("delta")
            content = getattr(delta, "content", None)
            if content is None and isinstance(delta, dict):
                content = delta.get("content")
            if isinstance(content, str) and content:
                pieces.append(content)
                if on_token:
                    try:
                        on_token(content)
                    except Exception:
                        pass
            # Reasoning models (e.g. LFM, DeepSeek-R1) stream their thinking
            # via delta.reasoning_content. Forward it to on_token so the live
            # visualizer shows the thinking process in real time.
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning is None and isinstance(delta, dict):
                reasoning = delta.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                reasoning_pieces.append(reasoning)
                if on_token:
                    try:
                        # Second positional arg marks this as a thinking token so
                        # the live visualizer can render it in a separate pane.
                        on_token(reasoning, True)
                    except Exception:
                        pass
            fr = getattr(choice, "finish_reason", None)
            if fr is None and isinstance(choice, dict):
                fr = choice.get("finish_reason")
            if fr:
                finish = str(fr).lower()

    try:
        stream = litellm.completion(
            **{**kwargs, "messages": messages, "stream": True,
               "stream_options": {"include_usage": True}}
        )
        _consume(stream)
        _augment_usage_thinking()
        return "".join(pieces), finish, usage, False
    except Exception as e:
        if pieces:
            return "".join(pieces), None, usage, True
        msg = str(e).lower()
        if any(h in msg for h in _PARAM_ERROR_HINTS):
            model_key = str(kwargs.get("model", ""))
            if "reasoning_effort" in kwargs and ("reasoning" in msg or "reasoning_effort" in msg):
                while True:
                    if not _lower_effort_kwarg(kwargs, model_key, dropped_out):
                        kwargs.pop("reasoning_effort", None)
                        dropped_out.append("reasoning_effort")
                        break
                    try:
                        stream = litellm.completion(
                            **{**kwargs, "messages": messages, "stream": True,
                               "stream_options": {"include_usage": True}}
                        )
                        _consume(stream)
                        return "".join(pieces), finish, usage, False
                    except Exception as e_step:
                        if pieces:
                            return "".join(pieces), None, usage, True
                        e = e_step
                        msg = str(e).lower()
                        if not any(h in msg for h in _PARAM_ERROR_HINTS):
                            raise
                        if not ("reasoning" in msg or "reasoning_effort" in msg):
                            break
            core_keys = {"model", "messages", "api_key", "api_base", "timeout",
                         "num_retries", "stream", "stream_options"}
            for key in [k for k in kwargs if k not in core_keys and k.lower() in msg]:
                kwargs.pop(key, None)
                dropped_out.append(key)
            if not dropped_out:
                for fallback_key in ("reasoning_effort", "temperature"):
                    if fallback_key in kwargs:
                        kwargs.pop(fallback_key, None)
                        dropped_out.append(fallback_key)
                        break
            try:
                stream = litellm.completion(
                    **{**kwargs, "messages": messages, "stream": True,
                       "stream_options": {"include_usage": True}}
                )
                _consume(stream)
                return "".join(pieces), finish, usage, False
            except Exception:
                if pieces:
                    return "".join(pieces), None, usage, True
                raise
        raise


def _streaming_completion_with_continue(
    kwargs: dict[str, Any],
    on_token: Callable[[str], None] | None = None,
) -> tuple[str, str | None, Any, int]:
    """Complete a request via streaming, surviving per-request time limits."""
    base_messages: list[dict[str, Any]] = list(kwargs.get("messages") or [])
    budget = int(kwargs.get("max_tokens") or kwargs.get("max_completion_tokens") or 0)
    dropped: list[str] = []

    texts: list[str] = []
    accumulated = ""
    input_tokens = completion_tokens = thinking_tokens = 0
    finish: str | None = None
    continuations = 0

    for segment in range(_MAX_STREAM_CONTINUATIONS + 1):
        if segment == 0:
            msgs = base_messages
        else:
            msgs = base_messages + [
                {"role": "assistant", "content": accumulated},
                {"role": "user", "content": _CONTINUE_PROMPT},
            ]
            remaining = budget - completion_tokens
            if remaining < _MIN_CONTINUE_BUDGET:
                finish = "length"
                break
            seg_kwargs = dict(kwargs)
            if "max_tokens" in seg_kwargs:
                seg_kwargs["max_tokens"] = remaining
            elif "max_completion_tokens" in seg_kwargs:
                seg_kwargs["max_completion_tokens"] = remaining
            kwargs = seg_kwargs

        try:
            text, seg_finish, seg_usage, was_cut = _stream_once(
                kwargs, msgs, dropped, on_token
            )
        except Exception as e:
            raise _redact_exception(e, str(kwargs.get("api_key") or "")) from None
        texts.append(text)
        accumulated = "".join(texts)
        if seg_usage is not None:
            if segment == 0:
                input_tokens += _usage_field(seg_usage, "prompt_tokens")
            completion_tokens += _usage_field(seg_usage, "completion_tokens")
            thinking_tokens += _usage_thinking(seg_usage)
        finish = seg_finish or finish
        if not was_cut or finish:
            break
        continuations += 1
        log.info(
            f"stream continue model={kwargs.get('model')}: cut mid-generation "
            f"after {len(accumulated)} chars; continuing (attempt {continuations}/"
            f"{_MAX_STREAM_CONTINUATIONS})"
        )

    if dropped:
        _log_dropped_params(str(kwargs.get("model", "")), dropped)
    if accumulated and finish is None and continuations >= _MAX_STREAM_CONTINUATIONS:
        finish = "length"
    usage_totals = {
        "prompt_tokens": input_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": thinking_tokens,
        "dropped": dropped,
    }
    return accumulated, finish, usage_totals, max(0, len(texts) - 1)
