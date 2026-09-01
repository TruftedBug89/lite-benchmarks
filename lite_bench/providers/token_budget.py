"""Context-overflow budget adjustments and parameter fallback completion."""

from __future__ import annotations

import threading
from typing import Any

import litellm
from rich.console import Console

from ..logging_utils import get_logger
from .effort import _lower_effort_kwarg
from .resilience import (
    _COMPLETION_OVERFLOW_HINTS,
    _PARAM_ERROR_HINTS,
    _PROMPT_OVERFLOW_HINTS,
    _log_dropped_params,
    _redact_exception,
)

console = Console()
log = get_logger("providers")

_max_tokens_overrides: dict[str, int] = {}
_max_tokens_lock = threading.Lock()


def _completion_with_fallback(kwargs: dict[str, Any]) -> tuple[Any, list[str], int | None]:
    """Call litellm.completion with visible fallbacks for parameter and context-overflow errors."""
    api_key = kwargs.get("api_key")
    model_key = str(kwargs.get("model", ""))

    def _sanitize(exc: Exception) -> Exception:
        return _redact_exception(exc, str(api_key) if api_key else "")

    def _current_max() -> int:
        return int(kwargs.get("max_tokens") or kwargs.get("max_completion_tokens") or 0)

    def _set_max(value: int) -> None:
        if "max_tokens" in kwargs:
            kwargs["max_tokens"] = value
        else:
            kwargs["max_completion_tokens"] = value

    try:
        return litellm.completion(**kwargs), [], None
    except Exception as e:
        msg = str(e).lower()
        if any(h in msg for h in _PROMPT_OVERFLOW_HINTS):
            raise _sanitize(e) from None
        if any(h in msg for h in _COMPLETION_OVERFLOW_HINTS):
            curr_max = _current_max()
            if curr_max > 512:
                clamped_max = max(512, int(curr_max * 0.5))
                _set_max(clamped_max)
                with _max_tokens_lock:
                    _max_tokens_overrides[model_key] = clamped_max
                console.print(
                    f"[yellow]Context size exceeded; clamping max_tokens to "
                    f"{clamped_max} for the rest of this model's run and retrying.[/yellow]"
                )
                log.warning(
                    f"Context size exceeded for {model_key}; clamped max_tokens "
                    f"to {clamped_max} (persisted for subsequent questions)"
                )
                try:
                    return litellm.completion(**kwargs), [f"max_tokens->{clamped_max}"], clamped_max
                except Exception as e_ctx:
                    raise _sanitize(e_ctx) from None
        if not any(hint in msg for hint in _PARAM_ERROR_HINTS):
            raise _sanitize(e) from None

        dropped: list[str] = []
        if "reasoning_effort" in kwargs and ("reasoning" in msg or "reasoning_effort" in msg):
            while True:
                if not _lower_effort_kwarg(kwargs, model_key, dropped):
                    kwargs.pop("reasoning_effort", None)
                    dropped.append("reasoning_effort")
                    break
                try:
                    return litellm.completion(**kwargs), dropped, None
                except Exception as e_step:
                    e = e_step
                    msg = str(e).lower()
                    if not any(hint in msg for hint in _PARAM_ERROR_HINTS):
                        raise _sanitize(e) from None
                    if not ("reasoning" in msg or "reasoning_effort" in msg):
                        break
        if "temperature" in kwargs and "temperature" in msg:
            kwargs.pop("temperature", None)
            dropped.append("temperature")
        if "max_tokens" in kwargs and ("max_tokens" in msg or "max_completion_tokens" in msg):
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
            dropped.append("max_tokens->max_completion_tokens")
        if not dropped:
            core_keys = {"model", "messages", "api_key", "api_base", "timeout", "num_retries"}
            named = [k for k in kwargs if k not in core_keys and k.lower() in msg]
            for key in named[:1]:
                kwargs.pop(key, None)
                dropped.append(key)
            if not dropped:
                if "reasoning_effort" in kwargs and _lower_effort_kwarg(kwargs, model_key, dropped):
                    pass
                elif "reasoning_effort" in kwargs:
                    kwargs.pop("reasoning_effort", None)
                    dropped.append("reasoning_effort")
                elif "temperature" in kwargs:
                    kwargs.pop("temperature", None)
                    dropped.append("temperature")
        if not dropped:
            raise _sanitize(e) from None
        _log_dropped_params(model_key, dropped)
        try:
            return litellm.completion(**kwargs), dropped, None
        except Exception as e2:
            raise _sanitize(e2) from None
