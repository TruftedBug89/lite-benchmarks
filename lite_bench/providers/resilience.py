"""Security sanitization, secret redaction, and provider error classification."""

from __future__ import annotations

import threading
from typing import Any

from rich.console import Console

from ..logging_utils import get_logger, scrub

console = Console()
log = get_logger("providers")

_warned_missing_keys: set[tuple[str, str]] = set()
_warned_keys_lock = threading.Lock()

_warned_dropped: set[tuple[str, str]] = set()
_warned_dropped_lock = threading.Lock()

_PARAM_ERROR_HINTS = (
    "unsupported",
    "unexpected keyword",
    "not supported",
    "invalid parameter",
    "unrecognized",
    "unknown parameter",
    "invalid_request_error",
)

_PROMPT_OVERFLOW_HINTS = (
    "prompt is too long",
    "input is too long",
    "reduce the length of the messages",
    "messages too long",
    "prompt_tokens",
    "input tokens",
    "your input",
)

_COMPLETION_OVERFLOW_HINTS = (
    "context size has been exceeded",
    "context_length_exceeded",
    "maximum context length",
    "context_length",
    "max_tokens",
    "max completion tokens",
    "context window",
)

_STREAM_CUT_HINTS = (
    "upstream error",
    "midstreamfallback",
    "during streaming",
    "connection reset",
    "connection was closed",
)


def redact_secrets(text: Any, *known: str) -> str:
    """Return text with credential material replaced by [REDACTED]."""
    out = str(text)
    for secret in known:
        if secret:
            out = out.replace(secret, "[REDACTED]")
    return scrub(out)


def _redact_exception(exc: Exception, *known: str) -> Exception:
    """Return exc with its text redacted, preserving type and traceback."""
    original = str(exc)
    safe = redact_secrets(original, *known)
    if safe == original:
        return exc
    try:
        new_exc = type(exc)(safe)
    except Exception:
        new_exc = RuntimeError(safe)
    new_exc.__traceback__ = exc.__traceback__
    return new_exc


def _is_midstream_cut(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(h in msg for h in _STREAM_CUT_HINTS)


def _log_dropped_params(model: str, dropped: list[str]) -> None:
    """Announce parameter drops: log file always, console once per (model, param)."""
    for param in dropped:
        if param.startswith("reasoning_effort:") and "->" in param:
            continue
        log.info(f"Model {model}: dropped parameter '{param}' after provider rejection")
        key = (model, param)
        with _warned_dropped_lock:
            already = key in _warned_dropped
            if not already:
                _warned_dropped.add(key)
        if not already:
            console.print(
                f"[yellow]Model {model} rejected parameter '{param}'; "
                f"continuing without it (recorded in results).[/yellow]"
            )
