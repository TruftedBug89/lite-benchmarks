"""Engine retry heuristics, backoff calculations, and error signatures."""

from __future__ import annotations

import random
import re

from ..providers import redact_secrets

# Permanent client/context errors that will never succeed on retry.
_NON_RETRYABLE_STATUS = re.compile(r"\b(?:400|402|403|404|405|406|409|410|413|415|422)\b")
_NON_RETRYABLE_HINTS = (
    "context_length_exceeded",
    "maximum context length",
    "context length",
    "context_window",
    "too many tokens",
    "reduce the length",
    "content_filter",
    "content_policy",
    "content policy",
    "responsibleaipolicy",
    "invalid_request_error",
    "invalid request",
    "truncated: no content generated",
)


def _is_retryable_error(e: Exception) -> bool:
    """False for errors that can never succeed (bad request, prompt too long,
    content filter, refusals) so we don't burn retries + backoff on them."""
    s = str(e).lower()
    if _NON_RETRYABLE_STATUS.search(s):
        return False
    return not any(hint in s for hint in _NON_RETRYABLE_HINTS)


_RETRY_BACKOFF_CAP = 60.0
_RETRY_JITTER_WINDOW = 5.0
_RATE_LIMIT_BACKOFF_FLOOR = 60.0
_RATE_LIMIT_JITTER_WINDOW = 60.0


def _retry_backoff(attempt: int, err_text: str) -> float:
    """Seconds to wait before retry number attempt (1-based) of a failure
    whose lower-cased text is err_text."""
    if "429" in err_text or "rate limit" in err_text:
        return _RATE_LIMIT_BACKOFF_FLOOR + random.uniform(0.0, _RATE_LIMIT_JITTER_WINDOW)
    backoff = min(_RETRY_BACKOFF_CAP, 5.0 * (2 ** min(attempt - 1, 4)))
    return backoff + random.uniform(0.0, _RETRY_JITTER_WINDOW)


# Volatile fields that differ on every attempt of the SAME underlying failure
_VOLATILE_ERROR_TEXT = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|(?:request|correlation|trace|x-)[\s_-]?id['\"\s:=]+\S+"
    r"|\b[0-9a-f]{16,}\b"
    r"|\d+\.\d+",
    re.IGNORECASE,
)


def _error_signature(e: Exception) -> str:
    """Stable identity for a repeated failure, used by the circuit breaker."""
    stable = _VOLATILE_ERROR_TEXT.sub("#", redact_secrets(e))
    return f"{type(e).__name__}:{stable[:300]}"
