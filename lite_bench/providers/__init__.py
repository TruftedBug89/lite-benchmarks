"""Unified model providers subpackage using litellm with resilience fallbacks."""

from __future__ import annotations

import litellm

from .base import (
    LOCAL_PREFIXES,
    GenerationResult,
    _is_local,
    _map_reasoning_effort,
    _usage_field,
    _usage_thinking,
    is_local_api_base,
)
from .effort import (
    _EFFORT_ALIASES,
    _EFFORT_LADDER,
    _canonical_effort,
    _effort_lock,
    _effort_overrides,
    _effort_rank,
    _lower_effort_kwarg,
    _step_down_effort,
)
from .resilience import (
    _COMPLETION_OVERFLOW_HINTS,
    _PARAM_ERROR_HINTS,
    _PROMPT_OVERFLOW_HINTS,
    _STREAM_CUT_HINTS,
    _is_midstream_cut,
    _log_dropped_params,
    _redact_exception,
    _warned_dropped,
    _warned_dropped_lock,
    _warned_keys_lock,
    _warned_missing_keys,
    redact_secrets,
)
from .runner import generate
from .streaming import (
    _CONTINUE_PROMPT,
    _MAX_STREAM_CONTINUATIONS,
    _MIN_CONTINUE_BUDGET,
    _stream_first_lock,
    _stream_first_models,
    _stream_once,
    _streaming_completion_with_continue,
)
from .token_budget import (
    _completion_with_fallback,
    _max_tokens_lock,
    _max_tokens_overrides,
)

__all__ = [
    "LOCAL_PREFIXES",
    "GenerationResult",
    "_COMPLETION_OVERFLOW_HINTS",
    "_CONTINUE_PROMPT",
    "_EFFORT_ALIASES",
    "_EFFORT_LADDER",
    "_MAX_STREAM_CONTINUATIONS",
    "_MIN_CONTINUE_BUDGET",
    "_PARAM_ERROR_HINTS",
    "_PROMPT_OVERFLOW_HINTS",
    "_STREAM_CUT_HINTS",
    "_canonical_effort",
    "_completion_with_fallback",
    "_effort_lock",
    "_effort_overrides",
    "_effort_rank",
    "_is_local",
    "_is_midstream_cut",
    "_log_dropped_params",
    "_lower_effort_kwarg",
    "_map_reasoning_effort",
    "_max_tokens_lock",
    "_max_tokens_overrides",
    "_redact_exception",
    "_step_down_effort",
    "_stream_first_lock",
    "_stream_first_models",
    "_stream_once",
    "_streaming_completion_with_continue",
    "_usage_field",
    "_usage_thinking",
    "_warned_dropped",
    "_warned_dropped_lock",
    "_warned_keys_lock",
    "_warned_missing_keys",
    "generate",
    "is_local_api_base",
    "litellm",
    "redact_secrets",
]
