"""Unified benchmark execution engine."""

from __future__ import annotations

from ..benchmarks import create_benchmark
from ..providers import generate
from ..results_store import aggregate, append_run_history, save_results
from .callbacks import (
    DefaultEngineCallbacks,
    EngineCallbacks,
    FatalModelError,
    _interruptible_sleep,
)
from .journal import (
    _journal_append,
    _journal_path,
    _journal_replay,
    _journal_start,
)
from .runner import (
    _EXECUTOR_DRAIN_TIMEOUT,
    _EXECUTOR_STOP_GRACE,
    _shutdown_executor,
    _warn_if_judge_matches_model,
    run_engine,
)
from .scoring import (
    _NON_RETRYABLE_HINTS,
    _NON_RETRYABLE_STATUS,
    _RATE_LIMIT_BACKOFF_FLOOR,
    _RATE_LIMIT_JITTER_WINDOW,
    _RETRY_BACKOFF_CAP,
    _RETRY_JITTER_WINDOW,
    _VOLATILE_ERROR_TEXT,
    _error_signature,
    _is_retryable_error,
    _retry_backoff,
)
from .worker import process_question

__all__ = [
    "DefaultEngineCallbacks",
    "EngineCallbacks",
    "FatalModelError",
    "_EXECUTOR_DRAIN_TIMEOUT",
    "_EXECUTOR_STOP_GRACE",
    "_NON_RETRYABLE_HINTS",
    "_NON_RETRYABLE_STATUS",
    "_RATE_LIMIT_BACKOFF_FLOOR",
    "_RATE_LIMIT_JITTER_WINDOW",
    "_RETRY_BACKOFF_CAP",
    "_RETRY_JITTER_WINDOW",
    "_VOLATILE_ERROR_TEXT",
    "_error_signature",
    "_interruptible_sleep",
    "_is_retryable_error",
    "_journal_append",
    "_journal_path",
    "_journal_replay",
    "_journal_start",
    "_retry_backoff",
    "_shutdown_executor",
    "_warn_if_judge_matches_model",
    "aggregate",
    "append_run_history",
    "create_benchmark",
    "generate",
    "process_question",
    "run_engine",
    "save_results",
]
