"""Results persistence, atomic writing, schema v2, and aggregation.

Facade package. Implementation lives in focused submodules:

- ``schema``       : SCHEMA_VERSION
- ``json_utils``   : RFC 8259 sanitization + atomic JSON writes
- ``fatal_errors`` : fatal provider-error detection
- ``aggregate``    : per-model summary rollups
- ``store``        : latest.json persistence
- ``history_lock`` : inter-process lock guarding history.json
- ``history``      : history run snapshots (append/read)
- ``load``         : latest.json loading + zombie-key cleanup

Every public symbol previously exported by the monolithic
``lite_bench/results_store.py`` remains importable from this package path, so
callers and tests do not change.
"""

from __future__ import annotations

import logging

from .aggregate import aggregate
from .fatal_errors import FATAL_PATTERNS, is_fatal_error
from .hashing import compute_question_hash
from .history import _history_lock, append_run_history, load_run_history
from .history_lock import (
    HISTORY_LOCK_POLL_SECONDS,
    HISTORY_LOCK_STALE_CHECK_SECONDS,
    HISTORY_LOCK_STEAL_SECONDS,
    HISTORY_LOCK_WAIT_SECONDS,
)
from .json_utils import atomic_write_json, sanitize_json
from .load import load_latest_results
from .schema import SCHEMA_VERSION
from .store import save_results

log = logging.getLogger("lite_bench.results_store")

# Backwards-compatible aliases: the monolith exposed sanitize_json as
# _sanitize_json and kept the lock as a module-level threading.Lock. External
# code only ever used the public functions, but tests may reference the
# underscore-prefixed names.
_sanitize_json = sanitize_json

# Re-exported so tests can monkeypatch the wait/stale-check timings on the
# facade (history.py reads them through _history_attr, honoring the patch).
_HISTORY_LOCK_WAIT_SECONDS = HISTORY_LOCK_WAIT_SECONDS
_HISTORY_LOCK_STALE_CHECK_SECONDS = HISTORY_LOCK_STALE_CHECK_SECONDS

# Backwards-compatible aliases: the monolith exposed sanitize_json as
# _sanitize_json and kept the lock as a module-level threading.Lock. External
# code only ever used the public functions, but tests may reference the
# underscore-prefixed names.
_sanitize_json = sanitize_json

__all__ = [
    "SCHEMA_VERSION",
    "FATAL_PATTERNS",
    "HISTORY_LOCK_POLL_SECONDS",
    "HISTORY_LOCK_STALE_CHECK_SECONDS",
    "HISTORY_LOCK_STEAL_SECONDS",
    "HISTORY_LOCK_WAIT_SECONDS",
    "aggregate",
    "append_run_history",
    "atomic_write_json",
    "compute_question_hash",
    "is_fatal_error",
    "load_latest_results",
    "load_run_history",
    "sanitize_json",
    "save_results",
    "log",
    "_history_lock",
    "_sanitize_json",
]
