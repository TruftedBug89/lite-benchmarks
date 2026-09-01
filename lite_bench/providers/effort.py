"""Reasoning effort ladder stepping and persistent override management."""

from __future__ import annotations

import threading
from typing import Any

from ..logging_utils import get_logger
from .base import _map_reasoning_effort

log = get_logger("providers")

_EFFORT_ALIASES = {"mid": "medium", "min": "low"}
_EFFORT_LADDER: tuple[str, ...] = ("max", "xhigh", "ultracode", "high", "medium", "low")
_effort_overrides: dict[str, str] = {}
_effort_lock = threading.Lock()


def _canonical_effort(effort: str) -> str:
    return _EFFORT_ALIASES.get(effort.strip().lower(), effort.strip().lower())


def _effort_rank(effort: str) -> int | None:
    name = _canonical_effort(effort)
    try:
        return _EFFORT_LADDER.index(name)
    except ValueError:
        return None


def _step_down_effort(effort: str) -> str | None:
    """Next-lower ladder rung, or None at the bottom / for unknown names."""
    rank = _effort_rank(effort)
    if rank is None or rank + 1 >= len(_EFFORT_LADDER):
        return None
    return _EFFORT_LADDER[rank + 1]


def _lower_effort_kwarg(kwargs: dict[str, Any], model_key: str, dropped: list[str]) -> bool:
    """Move kwargs['reasoning_effort'] one EFFECTIVE rung down."""
    cur = str(kwargs.get("reasoning_effort", ""))
    cur_wire = _map_reasoning_effort(cur)
    nxt = _step_down_effort(cur)
    while nxt is not None and _map_reasoning_effort(nxt) == cur_wire:
        nxt = _step_down_effort(nxt)
    if nxt is None:
        with _effort_lock:
            _effort_overrides[model_key] = ""
        return False
    kwargs["reasoning_effort"] = _map_reasoning_effort(nxt)
    dropped.append(f"reasoning_effort:{_canonical_effort(cur)}->{nxt}")
    log.info(
        f"Model {model_key}: rejected reasoning_effort '{_canonical_effort(cur)}'; "
        f"retrying with '{nxt}'"
    )
    with _effort_lock:
        prev = _effort_overrides.get(model_key)
        if prev is None or prev == "" or (_effort_rank(nxt) or 0) > (_effort_rank(prev) or 0):
            _effort_overrides[model_key] = nxt
    return True
