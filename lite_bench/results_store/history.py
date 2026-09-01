"""History run snapshots (append/read) for the leaderboard range view."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime, timezone

from ..config import Config
from ..logging_utils import get_logger
from .history_lock import (
    HISTORY_LOCK_POLL_SECONDS,
    HISTORY_LOCK_STALE_CHECK_SECONDS,
    HISTORY_LOCK_WAIT_SECONDS,
    acquire_history_lock,
    history_lock_is_stale,
    history_lock_path,
    history_path,
    release_history_lock,
)
from .json_utils import atomic_write_json

log = get_logger("results_store.history")

# Intra-process only. It does NOT protect against a second process appending to
# the same history.json — that is what the on-disk history.lock is for (see
# append_run_history). Both are held for the whole read -> append -> replace
# window, because two readers that both see N entries and both write N+1 lose
# one of the runs.
_history_lock = threading.Lock()


def _history_attr(name: str, default):
    """Read a history setting, honoring monkeypatching on the package facade
    (tests patch ``lite_bench.results_store._HISTORY_LOCK_WAIT_SECONDS``)."""
    pkg = sys.modules.get("lite_bench.results_store")
    if pkg is not None and hasattr(pkg, name):
        return getattr(pkg, name)
    return default


def _history_log():
    """Resolve the logger, honoring monkeypatching on the package facade
    (tests patch ``lite_bench.results_store.log.warning``)."""
    pkg = sys.modules.get("lite_bench.results_store")
    if pkg is not None and hasattr(pkg, "log"):
        return pkg.log
    return log


def _models_snapshot(results: dict, config: Config) -> dict[str, dict]:
    """Build the compact per-model snapshot stored in each history entry."""
    enabled_names = set(config.enabled_benchmarks().keys())
    models_snapshot: dict[str, dict] = {}
    for mname, mdata in results.items():
        if not isinstance(mdata, dict):
            continue
        bench_scores: dict[str, float] = {}
        for k in mdata:
            if k in enabled_names and isinstance(mdata[k], dict) and isinstance(mdata[k].get("score"), (int, float)):
                bench_scores[k] = mdata[k]["score"]
        overall = config.overall_score(bench_scores)
        entry_snap: dict = {
            "overall_score": round(overall, 4) if overall is not None else None,
            "completed_benchmarks": len(bench_scores),
            "total_benchmarks": len(enabled_names),
            "is_complete": (len(bench_scores) == len(enabled_names) and len(enabled_names) > 0),
            "benchmarks": {k: round(v, 4) for k, v in bench_scores.items()},
        }
        if mdata.get("quantization"):
            entry_snap["quantization"] = mdata["quantization"]
        if mdata.get("kv_quant"):
            entry_snap["kv_quant"] = mdata["kv_quant"]
        if mdata.get("flash_attention") is not None:
            entry_snap["flash_attention"] = mdata["flash_attention"]
        if mdata.get("outdated"):
            entry_snap["outdated"] = True
        models_snapshot[mname] = entry_snap
    return models_snapshot


def append_run_history(results: dict, config: Config, results_dir: str = "results") -> None:
    """Snapshot the current run's per-model summaries into history.json.

    Each entry records a timestamp and a compact per-model score map so the
    leaderboard can show a range (min–max / ±) across repeated runs of the
    same model.  Old runs are never deleted."""
    os.makedirs(results_dir, exist_ok=True)
    hp = history_path(results_dir)

    lock_path = history_lock_path(results_dir)
    hlog = _history_log()
    start_time = time.time()
    stale_check_s = _history_attr(
        "_HISTORY_LOCK_STALE_CHECK_SECONDS", HISTORY_LOCK_STALE_CHECK_SECONDS
    )
    wait_s = _history_attr("_HISTORY_LOCK_WAIT_SECONDS", HISTORY_LOCK_WAIT_SECONDS)
    next_stale_check = start_time + stale_check_s
    acquired_lock = False
    while True:
        if acquire_history_lock(lock_path):
            acquired_lock = True
            break
        now = time.time()
        if now >= next_stale_check:
            next_stale_check = now + stale_check_s
            if history_lock_is_stale(lock_path):
                hlog.warning(f"History lock {lock_path} is stale; stealing it")
                release_history_lock(lock_path)
                continue
        if now - start_time > wait_s:
            hlog.warning(
                f"History lock {lock_path} held >{wait_s}s; "
                f"proceeding without inter-process lock"
            )
            break
        time.sleep(HISTORY_LOCK_POLL_SECONDS)

    try:
        with _history_lock:
            history: list[dict] = []
            if hp.is_file():
                try:
                    data = json.loads(hp.read_text(encoding="utf-8"))
                    history = data if isinstance(data, list) else data.get("runs", [])
                    if not isinstance(history, list):
                        history = []
                except json.JSONDecodeError:
                    try:
                        corrupt = hp.with_name(hp.name + ".corrupt")
                        if corrupt.exists():
                            corrupt = hp.with_name(f"{hp.name}.{int(time.time())}.corrupt")
                        os.replace(hp, corrupt)
                    except OSError:
                        pass
                    history = []
                except OSError:
                    history = []

            models_snapshot = _models_snapshot(results, config)
            if not models_snapshot:
                return

            # Dedupe: both the engine and a dashboard wrapper may append at the
            # end of the same run — an identical snapshot within a couple of
            # minutes is the same run, not a repeat measurement.
            if history and isinstance(history[-1], dict) and history[-1].get("models") == models_snapshot:
                try:
                    last_ts = datetime.fromisoformat(str(history[-1].get("timestamp", "")))
                    if (datetime.now(timezone.utc) - last_ts).total_seconds() < 120:
                        return
                except ValueError:
                    pass

            history.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "models": models_snapshot,
            })

            atomic_write_json(hp, history)
    finally:
        if acquired_lock:
            release_history_lock(lock_path)


def load_run_history(results_dir: str = "results") -> list[dict]:
    """Return the list of historical run snapshots (newest last)."""
    hp = history_path(results_dir)
    if not hp.is_file():
        return []
    try:
        data = json.loads(hp.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else data.get("runs", [])
    except (json.JSONDecodeError, OSError):
        return []
