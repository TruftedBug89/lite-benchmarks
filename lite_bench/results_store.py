"""Results persistence, atomic writing, schema v2, and aggregation.

Invariants (do not "simplify" these away):

* **Every JSON file this module writes is strictly RFC 8259-valid.** Python's
  ``json`` emits bare ``NaN`` / ``Infinity`` / ``-Infinity`` literals, which are
  not JSON and make ``JSON.parse`` throw in the browser, taking down the whole
  leaderboard. Every payload is passed through :func:`_sanitize_json` *and*
  written with ``allow_nan=False``, so a non-finite value can never reach disk
  — it is converted to ``null``, or the write fails loudly.
* **Writes are atomic.** Content goes to a temp file in the destination
  directory, is flushed + fsynced, then ``os.replace``d over the target. A crash
  mid-write leaves the previous file intact.
* **`history.json` is guarded across processes, not just threads.**
  :data:`_history_lock` only synchronises threads *within* one process; the
  on-disk ``history.lock`` file is what stops two processes from clobbering
  each other's appended runs. Both are always held around the read-append-write
  window.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets
import litellm
from rich.console import Console

from .config import BenchmarkConfig, Config, Settings
from .logging_utils import get_logger

console = Console()
log = get_logger("results_store")

# Intra-process only. It does NOT protect against a second process appending to
# the same history.json — that is what the on-disk history.lock is for (see
# append_run_history). Both are held for the whole read -> append -> replace
# window, because two readers that both see N entries and both write N+1 lose
# one of the runs.
_history_lock = threading.Lock()

SCHEMA_VERSION = 2

FATAL_PATTERNS = (
    "invalid_api_key",
    "invalid api key",
    "authentication_error",
    "authenticationerror",
    "unauthorized",
    "account_deactivated",
    "model_not_found",
    "not_found_error",
    "payment_required",
    "insufficient_quota",
    "credit balance is too low",
)

def _sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/±Inf with None so the output is valid RFC 8259.

    ``json`` emits bare ``NaN`` / ``Infinity`` literals, which strict parsers
    (including the browser's ``JSON.parse``) reject with a SyntaxError — a
    single non-finite telemetry value would otherwise make ``latest.json``
    unreadable for the whole leaderboard.

    Tuples are walked too: ``json`` renders them as arrays, so a NaN nested in
    a tuple would still escape as a bare literal. Dict *keys* are cleaned for
    the same reason — ``json`` stringifies a float key with ``repr()``, so
    ``{nan: 1}`` would otherwise be written as ``{"NaN": 1}``, and with
    ``allow_nan=False`` it would raise instead of being fixed.
    """
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {_sanitize_json(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def is_fatal_error(exc: Exception) -> bool:
    """Return True if an exception indicates an unrecoverable model/account failure."""
    err_str = str(exc).lower()
    return any(pattern in err_str for pattern in FATAL_PATTERNS)


def _get_git_sha() -> str | None:
    try:
        import subprocess

        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return None


def compute_question_hash(
    questions: list[dict],
    bench: BenchmarkConfig | None = None,
    settings: Settings | None = None,
) -> str:
    """Hash the FULL sampled question content plus the sampling configuration.

    Keying on the whole content (not just the first recognized field) means
    benchmarks whose rows use other column names (tau_bench ``conversations``,
    bigcodebench ``code_prompt``) can never collide across dataset revisions,
    and the seed (which drives e.g. GPQA option shuffling) is part of the
    identity. A resume therefore only reuses results that are truly the same
    sample."""
    parts: list[str] = []
    if settings is not None:
        parts.append(f"seed={settings.seed}")
    if bench is not None:
        parts.append(
            f"{bench.dataset}|{bench.subset or ''}|{bench.split}|{bench.revision or ''}"
            f"|n={bench.num_samples}"
        )
    raw = "|".join(parts) + "|" + json.dumps(questions, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def aggregate(mdata: dict, config: Config) -> None:
    """Recompute summary rollups (scores, token totals) for a model entry in-place."""
    enabled_names = set(config.enabled_benchmarks().keys())
    # Benchmarks that were attempted (have a score field, even if null) — used
    # for token/cost/throughput rollups.
    attempted = [
        v for k, v in mdata.items()
        if k in enabled_names and isinstance(v, dict) and "score" in v
    ]
    # Only benchmarks with a real numeric score count toward averages. A
    # fully-failed benchmark has score=None and is EXCLUDED (not a hard 0), so a
    # provider outage for one benchmark no longer drags down the overall score.
    bench_scores = {
        k: mdata[k]["score"]
        for k in mdata
        if k in enabled_names
        and isinstance(mdata[k], dict)
        and isinstance(mdata[k].get("score"), (int, float))
    }
    overall = config.overall_score(bench_scores)

    total_expected = len(enabled_names)
    completed_count = len(bench_scores)
    is_complete = (completed_count == total_expected and total_expected > 0)

    summary: dict = {
        "overall_score": round(overall, 4) if overall is not None else None,
        "completed_benchmarks": completed_count,
        "total_benchmarks": total_expected,
        "is_complete": is_complete,
        "completion_status": "complete" if is_complete else f"partial ({completed_count}/{total_expected})",
        "total_input_tokens": sum((r.get("input_tokens") or 0) for r in attempted),
        "total_output_tokens": sum((r.get("output_tokens") or 0) for r in attempted),
        "total_thinking_tokens": sum((r.get("thinking_tokens") or 0) for r in attempted),
        "total_all_tokens": sum((r.get("total_tokens") or 0) for r in attempted),
    }

    total_cost = sum(r.get("total_cost_usd") for r in attempted if r.get("total_cost_usd") is not None)
    # 0.0 (not None) when nothing cost anything: "free" must be distinguishable
    # from "unknown".
    summary["total_cost_usd"] = round(total_cost, 6)

    for cat in config.categories:
        cat_s = config.category_score(bench_scores, cat)
        summary[f"{cat}_score"] = round(cat_s, 4) if cat_s is not None else None

    # Token-weighted throughput rollup: sum(completion tokens) / sum(seconds).
    # A plain mean of per-benchmark averages would let a benchmark with three
    # fast questions outweigh one with fifty slow ones.
    tot_tokens = 0.0
    tot_seconds = 0.0
    for r in attempted:
        tms = r.get("total_time_ms")
        if tms is None:
            avg_ms = r.get("avg_time_ms")
            n = r.get("attempted") or r.get("total") or 0
            tms = (avg_ms * n) if (avg_ms is not None and n) else None
        if tms:
            tot_tokens += (r.get("output_tokens") or 0) + (r.get("thinking_tokens") or 0)
            tot_seconds += tms / 1000.0
    summary["avg_tokens_per_second"] = round(tot_tokens / tot_seconds, 2) if tot_seconds > 0 else None

    time_vals = [r.get("avg_time_ms") for r in attempted if r.get("avg_time_ms") is not None]
    summary["avg_time_ms"] = round(sum(time_vals) / len(time_vals), 1) if time_vals else None

    mdata["summary"] = summary


def _get_pkg_version(mod: Any, name: str) -> str:
    v = getattr(mod, "__version__", None) or getattr(mod, "version", None)
    if v:
        return str(v)
    try:
        import importlib.metadata

        return importlib.metadata.version(name)
    except Exception:
        return "unknown"


def save_results(
    results: dict,
    config: Config,
    results_dir: str = "results",
    filename: str = "latest.json",
) -> str:
    """Save results atomically using temp file and atomic replace."""
    os.makedirs(results_dir, exist_ok=True)
    target_path = Path(results_dir) / filename

    payload = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python_version": sys.version.split()[0],
            "litellm_version": _get_pkg_version(litellm, "litellm"),
            "datasets_version": _get_pkg_version(datasets, "datasets"),
            "git_sha": _get_git_sha(),
        },
        "settings": {
            "seed": config.settings.seed,
            "max_tokens": config.settings.max_tokens,
            "temperature": config.settings.temperature,
            "request_timeout": config.settings.request_timeout,
            "max_retries": config.settings.max_retries,
            "max_concurrency": config.settings.max_concurrency,
            "max_concurrent_models": config.settings.max_concurrent_models,
        },
        "models": results,
    }

    # Write atomically: temp file in the target dir + os.replace (same volume,
    # so no cross-drive rename failure on Windows). Clean up the temp file on any
    # error, and retry the replace a few times in case Windows has the target
    # briefly locked (editor/antivirus/indexer) rather than aborting the run.
    payload = _sanitize_json(payload)
    dir_path = target_path.parent
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=dir_path, delete=False, encoding="utf-8") as tf:
            temp_name = tf.name
            # allow_nan=False is the backstop for _sanitize_json: if a non-finite
            # value ever evades it, fail the write loudly instead of emitting a
            # file the browser cannot JSON.parse.
            json.dump(payload, tf, indent=2, ensure_ascii=False, default=str, allow_nan=False)
            # Flush to disk before the atomic replace so a crash between
            # write and rename can never leave a truncated results file.
            tf.flush()
            os.fsync(tf.fileno())

        last_err: Exception | None = None
        for _ in range(5):
            try:
                os.replace(temp_name, target_path)
                temp_name = None  # moved successfully; nothing left to clean up
                break
            except PermissionError as e:
                last_err = e
                time.sleep(0.2)
            except OSError as e:
                # Windows can raise generic OSError (WinError 32) for locked files
                if getattr(e, "winerror", None) == 32:
                    last_err = e
                    time.sleep(0.2)
                else:
                    raise
        else:
            if last_err is not None:
                raise last_err
    finally:
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
    return str(target_path)


HISTORY_FILENAME = "history.json"

# A history lock older than this is considered abandoned (crashed holder) and
# stolen so one dead process can't block history saves forever.
_HISTORY_LOCK_STEAL_SECONDS = 300.0

# How long to wait for the on-disk lock before giving up and appending anyway.
# Giving up is the lesser evil (a missed lock degrades to the old racy
# behaviour) versus blocking a run forever on a lock nobody releases — but it
# must be long enough that a healthy writer is never overtaken.
_HISTORY_LOCK_WAIT_SECONDS = 30.0

# Polling interval while another writer holds the lock, and how often the
# (file-reading) staleness check runs. Checking rarely matters: on Windows a
# concurrent reader can make the holder's delete of the lock fail, which used
# to leave the lock behind permanently.
_HISTORY_LOCK_POLL_SECONDS = 0.05
_HISTORY_LOCK_STALE_CHECK_SECONDS = 1.0


def _history_path(results_dir: str) -> Path:
    return Path(results_dir) / HISTORY_FILENAME


def _history_lock_path(results_dir: str) -> Path:
    """Path of the inter-process lock guarding ``history.json``.

    A single lock *file* (not a directory): ``O_CREAT | O_EXCL`` makes creation
    atomic, and releasing it is one ``unlink`` instead of a recursive delete —
    a recursive delete of a directory whose "owner" file a waiting process was
    reading silently failed on Windows, leaving the lock held forever."""
    return _history_path(results_dir).with_suffix(".lock")


def _acquire_history_lock(lock_path: Path) -> bool:
    """Create the lock file atomically; True if this process now owns it."""
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    except OSError:
        return False
    try:
        os.write(fd, json.dumps({"pid": os.getpid(), "ts": time.time()}).encode("utf-8"))
    except OSError:
        pass
    finally:
        os.close(fd)
    return True


def _release_history_lock(lock_path: Path) -> None:
    """Delete the lock file (or a legacy lock directory), retrying briefly.

    A transient sharing violation (Windows keeps the file briefly visible to a
    concurrent poll) must not leave the lock behind: every later append would
    then fall through to the unlocked, racy path and lose history entries."""
    last_error: OSError | None = None
    for _ in range(5):
        try:
            if lock_path.is_dir():  # artifact of the pre-fix directory lock
                shutil.rmtree(lock_path)
            else:
                lock_path.unlink()
            return
        except FileNotFoundError:
            return
        except OSError as e:
            last_error = e
            time.sleep(0.05)
    if last_error is not None:
        log.warning(
            f"Could not remove history lock {lock_path}: {last_error}; "
            f"it will be stolen after {_HISTORY_LOCK_STEAL_SECONDS}s"
        )


def _history_lock_is_stale(lock_path: Path) -> bool:
    """True when the lock was acquired longer ago than the steal threshold.

    The lock file records the holder's PID and acquisition timestamp; if it is
    empty or unreadable (created but not yet written) the file's mtime decides."""
    try:
        try:
            data = json.loads(lock_path.read_text(encoding="utf-8"))
            acquired_at = float(data.get("ts", 0.0))
        except (ValueError, TypeError):
            acquired_at = lock_path.stat().st_mtime
        return (time.time() - acquired_at) > _HISTORY_LOCK_STEAL_SECONDS
    except OSError:
        return False


def append_run_history(results: dict, config: Config, results_dir: str = "results") -> None:
    """Snapshot the current run's per-model summaries into history.json.

    Each entry records a timestamp and a compact per-model score map so the
    leaderboard can show a range (min–max / ±) across repeated runs of the
    same model.  Old runs are never deleted."""
    os.makedirs(results_dir, exist_ok=True)
    hp = _history_path(results_dir)

    lock_path = _history_lock_path(results_dir)
    start_time = time.time()
    next_stale_check = start_time + _HISTORY_LOCK_STALE_CHECK_SECONDS
    acquired_lock = False
    while True:
        if _acquire_history_lock(lock_path):
            acquired_lock = True
            break
        now = time.time()
        if now >= next_stale_check:
            next_stale_check = now + _HISTORY_LOCK_STALE_CHECK_SECONDS
            if _history_lock_is_stale(lock_path):
                log.warning(f"History lock {lock_path} is stale; stealing it")
                _release_history_lock(lock_path)
                continue
        if now - start_time > _HISTORY_LOCK_WAIT_SECONDS:
            log.warning(
                f"History lock {lock_path} held >{_HISTORY_LOCK_WAIT_SECONDS}s; "
                f"proceeding without inter-process lock"
            )
            break
        time.sleep(_HISTORY_LOCK_POLL_SECONDS)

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
                entry_snap = {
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
            history = _sanitize_json(history)

            tmp_name = None
            try:
                with tempfile.NamedTemporaryFile("w", dir=hp.parent, delete=False, encoding="utf-8") as tf:
                    tmp_name = tf.name
                    # See save_results: allow_nan=False guarantees the leaderboard
                    # can always JSON.parse history.json.
                    json.dump(history, tf, indent=2, ensure_ascii=False, allow_nan=False)
                    tf.flush()
                    os.fsync(tf.fileno())
                last_err: Exception | None = None
                for _ in range(5):
                    try:
                        os.replace(tmp_name, hp)
                        tmp_name = None
                        break
                    except PermissionError as e:
                        last_err = e
                        time.sleep(0.1)
                    except OSError as e:
                        if getattr(e, "winerror", None) == 32:
                            last_err = e
                            time.sleep(0.1)
                        else:
                            raise
                else:
                    if last_err is not None:
                        raise last_err
            finally:
                if tmp_name is not None:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
    finally:
        if acquired_lock:
            _release_history_lock(lock_path)


def load_run_history(results_dir: str = "results") -> list[dict]:
    """Return the list of historical run snapshots (newest last)."""
    hp = _history_path(results_dir)
    if not hp.is_file():
        return []
    try:
        data = json.loads(hp.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else data.get("runs", [])
    except (json.JSONDecodeError, OSError):
        return []


def load_latest_results(config: Config, path: str | Path = "results/latest.json") -> dict:
    """Load latest results JSON, preserving all configured benchmark keys while dropping unknown zombie keys."""
    p = Path(path)
    if not p.is_file():
        return {}

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        console.print(f"[yellow]Warning: Failed to parse {path}: {e}[/yellow]")
        log.warning(f"Failed to parse results file {path}: {e}")
        return {}

    if not isinstance(data, dict):
        console.print(f"[yellow]Warning: {path} is not a results object; ignoring it.[/yellow]")
        log.warning(f"Results file {path} is not a results object; ignoring it")
        return {}

    sv = data.get("schema_version")
    if sv != SCHEMA_VERSION:
        console.print(f"[dim]Note: {path} schema_version is {sv} (current is {SCHEMA_VERSION}).[/dim]")
        log.info(f"Results file {path} schema_version is {sv} (current is {SCHEMA_VERSION})")

    models = data.get("models", {})
    if not isinstance(models, dict):
        return {}

    all_benchmarks = set(config.benchmarks.keys())
    cleaned_models: dict = {}

    for mname, mdata in models.items():
        if not isinstance(mdata, dict):
            continue
        cleaned_mdata: dict = {}
        for k, v in mdata.items():
            if k in ("model_id", "thinking_effort", "summary", "quantization", "kv_quant", "flash_attention", "outdated", "metadata"):
                cleaned_mdata[k] = v
            elif k in all_benchmarks:
                cleaned_mdata[k] = v
            else:
                console.print(f"[dim]Dropping stale benchmark key {k!r} from model {mname!r}[/dim]")
                log.info(f"Dropping stale benchmark key {k!r} from model {mname!r}")
        
        # Re-aggregate
        aggregate(cleaned_mdata, config)
        cleaned_models[mname] = cleaned_mdata

    return cleaned_models
