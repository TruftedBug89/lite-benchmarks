"""Run manifest persistence, progress tracking, and building."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

from ..config import BenchmarkConfig, Config, ModelConfig, Settings
from ..logging_utils import get_logger

log = get_logger("continue_run.manifest")

# Guards read-modify-write cycles on run_manifest.json. Multiple model threads
# update progress concurrently (max_concurrent_models > 1); without this lock a
# later writer could clobber an earlier writer's changes.
_manifest_lock = threading.Lock()

MANIFEST_FILENAME = "run_manifest.json"
MANIFEST_SCHEMA_VERSION = 1


def _git_sha() -> str | None:
    try:
        import subprocess

        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=2,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return None


def _model_manifest_entry(model: ModelConfig, settings: Settings) -> dict:
    return {
        "id": model.id,
        "name": model.name,
        "api_base": model.api_base,
        "api_key_env": model.api_key_env,
        "thinking_effort": model.thinking_effort,
        "max_tokens": model.max_tokens,
        "quantization": model.quantization,
        "kv_quant": model.kv_quant,
        "flash_attention": model.flash_attention,
    }


def build_run_manifest(
    config: Config,
    models: list[ModelConfig],
    benchmarks: dict[str, BenchmarkConfig],
    run_id: str | int | None = None,
    status: str = "running",
) -> dict:
    """Build a serializable snapshot of a run's conditions.

    The manifest is the durable record of "the conditions last time" that a
    continue must reproduce. It intentionally stores no secrets — only the
    *name* of the env var holding a key, never a key value.
    """
    settings = config.settings
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": str(run_id) if run_id is not None else None,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "status": status,
        "git_sha": _git_sha(),
        "settings": {
            "seed": settings.seed,
            "max_tokens": settings.max_tokens,
            "temperature": settings.temperature,
            "request_timeout": settings.request_timeout,
            "code_exec_timeout": settings.code_exec_timeout,
            "max_retries": settings.max_retries,
            "max_concurrency": settings.max_concurrency,
            "max_concurrent_models": settings.max_concurrent_models,
        },
        "models": [_model_manifest_entry(m, settings) for m in models],
        "benchmarks": {
            name: {
                "dataset": bc.dataset,
                "split": bc.split,
                "subset": bc.subset,
                "revision": bc.revision,
                "num_samples": bc.num_samples,
            }
            for name, bc in benchmarks.items()
        },
        "progress": {},
    }


def manifest_path(results_dir: str) -> Path:
    return Path(results_dir) / MANIFEST_FILENAME


def save_run_manifest(manifest: dict, results_dir: str) -> str | None:
    """Atomically write the manifest via a uniquely-named tempfile + rename.

    A fixed ``.tmp`` name would collide if two processes wrote the same results
    directory concurrently; the unique name makes this process-isolated.
    Never fatal — a manifest failure must not abort a run; it only degrades
    the continue plan to re-deriving state from ``latest.json``."""
    try:
        os.makedirs(results_dir, exist_ok=True)
        target = manifest_path(results_dir)
        fd, tmp_name = tempfile.mkstemp(
            suffix=".json", prefix=".manifest-", dir=results_dir,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, target)
            return str(target)
        except Exception:
            # Best-effort cleanup of the tempfile when the write itself fails.
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except OSError as e:
        log.warning(f"Could not save run manifest: {e}")
        return None


def load_run_manifest(results_dir: str) -> dict | None:
    p = manifest_path(results_dir)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        sv = data.get("schema_version")
        if isinstance(sv, int) and sv != MANIFEST_SCHEMA_VERSION:
            log.warning(
                f"Run manifest schema version is {sv} (current: "
                f"{MANIFEST_SCHEMA_VERSION}); best-effort load — planner may "
                f"misread progress fields"
            )
        return data
    except (OSError, json.JSONDecodeError):
        return None


def update_manifest_progress(
    results_dir: str,
    model_name: str,
    bench_name: str,
    *,
    status: str,
    done: int,
    total: int,
    question_hash: str | None = None,
    conditions_hash: str | None = None,
) -> None:
    """Record per-(model, benchmark) progress into the manifest (best-effort).

    The load→modify→save cycle is serialized by ``_manifest_lock`` so parallel
    model threads cannot clobber each other's progress entries."""
    with _manifest_lock:
        manifest = load_run_manifest(results_dir)
        if manifest is None:
            return
        progress = manifest.setdefault("progress", {})
        mprog = progress.setdefault(model_name, {})
        mprog[bench_name] = {
            "status": status,
            "done": done,
            "total": total,
            "question_hash": question_hash,
            "conditions_hash": conditions_hash,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        save_run_manifest(manifest, results_dir)


def finalize_manifest(results_dir: str, status: str) -> None:
    with _manifest_lock:
        manifest = load_run_manifest(results_dir)
        if manifest is None:
            return
        manifest["status"] = status
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_run_manifest(manifest, results_dir)
