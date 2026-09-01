"""Save results to latest.json (schema v2)."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets
import litellm

from ..config import Config
from .json_utils import atomic_write_json
from .schema import SCHEMA_VERSION


def _get_pkg_version(mod: Any, name: str) -> str:
    v = getattr(mod, "__version__", None) or getattr(mod, "version", None)
    if v:
        return str(v)
    try:
        import importlib.metadata

        return importlib.metadata.version(name)
    except Exception:
        return "unknown"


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

    atomic_write_json(target_path, payload)
    return str(target_path)
