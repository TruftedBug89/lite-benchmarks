"""Load and clean the latest results JSON."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console

from ..config import Config
from ..logging_utils import get_logger
from .aggregate import aggregate
from .schema import SCHEMA_VERSION

console = Console()
log = get_logger("results_store.load")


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
