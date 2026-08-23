"""HuggingFace dataset loading and deterministic sampling."""

from __future__ import annotations

import random
import threading
from collections.abc import Callable

from datasets import DatasetDict, load_dataset
from rich.console import Console

from .config import BenchmarkConfig, Settings
from .logging_utils import get_logger

console = Console()
log = get_logger("datasets")

_cache: dict[str, list[dict]] = {}
_cache_lock = threading.Lock()
# Serializes whole dataset loads (including the offline-fallback env mutation)
# so concurrent model threads can't race the process-global HF_DATASETS_OFFLINE
# flag or download the same dataset twice.
_load_lock = threading.Lock()

# Raised by the JSON/Parquet builders when sibling data files disagree on
# columns (e.g. SciCode1/SciCode ships problems_dev.jsonl with a
# 'general_solution' column that problems_test.jsonl lacks — the builder
# unifies the schema across ALL files, then fails generating the split whose
# file is missing the column).
_SCHEMA_MISMATCH_HINTS = ("must have the same columns", "missing columns")


def _matching_split_files(dataset: str, split: str) -> dict[str, list[str]] | None:
    """Repo data files whose name matches *split*, or None if none/no hub access.

    Used to work around cross-file schema mismatches: loading only the files
    for the requested split lets the builder infer a consistent schema.
    """
    import re
    from pathlib import Path

    try:
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(repo_id=dataset, repo_type="dataset")
    except Exception:
        return None
    data_exts = (".json", ".jsonl", ".parquet", ".csv", ".tsv")
    stem_re = re.compile(rf"(?:^|[_\-.]){re.escape(split)}(?:[_\-.]|[0-9]|$)", re.IGNORECASE)
    matched = sorted(
        f for f in files if f.lower().endswith(data_exts) and stem_re.search(Path(f).stem)
    )
    return {split: matched} if matched else None


def load_questions(
    bench: BenchmarkConfig,
    settings: Settings,
    row_filter: Callable[[dict], bool] | None = None,
    filter_stats: dict | None = None,
    bench_key: str | None = None,
) -> list[dict]:
    """Load and sample questions from a HuggingFace dataset.

    Uses a fixed seed so the same subset is used across runs. When ``row_filter``
    is given it is applied to the FULL dataset *before* sampling, so
    ``num_samples`` reflects the filtered population (e.g. SuperGPQA's "hard"
    subset) instead of silently shrinking after the fact. If ``filter_stats``
    is supplied and a filter is active, it is populated with ``available`` /
    ``pool`` / ``excluded`` counts so callers can report how many rows were
    dropped and why (e.g. code tasks the sandbox cannot run). ``bench_key``
    identifies the calling benchmark class for the cache — bound methods must
    not be used (their id() differs per instance and can even be reused after
    garbage collection, which would serve one benchmark another's questions).
    """
    if bench_key is not None:
        filter_id = bench_key
    elif row_filter is not None:
        filter_id = getattr(row_filter, "__qualname__", "lambda")
    else:
        filter_id = "all"
    cache_key = (
        f"{bench.name}/{bench.dataset}/{bench.subset}/{bench.split}/"
        f"{bench.revision or 'main'}/{bench.num_samples}/{settings.seed}/"
        f"{filter_id}"
    )
    with _cache_lock:
        if cache_key in _cache:
            return list(_cache[cache_key])

    label = bench.dataset + (f" ({bench.subset})" if bench.subset else "")
    console.print(f"  [dim]Loading {label}...[/dim]")
    log.info(f"Loading dataset {bench.dataset} (split={bench.split})")

    kwargs: dict = {"path": bench.dataset, "split": bench.split}
    if bench.subset:
        kwargs["name"] = bench.subset
    if bench.revision:
        kwargs["revision"] = bench.revision
    token = settings.hf_token
    if token:
        kwargs["token"] = token

    import os
    import warnings

    with _load_lock:
        # Re-check: another thread may have loaded this exact dataset while we
        # waited for the lock.
        with _cache_lock:
            if cache_key in _cache:
                return list(_cache[cache_key])

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=SyntaxWarning)
                ds = load_dataset(**kwargs)
        except Exception as e:
            err_str = str(e).lower()
            if "gated" in err_str or "401" in err_str or "token" in err_str:
                log.warning(
                    f"Dataset {bench.dataset} requires authentication; "
                    f"set {settings.hf_token_env}"
                )
                console.print(
                    f"  [red]Dataset {bench.dataset} requires authentication.[/red]\n"
                    f"  [red]Set the {settings.hf_token_env} environment variable with a "
                    f"HuggingFace token that has access to this dataset.[/red]"
                )
                raise

            # Schema mismatch across sibling data files: retry scoped to the
            # requested split's own file(s). An offline retry cannot fix a
            # schema error, so only fall back to it when this retry fails too.
            recovered = False
            if any(h in err_str for h in _SCHEMA_MISMATCH_HINTS):
                split_files = _matching_split_files(bench.dataset, bench.split)
                if split_files:
                    log.warning(
                        f"Dataset {bench.dataset} has inconsistent columns across data "
                        f"files; retrying split {bench.split!r} with explicit "
                        f"data_files={split_files}"
                    )
                    console.print(
                        f"  [yellow]Inconsistent dataset schema; loading only the "
                        f"{len(split_files[bench.split])} file(s) matching split "
                        f"'{bench.split}'...[/yellow]"
                    )
                    try:
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore", category=SyntaxWarning)
                            result = load_dataset(**{**kwargs, "data_files": split_files})
                            if isinstance(result, DatasetDict):
                                result = result[bench.split]
                            ds = result
                            recovered = True
                    except Exception as schema_retry_e:
                        log.warning(
                            f"data_files retry failed for {bench.dataset}: {schema_retry_e}"
                        )

            if not recovered:
                log.warning(f"Error loading {bench.dataset}: {e}. Attempting offline cache fallback...")
                console.print(f"  [yellow]Network error. Attempting offline fallback for {bench.dataset}...[/yellow]")
                prev_offline = os.environ.get("HF_DATASETS_OFFLINE")
                os.environ["HF_DATASETS_OFFLINE"] = "1"
                try:
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=SyntaxWarning)
                        ds = load_dataset(**kwargs)
                except Exception as fallback_e:
                    log.error(f"Offline fallback failed for {bench.dataset}: {fallback_e}")
                    console.print(f"  [red]Offline fallback failed for {bench.dataset}: {fallback_e}[/red]")
                    raise e from fallback_e
                finally:
                    if prev_offline is None:
                        os.environ.pop("HF_DATASETS_OFFLINE", None)
                    else:
                        os.environ["HF_DATASETS_OFFLINE"] = prev_offline

        available = len(ds)
        if available == 0:
            raise ValueError(f"Dataset {bench.dataset!r} split {bench.split!r} contains no examples.")

        if row_filter is not None:
            pool = []
            for i in range(available):
                try:
                    if row_filter(ds[i]):
                        pool.append(i)
                except Exception as e:
                    log.warning(f"Skipping corrupted row {i} during filtering: {e}")
                    continue
            if not pool:
                raise ValueError(
                    f"Dataset {bench.dataset!r} has no rows matching the benchmark filter."
                )
            if filter_stats is not None:
                filter_stats.update(
                    {"available": available, "pool": len(pool), "excluded": available - len(pool)}
                )
        else:
            pool = list(range(available))

        pool_size = len(pool)
        n = min(bench.num_samples, pool_size)
        if pool_size <= n:
            indices = pool
        else:
            rng = random.Random(settings.seed)
            indices = sorted(rng.sample(pool, n))

        questions = []
        for idx in indices:
            try:
                questions.append(dict(ds[idx]))
            except Exception as e:
                log.warning(f"Skipping corrupted row {idx}: {e}")
                continue

        with _cache_lock:
            _cache[cache_key] = list(questions)

    log.info(
        f"Dataset {bench.dataset} ready: available={available} pool={pool_size} "
        f"sampled={len(questions)} seed={settings.seed} "
        f"filter={filter_id if row_filter is not None else None}"
    )
    if row_filter is not None:
        console.print(
            f"  [dim]Sampled {len(questions)} questions from {pool_size} matching rows "
            f"({available} total, seeded random sample)[/dim]"
        )
    else:
        console.print(
            f"  [dim]Sampled {len(questions)} questions from {available} available (seeded random sample)[/dim]"
        )
    return questions
