"""HuggingFace dataset loading and deterministic sampling.

Invariant (do not "simplify" this away): **a cache key must be a pure function
of dataset identity + filter identity.** The key covers
name/dataset/subset/split/revision/num_samples/seed *and* the row filter's
content-derived fingerprint (see :func:`_filter_fingerprint`). Reducing the
filter back to a ``"filtered"``/``"all"`` flag re-introduces audit 4.1: two
benchmarks on the same dataset/seed/count with different predicates collide,
and the second is silently served the first's questions — corrupting every
score it produces.
"""

from __future__ import annotations

import hashlib
import random
import threading
import types
from collections.abc import Callable
from typing import Any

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

_MISSING = object()


def _stable_repr(value: Any, depth: int = 0) -> str:
    """Address-free repr, safe for use inside a cache key.

    Plain ``repr()`` falls back to ``<Foo object at 0x...>`` for objects without
    a custom ``__repr__``; embedding that in a cache key would change the key on
    every run and silently disable the dataset cache.
    """
    if depth > 4:
        return "..."
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return f"{type(value).__name__}:{value!r}"
    if isinstance(value, types.ModuleType):
        return f"<module {getattr(value, '__name__', '?')}>"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_stable_repr(v, depth + 1) for v in value) + "]"
    if isinstance(value, (set, frozenset)):
        return "{" + ",".join(sorted(_stable_repr(v, depth + 1) for v in value)) + "}"
    if isinstance(value, dict):
        return (
            "{"
            + ",".join(
                f"{_stable_repr(k, depth + 1)}:{_stable_repr(v, depth + 1)}"
                for k, v in value.items()
            )
            + "}"
        )
    return f"<{type(value).__module__}.{type(value).__qualname__}>"


def _filter_fingerprint(row_filter: Callable[[dict], bool]) -> str:
    """Return a stable, content-derived identity for a row filter callable.

    ``__qualname__`` alone cannot tell two filters apart — every lambda is
    literally named ``"<lambda>"`` — so two benchmarks sharing a dataset, split,
    seed and sample count but using *different* predicates would collide in the
    dataset cache and one would silently be served the other's questions.

    The digest therefore covers the callable's bytecode, its constants and
    nested code objects, the names it references (resolved against its globals,
    so two same-named module-level thresholds do not collide), its closure
    cells, and any ``functools.partial`` arguments / bound-method state. Two
    filters that really are the same predicate keep the same digest and still
    share a cache entry.
    """
    parts: list[str] = []

    def walk(func: Any, depth: int = 0) -> None:
        if func is None or depth > 4:
            return
        parts.append(str(getattr(func, "__qualname__", None) or type(func).__qualname__))

        code = getattr(func, "__code__", None)
        if isinstance(code, types.CodeType):
            # No co_firstlineno: two textually identical lambdas on different
            # lines are the same predicate and must share the cache entry.
            parts.append(code.co_filename)
            parts.append(hashlib.sha1(code.co_code).hexdigest())
            parts.append("|".join(code.co_names))
            for const in code.co_consts:
                if isinstance(const, types.CodeType):
                    parts.append(hashlib.sha1(const.co_code).hexdigest())
                else:
                    parts.append(_stable_repr(const))
            globals_ = getattr(func, "__globals__", None)
            if isinstance(globals_, dict):
                for name in code.co_names:
                    value = globals_.get(name, _MISSING)
                    parts.append(f"{name}={_stable_repr(value)}")

        closure = getattr(func, "__closure__", None) or ()
        for cell in closure:
            try:
                parts.append(_stable_repr(cell.cell_contents))
            except ValueError:  # not yet bound (recursive closure)
                parts.append("<empty>")

        owner = getattr(func, "__self__", None)
        if owner is not None and not isinstance(owner, types.ModuleType):
            owner_state = getattr(owner, "__dict__", None)
            parts.append(
                _stable_repr(owner_state) if isinstance(owner_state, dict) else "<no-state>"
            )
        # Callable objects (and configured instances) carry their configuration
        # as attributes — two instances of the same class must not share a key.
        state = getattr(func, "__dict__", None)
        if isinstance(state, dict) and state:
            parts.append(_stable_repr(state))

        for attr in ("func", "__func__"):  # functools.partial / bound method
            inner = getattr(func, attr, None)
            if inner is not None and inner is not func:
                walk(inner, depth + 1)
        for arg in getattr(func, "args", ()) or ():  # functools.partial
            parts.append(_stable_repr(arg))
        keywords = getattr(func, "keywords", None)
        if isinstance(keywords, dict):
            parts.append(_stable_repr(keywords))

    walk(row_filter)
    digest = hashlib.sha1("\x00".join(parts).encode("utf-8", "replace")).hexdigest()[:16]
    label = str(getattr(row_filter, "__qualname__", None) or type(row_filter).__qualname__)
    return f"{label}#{digest}"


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
    identifies the calling benchmark class for the cache and takes precedence
    over the filter's own content-derived identity (see
    :func:`_filter_fingerprint`), which is what keeps two benchmarks with
    different filters from being served each other's questions.
    """
    if bench_key is not None:
        filter_id = bench_key
    elif row_filter is not None:
        # Content-derived identity: two different filters must never share a
        # cache entry, even when both are lambdas (see _filter_fingerprint).
        filter_id = _filter_fingerprint(row_filter)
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
        # num_samples <= 0 (or "all") means take the ENTIRE filtered pool, so a
        # benchmark can be run on its full dataset instead of a fixed sample.
        full_coverage = bench.num_samples is None or bench.num_samples <= 0
        if full_coverage or pool_size <= bench.num_samples:
            indices = pool
        else:
            rng = random.Random(settings.seed)
            indices = sorted(rng.sample(pool, bench.num_samples))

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
