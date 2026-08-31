from __future__ import annotations

import contextlib
import glob
import json
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from lite_bench.config import BenchmarkConfig, Config, Settings
from lite_bench.results_store import SCHEMA_VERSION, load_latest_results, save_results


def _config() -> Config:
    """Minimal config with one enabled, categorised benchmark."""
    benchmarks = {
        "gpqa": BenchmarkConfig(name="gpqa", enabled=True, dataset="d/gpqa", num_samples=5)
    }
    return Config(benchmarks=benchmarks, categories={"science": ["gpqa"]})


def _strict_json(text: str, source: str) -> dict:
    """Parse with a parser that rejects the non-standard NaN/Infinity literals."""

    def _reject_constant(name: str):
        raise AssertionError(f"non-standard JSON literal {name!r} in {source}")

    return json.loads(text, parse_constant=_reject_constant)


def test_results_store_schema_v2_and_zombie_key_dropping(tmp_path: Path):
    settings = Settings(results_dir=str(tmp_path))
    benchmarks = {
        "gpqa": BenchmarkConfig(name="gpqa", enabled=True, dataset="nichenshun/gpqa_diamond", num_samples=50)
    }
    config = Config(benchmarks=benchmarks, settings=settings)

    raw_data = {
        "schema_version": 1,
        "models": {
            "Test Model": {
                "model_id": "test/model",
                "gpqa": {"score": 0.8, "correct": 4, "total": 5},
                "arc": {"score": 0.5, "correct": 5, "total": 10},  # Zombie key (not in config)
                "gsm8k": {"score": 0.9, "correct": 9, "total": 10},  # Zombie key
            }
        },
    }

    file_path = tmp_path / "latest.json"
    file_path.write_text(json.dumps(raw_data), encoding="utf-8")

    # Load should drop zombie keys (arc, gsm8k)
    cleaned = load_latest_results(config, path=file_path)

    assert "Test Model" in cleaned
    assert "gpqa" in cleaned["Test Model"]
    assert "arc" not in cleaned["Test Model"]
    assert "gsm8k" not in cleaned["Test Model"]

    # Save results should include schema_version: 2
    saved_path = save_results(cleaned, config, results_dir=str(tmp_path), filename="saved.json")
    saved_json = json.loads(Path(saved_path).read_text(encoding="utf-8"))

    assert saved_json["schema_version"] == SCHEMA_VERSION
    assert "environment" in saved_json
    assert "python_version" in saved_json["environment"]


def test_aggregate_scores_and_metrics():
    from lite_bench.results_store import aggregate
    benchmarks = {
        "gpqa": BenchmarkConfig(name="gpqa", enabled=True, dataset="", num_samples=50),
        "gsm8k": BenchmarkConfig(name="gsm8k", enabled=True, dataset="", num_samples=50),
        "mbpp": BenchmarkConfig(name="mbpp", enabled=True, dataset="", num_samples=50),
        "drop": BenchmarkConfig(name="drop", enabled=False, dataset="", num_samples=50),
    }
    categories = {
        "knowledge": ["gpqa"],
        "math": ["gsm8k"],
        "coding": ["mbpp"],
    }
    config = Config(benchmarks=benchmarks, categories=categories)
    
    mdata = {
        "gpqa": {
            "score": 0.5,
            "input_tokens": 100, "output_tokens": 50, "thinking_tokens": 10, "total_tokens": 150,
            "total_cost_usd": 0.01,
            "avg_tokens_per_second": 20.0,
            "avg_time_ms": 1000,
            "total_time_ms": 1000,
        },
        "gsm8k": {
            "score": 0.8,
            "input_tokens": 200, "output_tokens": 100, "thinking_tokens": 20, "total_tokens": 300,
            "total_cost_usd": 0.02,
            "avg_tokens_per_second": 40.0,
            "avg_time_ms": 2000,
            "total_time_ms": 2000,
        },
        "mbpp": {
            "score": None, # Failed or incomplete
            "input_tokens": 50, "output_tokens": 0, "thinking_tokens": 0, "total_tokens": 50,
            "total_cost_usd": 0.005,
        },
        "drop": {
            "score": 1.0, # Disabled, should not count
            "input_tokens": 999
        }
    }

    aggregate(mdata, config)

    summary = mdata["summary"]

    # mbpp is None, so score is ignored for overall/categories
    assert summary["overall_score"] == pytest.approx(0.65) # (0.5 + 0.8) / 2
    assert summary["knowledge_score"] == 0.5
    assert summary["math_score"] == 0.8
    assert summary["coding_score"] is None
    assert summary["completed_benchmarks"] == 2
    assert summary["total_benchmarks"] == 3
    assert summary["is_complete"] is False

    assert summary["total_input_tokens"] == 350 # 100 + 200 + 50
    assert summary["total_output_tokens"] == 150
    assert summary["total_thinking_tokens"] == 30
    assert summary["total_all_tokens"] == 500

    assert summary["total_cost_usd"] == pytest.approx(0.035)

    # Token-weighted throughput: (50+10 + 100+20) tokens / (1s + 2s) = 60 tok/s
    # (a plain mean of the per-benchmark averages would report 30).
    assert summary["avg_tokens_per_second"] == 60.0
    assert summary["avg_time_ms"] == 1500 # (1000+2000)/2


def test_aggregate_zero_cost_is_zero_not_none():
    """A genuinely free run reports 0.0 — distinguishable from unknown (None)."""
    from lite_bench.results_store import aggregate

    benchmarks = {
        "gpqa": BenchmarkConfig(name="gpqa", enabled=True, dataset="", num_samples=50),
    }
    config = Config(benchmarks=benchmarks, categories={"science": ["gpqa"]})
    mdata = {"gpqa": {"score": 1.0, "total_cost_usd": 0.0}}
    aggregate(mdata, config)
    assert mdata["summary"]["total_cost_usd"] == 0.0


def test_compute_question_hash_covers_full_content_and_config():
    """The hash keys the FULL question content plus sampling config, so
    benchmarks with exotic column names (tau_bench conversations) can never
    collide across dataset revisions or seeds."""
    from lite_bench.results_store import compute_question_hash

    q1 = [{"conversations": [{"role": "user", "content": "x"}]}]
    q2 = [{"conversations": [{"role": "user", "content": "COMPLETELY DIFFERENT"}]}]
    bench = BenchmarkConfig(name="tau_bench", enabled=True, dataset="d", num_samples=1)

    # Same content -> deterministic; different content -> different hash
    h1 = compute_question_hash(q1, bench, Settings(seed=42))
    assert h1 == compute_question_hash(q1, bench, Settings(seed=42))
    assert h1 != compute_question_hash(q2, bench, Settings(seed=42))

    # Config changes invalidate the sample identity: seed, revision, count.
    assert h1 != compute_question_hash(q1, bench, Settings(seed=43))
    rev_bench = BenchmarkConfig(name="tau_bench", enabled=True, dataset="d", num_samples=1, revision="abc")
    assert h1 != compute_question_hash(q1, rev_bench, Settings(seed=42))
    n_bench = BenchmarkConfig(name="tau_bench", enabled=True, dataset="d", num_samples=2)
    assert h1 != compute_question_hash(q1, n_bench, Settings(seed=42))

    assert len(h1) == 12


# --- 5.1: multi-process history appends must not lose entries ---------------

def test_history_lock_is_released_after_append(tmp_path: Path, monkeypatch):
    """The lock dir holds an "owner" file, so releasing it with os.rmdir() used
    to fail (ENOTEMPTY) silently and leave the lock held forever — every later
    append then fell back to the unlocked, racy path."""
    import lite_bench.results_store as store

    # Short wait so the fallback path is reached quickly when the lock leaks
    # (production uses 30s; a leaked lock is detected either way).
    monkeypatch.setattr(store, "_HISTORY_LOCK_WAIT_SECONDS", 2.0)

    store.append_run_history(
        {"m": {"gpqa": {"score": 0.5}}}, _config(), results_dir=str(tmp_path)
    )
    assert not (tmp_path / "history.lock").exists(), "history lock was never released"

    # A second append must acquire the lock again rather than warn and write
    # without it (which is what lets concurrent writers clobber each other).
    with patch.object(store.log, "warning") as warn:
        store.append_run_history(
            {"m": {"gpqa": {"score": 0.6}}}, _config(), results_dir=str(tmp_path)
        )
    assert warn.call_count == 0, [c.args for c in warn.call_args_list]
    assert len(store.load_run_history(str(tmp_path))) == 2
    assert not (tmp_path / "history.lock").exists()


def test_concurrent_history_writers_do_not_lose_entries(tmp_path: Path, monkeypatch):
    """Concurrent writers (separate processes, or threads that do not share the
    in-process lock) must not overwrite each other's history entries."""
    import lite_bench.results_store as store

    # Separate processes never share the threading lock, so neutralise it: only
    # the on-disk lock can protect the file in that situation.
    monkeypatch.setattr(store, "_history_lock", contextlib.nullcontext())
    # Comfortably longer than one lock-protected append (tens of ms), so a
    # healthy writer is never overtaken; short enough that a leaked lock is
    # detected in seconds instead of the production 30s.
    monkeypatch.setattr(store, "_HISTORY_LOCK_WAIT_SECONDS", 3.0)

    n_writers, n_appends = 3, 2
    # Every writer starts each append at the same instant, so unsynchronised
    # writers really do overlap their read -> write windows.
    barrier = threading.Barrier(n_writers)
    errors: list[BaseException] = []

    def writer(idx: int) -> None:
        try:
            for i in range(n_appends):
                barrier.wait(timeout=60)
                store.append_run_history(
                    {f"model-{idx}-{i}": {"gpqa": {"score": 0.1 * (idx + i + 1)}}},
                    _config(),
                    results_dir=str(tmp_path),
                )
        except BaseException as exc:  # surfaced below instead of hanging the barrier
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(n_writers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)

    assert not errors, errors
    assert not any(t.is_alive() for t in threads)
    history = store.load_run_history(str(tmp_path))
    assert len(history) == n_writers * n_appends, (
        f"lost {n_writers * n_appends - len(history)} history entries to concurrent writes"
    )
    assert not (tmp_path / "history.lock").exists()


# --- 5.2: NaN / Infinity must never be emitted as bare literals -------------

def test_non_finite_floats_are_written_as_null(tmp_path: Path):
    """NaN/Inf are not valid JSON; strict parsers (browser JSON.parse) reject
    them, so they must be written as null instead."""
    results = {
        "m": {
            "gpqa": {
                "score": float("nan"),
                "avg_time_ms": float("inf"),
                "avg_tokens_per_second": float("-inf"),
                "percentiles": (float("nan"), float("inf")),
                "details": [{"tps": float("nan")}, {"ok": 1.0}],
            }
        }
    }
    path = save_results(results, _config(), results_dir=str(tmp_path), filename="latest.json")
    text = Path(path).read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text

    data = _strict_json(text, str(path))
    gpqa = data["models"]["m"]["gpqa"]
    assert gpqa["score"] is None
    assert gpqa["avg_time_ms"] is None
    assert gpqa["avg_tokens_per_second"] is None
    # Tuples are rendered as arrays by json, so their contents must be cleaned
    # too — this is the case the naive dict/list-only sanitizer missed.
    assert gpqa["percentiles"] == [None, None]
    assert gpqa["details"][0]["tps"] is None
    assert gpqa["details"][1]["ok"] == 1.0


def test_non_finite_dict_keys_do_not_break_serialization(tmp_path: Path):
    """json stringifies a float key with repr(), so `{nan: ...}` is the one
    place a non-finite value can bypass a values-only sanitizer. With
    allow_nan=False (the write-path backstop) it would raise and abort the run,
    so the sanitizer has to cover keys too."""
    results = {"m": {"gpqa": {float("nan"): float("inf"), "score": 1.0}}}
    path = save_results(results, _config(), results_dir=str(tmp_path), filename="latest.json")
    text = Path(path).read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    assert _strict_json(text, str(path))["models"]["m"]["gpqa"]["score"] == 1.0


def test_history_with_non_finite_scores_is_strict_json(tmp_path: Path):
    """A NaN score must not make history.json unparseable for the leaderboard."""
    import lite_bench.results_store as store

    store.append_run_history(
        {"m": {"gpqa": {"score": float("nan")}}, "other": {"gpqa": {"score": float("inf")}}},
        _config(),
        results_dir=str(tmp_path),
    )
    hp = tmp_path / "history.json"
    data = _strict_json(hp.read_text(encoding="utf-8"), str(hp))
    assert len(data) == 1
    assert data[0]["models"]["m"]["overall_score"] is None
    assert data[0]["models"]["other"]["overall_score"] is None


# --- 7.2: historical-results loading must not depend on ambient state -------

def test_historical_results_loading_is_hermetic(tmp_path: Path, monkeypatch):
    """Hermetic stand-in for the results-loading test that globbed the repo's
    own results/ directory: the fixtures are built in a temp dir, so the outcome
    cannot depend on whether this machine has ever run a benchmark."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "latest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,  # legacy file
                "models": {
                    "Old Model": {
                        "model_id": "old/model",
                        "gpqa": {"score": 0.4, "correct": 2, "total": 5},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (results_dir / "history.json").write_text(
        json.dumps([{"timestamp": "2025-01-01T00:00:00+00:00", "models": {}}]), encoding="utf-8"
    )
    (results_dir / "run_manifest.json").write_text(
        json.dumps({"schema_version": 1, "progress": {}}), encoding="utf-8"
    )

    monkeypatch.chdir(tmp_path)  # the flaky original resolved "results/**" from CWD
    files = sorted(glob.glob("results/**/*.json", recursive=True))
    assert len(files) == 3

    config = _config()
    for filepath in files:
        loaded = load_latest_results(config, filepath)
        assert isinstance(loaded, dict)
        for mname, mdata in loaded.items():
            assert "summary" in mdata, f"{mname} in {filepath} missing summary rollup"
            assert "completed_benchmarks" in mdata["summary"]
            assert "overall_score" in mdata["summary"]

    assert "Old Model" in load_latest_results(config, "results/latest.json")
    # Non-leaderboard files parse to an empty mapping instead of crashing.
    assert load_latest_results(config, "results/history.json") == {}
    assert load_latest_results(config, "results/run_manifest.json") == {}


def test_historical_results_loading_with_no_result_files(tmp_path: Path, monkeypatch):
    """A fresh checkout / clean CI has an empty results/ — loading must be
    well-defined there, not a hard failure on missing files."""
    from lite_bench.results_store import load_run_history

    monkeypatch.chdir(tmp_path)
    assert glob.glob("results/**/*.json", recursive=True) == []
    assert load_latest_results(_config(), "results/latest.json") == {}
    assert load_run_history("results") == []
