from __future__ import annotations

import json
from pathlib import Path

import pytest

from lite_bench.config import BenchmarkConfig, Config, Settings
from lite_bench.results_store import SCHEMA_VERSION, load_latest_results, save_results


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
