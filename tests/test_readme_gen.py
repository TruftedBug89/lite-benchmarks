"""Tests for the data-driven scoring disclosure in readme_gen."""

from __future__ import annotations

from lite_bench.config import BenchmarkConfig, Config, Settings
from lite_bench.readme_gen import _judge_usage, generate


def _config() -> Config:
    benchmarks = {
        "gpqa": BenchmarkConfig(name="gpqa", enabled=True, dataset="d", num_samples=2),
        "aime": BenchmarkConfig(name="aime", enabled=True, dataset="d", num_samples=2),
    }
    return Config(
        benchmarks=benchmarks,
        categories={"science": ["gpqa"], "math": ["aime"]},
        settings=Settings(),
    )


def _results(gpqa_judge: bool) -> dict:
    gpqa_detail = {
        "question_id": 0,
        "status": "success",
        "score": 1.0,
        "judge_used": True,
        "judge_response": "[Primary (openai/gpt-4o)] verdict",
    } if gpqa_judge else {
        "question_id": 0,
        "status": "success",
        "score": 1.0,
        "judge_response": "Deterministic verifier (gpqa): score 1.0",
    }
    return {
        "Model A": {
            "model_id": "test/model",
            "gpqa": {"score": 1.0, "correct": 2, "total": 2, "details": [gpqa_detail, dict(gpqa_detail)]},
            "aime": {
                "score": 0.5, "correct": 1, "total": 2,
                "details": [
                    {"question_id": 0, "status": "success", "score": 1.0, "judge_response": "Deterministic verifier (aime): score 1.0"},
                    {"question_id": 1, "status": "success", "score": 0.0, "judge_response": "Deterministic verifier (aime): score 0.0"},
                ],
            },
        }
    }


def test_judge_usage_detected_from_details():
    usage = _judge_usage(_results(gpqa_judge=True), ["gpqa", "aime"])
    assert set(usage) == {"gpqa"}
    assert any("gpt-4o" in p for p in usage["gpqa"])

    assert _judge_usage(_results(gpqa_judge=False), ["gpqa", "aime"]) == {}


def test_legacy_judge_response_marker_is_detected():
    results = {
        "Model A": {
            "gpqa": {
                "score": 1.0,
                "details": [{"question_id": 0, "status": "success", "score": 1.0,
                             "judge_response": "[Fallback (openai/gpt-4o-mini)] ok"}],
            }
        }
    }
    usage = _judge_usage(results, ["gpqa"])
    assert set(usage) == {"gpqa"}


def test_programmatic_claim_only_when_no_judge_was_used():
    cfg = _config()
    clean = generate(_results(gpqa_judge=False), cfg, [])
    assert "100% programmatic scoring" in clean
    assert "LLM-as-judge was used for" not in clean

    judged = generate(_results(gpqa_judge=True), cfg, [])
    assert "100% programmatic scoring" not in judged
    assert "LLM-as-judge was used for" in judged
    assert "GPQA" in judged  # names the judge-scored benchmark
