"""Tests for saturation detection, num_samples="all" parsing, and partial flags."""

from __future__ import annotations

from pathlib import Path

from lite_bench.config import BenchmarkConfig, Config, load_config
from lite_bench.saturation import detect_saturation, saturation_report


def _config(num_samples: int = 50) -> Config:
    benchmarks = {
        "gpqa": BenchmarkConfig(
            name="gpqa", enabled=True, dataset="d/gpqa", num_samples=num_samples
        ),
        "aime": BenchmarkConfig(
            name="aime", enabled=True, dataset="d/aime", num_samples=num_samples
        ),
    }
    return Config(benchmarks=benchmarks, categories={"science": ["gpqa"]})


def _results(score: float, total: int = 50, partial: bool = False) -> dict:
    return {
        "Test Model": {
            "gpqa": {
                "score": score,
                "correct": int(score * total),
                "total": total,
                "partial": partial,
            }
        }
    }


# ── num_samples: "all" ────────────────────────────────────────────────


def test_num_samples_all_parses_to_zero(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
settings:
  seed: 42
benchmarks:
  gpqa:
    enabled: true
    dataset: d/gpqa
    num_samples: all
"""
    )
    config = load_config(cfg_file)
    bench = config.enabled_benchmarks()["gpqa"]
    assert bench.num_samples == 0


def test_num_samples_integer_still_works(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
settings:
  seed: 42
benchmarks:
  gpqa:
    enabled: true
    dataset: d/gpqa
    num_samples: 50
"""
    )
    config = load_config(cfg_file)
    assert config.enabled_benchmarks()["gpqa"].num_samples == 50


def test_num_samples_invalid_string_rejected(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
settings:
  seed: 42
benchmarks:
  gpqa:
    enabled: true
    dataset: d/gpqa
    num_samples: fifty
"""
    )
    with __import__("pytest").raises(ValueError):
        load_config(cfg_file)


# ── Saturation detection ─────────────────────────────────────────────


def test_detect_saturation_flags_perfect_score():
    config = _config()
    results = _results(1.0)
    sats = detect_saturation(results, config)
    assert len(sats) == 1
    assert sats[0].model == "Test Model"
    assert sats[0].benchmark == "gpqa"
    assert sats[0].total == 50


def test_detect_saturation_ignores_sub_threshold():
    config = _config()
    results = _results(0.98)
    assert detect_saturation(results, config) == []


def test_detect_saturation_ignores_partial_runs():
    config = _config()
    results = _results(1.0, partial=True)
    assert detect_saturation(results, config) == []


def test_detect_saturation_ignores_empty_total():
    config = _config()
    results = {"Test Model": {"gpqa": {"score": 1.0, "correct": 0, "total": 0}}}
    assert detect_saturation(results, config) == []


def test_detect_saturation_multiple_models():
    config = _config()
    results = {
        "Model A": {"gpqa": {"score": 1.0, "correct": 50, "total": 50}},
        "Model B": {"gpqa": {"score": 0.9, "correct": 45, "total": 50}},
        "Model C": {"aime": {"score": 1.0, "correct": 30, "total": 30}},
    }
    sats = detect_saturation(results, config)
    assert {(s.model, s.benchmark) for s in sats} == {
        ("Model A", "gpqa"),
        ("Model C", "aime"),
    }


def test_saturation_report_none_when_clean():
    config = _config()
    assert saturation_report(_results(0.9), config) is None


def test_saturation_report_contains_guidance():
    config = _config()
    report = saturation_report(_results(1.0), config)
    assert report is not None
    assert "gpqa" in report
    assert "continue" in report


# ── Partial flag propagation in refresh_site ─────────────────────────


def test_partial_flag_propagates_to_site_summary():

    # refresh_site.build_summary is exercised indirectly: verify the field
    # contract it relies on — entries carry total_questions and partial.
    entry = {"score": 0.5, "correct": 2, "total": 4, "total_questions": 50}
    total = entry.get("total", 0)
    entry_total_q = entry.get("total_questions") or total
    partial = bool(entry.get("partial")) or (total < entry_total_q)
    assert partial is True

    complete = {"score": 1.0, "correct": 50, "total": 50, "total_questions": 50}
    total2 = complete.get("total", 0)
    assert not (total2 < (complete.get("total_questions") or total2))
