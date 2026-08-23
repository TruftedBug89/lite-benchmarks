"""Tests for the bench_192 CLI wiring (model selection, config overrides, run path)."""

from __future__ import annotations

import json
import types
from unittest.mock import MagicMock

import bench_192
from lite_bench.config import ModelConfig


def _setup_root(tmp_path, monkeypatch):
    monkeypatch.setattr(bench_192, "ROOT", tmp_path)
    (tmp_path / "config.yaml").write_text(
        """
benchmarks:
  gpqa:
    dataset: example/dataset
    num_samples: 50
categories:
  science:
    benchmarks: [gpqa]
""",
        encoding="utf-8",
    )
    (tmp_path / "custom_models.json").write_text(
        json.dumps(
            [
                {
                    "id": "test-model",
                    "name": "Test Model",
                    "max_tokens": 8192,
                    "api_base": "http://192.168.50.57:8787/v1",
                }
            ]
        ),
        encoding="utf-8",
    )
    # Quiet the run log so tests don't touch the repo's logs/ directory.
    monkeypatch.setattr("lite_bench.logging_utils.open_run_log", lambda suffix="": MagicMock())


def _probe_ok(monkeypatch):
    entered = MagicMock()
    entered.read.return_value = b'{"ok": true}'
    holder = MagicMock()
    holder.__enter__.return_value = entered
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: holder)


def _args(dry_run: bool) -> types.SimpleNamespace:
    return types.SimpleNamespace(samples=None, concurrency=None, timeout=None, dry_run=dry_run)


def test_build_model_converts_custom_entry():
    model = bench_192._build_model(
        {
            "id": "m1",
            "name": "Model One",
            "thinking_effort": "high",
            "max_tokens": 4096,
            "api_base": "http://x/v1",
            "api_key_env": "KEY_ENV",
            "quantization": "Q5",
            "kv_quant": "q8_0",
            "flash_attention": True,
        }
    )
    assert isinstance(model, ModelConfig)
    assert model.id == "m1"
    assert model.max_tokens == 4096
    assert model.api_key_env == "KEY_ENV"
    # Invalid max_tokens falls back to None (settings default), never crashes.
    assert bench_192._build_model({"id": "m2", "max_tokens": -5}).max_tokens is None


def test_run_benchmarks_dry_run_validates(tmp_path, monkeypatch):
    _setup_root(tmp_path, monkeypatch)
    ran = []
    monkeypatch.setattr("lite_bench.engine.run_engine", lambda **kw: ran.append(kw) or {})
    code = bench_192.run_benchmarks(["test-model"], _args(dry_run=True))
    assert code == 0
    assert not ran  # dry run never calls the engine


def test_run_benchmarks_unknown_model_is_hard_error(tmp_path, monkeypatch, capsys):
    _setup_root(tmp_path, monkeypatch)
    code = bench_192.run_benchmarks(["not-defined"], _args(dry_run=True))
    assert code == 2
    assert "not defined in custom_models.json" in capsys.readouterr().err


def test_run_benchmarks_actually_runs_engine(tmp_path, monkeypatch, capsys):
    """--bench must run the engine (previously it probed and exited 0 with a
    'wire engine.run() here' message and NO results)."""
    _setup_root(tmp_path, monkeypatch)
    _probe_ok(monkeypatch)
    captured = {}

    def _fake_engine(**kw):
        captured.update(kw)
        return {"Test Model": {"summary": {"overall_score": 0.5},
                               "gpqa": {"score": 0.5, "answered_score": 0.5, "correct": 1, "total": 2}}}

    saved = []
    monkeypatch.setattr("lite_bench.engine.run_engine", _fake_engine)
    monkeypatch.setattr("lite_bench.results_store.save_results",
                        lambda results, config, rd, fn: saved.append((rd, fn)) or "x")
    monkeypatch.setattr("lite_bench.results_store.append_run_history", lambda *a, **k: saved.append("history"))

    code = bench_192.run_benchmarks(["test-model"], _args(dry_run=False))
    assert code == 0
    assert [m.id for m in captured["models"]] == ["test-model"]
    assert "gpqa" in captured["benchmarks"]
    assert any(s == "history" for s in saved)  # history appended
    out = capsys.readouterr().out
    assert "score=0.5" in out  # summary printed


def test_run_benchmarks_engine_failure_exits_1(tmp_path, monkeypatch):
    _setup_root(tmp_path, monkeypatch)
    _probe_ok(monkeypatch)

    def _boom(**kw):
        raise RuntimeError("judge unreachable")

    monkeypatch.setattr("lite_bench.engine.run_engine", _boom)
    code = bench_192.run_benchmarks(["test-model"], _args(dry_run=False))
    assert code == 1


def test_run_benchmarks_overrides_are_applied(tmp_path, monkeypatch):
    """--samples/--concurrency/--timeout override the loaded config via
    dataclasses.replace (frozen dataclasses are never mutated in place)."""
    _setup_root(tmp_path, monkeypatch)
    _probe_ok(monkeypatch)
    captured = {}

    def _fake_engine(**kw):
        captured["settings"] = kw["config"].settings
        captured["benchmarks"] = kw["benchmarks"]
        return {"Test Model": {}}

    monkeypatch.setattr("lite_bench.engine.run_engine", _fake_engine)
    monkeypatch.setattr("lite_bench.results_store.save_results", lambda *a, **k: "x")
    monkeypatch.setattr("lite_bench.results_store.append_run_history", lambda *a, **k: None)

    args = types.SimpleNamespace(samples=3, concurrency=7, timeout=99, dry_run=False)
    assert bench_192.run_benchmarks(["test-model"], args) == 0
    assert captured["settings"].max_concurrency == 7
    assert captured["settings"].request_timeout == 99
    assert captured["benchmarks"]["gpqa"].num_samples == 3
