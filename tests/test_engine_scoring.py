"""Score-denominator policy, harness-error abort, and journal resume tests."""

from __future__ import annotations

import json
import threading
import time
from unittest.mock import MagicMock, patch

from lite_bench.config import BenchmarkConfig, Config, ModelConfig, Settings
from lite_bench.engine import (
    _journal_append,
    _journal_path,
    _journal_replay,
    _journal_start,
    run_engine,
)


class QuietCallbacks:
    def on_event(self, model_name, message):
        pass

    def on_question_retry(self, model_name, bench_name, info):
        pass

    def on_benchmark_start(self, model_name, bench_name, total):
        pass

    def on_question_done(self, model_name, bench_name, detail):
        pass

    def on_benchmark_done(self, model_name, bench_name, summary):
        pass

    def on_model_done(self, model_name):
        pass


def _make_config(n_questions: int, settings: Settings) -> Config:
    models = [ModelConfig(id="fake/m0", name="Model 0")]
    benches = {
        "b0": BenchmarkConfig(name="b0", enabled=True, dataset="fake", num_samples=n_questions),
    }
    return Config(models=models, benchmarks=benches, categories={}, settings=settings)


def _fake_bench(questions):
    bench = MagicMock()
    bench.requires_code_execution = False
    bench.display_name = "FakeBench"
    bench.exclusion_note = lambda: None
    bench.load.return_value = questions
    return bench


def _run_with_details(tmp_path, statuses_by_qi, config=None):
    """Run one model/benchmark whose per-question outcome status is dictated by
    statuses_by_qi; returns the benchmark summary dict."""
    n = len(statuses_by_qi)
    settings = Settings(max_concurrency=1, results_dir=str(tmp_path), max_retries=1)
    config = config or _make_config(n, settings)
    lock = threading.Lock()
    done_qs: list[int] = []

    def fake_question(qi, q, bench, model, settings_, should_stop=None, *rest):
        with lock:
            done_qs.append(qi)
        time.sleep(0.05)  # let the poll loop observe progress mid-benchmark
        status = statuses_by_qi[qi]
        score = 1.0 if (status == "success" and qi == 0) else 0.0
        d = {"question_id": qi, "status": status, "score": score}
        if status == "eval_error":
            d["error_msg"] = "scorer exploded"
        return d

    with (
        patch("lite_bench.engine.create_benchmark", side_effect=lambda *a, **k: _fake_bench([{"i": i} for i in range(n)])),
        patch("lite_bench.engine.process_question", side_effect=fake_question),
        patch("lite_bench.engine.aggregate", lambda *a, **k: None),
        patch("lite_bench.engine.save_results", lambda *a, **k: None),
    ):
        results = run_engine(config, config.models, config.benchmarks, callbacks=QuietCallbacks())
    return results["Model 0"]["b0"], done_qs


def test_headline_score_counts_provider_errors_as_wrong(tmp_path):
    """qi0 success(1.0), qi1 provider error, qi2 success(0.0), qi3 eval_error.

    - headline score: provider error counts as WRONG -> 1/3
    - answered_score: graded successes only -> 1/2
    - eval_error: excluded from BOTH denominators
    """
    summary, _ = _run_with_details(
        tmp_path, ["success", "error", "success", "eval_error"]
    )
    assert summary["score"] == round(1 / 3, 4)
    assert summary["answered_score"] == 0.5
    assert summary["correct"] == 1
    assert summary["total"] == 3  # 4 attempted minus the eval_error
    assert summary["eval_error_count"] == 1
    assert summary["provider_error_count"] == 1
    assert summary["attempted"] == 4


def test_all_provider_errors_is_zero_not_none(tmp_path):
    """A model failing every question provider-side scores 0.0 — it must not
    vanish from the leaderboard (previously score=None by exclusion)."""
    summary, _ = _run_with_details(tmp_path, ["error", "error"])
    assert summary["score"] == 0.0
    assert summary["answered_score"] is None


def test_eval_error_storm_aborts_benchmark(tmp_path):
    """More than 25% scorer failures aborts the remaining questions of the
    benchmark and flags a harness problem instead of burning spend."""
    statuses = [
        "eval_error", "success", "eval_error", "success",
        "eval_error", "success", "success", "success",
    ]
    summary, done_qs = _run_with_details(tmp_path, statuses)
    assert summary.get("harness_error") is True
    assert summary["eval_error_count"] == 3
    # 3 eval errors > 25% of 8 questions -> abort before running everything.
    assert len(done_qs) < len(statuses)


def test_journal_roundtrip_and_stale_detection(tmp_path):
    journal = _journal_path(str(tmp_path), "Model 0", "b0")
    assert _journal_start(journal, "hashA")

    d0 = {"question_id": 0, "status": "success", "score": 1.0}
    d1 = {"question_id": 1, "status": "cancelled", "score": 0.0}
    _journal_append(journal, "hashA", d0)
    _journal_append(journal, "hashA", d1)

    replayed = _journal_replay(journal, "hashA")
    assert set(replayed) == {0}  # cancelled questions are retried, not replayed
    assert replayed[0]["score"] == 1.0

    # A different hash (config/dataset/seed change) invalidates the journal.
    assert _journal_replay(journal, "hashB") == {}


def test_journal_resume_skips_answered_questions(tmp_path):
    """A crash-recovered journal seeds the run: answered questions are not
    re-generated (no double spend), the rest run normally."""
    settings = Settings(max_concurrency=1, results_dir=str(tmp_path), max_retries=1)
    config = _make_config(4, settings)
    questions = [{"i": i} for i in range(4)]

    from lite_bench.results_store import compute_question_hash

    bench_cfg = config.benchmarks["b0"]
    q_hash = compute_question_hash(questions, bench_cfg, settings)
    journal = _journal_path(str(tmp_path), "Model 0", "b0")
    assert _journal_start(journal, q_hash)
    _journal_append(journal, q_hash, {"question_id": 0, "status": "success", "score": 1.0})
    _journal_append(journal, q_hash, {"question_id": 2, "status": "success", "score": 0.0})

    asked: list[int] = []
    lock = threading.Lock()

    def fake_question(qi, q, bench, model, settings_, should_stop=None, *rest):
        with lock:
            asked.append(qi)
        return {"question_id": qi, "status": "success", "score": 1.0}

    with (
        patch("lite_bench.engine.create_benchmark", side_effect=lambda *a, **k: _fake_bench(questions)),
        patch("lite_bench.engine.process_question", side_effect=fake_question),
        patch("lite_bench.engine.aggregate", lambda *a, **k: None),
        patch("lite_bench.engine.save_results", lambda *a, **k: None),
    ):
        results = run_engine(config, config.models, config.benchmarks, callbacks=QuietCallbacks())

    assert sorted(asked) == [1, 3]  # 0 and 2 came from the journal
    summary = results["Model 0"]["b0"]
    assert summary["total"] == 4
    assert summary["score"] == 0.75  # (1 + 0 + 1 + 1) / 4
    ids = [d["question_id"] for d in summary["details"]]
    assert ids == [0, 1, 2, 3]  # audit-friendly question order


def test_run_end_appends_history(tmp_path):
    settings = Settings(max_concurrency=1, results_dir=str(tmp_path), max_retries=1)
    config = _make_config(2, settings)
    with (
        patch("lite_bench.engine.create_benchmark", side_effect=lambda *a, **k: _fake_bench([{"i": 0}, {"i": 1}])),
        patch(
            "lite_bench.engine.process_question",
            side_effect=lambda qi, q, bench, model, s, should_stop=None, *rest: {
                "question_id": qi, "status": "success", "score": 1.0
            },
        ),
        patch("lite_bench.engine.aggregate", lambda *a, **k: None),
        patch("lite_bench.engine.save_results", lambda *a, **k: None),
    ):
        run_engine(config, config.models, config.benchmarks, callbacks=QuietCallbacks())
    history_file = tmp_path / "history.json"
    assert history_file.is_file()
    history = json.loads(history_file.read_text(encoding="utf-8"))
    assert history and "Model 0" in history[-1]["models"]


def test_journal_reseed_survives_second_crash(tmp_path):
    """After a resume, the journal must contain BOTH replayed and newly
    answered questions so a SECOND crash doesn't lose the replayed work.

    Scenario: Run 1 answers Q0, Q1 → crash.  Run 2 replays Q0, Q1,
    truncates the journal (header only), then re-seeds Q0 and Q1 before
    answering Q2.  If Run 2 crashes after Q2, Run 3 must recover Q0, Q1,
    and Q2 — not just Q2 alone."""
    settings = Settings(max_concurrency=1, results_dir=str(tmp_path), max_retries=1)
    config = _make_config(3, settings)
    questions = [{"i": i} for i in range(3)]

    from lite_bench.results_store import compute_question_hash

    bench_cfg = config.benchmarks["b0"]
    q_hash = compute_question_hash(questions, bench_cfg, settings)
    journal = _journal_path(str(tmp_path), "Model 0", "b0")

    # --- Simulate Run 1: Q0 and Q1 answered, crash before Q2 ---
    assert _journal_start(journal, q_hash)
    _journal_append(journal, q_hash, {"question_id": 0, "status": "success", "score": 1.0})
    _journal_append(journal, q_hash, {"question_id": 1, "status": "success", "score": 0.0})

    # --- Simulate Run 2 (resume): the engine replays Q0, Q1, truncates,
    #     re-seeds Q0 and Q1, then answers Q2 before crashing ---
    replayed = _journal_replay(journal, q_hash)
    assert set(replayed) == {0, 1}

    _journal_start(journal, q_hash)  # truncates: journal is now header-only
    # The engine's re-seed step (Bug A fix):
    for qi in sorted(replayed):
        _journal_append(journal, q_hash, replayed[qi])
    # Now answer Q2 and crash (simulated: just append it).
    _journal_append(journal, q_hash, {"question_id": 2, "status": "success", "score": 1.0})

    # --- Run 3: recover from the journal after Run 2's crash ---
    recovered = _journal_replay(journal, q_hash)
    # Without the re-seed, recovered would be {2} only — Q0 and Q1 would be
    # lost (re-billed). With the fix, all three survive.
    assert recovered == {0: {"question_id": 0, "status": "success", "score": 1.0},
                         1: {"question_id": 1, "status": "success", "score": 0.0},
                         2: {"question_id": 2, "status": "success", "score": 1.0}}


def test_retry_specific_question_ids(tmp_path):
    """When retry_question_ids is passed, only those specific questions are
    re-generated; all other answered questions are replayed from existing
    results."""
    settings = Settings(max_concurrency=1, results_dir=str(tmp_path), max_retries=1)
    config = _make_config(5, settings)
    questions = [{"i": i} for i in range(5)]

    from lite_bench.results_store import compute_question_hash

    bench_cfg = config.benchmarks["b0"]
    q_hash = compute_question_hash(questions, bench_cfg, settings)

    # Simulate existing results: Q0-Q4 all "answered", but Q1 and Q3 failed.
    existing = {
        "Model 0": {
            "b0": {
                "score": 0.6,
                "total_questions": 5,
                "question_hash": q_hash,
                "conditions_hash": None,
                "details": [
                    {"question_id": 0, "status": "success", "score": 1.0},
                    {"question_id": 1, "status": "error", "score": 0.0,
                     "error_msg": "timeout"},
                    {"question_id": 2, "status": "success", "score": 1.0},
                    {"question_id": 3, "status": "eval_error", "score": 0.0,
                     "error_msg": "verifier down"},
                    {"question_id": 4, "status": "success", "score": 1.0},
                ],
            }
        }
    }

    asked: list[int] = []
    lock = threading.Lock()

    def fake_question(qi, q, bench, model, settings_, should_stop=None, *rest):
        with lock:
            asked.append(qi)
        return {"question_id": qi, "status": "success", "score": 1.0}

    with (
        patch("lite_bench.engine.create_benchmark", side_effect=lambda *a, **k: _fake_bench(questions)),
        patch("lite_bench.engine.process_question", side_effect=fake_question),
        patch("lite_bench.engine.aggregate", lambda *a, **k: None),
        patch("lite_bench.engine.save_results", lambda *a, **k: None),
    ):
        results = run_engine(
            config, config.models, config.benchmarks,
            callbacks=QuietCallbacks(),
            existing_results=existing,
            retry_question_ids={1, 3},
        )

    # Only Q1 and Q3 should be re-generated; Q0, Q2, Q4 come from existing.
    assert sorted(asked) == [1, 3]
    summary = results["Model 0"]["b0"]
    # All 5 questions accounted for: 3 replayed + 2 re-generated.
    assert len(summary["details"]) == 5
    ids = [d["question_id"] for d in summary["details"]]
    assert ids == [0, 1, 2, 3, 4]
    # Q1 and Q3 should now be "success" (re-generated), not the original errors.
    for d in summary["details"]:
        if d["question_id"] in (1, 3):
            assert d["status"] == "success"
