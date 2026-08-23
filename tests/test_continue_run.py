"""Tests for the continue/resume system (lite_bench.continue_run)."""

from __future__ import annotations

from lite_bench.config import BenchmarkConfig, Config, ModelConfig, Settings
from lite_bench.continue_run import (
    RERUN_DRIFT,
    RESUME_PARTIAL,
    RUN_NEW,
    SKIP_COMPLETE,
    build_run_manifest,
    compute_conditions_fingerprint,
    finalize_manifest,
    format_plan,
    load_run_manifest,
    plan_continue,
    recorded_benchmark_totals,
    save_run_manifest,
    update_manifest_progress,
)


def _model(**kw) -> ModelConfig:
    base = dict(id="prov/model-a", name="Model A", api_base="http://192.168.50.57:8787/v1")
    base.update(kw)
    return ModelConfig(**base)


def _bench(**kw) -> BenchmarkConfig:
    base = dict(name="math_500", enabled=True, dataset="HuggingFaceH4/MATH-500", num_samples=50)
    base.update(kw)
    return BenchmarkConfig(**base)


def _settings(**kw) -> Settings:
    return Settings(**kw)


def _config(model, bench, settings=None) -> Config:
    return Config(
        models=[model],
        benchmarks={bench.name: bench},
        categories={"math": [bench.name]},
        settings=settings or Settings(),
    )


# ---------------------------------------------------------------------------
# Conditions fingerprint
# ---------------------------------------------------------------------------


def test_conditions_fingerprint_deterministic():
    m, b, s = _model(), _bench(), _settings()
    assert compute_conditions_fingerprint(m, b, s) == compute_conditions_fingerprint(m, b, s)


def test_conditions_fingerprint_changes_with_provider():
    m1 = _model(api_base="http://192.168.50.57:8787/v1")
    m2 = _model(api_base="http://other-host:9999/v1")
    b, s = _bench(), _settings()
    assert compute_conditions_fingerprint(m1, b, s) != compute_conditions_fingerprint(m2, b, s)


def test_conditions_fingerprint_changes_with_thinking_effort():
    b, s = _bench(), _settings()
    m1 = _model(thinking_effort=None)
    m2 = _model(thinking_effort="high")
    assert compute_conditions_fingerprint(m1, b, s) != compute_conditions_fingerprint(m2, b, s)


def test_conditions_fingerprint_changes_with_temperature():
    m, b = _model(), _bench()
    s1 = _settings(temperature=0.0)
    s2 = _settings(temperature=0.7)
    assert compute_conditions_fingerprint(m, b, s1) != compute_conditions_fingerprint(m, b, s2)


def test_conditions_fingerprint_changes_with_max_tokens():
    b, s = _bench(), _settings()
    m1 = _model(max_tokens=None)
    m2 = _model(max_tokens=8192)
    assert compute_conditions_fingerprint(m1, b, s) != compute_conditions_fingerprint(m2, b, s)


def test_conditions_fingerprint_ignores_display_name():
    # The display name does not affect how a question is answered.
    b, s = _bench(), _settings()
    m1 = _model(name="Model A")
    m2 = _model(name="Renamed Model")
    assert compute_conditions_fingerprint(m1, b, s) == compute_conditions_fingerprint(m2, b, s)


# ---------------------------------------------------------------------------
# Manifest round-trip
# ---------------------------------------------------------------------------


def test_manifest_round_trip(tmp_path):
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    manifest = build_run_manifest(cfg, [m], {b.name: b}, run_id="r1")
    assert manifest["status"] == "running"
    assert manifest["models"][0]["id"] == "prov/model-a"
    # The manifest stores the env-var NAME that holds a key, never a resolved
    # secret value. There must be no bare "api_key" field (a resolved secret).
    entry = manifest["models"][0]
    assert "api_key_env" in entry  # the NAME is recorded
    assert "api_key" not in entry  # no resolved secret field

    path = save_run_manifest(manifest, str(tmp_path))
    assert path is not None
    loaded = load_run_manifest(str(tmp_path))
    assert loaded is not None
    assert loaded["run_id"] == "r1"
    assert loaded["benchmarks"]["math_500"]["num_samples"] == 50


def test_manifest_progress_and_finalize(tmp_path):
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    save_run_manifest(build_run_manifest(cfg, [m], {b.name: b}), str(tmp_path))

    update_manifest_progress(
        str(tmp_path), m.name, b.name,
        status="running", done=10, total=50,
        question_hash="qh123", conditions_hash="ch456",
    )
    loaded = load_run_manifest(str(tmp_path))
    prog = loaded["progress"][m.name][b.name]
    assert prog["done"] == 10
    assert prog["total"] == 50
    assert prog["conditions_hash"] == "ch456"

    finalize_manifest(str(tmp_path), "completed")
    loaded = load_run_manifest(str(tmp_path))
    assert loaded["status"] == "completed"
    assert loaded["finished_at"] is not None


def test_load_manifest_missing(tmp_path):
    assert load_run_manifest(str(tmp_path)) is None


# ---------------------------------------------------------------------------
# Continue planning
# ---------------------------------------------------------------------------


def _complete_summary(q_hash, cond_hash, total=50):
    return {
        "score": 0.8,
        "total_questions": total,
        "question_hash": q_hash,
        "conditions_hash": cond_hash,
        "details": [{"question_id": i, "status": "success", "score": 1.0} for i in range(total)],
    }


def test_plan_skip_complete():
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    cond = compute_conditions_fingerprint(m, b, s)
    existing = {m.name: {"math_500": _complete_summary("qh", cond)}}
    plan = plan_continue(cfg, [m], {b.name: b}, existing)
    assert plan.plans[0].action == SKIP_COMPLETE
    assert not plan.has_work()


def test_plan_rerun_on_condition_drift():
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    # Prior result was generated under a DIFFERENT conditions hash.
    existing = {m.name: {"math_500": _complete_summary("qh", "stale_conditions")}}
    plan = plan_continue(cfg, [m], {b.name: b}, existing)
    assert plan.plans[0].action == RERUN_DRIFT
    assert plan.has_work()


def test_plan_resume_partial():
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    cond = compute_conditions_fingerprint(m, b, s)
    summary = _complete_summary("qh", cond, total=50)
    summary["details"] = summary["details"][:20]  # only 20 of 50 answered
    summary["partial"] = True
    existing = {m.name: {"math_500": summary}}
    plan = plan_continue(cfg, [m], {b.name: b}, existing)
    assert plan.plans[0].action == RESUME_PARTIAL
    assert plan.plans[0].done == 20
    assert plan.plans[0].total == 50


def test_plan_legacy_result_without_conditions_hash_is_trusted():
    # Results saved before the conditions fingerprint existed carry no
    # conditions_hash; they are trusted (best effort) rather than re-run.
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    summary = _complete_summary("qh", None)
    summary.pop("conditions_hash", None)
    existing = {m.name: {"math_500": summary}}
    plan = plan_continue(cfg, [m], {b.name: b}, existing)
    assert plan.plans[0].action == SKIP_COMPLETE


def test_plan_run_new_when_nothing():
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    plan = plan_continue(cfg, [m], {b.name: b}, {})
    assert plan.plans[0].action == RUN_NEW
    assert plan.has_work()


def test_plan_uses_manifest_progress_for_partial():
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    cond = compute_conditions_fingerprint(m, b, s)
    manifest = {
        "progress": {
            m.name: {
                b.name: {
                    "status": "running",
                    "done": 7,
                    "total": 50,
                    "question_hash": "qh",
                    "conditions_hash": cond,
                }
            }
        }
    }
    plan = plan_continue(cfg, [m], {b.name: b}, {}, manifest=manifest)
    assert plan.plans[0].action == RESUME_PARTIAL
    assert plan.plans[0].done == 7


def test_plan_manifest_drift_triggers_rerun():
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    manifest = {
        "progress": {
            m.name: {
                b.name: {
                    "status": "running",
                    "done": 7,
                    "total": 50,
                    "question_hash": "qh",
                    "conditions_hash": "different_conditions",
                }
            }
        }
    }
    plan = plan_continue(cfg, [m], {b.name: b}, {}, manifest=manifest)
    assert plan.plans[0].action == RERUN_DRIFT


def test_format_plan_renders():
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    plan = plan_continue(cfg, [m], {b.name: b}, {})
    text = format_plan(plan)
    assert "Model A" in text
    assert "math_500" in text
    assert "RUN" in text


def test_plan_question_drift_via_manifest():
    """When the manifest recorded a different question_hash than a *partial*
    saved result, the questions changed between runs → RERUN_DRIFT.  (Complete
    results in latest.json are authoritatively trusted — manifest drift doesn't
    override an already-completed benchmark.)"""
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    cond = compute_conditions_fingerprint(m, b, s)
    # Partial result: only 25 of 50 answered, with qh_old.
    summary = _complete_summary("qh_old", cond, total=50)
    summary["details"] = summary["details"][:25]
    summary["partial"] = True
    existing = {m.name: {"math_500": summary}}
    # Manifest says the *latest* (maybe later, interrupted) run had a
    # different question hash — the benchmark was running with new questions.
    manifest = {
        "progress": {
            m.name: {
                b.name: {
                    "status": "running",
                    "done": 30,
                    "total": 50,
                    "question_hash": "qh_new",
                    "conditions_hash": cond,
                }
            }
        }
    }
    plan = plan_continue(cfg, [m], {b.name: b}, existing, manifest=manifest)
    assert plan.plans[0].action == RERUN_DRIFT
    assert "question sample changed" in plan.plans[0].reason


def test_plan_empty_failed_benchmark_is_run_new():
    """A benchmark with score but zero answered details (fully failed) has
    nothing to resume — treat it as a fresh run, not RESUME_PARTIAL."""
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    cond = compute_conditions_fingerprint(m, b, s)
    summary = {
        "score": None,
        "total_questions": 50,
        "question_hash": "qh",
        "conditions_hash": cond,
        "details": [],
        "partial": True,
    }
    existing = {m.name: {"math_500": summary}}
    plan = plan_continue(cfg, [m], {b.name: b}, existing)
    assert plan.plans[0].action == RUN_NEW
    assert plan.plans[0].done == 0


def test_conditions_fingerprint_includes_code_exec_timeout():
    """code_exec_timeout changes whether sandboxed code passes or times out;
    it must be part of the conditions fingerprint."""
    m, b = _model(), _bench()
    s1 = _settings(code_exec_timeout=10.0)
    s2 = _settings(code_exec_timeout=30.0)
    assert compute_conditions_fingerprint(m, b, s1) != compute_conditions_fingerprint(m, b, s2)


def test_manifest_schema_version_tolerance(tmp_path):
    """A manifest with a different schema version still loads (best-effort),
    because the planner uses .get() everywhere."""
    import json
    target = tmp_path / "run_manifest.json"
    manifest = {"schema_version": 99, "run_id": "r99", "models": [], "progress": {}}
    target.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = load_run_manifest(str(tmp_path))
    assert loaded is not None
    assert loaded["run_id"] == "r99"


def test_manifest_save_uses_unique_tmp(tmp_path):
    """save_run_manifest uses a unique tempfile name, so two concurrent
    writers in the same results dir don't collide."""
    m, b, s = _model(), _bench(), _settings()
    cfg = _config(m, b, s)
    manifest = build_run_manifest(cfg, [m], {b.name: b}, run_id="r1")
    path = save_run_manifest(manifest, str(tmp_path))
    assert path is not None
    # The target file exists and was written atomically.
    target = tmp_path / "run_manifest.json"
    assert target.is_file()
    # No stale .tmp file left behind.
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())


# ---------------------------------------------------------------------------
# Questions-per-benchmark provenance (prior run sample sizes)
# ---------------------------------------------------------------------------


def test_recorded_benchmark_totals_prefers_manifest():
    """The manifest records what a run STARTED with, so it wins over the
    completed summaries when both are present."""
    manifest = {"benchmarks": {"math_500": {"num_samples": 5}}}
    existing = {
        "Model A": {
            "math_500": {"total_questions": 50, "score": 0.9},
            "gpqa": {"total_questions": 10, "score": 0.5},
        }
    }
    totals = recorded_benchmark_totals(manifest, existing)
    assert totals["math_500"] == 5      # from the manifest
    assert totals["gpqa"] == 10         # fallback: completed summary


def test_recorded_benchmark_totals_from_results_when_no_manifest():
    existing = {
        "Model A": {"aime": {"total_questions": 30, "score": 0.4}},
        "not-a-model": "junk",
        "Model B": {"aime": {"score": None}},  # no total_questions → skipped
    }
    totals = recorded_benchmark_totals(None, existing)
    assert totals == {"aime": 30}


def test_recorded_benchmark_totals_ignores_junk_values():
    manifest = {
        "benchmarks": {
            "bad_str": {"num_samples": "ten"},
            "bad_zero": {"num_samples": 0},
            "missing": {},
        }
    }
    assert recorded_benchmark_totals(manifest, None) == {}


def test_plan_carries_prior_and_requested_sample_sizes():
    """Every plan entry records how many questions per benchmark prior runs
    started with and what the current request asks for — even for RUN_NEW."""
    m, b, s = _model(), _bench(num_samples=10), _settings()
    cfg = _config(m, b, s)
    manifest = {"benchmarks": {b.name: {"num_samples": 5}}}
    plan = plan_continue(cfg, [m], {b.name: b}, {}, manifest=manifest)
    entry = plan.plans[0]
    assert entry.prior_num_samples == 5
    assert entry.requested_num_samples == 10


def test_format_plan_flags_question_count_drift():
    """When other systems ran with a different questions-per-benchmark count
    than this continue requests, the plan says so explicitly."""
    m, b, s = _model(), _bench(num_samples=10), _settings()
    cfg = _config(m, b, s)
    cond = compute_conditions_fingerprint(m, b, s)
    # Prior systems ran the benchmark complete at 5 questions.
    summary = _complete_summary("qh", cond, total=5)
    existing = {m.name: {b.name: summary}}
    manifest = {"benchmarks": {b.name: {"num_samples": 5}}}
    plan = plan_continue(cfg, [m], {b.name: b}, existing, manifest=manifest)
    text = format_plan(plan)
    assert "Question-count drift" in text
    assert "other systems ran with 5" in text
    assert "this run requests 10" in text


def test_format_plan_no_drift_note_when_counts_match():
    m, b, s = _model(), _bench(num_samples=5), _settings()
    cfg = _config(m, b, s)
    cond = compute_conditions_fingerprint(m, b, s)
    existing = {m.name: {b.name: _complete_summary("qh", cond, total=5)}}
    manifest = {"benchmarks": {b.name: {"num_samples": 5}}}
    plan = plan_continue(cfg, [m], {b.name: b}, existing, manifest=manifest)
    text = format_plan(plan)
    assert "Question-count drift" not in text
    assert "(prior run: 5 questions)" in text
