"""Tests for run_engine's parallel-model execution and fast force-stop."""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock, patch

from lite_bench.config import BenchmarkConfig, Config, ModelConfig, Settings
from lite_bench.engine import run_engine

# Deliberately obvious placeholder. No test in this repo may contain — or read
# — a real credential.
FAKE_KEY = "sk-FAKE-TEST-000000"


class RecordingCallbacks:
    def __init__(self):
        self.events: list[tuple] = []
        self.lock = threading.Lock()
        self.active: set[str] = set()
        self.max_active = 0

    def on_event(self, model_name, message):
        pass

    def on_question_retry(self, model_name, bench_name, info):
        pass

    def on_benchmark_start(self, model_name, bench_name, total):
        with self.lock:
            self.events.append(("start", model_name, bench_name))
            self.active.add(model_name)
            self.max_active = max(self.max_active, len(self.active))

    def on_question_done(self, model_name, bench_name, detail):
        pass

    def on_benchmark_done(self, model_name, bench_name, summary):
        with self.lock:
            self.events.append(("done", model_name, bench_name))

    def on_model_done(self, model_name):
        with self.lock:
            self.events.append(("model_done", model_name, None))
            self.active.discard(model_name)


def _make_config(n_models: int, n_benches: int, settings: Settings) -> Config:
    models = [ModelConfig(id=f"fake/m{i}", name=f"Model {i}") for i in range(n_models)]
    benches = {
        f"b{i}": BenchmarkConfig(name=f"b{i}", enabled=True, dataset="fake", num_samples=3)
        for i in range(n_benches)
    }
    return Config(models=models, benchmarks=benches, categories={}, settings=settings)


def _fake_bench(questions: list[dict]):
    bench = MagicMock()
    bench.requires_code_execution = False
    bench.display_name = "FakeBench"
    bench.exclusion_note = lambda: None
    bench.load.return_value = questions
    return bench


def _detail(qi: int) -> dict:
    return {"question_id": qi, "status": "success", "score": 1.0}


def test_models_run_in_parallel_but_benchmarks_sequential(tmp_path):
    """Up to max_concurrent_models models run at once; each model does its
    benchmarks strictly one after another."""
    settings = Settings(max_concurrency=1, max_concurrent_models=4, results_dir=str(tmp_path))
    config = _make_config(n_models=6, n_benches=2, settings=settings)
    cb = RecordingCallbacks()

    def slow_question(qi, q, bench, model, settings_, should_stop=None, *rest):
        time.sleep(0.2)
        return _detail(qi)

    with (
        patch("lite_bench.engine.create_benchmark", side_effect=lambda *a, **k: _fake_bench([{"i": 0}, {"i": 1}, {"i": 2}])),
        patch("lite_bench.engine.process_question", side_effect=slow_question),
        patch("lite_bench.engine.aggregate", lambda *a, **k: None),
        patch("lite_bench.engine.save_results", lambda *a, **k: None),
    ):
        results = run_engine(config, config.models, config.benchmarks, callbacks=cb)

    # 4-way model parallelism actually reached
    assert cb.max_active == 4

    # on_model_done fired exactly once per model
    model_dones = [e for e in cb.events if e[0] == "model_done"]
    assert sorted(e[1] for e in model_dones) == sorted(m.name for m in config.models)

    # Per model, benchmarks ran sequentially: start/done events alternate
    for m in config.models:
        seq = [e[0] for e in cb.events if e[1] == m.name and e[0] in ("start", "done")]
        assert seq == ["start", "done", "start", "done"], f"{m.name}: {seq}"

    # Results contain every model with both benchmark summaries
    for m in config.models:
        assert m.name in results
        assert set(results[m.name]) >= {"b0", "b1"}

    # Checkpoint journals are cleaned up once a benchmark is fully persisted.
    assert not list((tmp_path / "checkpoints").glob("*.jsonl")) if (tmp_path / "checkpoints").exists() else True


def test_stop_drains_in_flight_questions_before_returning(tmp_path):
    """shutdown(wait=False, cancel_futures=True) only drops QUEUED work — it
    cannot touch what is already running, so run_engine used to return while
    workers were still inside a provider call, orphaning the thread (and its
    socket) for the rest of the process. The pool must now be drained."""
    settings = Settings(max_concurrency=2, max_concurrent_models=1, results_dir=str(tmp_path))
    config = _make_config(n_models=1, n_benches=1, settings=settings)
    cb = RecordingCallbacks()
    stop_event = threading.Event()

    live = {"started": 0, "finished": 0}
    live_lock = threading.Lock()

    first_start = threading.Event()

    def hung_question(qi, q, bench, model, settings_, should_stop=None, *rest):
        first_start.set()
        # Deliberately ignores should_stop: a request wedged in a provider call.
        with live_lock:
            live["started"] += 1
        try:
            time.sleep(1.5)
        finally:
            with live_lock:
                live["finished"] += 1
        return _detail(qi)

    with (
        patch("lite_bench.engine.create_benchmark", side_effect=lambda *a, **k: _fake_bench([{"i": i} for i in range(4)])),
        patch("lite_bench.engine.process_question", side_effect=hung_question),
        patch("lite_bench.engine.aggregate", lambda *a, **k: None),
        patch("lite_bench.engine.save_results", lambda *a, **k: None),
    ):
        # Arm the stop timer only once the pool is provably running: a fixed
        # pre-armed timer races engine startup (imports, manifest I/O) on slow
        # CI machines and fires before any question has a chance to start.
        def _arm_timer():
            assert first_start.wait(10), "pool never started"
            timer = threading.Timer(0.15, stop_event.set)
            timer.start()

        arm_thread = threading.Thread(target=_arm_timer)
        arm_thread.start()
        run_engine(
            config,
            config.models,
            config.benchmarks,
            callbacks=cb,
            should_stop=stop_event.is_set,
        )
        arm_thread.join(5)

    # run_engine has returned: no worker may still be running our code.
    with live_lock:
        assert live["started"] > 0, "no question started — test did not exercise the pool"
        assert live["started"] == live["finished"], (
            f"{live['started'] - live['finished']} in-flight question(s) abandoned"
        )


def test_hung_question_cannot_wedge_shutdown_forever(tmp_path):
    """The drain is bounded: a question that never comes back is abandoned
    after the grace period instead of blocking run_engine indefinitely."""
    settings = Settings(max_concurrency=1, max_concurrent_models=1, results_dir=str(tmp_path))
    config = _make_config(n_models=1, n_benches=1, settings=settings)
    cb = RecordingCallbacks()
    stop_event = threading.Event()
    release = threading.Event()

    def wedged_question(qi, q, bench, model, settings_, should_stop=None, *rest):
        release.wait(30)  # never returns until the test releases it
        return _detail(qi)

    started = time.monotonic()
    try:
        with (
            patch("lite_bench.engine.create_benchmark", side_effect=lambda *a, **k: _fake_bench([{"i": i} for i in range(4)])),
            patch("lite_bench.engine.process_question", side_effect=wedged_question),
            patch("lite_bench.engine.aggregate", lambda *a, **k: None),
            patch("lite_bench.engine.save_results", lambda *a, **k: None),
            patch("lite_bench.engine._EXECUTOR_STOP_GRACE", 0.3),
            patch("lite_bench.engine._EXECUTOR_DRAIN_TIMEOUT", 0.3),
        ):
            timer = threading.Timer(0.15, stop_event.set)
            timer.start()
            run_engine(
                config,
                config.models,
                config.benchmarks,
                callbacks=cb,
                should_stop=stop_event.is_set,
            )
            timer.cancel()
        elapsed = time.monotonic() - started
    finally:
        release.set()

    # A 30s-wedged question must not hold run_engine for anything like 30s.
    assert elapsed < 10, f"shutdown was wedged by a hung task: {elapsed:.1f}s"


def test_run_engine_never_persists_key_material(tmp_path):
    """_run_model stores ``str(exc)`` straight into the results and the crash
    journal, and pushes it to the UI — a provider error that echoes the key
    must already be redacted by then."""

    class DetailRecorder(RecordingCallbacks):
        def on_question_done(self, model_name, bench_name, detail):
            self.events.append(("detail", model_name, dict(detail)))

        def on_event(self, model_name, message):
            self.events.append(("event", model_name, str(message)))

    settings = Settings(max_concurrency=1, max_concurrent_models=1, results_dir=str(tmp_path))
    config = _make_config(n_models=1, n_benches=1, settings=settings)
    cb = DetailRecorder()

    def exploding_question(qi, q, bench, model, settings_, should_stop=None, *rest):
        raise RuntimeError(f"upstream 500: rejected api_key={FAKE_KEY}")

    with (
        patch("lite_bench.engine.create_benchmark", side_effect=lambda *a, **k: _fake_bench([{"i": 0}, {"i": 1}])),
        patch("lite_bench.engine.process_question", side_effect=exploding_question),
        patch("lite_bench.engine.aggregate", lambda *a, **k: None),
        patch("lite_bench.engine.save_results", lambda *a, **k: None),
    ):
        run_engine(config, config.models, config.benchmarks, callbacks=cb)

    rendered = [e[2] for e in cb.events if e[0] in ("detail", "event")]
    assert rendered, "no detail/event was rendered — test did not exercise the path"
    assert all(FAKE_KEY not in str(item) for item in rendered)


def test_force_stop_cancels_queued_models_fast(tmp_path):
    """Stop must cancel queued models/questions and return quickly without
    waiting for hung in-flight requests."""
    settings = Settings(max_concurrency=2, max_concurrent_models=2, results_dir=str(tmp_path))
    config = _make_config(n_models=3, n_benches=2, settings=settings)
    cb = RecordingCallbacks()
    stop_event = threading.Event()
    calls = {"n": 0}
    calls_lock = threading.Lock()

    def hung_question(qi, q, bench, model, settings_, should_stop=None, *rest):
        if should_stop and should_stop():
            return {"question_id": qi, "status": "cancelled", "score": 0.0}
        with calls_lock:
            calls["n"] += 1
        time.sleep(2)  # simulates a hung provider request
        return _detail(qi)

    started = time.monotonic()
    with (
        patch("lite_bench.engine.create_benchmark", side_effect=lambda *a, **k: _fake_bench([{"i": i} for i in range(4)])),
        patch("lite_bench.engine.process_question", side_effect=hung_question),
        patch("lite_bench.engine.aggregate", lambda *a, **k: None),
        patch("lite_bench.engine.save_results", lambda *a, **k: None),
    ):
        timer = threading.Timer(0.7, stop_event.set)
        timer.start()
        results = run_engine(
            config,
            config.models,
            config.benchmarks,
            callbacks=cb,
            should_stop=stop_event.is_set,
        )
        timer.cancel()
    elapsed = time.monotonic() - started

    # Serial execution would take 3 models x 2 benches x 4 questions x 2s = 48s.
    # Force stop must unwind in a few seconds (poll interval + one hung wave).
    assert elapsed < 8, f"stop took too long: {elapsed:.1f}s"

    # Queued questions were cancelled — far fewer calls than the 24 total
    assert calls["n"] < 24

    # Every model still got on_model_done so the UI closes out cleanly
    model_dones = [e[1] for e in cb.events if e[0] == "model_done"]
    assert sorted(model_dones) == sorted(m.name for m in config.models)
    assert set(results) == {m.name for m in config.models}


def test_force_stop_cancels_long_running_fast(tmp_path):
    """Stop must cancel queued questions and return immediately (< 1s)
    without waiting for hung in-flight requests that take 60s."""
    settings = Settings(max_concurrency=2, max_concurrent_models=2, results_dir=str(tmp_path))
    config = _make_config(n_models=3, n_benches=2, settings=settings)
    cb = RecordingCallbacks()
    stop_event = threading.Event()

    def hung_question(qi, q, bench, model, settings_, should_stop=None, *rest):
        if should_stop and should_stop():
            return {"question_id": qi, "status": "cancelled", "score": 0.0}

        # Check every 0.1s for 60 seconds. This simulates a block but lets us eventually exit.
        for _ in range(600):
            if should_stop and should_stop():
                return {"question_id": qi, "status": "cancelled", "score": 0.0}
            time.sleep(0.1)
        return _detail(qi)

    started = time.monotonic()
    with (
        patch("lite_bench.engine.create_benchmark", side_effect=lambda *a, **k: _fake_bench([{"i": i} for i in range(4)])),
        patch("lite_bench.engine.process_question", side_effect=hung_question),
        patch("lite_bench.engine.aggregate", lambda *a, **k: None),
        patch("lite_bench.engine.save_results", lambda *a, **k: None),
    ):
        timer = threading.Timer(0.5, stop_event.set)
        timer.start()
        _results = run_engine(
            config,
            config.models,
            config.benchmarks,
            callbacks=cb,
            should_stop=stop_event.is_set,
        )
        timer.cancel()
    elapsed = time.monotonic() - started

    assert elapsed < 1.0, f"stop took too long: {elapsed:.2f}s"


def test_force_stop_keeps_results_finishing_in_grace_period(tmp_path):
    """Questions already running when Stop fires that finish within the reap
    grace period must have their results kept — the API spend is already
    paid, and their worker threads must be reaped, not orphaned."""
    settings = Settings(max_concurrency=2, max_concurrent_models=1, results_dir=str(tmp_path))
    config = _make_config(n_models=1, n_benches=1, settings=settings)
    stop_event = threading.Event()
    done_details: list[dict] = []
    lock = threading.Lock()
    started_count = 0

    class CountingCallbacks(RecordingCallbacks):
        def on_question_done(self, model_name, bench_name, detail):
            with lock:
                done_details.append(detail)

    cb = CountingCallbacks()

    def finishing_question(qi, q, bench, model, settings_, should_stop=None, *rest):
        # Does not watch the stop flag: simulates an in-flight provider call
        # that simply completes shortly after Stop is pressed.
        nonlocal started_count
        with lock:
            started_count += 1
            if started_count >= 2:
                stop_event.set()
        time.sleep(0.5)
        return _detail(qi)

    started = time.monotonic()
    with (
        patch("lite_bench.engine.create_benchmark", side_effect=lambda *a, **k: _fake_bench([{"i": i} for i in range(4)])),
        patch("lite_bench.engine.process_question", side_effect=finishing_question),
        patch("lite_bench.engine.aggregate", lambda *a, **k: None),
        patch("lite_bench.engine.save_results", lambda *a, **k: None),
    ):
        run_engine(
            config,
            config.models,
            config.benchmarks,
            callbacks=cb,
            should_stop=stop_event.is_set,
        )
    elapsed = time.monotonic() - started

    # The two questions that were already running when stop fired finished
    # inside the grace period and were kept, not silently dropped.
    assert len(done_details) == 2, done_details
    # The two queued questions were cancelled outright.
    # And stop stayed fast: well under the 5s grace ceiling.
    assert elapsed < 5, f"stop took too long: {elapsed:.2f}s"

    # No orphaned worker threads outlive the stopped run.
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if not any(t.is_alive() for t in threading.enumerate() if t is not threading.main_thread() and "ThreadPoolExecutor" in t.name):
            break
        time.sleep(0.05)
    stragglers = [
        t.name for t in threading.enumerate()
        if t is not threading.main_thread() and "ThreadPoolExecutor" in t.name and t.is_alive()
    ]
    assert not stragglers, f"orphaned executor threads after stop: {stragglers}"
