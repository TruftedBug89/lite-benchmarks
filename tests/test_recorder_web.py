"""Tests for the Fast Recorder web backend (RecorderService)."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from lite_bench.config import BenchmarkConfig, Config, ModelConfig, Settings
from lite_bench.fast_recorder.session_store import RecordedQuestion, create_session
from lite_bench.web.recorder import RecorderService


def _config(tmp: Path) -> Config:
    return Config(
        models=[ModelConfig(id="test/model", name="Test Model")],
        benchmarks={"mock_bench": BenchmarkConfig(name="mock_bench", enabled=True, num_samples=4)},
        settings=Settings(results_dir=str(tmp)),
    )


class FakeEngine:
    """Synchronous stand-in for FastRecorderEngine driving the callbacks."""

    last_instance = None

    def __init__(self, config, model, benchmarks, sample_limit=None, callbacks=None,
                 existing_session=None, resume=True, workers=1):
        self.callbacks = callbacks
        self.config = config
        self.benchmarks = list(benchmarks)
        self.existing_session = existing_session
        self.workers = workers
        FakeEngine.last_instance = self

    def run(self):
        from lite_bench.fast_recorder.session_store import create_session

        rec_dir = self.config.settings.results_dir + "/recordings"
        sess = create_session(
            ModelConfig(id="test/model", name="Test Model"),
            ["mock_bench"],
            recordings_dir=rec_dir,
        )
        cb = self.callbacks
        cb.on_session_start(sess, resumed=False, total_existing=0)
        cb.on_benchmark_start("mock_bench", 2, 0)
        for qi in range(2):
            cb.on_question_start(qi, 2, "mock_bench", f"Prompt {qi}", worker_id=1)
            cb.on_token("thinking...", True, worker_id=1)
            cb.on_token("answer!", False, worker_id=1)
            rec = RecordedQuestion(
                    question_id=qi,
                    benchmark="mock_bench",
                    q={"question": f"Q{qi}", "answer": "A"},
                    prompt=f"Prompt {qi}",
                    response="answer!",
                    thinking_text="thinking...",
                    input_tokens=5,
                    output_tokens=3,
                    thinking_tokens=4,
                    total_tokens=12,
                    total_time_ms=100.0,
                    tokens_per_second=30.0,
                    finish_reason="stop",
                )
            sess.append_record(rec)
            cb.on_question_done(rec, worker_id=1)
        cb.on_session_done(sess)
        return sess

    def request_stop(self):
        pass


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def _start_ok(svc: RecorderService, config: Config) -> str:
    with patch("lite_bench.web.recorder.FastRecorderEngine", FakeEngine):
        return svc.start(
            config=config,
            model=config.models[0],
            benchmarks=["mock_bench"],
            sample_limit=2,
            workers=2,
            resume=True,
        )


def test_start_runs_to_done_and_status_shape(temp_dir):
    svc = RecorderService()
    sid = _start_ok(svc, _config(temp_dir))
    assert sid.startswith("rec_")
    st = svc.status_dict()
    assert st["is_running"] is False
    assert st["session_id"] == sid
    assert st["model"] == "Test Model"
    assert st["workers"] == 2
    assert st["progress"]["done"] == 2
    assert st["progress"]["planned"] == 2
    assert st["progress"]["pct"] == 100.0
    assert len(st["questions"]) == 2
    assert st["questions"][0]["qid"] == 0
    assert st["questions"][0]["status"] == "recorded"
    assert len(st["workers_live"]) == 2
    assert st["total_tps"] == 0.0


def test_start_validation(temp_dir):
    svc = RecorderService()
    config = _config(temp_dir)
    with pytest.raises(ValueError):
        svc.start(config, config.models[0], [], 2, 2, True)
    with pytest.raises(ValueError):
        svc.start(config, config.models[0], ["mock_bench"], 0, 2, True)
    with pytest.raises(ValueError):
        svc.start(config, config.models[0], ["mock_bench"], 501, 2, True)


def test_start_while_running_rejected(temp_dir):
    svc = RecorderService()
    config = _config(temp_dir)
    svc.is_running = True
    try:
        with pytest.raises(RuntimeError):
            svc.start(config, config.models[0], ["mock_bench"], 2, 2, True)
    finally:
        svc.is_running = False


def test_session_detail_truncates(temp_dir):
    svc = RecorderService()
    config = _config(temp_dir)
    sid = _start_ok(svc, config)
    detail = svc.session_detail(sid, config.settings.results_dir + "/recordings")
    assert detail["session_id"] == sid
    assert len(detail["records"]) == 2
    rec = detail["records"][0]
    assert rec["prompt"] == "Prompt 0"
    assert rec["expected"] == "A"
    assert rec["response"] == "answer!"


def test_session_detail_missing_raises(temp_dir):
    svc = RecorderService()
    with pytest.raises(FileNotFoundError):
        svc.session_detail("rec_nope", str(temp_dir / "recordings"))


def test_judge_rejected_while_running(temp_dir):
    svc = RecorderService()
    svc.is_running = True
    try:
        with pytest.raises(RuntimeError):
            svc.judge_start(_config(temp_dir), "rec_x")
    finally:
        svc.is_running = False


def test_resume_keeps_session_benchmark_order(temp_dir):
    """A reordered request must not push the half-done bench to the back."""
    config = _config(temp_dir)
    rec_dir = str(temp_dir / "recordings")
    sess = create_session(config.models[0], ["benchA", "benchB"], recordings_dir=rec_dir)
    svc = RecorderService()
    with patch("lite_bench.web.recorder.FastRecorderEngine", FakeEngine):
        svc.start(
            config=config,
            model=config.models[0],
            benchmarks=["benchB", "benchA"],  # e.g. alphabetically sorted UI order
            sample_limit=2,
            workers=1,
            resume=True,
            session_id=sess.session_id,
        )
    assert FakeEngine.last_instance.benchmarks == ["benchA", "benchB"]
    assert svc.benchmarks == ["benchA", "benchB"]


def test_resume_finds_latest_unfinished_session(temp_dir):
    """resume=True without session_id picks up the latest unfinished session."""
    config = _config(temp_dir)
    rec_dir = str(temp_dir / "recordings")
    sess = create_session(config.models[0], ["mock_bench"], recordings_dir=rec_dir)
    svc = RecorderService()
    with patch("lite_bench.web.recorder.FastRecorderEngine", FakeEngine):
        svc.start(
            config=config,
            model=config.models[0],
            benchmarks=["mock_bench"],
            sample_limit=2,
            workers=1,
            resume=True,
        )
    assert FakeEngine.last_instance.existing_session is not None
    assert FakeEngine.last_instance.existing_session.session_id == sess.session_id


def test_skipped_benchmarks_surface_in_status(temp_dir):
    config = _config(temp_dir)

    class SkipFake(FakeEngine):
        def run(self):
            rec_dir = self.config.settings.results_dir + "/recordings"
            sess = create_session(
                ModelConfig(id="test/model", name="Test Model"),
                ["mock_bench"],
                recordings_dir=rec_dir,
            )
            self.callbacks.on_session_start(sess, resumed=True, total_existing=2)
            self.callbacks.on_benchmark_skipped("mock_bench", 2, 2)
            self.callbacks.on_session_done(sess)
            return sess

    svc = RecorderService()
    with patch("lite_bench.web.recorder.FastRecorderEngine", SkipFake):
        svc.start(
            config=config,
            model=config.models[0],
            benchmarks=["mock_bench"],
            sample_limit=2,
            workers=1,
            resume=True,
        )
    st = svc.status_dict()
    assert st["skipped"] == [{"bench": "mock_bench", "done": 2, "total": 2}]


def test_recorder_http_routes_and_judge_error_handling(temp_dir, monkeypatch):
    """Verify /api/recorder/* GET/POST routes and F823 fix on /api/recorder/judge."""
    import http.client
    import json
    import threading
    from http.server import ThreadingHTTPServer

    import web_app
    from lite_bench.web import runtime, utils

    cfg_file = temp_dir / "config.yaml"
    cfg_file.write_text(
        "models:\n"
        "  - id: test/model\n"
        "    name: Test Model\n"
        "benchmarks:\n"
        "  math_500:\n"
        "    enabled: true\n"
        "    dataset: HuggingFaceH4/MATH-500\n"
        "    num_samples: 4\n"
        "categories:\n"
        "  math:\n"
        "    benchmarks:\n"
        "      - math_500\n"
        "settings:\n"
        "  results_dir: results\n",
        encoding="utf-8",
    )
    custom_file = temp_dir / "custom_models.json"
    custom_file.write_text("[]", encoding="utf-8")
    monkeypatch.chdir(temp_dir)
    monkeypatch.setattr(utils, "ROOT_DIR", temp_dir)
    monkeypatch.setattr(utils, "CONFIG_FILE", cfg_file)
    monkeypatch.setattr(utils, "CUSTOM_MODELS_FILE", custom_file)
    fresh_recorder = RecorderService()
    monkeypatch.setattr(runtime, "RECORDER", fresh_recorder)
    utils.set_bound_host("127.0.0.1")

    server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.DashboardRequestHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    def req(method: str, path: str, body: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        return resp.status, data

    try:
        st_code, st_data = req("GET", "/api/recorder/status")
        assert st_code == 200
        assert st_data["is_running"] is False

        st_code, sess_data = req("GET", "/api/recorder/sessions")
        assert st_code == 200
        assert sess_data["sessions"] == []

        st_code, _ = req("GET", "/api/recorder/session?id=rec_missing")
        assert st_code == 404

        # Start recording via HTTP
        with patch("lite_bench.web.recorder.FastRecorderEngine", FakeEngine):
            st_code, start_data = req(
                "POST",
                "/api/recorder/start",
                {"model_id": "test/model", "benchmarks": ["math_500"], "limit": 2, "workers": 1},
            )
            assert st_code == 200
            sid = start_data["session_id"]
            assert sid.startswith("rec_")

        st_code, detail = req("GET", f"/api/recorder/session?id={sid}")
        assert st_code == 200
        assert detail["session_id"] == sid

        # Stop works cleanly
        st_code, stop_data = req("POST", "/api/recorder/stop", {})
        assert st_code == 200
        assert stop_data["status"] == "stopping"

        # Trigger RuntimeError in judge_start -> must return 400 (not 500 UnboundLocalError!)
        fresh_recorder.judge.active = True
        try:
            st_code, j_err = req("POST", "/api/recorder/judge", {"session_id": sid})
            assert st_code == 400
            assert "already running" in j_err["error"]
        finally:
            fresh_recorder.judge.active = False

        # Delete session
        st_code, del_data = req("POST", "/api/recorder/session/delete", {"session_id": sid})
        assert st_code == 200
        assert del_data["status"] == "deleted"

        st_code, _ = req("POST", "/api/recorder/session/delete", {"session_id": sid})
        assert st_code == 404
    finally:
        server.shutdown()
        server.server_close()
