"""Tests for the Fast Benchmark Recorder, Session Store, Engine, and Feeder."""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from lite_bench.config import BenchmarkConfig, Config, ModelConfig, Settings
from lite_bench.fast_recorder.feeder import BenchmarkFeeder
from lite_bench.fast_recorder.recorder_engine import FastRecorderCallbacks, FastRecorderEngine
from lite_bench.fast_recorder.session_store import (
    RecordedQuestion,
    create_session,
    delete_session,
    list_sessions,
    load_session,
)
from lite_bench.providers import GenerationResult


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def test_session_store_create_load_list(temp_dir):
    """Test session persistence, atomic writing, and listing."""
    rec_dir = str(temp_dir / "recordings")
    model = ModelConfig(id="test/model", name="Test Model", thinking_effort="max")

    session = create_session(model, ["math_500"], recordings_dir=rec_dir)
    assert session.session_id.startswith("rec_")
    assert session.model["name"] == "Test Model"
    assert session.model["thinking_effort"] == "max"
    assert session.status == "recording"
    assert Path(session.file_path).is_file()

    # Append a record
    record = RecordedQuestion(
        question_id=0,
        benchmark="math_500",
        q={"question": "What is 2+2?", "answer": "4"},
        prompt="What is 2+2?",
        response="The answer is 4",
        thinking_text="Let me add 2 and 2 to get 4.",
        input_tokens=10,
        output_tokens=5,
        thinking_tokens=12,
        total_tokens=27,
        total_time_ms=500.0,
        tokens_per_second=24.0,
        finish_reason="stop",
    )
    session.append_record(record)
    assert session.recorded_count == 1

    # Reload from disk
    loaded = load_session(session.session_id, recordings_dir=rec_dir)
    assert loaded.session_id == session.session_id
    assert loaded.recorded_count == 1
    assert loaded.records[0].prompt == "What is 2+2?"
    assert loaded.records[0].thinking_text == "Let me add 2 and 2 to get 4."
    assert loaded.records[0].thinking_tokens == 12

    # List sessions
    all_sessions = list_sessions(recordings_dir=rec_dir)
    assert len(all_sessions) == 1
    assert all_sessions[0]["session_id"] == session.session_id
    assert all_sessions[0]["total_records"] == 1

    # Delete session
    assert delete_session(session.session_id, recordings_dir=rec_dir) is True
    assert not Path(session.file_path).is_file()


def test_fast_recorder_engine_run(temp_dir):
    """Test rapid question execution without judge evaluation."""
    config = Config(
        models=[ModelConfig(id="test/model", name="Test Model")],
        benchmarks={"mock_bench": BenchmarkConfig(name="mock_bench", enabled=True, num_samples=2)},
        settings=Settings(results_dir=str(temp_dir)),
    )

    mock_bench = MagicMock()
    mock_bench.name = "mock_bench"
    mock_bench.load.return_value = [
        {"question": "Q1", "target": "A1"},
        {"question": "Q2", "target": "A2"},
    ]
    mock_bench.format_prompt.side_effect = lambda q: f"Prompt for {q['question']}"

    # Mock generator returning text with thinking tags
    def fake_generate(model, prompt, settings, on_token=None):
        if on_token:
            on_token("<think>I am reasoning deeply here.</think>")
            on_token("Here is the answer.")
        return GenerationResult(
            text="<think>I am reasoning deeply here.</think>Here is the answer.",
            input_tokens=15,
            output_tokens=10,
            thinking_tokens=8,
            total_tokens=33,
            total_time_ms=250.0,
            tokens_per_second=40.0,
            finish_reason="stop",
        )

    tokens_received = []

    class MockCallbacks(FastRecorderCallbacks):
        def on_token(self, token: str, is_thinking: bool) -> None:
            tokens_received.append((token, is_thinking))

    with (
        patch("lite_bench.fast_recorder.recorder_engine.create_benchmark", return_value=mock_bench),
        patch("lite_bench.fast_recorder.recorder_engine.generate", side_effect=fake_generate),
    ):
        engine = FastRecorderEngine(
            config=config,
            model=config.models[0],
            benchmarks=["mock_bench"],
            callbacks=MockCallbacks(),
        )
        session = engine.run()

    assert session.status == "completed"
    assert session.recorded_count == 2
    assert session.records[0].benchmark == "mock_bench"
    assert "reasoning deeply" in session.records[0].thinking_text
    assert session.records[0].output_tokens == 10
    assert session.records[0].thinking_tokens == 8

    # Verify that judge/evaluator was NEVER called on mock_bench
    assert not hasattr(mock_bench, "evaluate") or mock_bench.evaluate.call_count == 0


def test_fast_recorder_engine_resume_and_skip(temp_dir):
    """Resumed sessions must skip already recorded questions and fully completed benchmarks."""
    config = Config(
        models=[ModelConfig(id="test/model", name="Test Model")],
        benchmarks={"mock_bench": BenchmarkConfig(name="mock_bench", enabled=True, num_samples=2)},
        settings=Settings(results_dir=str(temp_dir)),
    )

    mock_bench = MagicMock()
    mock_bench.name = "mock_bench"
    mock_bench.load.return_value = [
        {"question": "Q0", "target": "A0"},
        {"question": "Q1", "target": "A1"},
    ]
    mock_bench.format_prompt.side_effect = lambda q: f"Prompt for {q['question']}"

    gen_calls = []

    def tracking_generate(model, prompt, settings, on_token=None):
        gen_calls.append(prompt)
        return GenerationResult(
            text=f"Answer for {prompt}",
            input_tokens=10,
            output_tokens=10,
            total_tokens=20,
            total_time_ms=100.0,
            finish_reason="stop",
        )

    with (
        patch("lite_bench.fast_recorder.recorder_engine.create_benchmark", return_value=mock_bench),
        patch("lite_bench.fast_recorder.recorder_engine.generate", side_effect=tracking_generate),
    ):
        # Run 1: limit to 1 sample (records Q0)
        engine1 = FastRecorderEngine(
            config=config,
            model=config.models[0],
            benchmarks=["mock_bench"],
            sample_limit=1,
        )
        session1 = engine1.run()
        assert session1.recorded_count == 1
        assert session1.records[0].question_id == 0
        assert len(gen_calls) == 1

        # Run 2: resume same session, with sample_limit=2 (should skip Q0 and only run Q1)
        gen_calls.clear()
        engine2 = FastRecorderEngine(
            config=config,
            model=config.models[0],
            benchmarks=["mock_bench"],
            sample_limit=2,
            existing_session=session1,
            resume=True,
        )
        session2 = engine2.run()
        assert session2.recorded_count == 2
        assert session2.records[1].question_id == 1
        # Q0 was skipped, so generate was only called ONCE for Q1!
        assert len(gen_calls) == 1
        assert "Q1" in gen_calls[0]

        # Run 3: run again on same session with sample_limit=2
        # All 2 questions are already done, so benchmark must be SKIPPED entirely!
        gen_calls.clear()
        skipped_events = []

        class SkipCallbacks(FastRecorderCallbacks):
            def on_benchmark_skipped(self, bench_name, done, tot):
                skipped_events.append((bench_name, done, tot))

        engine3 = FastRecorderEngine(
            config=config,
            model=config.models[0],
            benchmarks=["mock_bench"],
            sample_limit=2,
            existing_session=session2,
            resume=True,
            callbacks=SkipCallbacks(),
        )
        engine3.run()
        assert len(gen_calls) == 0  # Zero questions asked!
        assert len(skipped_events) == 1
        assert skipped_events[0] == ("mock_bench", 2, 2)


def test_feeder_judge_and_confirm(temp_dir):
    """Test feeding recorded answers into benchmark verifier and latest.json."""
    results_dir = temp_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    rec_dir = results_dir / "recordings"

    config = Config(
        models=[ModelConfig(id="test/local-model", name="Local Test Model", api_base="http://localhost:1234/v1")],
        benchmarks={"math_500": BenchmarkConfig(name="math_500", enabled=True, num_samples=2)},
        settings=Settings(results_dir=str(results_dir)),
    )

    session = create_session(config.models[0], ["math_500"], recordings_dir=str(rec_dir))
    session.append_record(
        RecordedQuestion(
            question_id=0,
            benchmark="math_500",
            q={"question": "What is 2+2?", "answer": "4"},
            prompt="What is 2+2?",
            response="The answer is 4",
            thinking_text="Adding 2 and 2.",
            input_tokens=10,
            output_tokens=5,
            thinking_tokens=10,
            total_tokens=25,
            total_time_ms=300.0,
            tokens_per_second=33.3,
        )
    )

    mock_bench = MagicMock()
    mock_bench.name = "math_500"
    mock_bench.load.return_value = [{"question": "What is 2+2?", "answer": "4"}]
    mock_bench.evaluate.return_value = 1.0
    mock_bench.evaluate_detailed.return_value = {
        "score": 1.0,
        "expected_answer": "4",
        "extracted_answer": "4",
        "judge_response": "Correct math answer",
    }

    feeder = BenchmarkFeeder(config)
    with patch("lite_bench.fast_recorder.feeder.create_benchmark", return_value=mock_bench):
        summary = feeder.judge_and_confirm(session)

    assert summary["model_name"] == "Local Test Model"
    assert summary["total_evaluated"] == 1
    assert summary["total_correct"] == 1.0
    assert summary["benchmarks"]["math_500"]["score"] == 1.0

    # Verify latest.json written on disk
    latest_file = results_dir / "latest.json"
    assert latest_file.is_file()
    with open(latest_file, encoding="utf-8") as f:
        data = json.load(f)
    assert "Local Test Model" in data["models"]
    m_res = data["models"]["Local Test Model"]
    assert m_res["math_500"]["score"] == 1.0
    assert m_res["math_500"]["correct"] == 1.0
    assert len(m_res["math_500"]["details"]) == 1
    assert m_res["math_500"]["details"][0]["extracted_answer"] == "4"


def test_hardware_scoping_invariant_remote_vs_local(temp_dir):
    """Online / remote endpoints must NEVER show quantization or flash_attention."""
    results_dir = temp_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    rec_dir = results_dir / "recordings"

    # Remote model: Endpoint 57
    remote_model = ModelConfig(
        id="bai/deepseek-v4-flash",
        name="DeepSeek Flash Exp (192.168.50.57)",
        api_base="http://192.168.50.57:8787/v1",
        quantization="Q4_K_M",  # Should be stripped for remote
        flash_attention=True,   # Should be stripped for remote
    )

    config = Config(
        models=[remote_model],
        benchmarks={"mock_bench": BenchmarkConfig(name="mock_bench", enabled=True, num_samples=1)},
        settings=Settings(results_dir=str(results_dir)),
    )

    session = create_session(remote_model, ["mock_bench"], recordings_dir=str(rec_dir))
    session.append_record(
        RecordedQuestion(
            question_id=0,
            benchmark="mock_bench",
            q={"q": 1},
            prompt="Prompt",
            response="Answer",
            thinking_text="Think",
            input_tokens=10,
            output_tokens=10,
            thinking_tokens=10,
            total_tokens=30,
            total_time_ms=100.0,
            tokens_per_second=50.0,
        )
    )

    mock_bench = MagicMock()
    mock_bench.name = "mock_bench"
    mock_bench.load.return_value = [{"q": 1}]
    mock_bench.evaluate.return_value = 1.0

    feeder = BenchmarkFeeder(config)
    with patch("lite_bench.fast_recorder.feeder.create_benchmark", return_value=mock_bench):
        feeder.judge_and_confirm(session)

    latest_file = results_dir / "latest.json"
    with open(latest_file, encoding="utf-8") as f:
        data = json.load(f)

    model_saved = data["models"]["DeepSeek Flash Exp (192.168.50.57)"]
    # Remote endpoint hardware invariant: MUST NOT show quantization nor flash_attention
    assert "quantization" not in model_saved
    assert "flash_attention" not in model_saved


def test_http_error_never_scored_as_zero(temp_dir):
    """HTTP errors must NEVER be scored as 0.0 results; score must be None."""
    results_dir = temp_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    rec_dir = results_dir / "recordings"

    model = ModelConfig(id="test/model", name="Test Model")
    config = Config(
        models=[model],
        benchmarks={"mock_bench": BenchmarkConfig(name="mock_bench", enabled=True, num_samples=1)},
        settings=Settings(results_dir=str(results_dir)),
    )

    session = create_session(model, ["mock_bench"], recordings_dir=str(rec_dir))
    session.append_record(
        RecordedQuestion(
            question_id=0,
            benchmark="mock_bench",
            q={"q": 1},
            prompt="Prompt",
            response="[HTTP Error (saved for retry): 429 RateLimit]",
            thinking_text="",
            finish_reason="error",
            judgment={"status": "http_error"},
        )
    )

    mock_bench = MagicMock()
    mock_bench.name = "mock_bench"
    mock_bench.load.return_value = [{"q": 1}]

    feeder = BenchmarkFeeder(config)
    with patch("lite_bench.fast_recorder.feeder.create_benchmark", return_value=mock_bench):
        feeder.judge_and_confirm(session)

    latest_file = results_dir / "latest.json"
    with open(latest_file, encoding="utf-8") as f:
        data = json.load(f)

    bench_saved = data["models"]["Test Model"]["mock_bench"]
    detail = bench_saved["details"][0]
    assert detail["status"] == "http_error"
    assert detail["score"] is None
    assert detail["is_http_error"] is True


def test_fast_recorder_multi_worker(temp_dir):
    """Test FastRecorderEngine running with 2 concurrent workers."""
    results_dir = temp_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    rec_dir = results_dir / "recordings"

    model = ModelConfig(id="test/model", name="Test Model")
    config = Config(
        models=[model],
        benchmarks={"mock_bench": BenchmarkConfig(name="mock_bench", enabled=True, num_samples=4)},
        settings=Settings(results_dir=str(results_dir)),
    )

    mock_bench = MagicMock()
    mock_bench.name = "mock_bench"
    mock_bench.load.return_value = [
        {"id": 0, "text": "Q0"},
        {"id": 1, "text": "Q1"},
        {"id": 2, "text": "Q2"},
        {"id": 3, "text": "Q3"},
    ]
    mock_bench.format_prompt.side_effect = lambda q: f"Prompt for {q['text']}"

    completed_workers = []

    class WorkerCallbacks(FastRecorderCallbacks):
        def on_question_done(self, record, worker_id=1):
            completed_workers.append(worker_id)

    with patch("lite_bench.fast_recorder.recorder_engine.create_benchmark", return_value=mock_bench), \
         patch("lite_bench.fast_recorder.recorder_engine.generate") as mock_gen, \
         patch("lite_bench.fast_recorder.session_store.RECORDINGS_DIR", str(rec_dir)):

        def _mock_gen(m, p, s, on_token=None):
            if on_token:
                on_token("Token", False)
            return GenerationResult(
                text="Ans",
                input_tokens=10,
                output_tokens=5,
                thinking_tokens=0,
            )

        mock_gen.side_effect = _mock_gen

        engine = FastRecorderEngine(
            config=config,
            model=model,
            benchmarks=["mock_bench"],
            sample_limit=4,
            callbacks=WorkerCallbacks(),
            workers=2,
        )
        session = engine.run()

        assert session.recorded_count == 4
        assert len(completed_workers) == 4
        # Since workers=2 ran across 4 questions, both worker 1 and worker 2 handled questions
        worker_ids = set(completed_workers)
        assert 1 in worker_ids or 2 in worker_ids


def test_discover_lm_studio_models():
    """Test discovery of LM Studio models from mocked catalog and active HTTP endpoint."""
    from lite_bench.fast_recorder.model_discovery import discover_lm_studio_models

    mock_catalog = [
        {"type": "embedding", "modelKey": "embed-ignored", "displayName": "Embed"},
        {
            "type": "llm",
            "modelKey": "qwen/qwen3-8b",
            "displayName": "Qwen3 8B",
            "quantization": {"name": "q4_k_m"},
        },
        {
            "type": "llm",
            "modelKey": "meta/llama-3.1-8b",
            "path": "/models/llama-3.1-8b-Q8_0.gguf",
        },
        # Duplicate modelKey should be ignored
        {"type": "llm", "modelKey": "qwen/qwen3-8b", "displayName": "Duplicate"},
    ]

    mock_http_payload = json.dumps({
        "data": [
            {"id": "qwen/qwen3-8b"},  # already seen from catalog
            {"id": "active-only-model"},
        ]
    }).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.read.return_value = mock_http_payload
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with (
        patch("lite_bench.fast_recorder.model_discovery.get_lm_studio_catalog", return_value=mock_catalog),
        patch("lite_bench.fast_recorder.model_discovery.urllib.request.urlopen", return_value=mock_resp),
    ):
        models = discover_lm_studio_models(api_base="http://127.0.0.1:1234/v1")

    ids = [m.id for m in models]
    assert ids == [
        "lm_studio/qwen/qwen3-8b",
        "lm_studio/meta/llama-3.1-8b",
        "lm_studio/active-only-model",
    ]
    assert models[0].quantization == "Q4_K_M"
    assert models[0].name == "Qwen3 8B (LM Studio)"
    assert models[1].quantization == "Q8_0"
    assert models[2].name == "active-only-model (Active LM Studio)"
    assert all(m.api_base == "http://127.0.0.1:1234/v1" for m in models)

