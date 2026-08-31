from __future__ import annotations

import random
from unittest.mock import MagicMock, patch

from lite_bench.config import ModelConfig, Settings
from lite_bench.engine import FatalModelError, process_question

# Deliberately obvious placeholder. No test in this repo may contain — or read
# — a real credential.
FAKE_KEY = "sk-FAKE-TEST-000000"


def test_process_question_eval_error_handling():
    bench = MagicMock()
    bench.name = "mock_bench"
    bench.format_prompt.return_value = "Test prompt"
    bench.evaluate.side_effect = AttributeError("Unexpected list type in dependencies")

    model = ModelConfig(id="test/model", name="Test Model")
    settings = Settings(max_retries=2)

    gen_mock = MagicMock()
    gen_mock.text = "Model answer"
    gen_mock.input_tokens = 10
    gen_mock.output_tokens = 20
    gen_mock.thinking_tokens = 0
    gen_mock.total_tokens = 30
    gen_mock.total_time_ms = 100.0
    gen_mock.tokens_per_second = 200.0
    gen_mock.cost_usd = 0.001

    with patch("lite_bench.engine.generate", return_value=gen_mock) as mock_generate:
        result = process_question(0, {"q": 1}, bench, model, settings)

        # Scorer exception must score 0.0, record eval_error, and call generate exactly ONCE (no provider retry)
        assert mock_generate.call_count == 1
        assert result["status"] == "eval_error"
        assert result["score"] == 0.0
        assert "Unexpected list type" in result["error_msg"]


def test_process_question_fatal_error():
    bench = MagicMock()
    bench.format_prompt.return_value = "Test prompt"

    model = ModelConfig(id="test/model", name="Test Model")
    settings = Settings(max_retries=3)

    with patch("lite_bench.engine.generate", side_effect=ValueError("invalid_api_key")):
        try:
            process_question(0, {"q": 1}, bench, model, settings)
            raise AssertionError("Expected FatalModelError")
        except FatalModelError:
            pass


def _ok_gen(text: str = "Model answer") -> MagicMock:
    gen = MagicMock()
    gen.text = text
    gen.input_tokens = 10
    gen.output_tokens = 20
    gen.thinking_tokens = 0
    gen.total_tokens = 30
    gen.total_time_ms = 100.0
    gen.tokens_per_second = 200.0
    gen.cost_usd = 0.001
    return gen


def test_process_question_waits_for_good_response():
    """max_retries=0 (default): transient errors retry until a good response
    arrives — the question never advances on an error."""
    bench = MagicMock()
    bench.name = "mock_bench"
    bench.format_prompt.return_value = "Test prompt"
    bench.evaluate.return_value = 1.0

    model = ModelConfig(id="test/model", name="Test Model")
    settings = Settings(max_retries=0)
    transient = ConnectionError("upstream 503 service unavailable")
    retries: list[dict] = []

    with (
        patch(
            "lite_bench.engine.generate",
            side_effect=[transient, transient, _ok_gen()],
        ) as mock_generate,
        patch("lite_bench.engine._interruptible_sleep", return_value=False),
    ):
        result = process_question(
            0, {"q": 1}, bench, model, settings,
            on_retry=lambda m, b, info: retries.append(info),
        )

        assert mock_generate.call_count == 3
        assert result["status"] == "success"
        assert result["score"] == 1.0
        assert len(retries) == 2
        assert retries[0]["attempt"] == 1
        assert retries[1]["attempt"] == 2
        assert retries[0]["max_attempts"] is None  # unlimited


def test_process_question_permanent_error_never_waits():
    """Permanent errors (context length, content filter) can never succeed, so
    they give up immediately even with unlimited retries enabled."""
    bench = MagicMock()
    bench.name = "mock_bench"
    bench.format_prompt.return_value = "Test prompt"

    model = ModelConfig(id="test/model", name="Test Model")
    settings = Settings(max_retries=0)

    with (
        patch(
            "lite_bench.engine.generate",
            side_effect=ValueError("context_length_exceeded: too many tokens"),
        ) as mock_generate,
        patch("lite_bench.engine._interruptible_sleep", return_value=False) as mock_sleep,
    ):
        result = process_question(0, {"q": 1}, bench, model, settings)

        assert mock_generate.call_count == 1
        assert mock_sleep.call_count == 0
        assert result["status"] == "error"
        assert result["score"] == 0.0


def test_process_question_persistent_connection_error_circuit_breaker():
    """The circuit breaker applies to provider exceptions too: the SAME
    transient error repeating 3 times in a row gives up instead of burning
    retries forever (a hard-down upstream must not stall an unattended run)."""
    bench = MagicMock()
    bench.name = "mock_bench"
    bench.format_prompt.return_value = "Test prompt"
    bench.evaluate.return_value = 1.0

    model = ModelConfig(id="test/model", name="Test Model")
    settings = Settings(max_retries=0)
    conn_error = ValueError("litellm.APIError: APIError: OpenAIException - Connection error.")
    retries: list[dict] = []

    with (
        patch(
            "lite_bench.engine.generate",
            side_effect=[conn_error, conn_error, conn_error, conn_error, _ok_gen()],
        ) as mock_generate,
        patch("lite_bench.engine._interruptible_sleep", return_value=False),
    ):
        result = process_question(
            0, {"q": 1}, bench, model, settings,
            on_retry=lambda m, b, info: retries.append(info),
        )

        assert mock_generate.call_count == 3  # bailed after 3 identical provider errors
        assert result["status"] == "error"
        assert result["score"] == 0.0
        assert len(retries) == 2


def test_process_question_truncated_no_content_is_not_retried():
    """An empty CoT-truncated completion that already failed a doubled-budget
    retry raises 'truncated: no content generated' — deterministic, so the
    engine must mark it a permanent error on the FIRST failure."""
    bench = MagicMock()
    bench.name = "mock_bench"
    bench.format_prompt.return_value = "Test prompt"

    model = ModelConfig(id="test/model", name="Test Model")
    settings = Settings(max_retries=10)

    with (
        patch(
            "lite_bench.engine.generate",
            side_effect=RuntimeError("truncated: no content generated"),
        ) as mock_generate,
        patch("lite_bench.engine._interruptible_sleep", return_value=False) as mock_sleep,
    ):
        result = process_question(0, {"q": 1}, bench, model, settings)

        assert mock_generate.call_count == 1
        assert mock_sleep.call_count == 0
        assert result["status"] == "error"
        assert "truncated" in result["error_msg"]


def test_process_question_same_runtime_error_three_times_gives_up():
    """The 3x bailout still protects against the engine's own semantic
    RuntimeErrors (empty completion) repeating identically forever."""
    bench = MagicMock()
    bench.name = "mock_bench"
    bench.format_prompt.return_value = "Test prompt"

    model = ModelConfig(id="test/model", name="Test Model")
    settings = Settings(max_retries=0)

    with (
        patch(
            "lite_bench.engine.generate",
            side_effect=[
                RuntimeError("The provider returned an empty completion."),
                RuntimeError("The provider returned an empty completion."),
                RuntimeError("The provider returned an empty completion."),
                RuntimeError("The provider returned an empty completion."),
            ],
        ) as mock_generate,
        patch("lite_bench.engine._interruptible_sleep", return_value=False),
    ):
        result = process_question(0, {"q": 1}, bench, model, settings)

        assert mock_generate.call_count == 3  # bailed after 3 identical RuntimeErrors
        assert result["status"] == "error"


def test_process_question_capped_retries():
    """A positive max_retries still caps attempts on transient errors."""
    bench = MagicMock()
    bench.name = "mock_bench"
    bench.format_prompt.return_value = "Test prompt"

    model = ModelConfig(id="test/model", name="Test Model")
    settings = Settings(max_retries=2)

    with (
        patch(
            "lite_bench.engine.generate",
            side_effect=TimeoutError("request timed out"),
        ) as mock_generate,
        patch("lite_bench.engine._interruptible_sleep", return_value=False),
    ):
        result = process_question(0, {"q": 1}, bench, model, settings)

        assert mock_generate.call_count == 2
        assert result["status"] == "error"
        assert "timed out" in result["error_msg"]


def test_process_question_stop_during_backoff_cancels():
    """Force Stop during the retry wait returns 'cancelled', not 'error'."""
    bench = MagicMock()
    bench.name = "mock_bench"
    bench.format_prompt.return_value = "Test prompt"

    model = ModelConfig(id="test/model", name="Test Model")
    settings = Settings(max_retries=0)

    with (
        patch(
            "lite_bench.engine.generate",
            side_effect=ConnectionError("connection reset"),
        ),
        patch("lite_bench.engine._interruptible_sleep", return_value=True),
    ):
        result = process_question(
            0, {"q": 1}, bench, model, settings, should_stop=lambda: False
        )

        assert result["status"] == "cancelled"
        assert "error_msg" not in result


def test_rate_limit_backoff_uses_full_jitter():
    """A 429 must not park every worker on the same 60-second timer. The wait
    is a 60s floor plus a FULL random window, so N workers that tripped the
    same limit spread out instead of waking in lockstep and re-hitting it."""
    from lite_bench.engine import _retry_backoff

    random.seed(20240607)
    waits = [
        _retry_backoff(1, "litellm.ratelimiterror: 429 rate limit exceeded")
        for _ in range(200)
    ]
    assert min(waits) >= 60.0
    assert max(waits) <= 120.0
    # The old code clamped to a hard 60s and then added at most 5s of jitter,
    # so 200 concurrent workers all woke inside the same 5-second window.
    assert (max(waits) - min(waits)) > 30.0


def test_retry_backoff_non_rate_limit_unchanged():
    """Ordinary transient errors keep the capped exponential ramp — only the
    rate-limit branch is widened."""
    from lite_bench.engine import _retry_backoff

    random.seed(7)
    waits = [_retry_backoff(1, "connection reset by peer") for _ in range(50)]
    assert all(5.0 <= w <= 10.0 for w in waits)
    # Exponential growth is still capped at 60s for later attempts.
    assert all(_retry_backoff(9, "connection reset by peer") <= 65.0 for _ in range(20))


def test_circuit_breaker_trips_on_errors_with_volatile_request_ids():
    """Provider SDKs stamp a fresh request id and elapsed time on every
    attempt, so the raw ``str(e)`` of the SAME underlying failure never
    compares equal and the breaker never trips — with max_retries=0 (unlimited)
    that is an infinite retry loop. The breaker must match on a stable
    signature and must work for non-``RuntimeError`` provider exceptions."""

    class ProviderRateLimitError(Exception):
        """Stands in for openai.APIError / litellm.RateLimitError —
        deliberately NOT a RuntimeError subclass."""

    counter = {"n": 0}

    def flaky(*_args, **_kwargs):
        counter["n"] += 1
        raise ProviderRateLimitError(
            f"litellm.RateLimitError: 429 rate limit exceeded "
            f"(request id=req-{counter['n']:05d}, retry after 12.{counter['n']}s)"
        )

    bench = MagicMock()
    bench.name = "mock_bench"
    bench.format_prompt.return_value = "Test prompt"
    bench.evaluate.return_value = 1.0

    model = ModelConfig(id="test/model", name="Test Model")
    settings = Settings(max_retries=0)
    polls = {"n": 0}

    def safety_stop():
        """Only stops an unbounded loop from hanging the suite; the breaker
        must fire long before this does."""
        polls["n"] += 1
        return polls["n"] > 12

    with (
        patch("lite_bench.engine.generate", side_effect=flaky) as mock_generate,
        patch("lite_bench.engine._interruptible_sleep", return_value=False),
    ):
        result = process_question(
            0, {"q": 1}, bench, model, settings, should_stop=safety_stop
        )

    assert mock_generate.call_count == 3  # gave up after 3 repeats
    assert result["status"] == "error"
    assert polls["n"] < 12  # breaker tripped, not the safety valve


def test_retry_payload_and_error_never_render_the_api_key():
    """The retry payload is printed on the console and the error message is
    persisted into results — key material echoed by a provider must never
    reach either."""
    bench = MagicMock()
    bench.name = "mock_bench"
    bench.format_prompt.return_value = "Test prompt"
    bench.evaluate.return_value = 1.0

    model = ModelConfig(id="test/model", name="Test Model")
    settings = Settings(max_retries=0)
    retries: list[dict] = []

    def leaky(*_args, **_kwargs):
        raise RuntimeError(
            f"500 upstream failure: rejected api_key={FAKE_KEY} "
            f"(Authorization: Bearer {FAKE_KEY})"
        )

    polls = {"n": 0}

    def safety_stop():
        polls["n"] += 1
        return polls["n"] > 6

    with (
        patch("lite_bench.engine.generate", side_effect=leaky),
        patch("lite_bench.engine._interruptible_sleep", return_value=False),
    ):
        result = process_question(
            0, {"q": 1}, bench, model, settings,
            on_retry=lambda m, b, info: retries.append(info),
            should_stop=safety_stop,
        )

    assert retries, "expected at least one retry payload"
    assert FAKE_KEY not in retries[0]["error"]
    assert FAKE_KEY not in result.get("error_msg", "")


def test_eval_error_never_renders_the_api_key():
    """A scorer failure is both persisted (judge_response / error_msg) and
    printed, so it is scrubbed at the boundary too."""
    bench = MagicMock()
    bench.name = "mock_bench"
    bench.format_prompt.return_value = "Test prompt"
    bench.evaluate.side_effect = RuntimeError(
        f"judge transport failure for api_key={FAKE_KEY}"
    )

    model = ModelConfig(id="test/model", name="Test Model")

    with patch("lite_bench.engine.generate", return_value=_ok_gen()):
        result = process_question(0, {"q": 1}, bench, model, Settings(max_retries=1))

    assert result["status"] == "eval_error"
    assert FAKE_KEY not in result["error_msg"]
    assert FAKE_KEY not in result["judge_response"]


def test_process_question_evaluates_exactly_once():
    """When a benchmark provides evaluate_detailed (every real one does), the
    engine must use it as the single source of truth and NOT also call
    evaluate() — code-execution benchmarks run the sandbox per call, so a
    second invocation doubles cost and can collide on bound ports."""

    class CountingBench:
        name = "counting"

        def format_prompt(self, q):
            return "p"

        def evaluate(self, q, response):
            raise AssertionError("evaluate() must not run when evaluate_detailed returns a dict")

        def evaluate_detailed(self, q, response):
            return {
                "score": 1.0,
                "expected_answer": "gold",
                "extracted_answer": "pred",
                "judge_response": "single pass",
            }

    model = ModelConfig(id="test/model", name="Test Model")
    settings = Settings(max_retries=1)

    with patch("lite_bench.engine.generate", return_value=_ok_gen("pred")):
        result = process_question(0, {"q": 1}, CountingBench(), model, settings)

    assert result["status"] == "success"
    assert result["score"] == 1.0
    assert result["expected_answer"] == "gold"
    assert result["extracted_answer"] == "pred"
    assert result["judge_response"] == "single pass"


def test_self_judging_is_warned():
    """The judge being one of the models under test (or sharing its endpoint)
    must produce a loud warning — self-judging biases scores."""
    from lite_bench.engine import _warn_if_judge_matches_model

    class Recorder:
        def __init__(self):
            self.events = []

        def on_event(self, model_name, message):
            self.events.append((model_name, message))

    cb = Recorder()
    models = [
        ModelConfig(id="openai/gpt-4o", name="GPT-4o"),  # same id as the judge
        ModelConfig(id="provider/other", name="Other",
                    api_base="https://judge.example.com/v1"),  # same endpoint
        ModelConfig(id="provider/unrelated", name="Unrelated",
                    api_base="https://elsewhere.example.com/v1"),
    ]
    identities = [
        {"model": "openai/gpt-4o", "api_base": None, "api_key_env": "X"},
        {"model": "judge/fb", "api_base": "https://judge.example.com/v1", "api_key_env": "Y"},
    ]
    with patch("lite_bench.llm_verifier.GLOBAL_JUDGE.identity", return_value=identities):
        _warn_if_judge_matches_model(models, cb)

    warned = {name for name, _ in cb.events}
    assert warned == {"GPT-4o", "Other"}
    assert all("self-judging" in msg.lower() for _, msg in cb.events)
