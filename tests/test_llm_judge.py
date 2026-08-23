"""Comprehensive tests for LLM Judge, Verifier Failover, Admin Pause/Resume, and Pre-flight Speed Benchmark."""

from __future__ import annotations

import json
import os
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from lite_bench.llm_verifier import (
    _PAUSE_AFTER_CONSECUTIVE_FAILURES,
    LLMJudge,
    VerifierConfig,
    VerifierEndpointConfig,
    VerifierUnavailableError,
    _get_benchmark_domain,
    _math_tolerance_note,
    _parse_judge_json,
    measure_model_speed,
)

GOOD_JSON = (
    '{"score": 1.0, "is_correct": true, "extracted_answer": "B", '
    '"reasoning": "Correct choice B", "verdict": "CORRECT"}'
)


def _mock_response(content: str = GOOD_JSON) -> MagicMock:
    mock_response = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = content
    mock_response.choices = [mock_choice]
    mock_response.usage.prompt_tokens = 150
    mock_response.usage.completion_tokens = 30
    mock_response.usage.total_tokens = 180
    return mock_response


class LLMJudgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.primary_ep = VerifierEndpointConfig(
            model="openai/gpt-4o",
            api_base="https://custom.api.endpoint/v1",
            api_key_env="TEST_VERIFIER_API_KEY",
        )
        self.fallback_ep = VerifierEndpointConfig(
            model="openai/gpt-4o-mini",
            api_base="https://fallback.api.endpoint/v1",
            api_key_env="TEST_VERIFIER_API_KEY",
        )
        # max_retries=0 keeps provider call counts deterministic in the
        # failover tests; retry behavior has its own dedicated tests below.
        self.config = VerifierConfig(primary=self.primary_ep, fallback=self.fallback_ep, max_retries=0)
        self.judge = LLMJudge(self.config)

    def test_domain_mapping(self) -> None:
        self.assertEqual(_get_benchmark_domain("humaneval"), "coding")
        self.assertEqual(_get_benchmark_domain("mbpp"), "coding")
        self.assertEqual(_get_benchmark_domain("math_500"), "math")
        self.assertEqual(_get_benchmark_domain("aime"), "math")
        self.assertEqual(_get_benchmark_domain("gpqa"), "multiple_choice")
        self.assertEqual(_get_benchmark_domain("supergpqa"), "multiple_choice")
        self.assertEqual(_get_benchmark_domain("ifeval"), "instruction")
        self.assertEqual(_get_benchmark_domain("tau_bench"), "tool_use")
        self.assertEqual(_get_benchmark_domain("scibench"), "math")
        self.assertEqual(_get_benchmark_domain("unknown_bench"), "general")

    def test_math_tolerance_is_per_benchmark(self) -> None:
        self.assertIn("1e-2", _math_tolerance_note("scibench"))
        self.assertIn("EXACT integer", _math_tolerance_note("aime"))
        self.assertIn("EXACT equality", _math_tolerance_note("scicode"))
        self.assertIn("symbolic equivalence", _math_tolerance_note("math_500"))
        # Loose numeric tolerance must NOT be granted to exact-answer benches.
        self.assertNotIn("1e-2", _math_tolerance_note("aime"))
        self.assertNotIn("1e-2", _math_tolerance_note("math_500"))

    def test_parse_judge_json(self) -> None:
        # Standard clean JSON
        clean_json = '{"score": 1.0, "is_correct": true, "extracted_answer": "42", "reasoning": "Exact match", "verdict": "CORRECT"}'
        res = _parse_judge_json(clean_json)
        self.assertEqual(res["score"], 1.0)
        self.assertTrue(res["is_correct"])
        self.assertEqual(res["extracted_answer"], "42")

        # Markdown fenced JSON
        markdown_json = '```json\n{"score": 0.0, "is_correct": false, "extracted_answer": "43", "reasoning": "Wrong answer", "verdict": "INCORRECT"}\n```'
        res2 = _parse_judge_json(markdown_json)
        self.assertEqual(res2["score"], 0.0)
        self.assertFalse(res2["is_correct"])

    def test_parse_judge_json_prose_is_never_a_verdict(self) -> None:
        """No prose heuristic: a negated sentence like 'it is not true that the
        candidate matches' must NOT be read as is_correct=true (it previously
        was — flipping wrong answers to correct)."""
        self.assertIsNone(_parse_judge_json(
            "After checking, it is not true that the candidate matches. "
            "The derivation diverges from the reference at step 3."
        ))
        self.assertIsNone(_parse_judge_json("The solution is completely wrong.\nVerdict: INCORRECT"))
        self.assertIsNone(_parse_judge_json("Looks good to me, valid answer!"))

    def test_parse_judge_json_malformed(self) -> None:
        # Empty completion
        self.assertIsNone(_parse_judge_json(""))
        # Unicode corruption that breaks strict JSON parsing
        toxic = '{"score": 1.0, "is_correct": true, "reasoning": "Toxic \x00 \xff"}'
        self.assertIsNone(_parse_judge_json(toxic))
        # Corrupted JSON missing braces — no regex guessing anymore
        self.assertIsNone(_parse_judge_json('"score": 1.0, "is_correct": true'))

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_judge_primary_success(self, mock_comp: MagicMock) -> None:
        mock_comp.return_value = _mock_response()

        with patch.dict(os.environ, {"TEST_VERIFIER_API_KEY": "sk-test-key-123"}):
            res = self.judge.verify(
                bench_name="gpqa",
                prompt="Question: Which element has atomic number 1?",
                candidate_response="The answer is B.",
                ground_truth="Correct Answer Option: B",
            )
            self.assertEqual(res.score, 1.0)
            self.assertTrue(res.is_correct)
            self.assertEqual(res.extracted_answer, "B")
            self.assertIn("Primary", res.provider_used)

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_judge_failover_to_secondary(self, mock_comp: MagicMock) -> None:
        # Primary always raises (repeating a single exception instance), fallback succeeds
        mock_comp.side_effect = [RuntimeError("Primary connection timeout"), _mock_response()]

        with patch.dict(os.environ, {"TEST_VERIFIER_API_KEY": "sk-test-key-123"}):
            res = self.judge.verify(
                bench_name="gsm8k",
                prompt="Solve 50 * 2",
                candidate_response="The result is #### 100",
                ground_truth="Expected Final Answer: 100",
            )
            self.assertEqual(res.score, 1.0)
            self.assertIn("Fallback", res.provider_used)

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_single_total_failure_is_runtime_error_not_pause(self, mock_comp: MagicMock) -> None:
        """Both providers failing ONCE surfaces as a per-question error
        (RuntimeError); only 5 consecutive total failures trigger Admin Pause."""
        mock_comp.side_effect = RuntimeError("Primary 500 server error")

        with patch.dict(os.environ, {"TEST_VERIFIER_API_KEY": "sk-test-key-123"}):
            with self.assertRaises(RuntimeError) as ctx:
                self.judge.verify(
                    bench_name="humaneval",
                    prompt="def add(a, b):",
                    candidate_response="def add(a, b): return a + b",
                    ground_truth="def check(): assert add(1, 2) == 3",
                )
            self.assertNotIsInstance(ctx.exception, VerifierUnavailableError)
            self.assertIn("Primary 500", str(ctx.exception))

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_pause_only_after_consecutive_failures(self, mock_comp: MagicMock) -> None:
        import litellm

        rate_limit = litellm.exceptions.RateLimitError(
            "Rate limit exceeded", llm_provider="openai", model="gpt-4o"
        )
        mock_comp.side_effect = rate_limit

        with patch.dict(os.environ, {"TEST_VERIFIER_API_KEY": "sk-test-key-123"}):
            for _ in range(_PAUSE_AFTER_CONSECUTIVE_FAILURES - 1):
                with self.assertRaises(RuntimeError):
                    self.judge.verify(bench_name="math", prompt="S", candidate_response="42", ground_truth="42")
            # The 5th consecutive total failure pauses the run.
            with self.assertRaises(VerifierUnavailableError):
                self.judge.verify(bench_name="math", prompt="S", candidate_response="42", ground_truth="42")

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_success_resets_consecutive_failure_counter(self, mock_comp: MagicMock) -> None:
        mock_comp.side_effect = [
            RuntimeError("Primary down"), RuntimeError("Fallback down"),  # failure 1
            _mock_response(),  # success resets the counter
            RuntimeError("Primary down"), RuntimeError("Fallback down"),  # failure 1 again
        ]
        with patch.dict(os.environ, {"TEST_VERIFIER_API_KEY": "sk-test-key-123"}):
            with self.assertRaises(RuntimeError):
                self.judge.verify(bench_name="math", prompt="S", candidate_response="42", ground_truth="42")
            res = self.judge.verify(bench_name="math", prompt="S", candidate_response="42", ground_truth="42")
            self.assertEqual(res.score, 1.0)
            # Still below the threshold — RuntimeError, not a pause.
            with self.assertRaises(RuntimeError):
                self.judge.verify(bench_name="math", prompt="S", candidate_response="42", ground_truth="42")

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_transient_errors_retry_with_backoff(self, mock_comp: MagicMock) -> None:
        """A 429 is retried (with backoff) inside _call_provider before the
        exception propagates — one blip must not fail the judging attempt."""
        judge = LLMJudge(VerifierConfig(primary=self.primary_ep, max_retries=2))
        mock_comp.side_effect = [
            RuntimeError("429 rate limit exceeded"),
            _mock_response(),
        ]
        with (
            patch.dict(os.environ, {"TEST_VERIFIER_API_KEY": "sk-test-key-123"}),
            patch("lite_bench.llm_verifier.time.sleep") as mock_sleep,
        ):
            res = judge.verify(
                bench_name="gpqa", prompt="Q", candidate_response="B", ground_truth="B"
            )
            self.assertEqual(res.score, 1.0)
            self.assertEqual(mock_comp.call_count, 2)
            self.assertGreaterEqual(mock_sleep.call_count, 1)

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_unparseable_judge_output_retries_then_fails(self, mock_comp: MagicMock) -> None:
        """Unparseable judge output is a failed attempt: retried, then treated
        as a provider failure (never guessed from prose)."""
        judge = LLMJudge(VerifierConfig(primary=self.primary_ep, max_retries=1))
        mock_comp.side_effect = [_mock_response("I think the answer looks right."), _mock_response("Still prose.")]
        with (
            patch.dict(os.environ, {"TEST_VERIFIER_API_KEY": "sk-test-key-123"}),
            patch("lite_bench.llm_verifier.time.sleep"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                judge.verify(bench_name="gpqa", prompt="Q", candidate_response="B", ground_truth="B")
            self.assertIn("unparseable", str(ctx.exception))

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_math_scores_are_binary(self, mock_comp: MagicMock) -> None:
        judge = LLMJudge(VerifierConfig(primary=self.primary_ep, max_retries=0))
        mock_comp.return_value = _mock_response(
            '{"score": 0.7, "is_correct": true, "reasoning": "partially right", "verdict": "MOSTLY"}'
        )
        with patch.dict(os.environ, {"TEST_VERIFIER_API_KEY": "sk-test-key-123"}):
            res = judge.verify(bench_name="math_500", prompt="Q", candidate_response="42", ground_truth="42")
            self.assertIn(res.score, (0.0, 1.0))  # fractional math scores are coerced

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_quoted_false_is_correct_is_not_truthy(self, mock_comp: MagicMock) -> None:
        """A quoted boolean (common LLM artifact, e.g. ``"is_correct": "false"``)
        must NOT be graded correct — ``bool("false")`` is True, the old bug."""
        judge = LLMJudge(VerifierConfig(primary=self.primary_ep, max_retries=0))
        mock_comp.return_value = _mock_response(
            '{"score": "0", "is_correct": "false", "reasoning": "wrong", "verdict": "INCORRECT"}'
        )
        with patch.dict(os.environ, {"TEST_VERIFIER_API_KEY": "sk-test-key-123"}):
            res = judge.verify(bench_name="gpqa", prompt="Q", candidate_response="B", ground_truth="A")
            self.assertFalse(res.is_correct)
            self.assertEqual(res.score, 0.0)
        mock_comp.return_value = _mock_response(
            '{"score": "1", "is_correct": "true", "reasoning": "right", "verdict": "CORRECT"}'
        )
        with patch.dict(os.environ, {"TEST_VERIFIER_API_KEY": "sk-test-key-123"}):
            res = judge.verify(bench_name="gpqa", prompt="Q", candidate_response="A", ground_truth="A")
            self.assertTrue(res.is_correct)
            self.assertEqual(res.score, 1.0)

    def test_as_bool_coercion(self) -> None:
        from lite_bench.llm_verifier import _as_bool

        self.assertTrue(_as_bool(True))
        self.assertTrue(_as_bool("true"))
        self.assertTrue(_as_bool("TRUE"))
        self.assertTrue(_as_bool(1))
        self.assertTrue(_as_bool("1"))
        self.assertTrue(_as_bool("yes"))
        self.assertFalse(_as_bool(False))
        self.assertFalse(_as_bool("false"))
        self.assertFalse(_as_bool("no"))
        self.assertFalse(_as_bool(0))
        self.assertFalse(_as_bool(""))
        self.assertIsNone(_as_bool("maybe"))
        self.assertIsNone(_as_bool(None))
        self.assertIsNone(_as_bool("uncertain"))

    def test_endpoint_temperature_is_clamped(self) -> None:
        ep = VerifierEndpointConfig(model="openai/gpt-4o", temperature=7.5)
        self.assertEqual(ep.temperature, 2.0)
        ep = VerifierEndpointConfig(model="openai/gpt-4o", temperature=-3.0)
        self.assertEqual(ep.temperature, 0.0)

    def test_pause_controller_sync(self) -> None:
        from lite_bench.llm_verifier import VerifierPauseController

        controller = VerifierPauseController()
        self.assertFalse(controller.is_paused)

        # Trigger pause
        controller.trigger_pause(
            primary_err="Auth Failed",
            fallback_err="Timeout",
            model="openai/gpt-4o",
        )
        self.assertTrue(controller.is_paused)
        info = controller.get_pause_info()
        self.assertIsNotNone(info)
        self.assertEqual(info.get("primary_error"), "Auth Failed")

        # Worker thread waits
        worker_res = []

        def worker_task() -> None:
            controller.wait_if_paused()
            worker_res.append("resumed")

        t = threading.Thread(target=worker_task)
        t.start()
        time.sleep(0.1)
        self.assertEqual(len(worker_res), 0)  # Worker is paused

        # Resume
        controller.resume()
        t.join(timeout=2.0)
        self.assertEqual(worker_res, ["resumed"])
        self.assertFalse(controller.is_paused)

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_speed_benchmark_probe(self, mock_comp: MagicMock) -> None:
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "Hello world! This is a speed test."
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 8
        mock_comp.return_value = mock_response

        with patch.dict(os.environ, {"TEST_VERIFIER_API_KEY": "sk-test-key-123"}):
            res = measure_model_speed(
                model_id="openai/gpt-4o-mini",
                api_key_env="TEST_VERIFIER_API_KEY",
                prompt="Say hello",
            )
            self.assertTrue(res.ok)
            self.assertGreaterEqual(res.tokens_per_second, 0.0)
            self.assertEqual(res.output_text, "Hello world! This is a speed test.")

    def test_verifier_config_disk_persistence(self) -> None:
        import tempfile  # noqa: I001
        from lite_bench.llm_verifier import load_saved_verifier_config  # noqa: I001

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "verifier_config.json")
            judge = LLMJudge(persistence_path=cfg_path)
            judge.update_config(
                primary_model="orcarouter/free",
                primary_api_base="https://api.orcarouter.ai/v1",
                primary_key_env="ORCA_API_KEY",
                fallback_model="openai/gpt-4o-mini",
                fallback_api_base="https://api.openai.com/v1",
                fallback_key_env="OPENAI_API_KEY",
            )
            self.assertTrue(os.path.exists(cfg_path))

            # Reload from disk: file values win, defaults match the dataclass
            loaded = load_saved_verifier_config(cfg_path)
            self.assertEqual(loaded.primary.model, "orcarouter/free")
            self.assertEqual(loaded.primary.api_base, "https://api.orcarouter.ai/v1")
            self.assertEqual(loaded.primary.api_key_env, "ORCA_API_KEY")
            self.assertIsNotNone(loaded.fallback)
            self.assertEqual(loaded.fallback.model, "openai/gpt-4o-mini")
            self.assertEqual(loaded.timeout, VerifierConfig.timeout)
            self.assertEqual(loaded.max_retries, VerifierConfig.max_retries)
            self.assertEqual(loaded.primary.max_tokens, VerifierEndpointConfig.max_tokens)

    def test_default_config_matches_loader_defaults(self) -> None:
        """No drift between the dataclass defaults and the file loader's
        fallbacks — they must be the same numbers."""
        from lite_bench.llm_verifier import load_saved_verifier_config

        with patch("lite_bench.llm_verifier.Path.exists", return_value=False):
            loaded = load_saved_verifier_config("nonexistent.json")
        self.assertEqual(loaded.timeout, VerifierConfig.timeout)
        self.assertEqual(loaded.max_retries, VerifierConfig.max_retries)
        self.assertEqual(loaded.primary.max_tokens, VerifierEndpointConfig.max_tokens)
        self.assertEqual(loaded.primary.temperature, VerifierEndpointConfig.temperature)

    def test_primary_key_env_cleared_for_keyless_endpoint(self) -> None:
        """Empty primary_key_env clears the key env (keyless endpoint, e.g.
        local rig); None is the sentinel for 'no change'."""
        import tempfile  # noqa: I001

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "verifier_config.json")
            judge = LLMJudge(persistence_path=cfg_path)
            judge.update_config(
                primary_model="x-preview-f",
                primary_api_base="http://192.168.50.57:8787/v1",
                primary_key_env="",
            )
            self.assertIsNone(judge.config.primary.api_key_env)
            self.assertIsNone(judge.config.primary.resolve_api_key())

            from lite_bench.llm_verifier import load_saved_verifier_config  # noqa: I001

            loaded = load_saved_verifier_config(cfg_path)
            self.assertIsNone(loaded.primary.api_key_env)

    def test_malformed_field_does_not_discard_whole_config(self) -> None:
        """A single bad numeric field (e.g. a non-numeric temperature) must not
        throw away the whole saved config and silently fall back to the default
        judge — the good fields must still load."""
        import tempfile  # noqa: I001

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "verifier_config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "primary": {
                            "model": "x-preview-f",
                            "api_base": "http://192.168.50.57:8787/v1",
                            "api_key_env": None,
                            "temperature": "not-a-number",
                            "max_tokens": 4096,
                        },
                        "timeout": 60,
                    },
                    f,
                )

            from lite_bench.llm_verifier import load_saved_verifier_config  # noqa: I001

            loaded = load_saved_verifier_config(cfg_path)
            self.assertEqual(loaded.primary.model, "x-preview-f")
            self.assertEqual(loaded.primary.api_base, "http://192.168.50.57:8787/v1")
            self.assertEqual(loaded.primary.max_tokens, 4096)
            # The malformed temperature falls back to the default clamp, not a throw.
            self.assertEqual(loaded.primary.temperature, VerifierEndpointConfig.temperature)

    # ------------------------------------------------------------------
    # Local / keyless endpoint support
    # ------------------------------------------------------------------

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_keyless_custom_endpoint_sends_placeholder_auth(self, mock_comp: MagicMock) -> None:
        """Local OpenAI-compatible routers reject header-less requests (litellm
        omits Authorization entirely when api_key is None). A keyless custom
        endpoint must get a placeholder key so the header is always sent."""
        from lite_bench.llm_verifier import PLACEHOLDER_LOCAL_API_KEY

        ep = VerifierEndpointConfig(
            model="x-preview-f",
            api_base="http://192.168.50.57:8787/v1",
            api_key_env=None,
        )
        judge = LLMJudge(VerifierConfig(primary=ep, max_retries=0))
        mock_comp.return_value = _mock_response()
        judge.verify(bench_name="gpqa", prompt="Q", candidate_response="B", ground_truth="B")
        kwargs = mock_comp.call_args.kwargs
        self.assertEqual(kwargs.get("api_key"), PLACEHOLDER_LOCAL_API_KEY)
        self.assertEqual(kwargs.get("api_base"), "http://192.168.50.57:8787/v1")

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_no_placeholder_for_default_cloud_routing(self, mock_comp: MagicMock) -> None:
        """Without a custom api_base, litellm's own env-key resolution must stay
        in charge — no placeholder is injected."""
        ep = VerifierEndpointConfig(model="gpt-4o", api_base=None, api_key_env=None)
        judge = LLMJudge(VerifierConfig(primary=ep, max_retries=0))
        mock_comp.return_value = _mock_response()
        judge.verify(bench_name="gpqa", prompt="Q", candidate_response="B", ground_truth="B")
        self.assertNotIn("api_key", mock_comp.call_args.kwargs)

    def _reasoning_mock(self, content: str | None, reasoning: str | None, finish: str | None = None) -> MagicMock:
        resp = MagicMock()
        choice = MagicMock()
        choice.message.content = content
        choice.message.reasoning_content = reasoning
        if finish is not None:
            choice.finish_reason = finish
        resp.choices = [choice]
        resp.usage.prompt_tokens = 10
        resp.usage.completion_tokens = 5
        resp.usage.total_tokens = 15
        return resp

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_empty_content_uses_verdict_json_from_reasoning(self, mock_comp: MagicMock) -> None:
        """Reasoning models can spend the whole budget thinking and return
        content=None; when the chain-of-thought carries a complete verdict JSON
        it must be used rather than discarding the judgment."""
        verdict = (
            '{"score": 1.0, "is_correct": true, "extracted_answer": "B", '
            '"reasoning": "B matches ground truth", "verdict": "CORRECT"}'
        )
        mock_comp.return_value = self._reasoning_mock(None, f"Let me check... {verdict}")
        ep = VerifierEndpointConfig(
            model="x-preview-f",
            api_base="http://192.168.50.57:8787/v1",
            api_key_env=None,
        )
        judge = LLMJudge(VerifierConfig(primary=ep, max_retries=0))
        res = judge.verify(bench_name="gpqa", prompt="Q", candidate_response="B", ground_truth="B")
        self.assertEqual(res.score, 1.0)
        self.assertTrue(res.is_correct)

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_empty_content_prose_reasoning_raises_with_length_hint(self, mock_comp: MagicMock) -> None:
        """content=None plus prose-only chain-of-thought is a failed attempt —
        never guessed — and a length finish reason points at max_tokens."""
        mock_comp.return_value = self._reasoning_mock(
            None, "The answer seems right because...", finish="length"
        )
        ep = VerifierEndpointConfig(
            model="x-preview-f",
            api_base="http://192.168.50.57:8787/v1",
            api_key_env=None,
        )
        judge = LLMJudge(VerifierConfig(primary=ep, max_retries=0))
        with patch.dict(os.environ, {}):
            with self.assertRaises(RuntimeError) as ctx:
                judge.verify(bench_name="gpqa", prompt="Q", candidate_response="B", ground_truth="B")
        self.assertIn("empty content", str(ctx.exception))
        self.assertIn("max_tokens", str(ctx.exception))

    def test_health_check_allows_keyless_custom_endpoint(self) -> None:
        """A configured env var that is unset must not hard-fail the health
        check when a custom api_base is set (local rigs are frequently
        keyless); the live probe decides instead."""
        from unittest.mock import patch as _patch

        ep = VerifierEndpointConfig(
            model="x-preview-f",
            api_base="http://192.168.50.57:8787/v1",
            api_key_env="DEFINITELY_UNSET_ENV_VAR_123",
        )
        judge = LLMJudge(VerifierConfig(primary=ep, max_retries=0))
        with _patch.object(LLMJudge, "_call_provider", return_value=('{"status": "ok"}', {}, 12.0)):
            res = judge.check_health("primary")
        self.assertTrue(res.ok)

    def test_health_check_still_requires_env_key_without_api_base(self) -> None:
        """No custom api_base + missing key env stays a hard failure (default
        cloud routing genuinely needs the key)."""
        ep = VerifierEndpointConfig(
            model="gpt-4o",
            api_base=None,
            api_key_env="DEFINITELY_UNSET_ENV_VAR_123",
        )
        judge = LLMJudge(VerifierConfig(primary=ep, max_retries=0))
        res = judge.check_health("primary")
        self.assertFalse(res.ok)
        self.assertIn("not set or empty", res.status_message)


if __name__ == "__main__":
    unittest.main()
