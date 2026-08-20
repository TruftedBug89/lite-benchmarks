"""Comprehensive tests for LLM Judge, Verifier Failover, Admin Pause/Resume, and Pre-flight Speed Benchmark."""

from __future__ import annotations

import os
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from lite_bench.llm_verifier import (
    GLOBAL_JUDGE,
    HealthCheckResult,
    JudgeResult,
    LLMJudge,
    SpeedTestResult,
    VerifierConfig,
    VerifierEndpointConfig,
    VerifierPauseController,
    VerifierUnavailableError,
    _get_benchmark_domain,
    _parse_judge_json,
    measure_model_speed,
)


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
        self.config = VerifierConfig(primary=self.primary_ep, fallback=self.fallback_ep)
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

        # Fallback text with verdict
        text_resp = "The solution is completely wrong.\nVerdict: INCORRECT\nExtracted Answer: 0"
        res3 = _parse_judge_json(text_resp)
        self.assertEqual(res3["score"], 0.0)
        self.assertFalse(res3["is_correct"])

    @patch("lite_bench.llm_verifier.litellm.completion")
    def test_judge_primary_success(self, mock_comp: MagicMock) -> None:
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = '{"score": 1.0, "is_correct": true, "extracted_answer": "B", "reasoning": "Correct choice B", "verdict": "CORRECT"}'
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 150
        mock_response.usage.completion_tokens = 30
        mock_response.usage.total_tokens = 180
        mock_comp.return_value = mock_response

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
        # First call fails (primary), second call succeeds (fallback)
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = '{"score": 1.0, "is_correct": true, "extracted_answer": "100", "reasoning": "Matches gold", "verdict": "CORRECT"}'
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 120
        mock_response.usage.completion_tokens = 25
        mock_response.usage.total_tokens = 145

        mock_comp.side_effect = [
            RuntimeError("Primary connection timeout"),
            mock_response,
        ]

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
    def test_judge_both_failed_raises_verifier_unavailable_error(self, mock_comp: MagicMock) -> None:
        mock_comp.side_effect = [
            RuntimeError("Primary 500 server error"),
            RuntimeError("Fallback 502 bad gateway"),
        ]

        with patch.dict(os.environ, {"TEST_VERIFIER_API_KEY": "sk-test-key-123"}):
            with self.assertRaises(VerifierUnavailableError) as ctx:
                self.judge.verify(
                    bench_name="humaneval",
                    prompt="def add(a, b):",
                    candidate_response="def add(a, b): return a + b",
                    ground_truth="def check(): assert add(1, 2) == 3",
                )
            self.assertIn("Primary 500", str(ctx.exception))
            self.assertIn("Fallback 502", str(ctx.exception))

    def test_pause_controller_sync(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
