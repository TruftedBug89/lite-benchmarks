"""Tests for SuperGPQA, SciCode, and TauBench benchmarks."""

from __future__ import annotations

import unittest

from lite_bench.benchmarks import (
    SciCodeBenchmark,
    SuperGPQABenchmark,
    TauBenchBenchmark,
)
from lite_bench.config import BenchmarkConfig, Settings


class NewBenchmarksTests(unittest.TestCase):
    def setUp(self) -> None:
        # SciCode runs real code; the sandbox fails closed unless opted in.
        self.settings = Settings(code_exec_timeout=5, allow_unsafe_code_execution=True)
        self.dummy_config = BenchmarkConfig(
            name="test",
            enabled=True,
            dataset="test/dataset",
            num_samples=10,
        )

    def test_supergpqa_benchmark(self) -> None:
        bench = SuperGPQABenchmark(self.dummy_config, self.settings)
        q = {
            "question": "What is the capital of France?",
            "difficulty": "hard",
            "options": ["Paris", "London", "Berlin", "Madrid"],
            "answer_letter": "A",
        }
        prompt = bench.format_prompt(q)
        self.assertIn("What is the capital of France?", prompt)
        self.assertIn("A. Paris", prompt)

        # Test evaluation
        self.assertEqual(bench.evaluate(q, "The answer is A."), 1.0)
        self.assertEqual(bench.evaluate(q, "The answer is B."), 0.0)

    def test_scicode_benchmark(self) -> None:
        bench = SciCodeBenchmark(self.dummy_config, self.settings)
        q = {
            "problem_description_main": "Compute square of x.",
            "required_dependencies": "import math",
            "general_tests": "assert square(3) == 9",
        }
        prompt = bench.format_prompt(q)
        self.assertIn("Compute square of x.", prompt)

        # Correct response
        code_resp = "def square(x):\n    return x * x"
        self.assertEqual(bench.evaluate(q, code_resp), 1.0)

        # Incorrect response
        wrong_resp = "def square(x):\n    return x + 1"
        self.assertEqual(bench.evaluate(q, wrong_resp), 0.0)

    def test_tau_bench_benchmark(self) -> None:
        bench = TauBenchBenchmark(self.dummy_config, self.settings)
        q = {
            "conversations": [
                {"role": "user", "content": "I want to return item #123."},
            ],
            "answer": [
                {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "return_item",
                                "arguments": '{"item_id": "123"}',
                            }
                        }
                    ]
                }
            ],
        }
        prompt = bench.format_prompt(q)
        self.assertIn("I want to return item #123.", prompt)

        # Correct tool call in response
        response = 'Action: {"name": "return_item", "arguments": {"item_id": "123"}}'
        self.assertEqual(bench.evaluate(q, response), 1.0)

        # Incorrect response
        wrong_response = 'I cannot help with returns.'
        self.assertEqual(bench.evaluate(q, wrong_response), 0.0)

    # ── Audit 3.1: malformed tool arguments must never score 1.0 ──────────

    def _zero_arg_tau_bench(self) -> tuple[TauBenchBenchmark, dict]:
        bench = TauBenchBenchmark(self.dummy_config, self.settings)
        q = {
            "conversations": [{"role": "user", "content": "What time is it?"}],
            "answer": [
                {"tool_calls": [{"function": {"name": "get_time", "arguments": {}}}]}
            ],
        }
        return bench, q

    def test_tau_bench_invalid_arguments_score_zero(self) -> None:
        """A zero-argument gold tool used to score 1.0 for *any* response whose
        ``arguments`` field was malformed: the old code collapsed undecodable
        values to ``{}`` and then compared ``{} == {}`` (audit 3.1)."""
        bench, q = self._zero_arg_tau_bench()

        # Unparseable string, explicit null, wrong type — all malformed calls.
        self.assertEqual(
            bench.evaluate(q, '{"name": "get_time", "arguments": "not json"}'), 0.0
        )
        self.assertEqual(bench.evaluate(q, '{"name": "get_time", "arguments": null}'), 0.0)
        self.assertEqual(bench.evaluate(q, '{"name": "get_time", "arguments": 5}'), 0.0)
        self.assertEqual(bench.evaluate(q, '{"name": "get_time", "arguments": [1, 2]}'), 0.0)
        # The tool name matched but the arguments are junk -> still a failure.
        self.assertEqual(
            bench.evaluate(q, '{"name": "get_time", "arguments": {"oops": true}}'), 0.0
        )

        # Genuinely well-formed zero-argument calls still pass.
        self.assertEqual(bench.evaluate(q, '{"name": "get_time", "arguments": {}}'), 1.0)
        self.assertEqual(bench.evaluate(q, '{"name": "get_time"}'), 1.0)

    def test_tau_bench_every_non_object_argument_shape_is_malformed(self) -> None:
        """`arguments` is a JSON object *or a string holding one*. A boolean,
        and a string that decodes to anything but an object, are all malformed
        calls and must not be collapsed into "no arguments"."""
        bench, q = self._zero_arg_tau_bench()
        malformed = [
            "true",
            '"null"',
            '"[1]"',
            '"5"',
            '{"a": 1}',
        ]
        for raw in malformed:
            with self.subTest(arguments=raw):
                response = f'{{"name": "get_time", "arguments": {raw}}}'
                self.assertEqual(bench.evaluate(q, response), 0.0)

    def test_tau_bench_nameless_gold_tool_is_ungradeable(self) -> None:
        """Degenerate form of audit 3.1: a gold tool call whose ``function``
        carries no ``name`` resolved the name to ``""`` on both sides, so ANY
        JSON object in the response scored 1.0. A gold call with no tool name
        cannot be satisfied by a specific call, so the row is ungradeable."""
        nameless_gold = {"answer": [{"tool_calls": [{"function": {"arguments": {}}}]}]}
        bench = TauBenchBenchmark(self.dummy_config, self.settings)
        for response in ("{}", '{"arguments": {}}', '{"arguments": "garbage"}'):
            with self.subTest(response=response):
                self.assertEqual(bench.evaluate(nameless_gold, response), 0.0)
                self.assertEqual(
                    bench.evaluate_verdict(nameless_gold, response), (0.0, "ungradeable")
                )
        # A well-formed gold row is unaffected: naming the tool still works.
        bench_ok, q_ok = self._zero_arg_tau_bench()
        self.assertEqual(bench_ok.evaluate(q_ok, '{"name": "get_time"}'), 1.0)

    def test_tau_bench_distinguishes_missing_call_from_bad_call(self) -> None:
        """Both score 0.0, but "no tool call" and "tool called wrongly" are
        different failures and must stay distinguishable."""
        bench, q = self._zero_arg_tau_bench()

        self.assertEqual(bench.evaluate_verdict(q, "I cannot help with that.")[1], "no_tool_call")
        self.assertEqual(
            bench.evaluate_verdict(q, '{"name": "get_time", "arguments": "oops"}')[1],
            "invalid_arguments",
        )
        self.assertEqual(
            bench.evaluate_verdict(q, '{"name": "get_time", "arguments": null}')[1],
            "invalid_arguments",
        )
        # A different tool is neither of the two — it is the wrong tool.
        self.assertEqual(
            bench.evaluate_verdict(q, '{"name": "send_email", "arguments": {}}')[1],
            "wrong_tool_name",
        )
        self.assertEqual(
            bench.evaluate_verdict(q, '{"name": "get_time", "arguments": {}}')[1],
            "tool_call_match",
        )


if __name__ == "__main__":
    unittest.main()
