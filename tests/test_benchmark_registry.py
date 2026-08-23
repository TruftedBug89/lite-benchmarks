"""Regression tests: the engine's default evaluation path is deterministic.

The engine dispatches every evaluation through ``evaluate_detailed``; the base
implementation must wrap the deterministic ``evaluate()`` verifier. The LLM
judge may only ever be reached through an explicit ``uses_judge = True`` opt-in
(previously ALL benchmarks without an evaluate_detailed override — scibench,
aime, math_500, supergpqa, scicode, tau_bench — were silently judge-scored
while their deterministic graders sat unused).
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from lite_bench.benchmarks import (
    BENCHMARK_CLASSES,
    AIMEBenchmark,
    BenchmarkBase,
    MATH500Benchmark,
    SciBenchBenchmark,
    SciCodeBenchmark,
    SuperGPQABenchmark,
    TauBenchBenchmark,
    _extract_letter,
)
from lite_bench.config import BenchmarkConfig, Settings

# One representative, fully-formed question per benchmark that previously took
# the judge path (these must now score deterministically end-to-end).
DETERMINISTIC_CASES = {
    "scibench": (
        SciBenchBenchmark,
        {"problem_text": "Compute the force.", "answer_number": 9.81, "unit": "N"},
        "\\boxed{9.81}",
    ),
    "aime": (
        AIMEBenchmark,
        {"problem": "Find integer n.", "answer": "314"},
        "The final answer is \\boxed{314}.",
    ),
    "math_500": (
        MATH500Benchmark,
        {"problem": "Simplify.", "answer": "42"},
        "Therefore \\boxed{42}.",
    ),
    "supergpqa": (
        SuperGPQABenchmark,
        {
            "question": "What is the capital of France?",
            "difficulty": "hard",
            "options": ["Paris", "London", "Berlin", "Madrid"],
            "answer_letter": "A",
        },
        "The answer is A.",
    ),
    "scicode": (
        SciCodeBenchmark,
        {
            "problem_description_main": "Compute square of x.",
            "required_dependencies": "import math",
            "general_tests": "assert square(3) == 9",
        },
        "def square(x):\n    return x * x",
    ),
    "tau_bench": (
        TauBenchBenchmark,
        {
            "conversations": [{"role": "user", "content": "I want to return item #123."}],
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
        },
        'Action: {"name": "return_item", "arguments": {"item_id": "123"}}',
    ),
}


class BenchmarkRegistryDeterminismTests(unittest.TestCase):
    def setUp(self) -> None:
        # SciCode runs real code; the sandbox fails closed unless opted in.
        self.settings = Settings(code_exec_timeout=5, allow_unsafe_code_execution=True)
        self.config = BenchmarkConfig(
            name="test", enabled=True, dataset="test/dataset", num_samples=10
        )

    def test_no_shipped_benchmark_opts_into_the_judge(self) -> None:
        for name, cls in BENCHMARK_CLASSES.items():
            self.assertFalse(
                getattr(cls, "uses_judge", False),
                f"{name} opts into LLM-judge scoring; judge use must be a "
                f"deliberate, reviewed decision",
            )

    # A question carrying every field any evaluator reads, so the registry-wide
    # sweep never KeyErrors before reaching the scoring logic.
    GENERIC_QUESTION = {
        "question": "What is 2+2?",
        "prompt": "def f(x):\n    '''doc'''\n",
        "problem": "What is 2+2?",
        "text": "What is 2+2?",
        "answer": "1",
        "answerKey": "A",
        "solution": "1",
        "target": "1",
        "options": ["1", "2", "3", "4"],
        "choices": {"text": ["1", "2", "3", "4"], "label": ["A", "B", "C", "D"]},
        "test": "assert True",
        "test_list": ["assert True"],
        "test_imports": [],
        "code": "def f(x):\n    return x",
        "canonical_solution": "def f(x):\n    return x",
        "entry_point": "f",
        "instruct_prompt": "Return the input.",
        "code_prompt": "def f(x):",
        "instruction_id_list": ["punctuation:no_comma"],
        "kwargs": [{}],
        "conversations": [{"role": "user", "content": "hi"}],
    }

    def test_every_benchmark_scores_without_calling_the_judge(self) -> None:
        """For EVERY benchmark class in the registry, evaluate_detailed must
        not touch GLOBAL_JUDGE unless the class opts in."""
        def _judge_forbidden(*args, **kwargs):
            raise AssertionError("GLOBAL_JUDGE.verify was called for a benchmark that did not opt in")

        for name, cls in BENCHMARK_CLASSES.items():
            with self.subTest(benchmark=name):
                bench = cls(self.config, self.settings)
                with patch("lite_bench.llm_verifier.GLOBAL_JUDGE.verify", side_effect=_judge_forbidden):
                    result = bench.evaluate_detailed(dict(self.GENERIC_QUESTION), "The answer is A.")
                self.assertIsInstance(result, dict)
                self.assertIsInstance(result.get("score"), float)
                self.assertNotIn("judge_used", result)

    def test_previously_judge_scored_benchmarks_are_deterministic_end_to_end(self) -> None:
        """scibench / aime / math_500 / supergpqa / scicode / tau_bench:
        evaluate_detailed must agree exactly with the deterministic evaluate()
        and never invoke the judge."""
        for name, (cls, question, response) in DETERMINISTIC_CASES.items():
            with self.subTest(benchmark=name):
                bench = cls(self.config, self.settings)

                def _judge_forbidden(*args, _bench_name=name, **kwargs):
                    raise AssertionError(f"{_bench_name} unexpectedly used the LLM judge")

                with patch("lite_bench.llm_verifier.GLOBAL_JUDGE.verify", side_effect=_judge_forbidden):
                    detailed = bench.evaluate_detailed(question, response)
                direct = bench.evaluate(question, response)
                self.assertEqual(detailed["score"], direct)
                # The known-good responses above are actually correct.
                self.assertEqual(direct, 1.0, f"{name} should answer its sample correctly")

    def test_judge_opt_in_subclass_still_reaches_the_judge(self) -> None:
        """uses_judge = True remains a working, explicit escape hatch."""

        class JudgedBench(BenchmarkBase):
            name = "judged_test"
            display_name = "Judged Test"
            uses_judge = True

            def format_prompt(self, question: dict) -> str:
                return "prompt"

            def evaluate(self, question: dict, response: str) -> float:
                return 0.0

        from lite_bench.llm_verifier import GLOBAL_JUDGE, JudgeResult

        fake = JudgeResult(
            score=1.0, is_correct=True, extracted_answer="x", reasoning="r",
            judge_response="v", provider_used="Primary (mock)", time_ms=1.0,
            input_tokens=10, output_tokens=5, total_tokens=15,
        )
        bench = JudgedBench(self.config, self.settings)
        with patch.object(GLOBAL_JUDGE, "verify", return_value=fake) as mock_verify:
            result = bench.evaluate_detailed({"question": "q"}, "resp")
        self.assertEqual(result["score"], 1.0)
        self.assertTrue(result["judge_used"])
        self.assertEqual(result["judge_total_tokens"], 15)
        mock_verify.assert_called_once()


class ExtractLetterHardeningTests(unittest.TestCase):
    """Fix 3: anchored letters, no pronoun-I weak matches, negation rejection."""

    def test_negated_answer_is_rejected(self) -> None:
        self.assertIsNone(_extract_letter("The answer is not C", {"A", "B", "C", "D"}))

    def test_indeed_is_not_an_option_letter(self) -> None:
        letters = set("ABCDEFGHIJ")
        self.assertEqual(_extract_letter("The answer is indeed B", letters), "B")

    def test_negation_does_not_leak_across_clauses(self) -> None:
        self.assertEqual(
            _extract_letter("It is not A, it is B", {"A", "B", "C", "D"}), "B"
        )

    def test_weak_pattern_never_returns_pronoun_i(self) -> None:
        # "option I" is the pronoun pattern the weak regex must skip.
        self.assertIsNone(_extract_letter("The option I chose was none of these.", set("ABCDEFGHIJ")))

    def test_positive_cases_still_extract(self) -> None:
        self.assertEqual(_extract_letter("The answer is B.", {"A", "B", "C", "D"}), "B")
        self.assertEqual(_extract_letter("The correct choice is (C).", {"A", "B", "C", "D"}), "C")
        self.assertEqual(_extract_letter("I believe A is possible, but \\boxed{B} is right.", {"A", "B", "C", "D"}), "B")
        self.assertEqual(_extract_letter("I think option J is correct.", set("ABCDEFGHIJ")), "J")


if __name__ == "__main__":
    unittest.main()
