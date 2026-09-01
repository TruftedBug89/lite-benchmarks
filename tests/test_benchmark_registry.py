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
    REGISTRY,
    AIMEBenchmark,
    BenchmarkBase,
    BenchmarkRegistry,
    BenchmarkSpec,
    MATH500Benchmark,
    SciBenchBenchmark,
    SciCodeBenchmark,
    SuperGPQABenchmark,
    TauBenchBenchmark,
    _extract_letter,
    create_benchmark,
    get_benchmark_class,
    get_benchmark_spec,
    list_benchmarks,
    register_benchmark,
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

    def test_evaluate_agrees_with_evaluate_detailed_for_every_benchmark(self) -> None:
        """Several benchmarks used to carry near-duplicate ``evaluate`` and
        ``evaluate_detailed`` bodies; the copies were removed in favour of the
        base-class ``evaluate``. This pins both entry points to one score so a
        future edit cannot let them drift apart again."""
        for name, cls in BENCHMARK_CLASSES.items():
            with self.subTest(benchmark=name):
                bench = cls(self.config, self.settings)
                question = dict(self.GENERIC_QUESTION)
                self.assertEqual(
                    bench.evaluate(question, "The answer is A."),
                    bench.evaluate_detailed(question, "The answer is A.")["score"],
                )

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


class BenchmarkPackageSurfaceTests(unittest.TestCase):
    """``lite_bench.benchmarks`` was split from one 1888-line module into a
    package. The split is navigational only: every name the module exported must
    still resolve from the package root, with the same semantics."""

    # Every name the old single-file module exposed at module level, minus the
    # stdlib imports (which are importable regardless).
    EXPECTED_SURFACE = [
        "BENCHMARK_CLASSES", "REGISTRY", "BenchmarkRegistry", "BenchmarkSpec", "create_benchmark",
        "get_benchmark_class", "get_benchmark_spec", "list_benchmarks", "register_benchmark",
        "BenchmarkBase", "HumanEvalBenchmark", "HumanEvalPlusBenchmark", "MBPPBenchmark",
        "MBPPPlusBenchmark", "BigCodeBenchBenchmark", "BigCodeBenchHardBenchmark", "GPQABenchmark",
        "ARCBenchmark", "GSM8KBenchmark", "MMLUProBenchmark", "IFEvalBenchmark", "SciBenchBenchmark",
        "AIMEBenchmark", "MATH500Benchmark", "SuperGPQABenchmark", "SciCodeBenchmark", "TauBenchBenchmark",
        "_clean_latex", "_strip_code_blocks", "_extract_sci_number", "_extract_number", "_extract_boxed",
        "_candidate_letter_matches", "_candidate_letters", "_extract_letter", "_negation_before",
        "_PRONOUN_I", "_NEGATION_HINTS", "_canonical_solution_gradeable", "_bigcodebench_gradeable",
        "_execute_code", "_execute_code_with_details", "_normalize_latex", "_latex_to_sympy",
        "_symbolic_equivalent", "_parse_numeric_literal", "_numeric_answer_matches", "_PLAIN_NUMBER_RE",
        "_reject_unsafe_sympy_tokens", "_sympy_parse_namespace", "_sympy_transformations",
        "_SYMPY_ALLOWED_NAMES", "_SYMPY_BLOCKED_NAMES", "_SYMPY_NAMESPACE", "_SYMPY_TRANSFORMATIONS",
        "_extract_tool_json", "_norm_arg_value", "_coerce_tool_arguments", "_tau_tool_call_verdict",
        "TAU_UNGRADEABLE", "TAU_NO_TOOL_CALL", "TAU_WRONG_TOOL", "TAU_INVALID_ARGUMENTS",
        "TAU_ARGUMENT_MISMATCH", "TAU_TOOL_CALL_MATCH", "TAU_TEXT_MATCH", "TAU_TEXT_MISMATCH",
        "load_questions", "BenchmarkConfig", "Settings", "verify_all", "execute_sandboxed",
        "scan_code", "console",
    ]

    def test_every_legacy_name_still_resolves_from_the_package(self) -> None:
        import lite_bench.benchmarks as benchmarks

        missing = [n for n in self.EXPECTED_SURFACE if not hasattr(benchmarks, n)]
        self.assertEqual(missing, [], f"names lost in the package split: {missing}")

    def test_benchmarks_is_a_package_not_a_module(self) -> None:
        """The package must fully replace benchmarks.py — a leftover
        benchmarks.py beside the package would shadow it on some import paths."""
        import lite_bench.benchmarks as benchmarks

        self.assertEqual(benchmarks.__name__, "lite_bench.benchmarks")
        self.assertTrue(
            (benchmarks.__file__ or "").replace("\\", "/").endswith(
                "lite_bench/benchmarks/__init__.py"
            ),
            f"lite_bench.benchmarks resolved to {benchmarks.__file__}",
        )

    def test_monkeypatching_the_package_loader_still_reaches_load(self) -> None:
        """``BenchmarkBase.load`` lives in a submodule but must stay patchable
        through ``lite_bench.benchmarks.load_questions`` — that is how tests
        inject a fake dataset."""
        import lite_bench.benchmarks as benchmarks

        captured = {}

        class Probe(benchmarks.BenchmarkBase):
            name = "probe"

            def format_prompt(self, question: dict) -> str:
                return ""

            def evaluate(self, question: dict, response: str) -> float:
                return 0.0

        def fake_load(cfg, settings, row_filter=None, filter_stats=None, bench_key=None):
            captured["called"] = True
            return [{"answer": "A"}]

        original = benchmarks.load_questions
        benchmarks.load_questions = fake_load
        try:
            bench = Probe(self._config(), self._settings())
            bench.load()
        finally:
            benchmarks.load_questions = original
        self.assertTrue(captured.get("called"), "submodule did not see the patched loader")

    @staticmethod
    def _config():
        return BenchmarkConfig(name="test", enabled=True, dataset="test/dataset", num_samples=10)

    @staticmethod
    def _settings():
        return Settings(code_exec_timeout=5)


class MockRegistryBench(BenchmarkBase):
    name = "mock_reg_bench"
    display_name = "Mock Registry Benchmark"

    def format_prompt(self, question: dict) -> str:
        return "mock prompt"

    def evaluate(self, question: dict, response: str) -> float:
        return 1.0


class BenchmarkRegistryFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(code_exec_timeout=5, allow_unsafe_code_execution=True)
        self.config = BenchmarkConfig(name="test", enabled=True, dataset="test/dataset", num_samples=10)

    def tearDown(self) -> None:
        for name in ["mock_reg_bench", "mock_dec_bench", "mock_alias", "manual_bench", "plugin_bench"]:
            REGISTRY.unregister(name)

    def test_decorator_and_spec_registration(self) -> None:
        @register_benchmark("mock_dec_bench", aliases=["mock_alias"], category="custom_cat", description="desc")
        class DecBench(BenchmarkBase):
            def format_prompt(self, q: dict) -> str:
                return ""

            def evaluate(self, q: dict, r: str) -> float:
                return 1.0

        self.assertIn("mock_dec_bench", list_benchmarks())
        self.assertIn("mock_dec_bench", BENCHMARK_CLASSES)
        self.assertEqual(get_benchmark_class("mock_dec_bench"), DecBench)
        self.assertEqual(REGISTRY.get("mock_alias"), DecBench)
        self.assertEqual(BENCHMARK_CLASSES["mock_alias"], DecBench)
        spec = get_benchmark_spec("mock_dec_bench")
        self.assertIsInstance(spec, BenchmarkSpec)
        self.assertEqual(spec.category, "custom_cat")
        self.assertEqual(spec.aliases, ("mock_alias",))
        self.assertIn(spec, REGISTRY.list_specs("custom_cat"))

    def test_manual_register_unregister_and_create(self) -> None:
        REGISTRY.register("manual_bench", MockRegistryBench)
        self.assertIn("manual_bench", BENCHMARK_CLASSES)
        instance = create_benchmark("manual_bench", self.config, self.settings)
        self.assertIsInstance(instance, MockRegistryBench)

        self.assertTrue(REGISTRY.unregister("manual_bench"))
        self.assertNotIn("manual_bench", BENCHMARK_CLASSES)
        with self.assertRaises(ValueError):
            create_benchmark("manual_bench", self.config, self.settings)

    def test_proxy_mapping_view_methods(self) -> None:
        self.assertEqual(len(BENCHMARK_CLASSES), len(REGISTRY.list_benchmarks()))
        self.assertIn("gpqa", BENCHMARK_CLASSES)
        self.assertNotIn("nonexistent_bench_xyz", BENCHMARK_CLASSES)
        self.assertEqual(BENCHMARK_CLASSES.get("gpqa"), REGISTRY.get("gpqa"))
        self.assertIsNone(BENCHMARK_CLASSES.get("nonexistent_bench_xyz"))
        self.assertEqual(list(BENCHMARK_CLASSES.keys()), REGISTRY.list_benchmarks())
        self.assertIsInstance(BENCHMARK_CLASSES.copy(), dict)
        with self.assertRaises(KeyError):
            _ = BENCHMARK_CLASSES["nonexistent_bench_xyz"]

    def test_class_path_loading_and_validation(self) -> None:
        cls = BenchmarkRegistry.load_class("lite_bench.benchmarks.choice_bench:GPQABenchmark")
        from lite_bench.benchmarks.choice_bench import GPQABenchmark

        self.assertIs(cls, GPQABenchmark)
        cls_dot = BenchmarkRegistry.resolve_class_path("lite_bench.benchmarks.choice_bench.GPQABenchmark")
        self.assertIs(cls_dot, GPQABenchmark)

        for bad in ["no_colon", ":OnlyClass", "ModOnly:", "", 123]:
            with self.assertRaises(ValueError):
                BenchmarkRegistry.load_class(bad)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            BenchmarkRegistry.load_class("lite_bench.benchmarks:NonexistentClassXYZ")

        with self.assertRaises(TypeError):
            BenchmarkRegistry.load_class("pathlib:Path")

    def test_register_invalid_types_rejected(self) -> None:
        class NotBench:
            pass

        with self.assertRaises(TypeError):
            REGISTRY.register("bad", NotBench)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            REGISTRY.register("bad name with spaces!", MockRegistryBench)

    def test_concurrent_registrations(self) -> None:
        import threading

        errors = []

        def worker(idx: int) -> None:
            name = f"thread_bench_{idx}"
            try:
                REGISTRY.register(name, MockRegistryBench, override=True)
                if REGISTRY.get(name) is not MockRegistryBench:
                    errors.append(f"Lookup mismatch in thread {idx}")
                REGISTRY.unregister(name)
            except Exception as e:
                errors.append(f"Exception in thread {idx}: {e}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(15)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_entry_points_discovery(self) -> None:
        from unittest.mock import MagicMock

        mock_ep = MagicMock()
        mock_ep.name = "plugin_bench"
        mock_ep.load.return_value = MockRegistryBench
        mock_ep.value = "mock:MockRegistryBench"

        with patch("importlib.metadata.entry_points", return_value=[mock_ep]):
            count = REGISTRY.discover_entry_points("fake_group", override=True)
            self.assertEqual(count, 1)
            self.assertEqual(REGISTRY.get("plugin_bench"), MockRegistryBench)
            REGISTRY.unregister("plugin_bench")


if __name__ == "__main__":
    unittest.main()
