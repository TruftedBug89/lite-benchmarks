"""Comprehensive test suite for Judge System Integrity and Backward Compatibility."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from lite_bench.benchmarks import (
    AIMEBenchmark,
    MATH500Benchmark,
    SciBenchBenchmark,
    _extract_boxed,
    _extract_letter,
    _extract_number,
    _normalize_latex,
)
from lite_bench.config import BenchmarkConfig, Settings, load_config
from lite_bench.ifeval_verifiers import (
    verify_forbidden_words,
    verify_json_format,
    verify_keywords_existence,
    verify_number_paragraphs,
    verify_number_words,
)
from lite_bench.results_store import SCHEMA_VERSION, compute_question_hash, load_latest_results

# Resolved from this file, never from the CWD: `py -m pytest` must behave the
# same no matter which directory it is invoked from.
REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config.yaml"

# Set this to point the historical-results scan at another tree. It exists so a
# clean checkout (no benchmark has been run yet) can be simulated without
# touching the real results/ directory — see the skipTest below.
RESULTS_DIR_ENV = "LITE_BENCH_RESULTS_DIR"


def _results_dir() -> Path:
    override = os.environ.get(RESULTS_DIR_ENV)
    return Path(override) if override else REPO_ROOT / "results"


def _result_files(root: Path) -> list[Path]:
    """Every JSON file under *root*, or [] when the directory does not exist."""
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*.json") if p.is_file())


class JudgeIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(code_exec_timeout=5)

    def _load_config(self):
        if not CONFIG_PATH.is_file():
            self.skipTest(f"config.yaml not found at {CONFIG_PATH}")
        return load_config(CONFIG_PATH)

    def _assert_model_entry(self, filepath, mname, mdata) -> None:
        self.assertIn("summary", mdata, f"Model {mname} in {filepath} missing summary rollup")
        summary = mdata["summary"]
        self.assertIn("completed_benchmarks", summary)
        self.assertIn("overall_score", summary)

    # ---------------------------------------------------------------------------
    # 1. Historical Results & Schema Viability Tests
    # ---------------------------------------------------------------------------

    def test_result_fixture_loads_with_valid_summaries(self) -> None:
        """A results document must round-trip through the loader correctly.

        The fixture is generated into a temp dir rather than read from
        ``results/`` so the assertion has real value on a fresh checkout or in
        clean CI, where no benchmark has been run yet (audit item 7.2). It
        pins the schema behaviours that matter: models and their scores
        survive, keys for benchmarks that no longer exist are dropped, and a
        benchmark that produced no score is excluded from the rollup instead
        of being counted as a hard zero.
        """
        config = self._load_config()
        bench = next(iter(config.benchmarks))
        payload = {
            "schema_version": SCHEMA_VERSION,
            "timestamp": "2026-01-01T00:00:00+00:00",
            "environment": {},
            "settings": {},
            "models": {
                "Fixture Model": {
                    "model_id": "fixture/model",
                    bench: {
                        "score": 50.0,
                        "input_tokens": 10,
                        "output_tokens": 20,
                        "total_tokens": 30,
                        "total_cost_usd": 0.0,
                    },
                    "benchmark_removed_from_config": {"score": 1.0},
                },
                "Fixture Model (all failed)": {
                    "model_id": "fixture/model-failed",
                    bench: {"score": None},
                },
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results" / "latest.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(payload), encoding="utf-8")
            results = load_latest_results(config, path)

        self.assertIsInstance(results, dict)
        self.assertIn("Fixture Model", results, "a healthy model entry was dropped on load")
        entry = results["Fixture Model"]
        self._assert_model_entry("<fixture>", "Fixture Model", entry)
        self.assertEqual(entry["summary"]["completed_benchmarks"], 1)
        self.assertIsNotNone(entry["summary"]["overall_score"])
        self.assertNotIn(
            "benchmark_removed_from_config",
            entry,
            "a stale benchmark key survived and would skew the leaderboard",
        )

        failed = results["Fixture Model (all failed)"]
        self._assert_model_entry("<fixture>", "Fixture Model (all failed)", failed)
        self.assertEqual(failed["summary"]["completed_benchmarks"], 0)
        self.assertIsNone(
            failed["summary"]["overall_score"],
            "a fully-failed model must be excluded from the average, not scored 0",
        )

    def test_repository_results_load_when_present(self) -> None:
        """Every results document shipped in the repo must still load and roll up.

        Skipped, with a reason, when ``results/`` holds no JSON at all: a fresh
        checkout or a clean CI workspace has nothing to validate, and the
        equivalent coverage is provided by the fixture test above rather than
        by failing the suite. Set ``LITE_BENCH_RESULTS_DIR`` to run this scan
        against a different tree.
        """
        config = self._load_config()
        results_dir = _results_dir()
        json_files = _result_files(results_dir)
        if not json_files:
            self.skipTest(
                f"No result files found under {results_dir} "
                f"(override with {RESULTS_DIR_ENV}); nothing to validate"
            )

        validated = 0
        for filepath in json_files:
            results = load_latest_results(config, filepath)
            # Not every JSON under results/ is a results document: history.json
            # is a list and run_manifest/bench_192/verifier_config carry no
            # "models" mapping. The loader returns {} for those by design.
            if not results:
                continue
            validated += 1
            self.assertIsInstance(results, dict, f"Failed to parse {filepath} as dict")
            for mname, mdata in results.items():
                self._assert_model_entry(filepath, mname, mdata)

        if not validated:
            self.skipTest(
                f"{len(json_files)} JSON file(s) under {results_dir} but none is a results "
                "document (no models mapping); nothing to validate"
            )

    def test_question_hash_determinism(self) -> None:
        """compute_question_hash is deterministic and content-complete: the
        same questions hash identically, different content (even under
        different column names) hashes differently — the old field-probing
        hash collapsed tau_bench/bigcodebench rows to their indices."""
        questions_a = [{"question": "What is 2+2?"}, {"question": "What is 3+3?"}]
        questions_b = [{"prompt": "What is 2+2?"}, {"prompt": "What is 3+3?"}]

        hash_a = compute_question_hash(questions_a)
        self.assertEqual(len(hash_a), 12)
        # Repeated call must produce identical hash
        self.assertEqual(compute_question_hash(questions_a), hash_a)
        # Different column name = different content = different hash
        self.assertNotEqual(hash_a, compute_question_hash(questions_b))

    # ---------------------------------------------------------------------------
    # 2. Answer Extraction Integrity Tests
    # ---------------------------------------------------------------------------

    def test_extract_boxed_nested_and_whitespace(self) -> None:
        """Verify _extract_boxed handles nested TeX braces and optional whitespace."""
        self.assertEqual(_extract_boxed("The answer is \\boxed{42}."), "42")
        self.assertEqual(_extract_boxed("Answer: \\boxed {100}"), "100")
        self.assertEqual(_extract_boxed("\\boxed{\\frac{x^2}{y + 1}}"), "\\frac{x^2}{y + 1}")
        self.assertIsNone(_extract_boxed("No boxed content here"))

    def test_extract_number_fraction_exclusion(self) -> None:
        """Verify _extract_number extracts correct digits without pulling TeX fraction denominators."""
        self.assertEqual(_extract_number("Result is #### 42"), "42")
        self.assertEqual(_extract_number("Answer: \\boxed{-3.14}"), "-3.14")
        self.assertEqual(_extract_number("The answer is 1,000,000."), "1000000")
        # Should not extract isolated denominator from \frac{3}{5}
        self.assertIsNone(_extract_number("The fraction is \\frac{3}{5}"))

    def test_extract_letter_prose_isolation(self) -> None:
        """Verify multi-choice option letter extraction is isolated from prose false positives."""
        valid_options = {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J"}

        # Pronoun "I think" must not be extracted as option I when real option J is present
        self.assertEqual(_extract_letter("I think option J is correct.", valid_options), "J")

        # Lowercase article "a" should not hijack option A when explicit choice C is stated
        self.assertEqual(_extract_letter("This is a tough question. The answer is (C).", valid_options), "C")

        # Explicit boxed option wins over surrounding prose
        self.assertEqual(_extract_letter("I believe A is possible, but \\boxed{B} is right.", valid_options), "B")

    def test_normalize_latex_consistency(self) -> None:
        """Verify _normalize_latex normalizes TeX spacing, text commands, and fraction variants."""
        self.assertEqual(_normalize_latex(r" \dfrac{3}{5} "), r"\frac{3}{5}")
        self.assertEqual(_normalize_latex(r"3\,x"), "3x")
        self.assertEqual(_normalize_latex(r"90^\circ"), r"90^")

    # ---------------------------------------------------------------------------
    # 3. Benchmark Evaluator Precision Tests
    # ---------------------------------------------------------------------------

    def test_math500_evaluator_precision(self) -> None:
        """Verify MATH-500 evaluator strictly distinguishes symbolic gold from numeric gold."""
        bench = MATH500Benchmark(
            BenchmarkConfig(name="math_500", enabled=True, dataset="HuggingFaceH4/MATH-500", num_samples=50),
            self.settings,
        )

        # Plain numeric gold vs numeric boxed
        self.assertEqual(bench.evaluate({"answer": "42"}, "Therefore \\boxed{42}."), 1.0)
        self.assertEqual(bench.evaluate({"answer": "42"}, "\\boxed{43}"), 0.0)

        # Symbolic gold vs bare number must NOT give false positive
        self.assertEqual(bench.evaluate({"answer": "\\sqrt{2}"}, "\\boxed{2}"), 0.0)

        # LaTeX fraction matching
        self.assertEqual(bench.evaluate({"answer": "\\dfrac{1}{2}"}, "\\boxed{\\frac{1}{2}}"), 1.0)

    def test_aime_evaluator_precision(self) -> None:
        """Verify AIME evaluator evaluates integer solutions correctly."""
        bench = AIMEBenchmark(
            BenchmarkConfig(name="aime", enabled=True, dataset="AI-MO/aimo-validation-aime", num_samples=50),
            self.settings,
        )

        q = {"problem": "Find integer n.", "answer": "314"}
        self.assertEqual(bench.evaluate(q, "The final answer is \\boxed{314}."), 1.0)
        self.assertEqual(bench.evaluate(q, "Answer: 314"), 1.0)
        self.assertEqual(bench.evaluate(q, "Answer: 315"), 0.0)

    def test_scibench_evaluator_tolerance(self) -> None:
        """Verify SciBench evaluator handles zero values and floating-point tolerances."""
        bench = SciBenchBenchmark(
            BenchmarkConfig(name="scibench", enabled=True, dataset="xw27/scibench", num_samples=50),
            self.settings,
        )

        q_zero = {"problem_text": "Calculate flux.", "answer_number": 0.0}
        self.assertEqual(bench.evaluate(q_zero, "\\boxed{0}"), 1.0)
        self.assertEqual(bench.evaluate(q_zero, "\\boxed{0.0}"), 1.0)

        q_float = {"problem_text": "Calculate force.", "answer_number": 9.81}
        self.assertEqual(bench.evaluate(q_float, "\\boxed{9.81}"), 1.0)
        self.assertEqual(bench.evaluate(q_float, "\\boxed{9.82}"), 1.0)  # within 1% rel_tol

    # ---------------------------------------------------------------------------
    # 4. IFEval Verifiers Constraint Tests
    # ---------------------------------------------------------------------------

    def test_ifeval_verifiers_integrity(self) -> None:
        """Verify IFEval verifier functions behave correctly under various constraints."""
        # Word counts with relations
        self.assertTrue(verify_number_words("alpha beta gamma", relation="equal to", num_words=3))
        self.assertTrue(verify_number_words("alpha beta", relation="at most", num_words=3))
        self.assertTrue(verify_number_words("alpha beta gamma delta", relation="more than", num_words=3))

        # Keyword existence & regex escaping
        self.assertTrue(verify_keywords_existence("Code in C++ works.", keywords=["C++"]))
        self.assertFalse(verify_forbidden_words("Code in Python.", forbidden_words=["Python"]))

        # Paragraph splitting
        three_paras = "Para 1 *** Para 2 *** Para 3"
        self.assertTrue(verify_number_paragraphs(three_paras, num_paragraphs=3))

        # Official IFEval semantics: raw JSON passes, markdown fences do NOT.
        self.assertTrue(verify_json_format('{"valid": true}'))
        json_resp = "```json\n{\"valid\": true}\n```"
        self.assertFalse(verify_json_format(json_resp))


if __name__ == "__main__":
    unittest.main()
