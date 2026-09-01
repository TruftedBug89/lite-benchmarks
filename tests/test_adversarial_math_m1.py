"""Adversarial stress test suite for math scoring decomposition and SymPy engine.

Challenger 2 Empirical Verification:
- Complex nested LaTeX expressions (nested roots, fractions, powers, matrices, equations).
- Adversarial math injection strings (code execution, dunder access, builtins tampering).
- Zero SymPy deprecation warnings verification under strict warning-as-error mode.
- Numeric vs symbolic fallback pathway isolation and magnitude boundary verification.
"""

from __future__ import annotations

import os
import tempfile
import unittest
import warnings

from lite_bench.benchmarks.math import (
    AIMEBenchmark,
    GSM8KBenchmark,
    MATH500Benchmark,
    SciBenchBenchmark,
    _normalize_latex,
    _numeric_answer_matches,
    _parse_numeric_literal,
    _symbolic_equivalent,
    _sympy_parse_namespace,
)
from lite_bench.config import BenchmarkConfig, Settings


class AdversarialMathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(code_exec_timeout=5)
        self.config = BenchmarkConfig(name="test_math", enabled=True, dataset="test")
        self.math_bench = MATH500Benchmark(self.config, self.settings)
        self.scibench = SciBenchBenchmark(self.config, self.settings)
        self.aime = AIMEBenchmark(self.config, self.settings)
        self.gsm8k = GSM8KBenchmark(self.config, self.settings)

    # ══════════════════════════════════════════════════════════════════════════
    # 1. COMPLEX NESTED LATEX EXPRESSIONS & EVALUATION
    # ══════════════════════════════════════════════════════════════════════════

    def test_nested_roots_and_fractions_math500_pipeline(self) -> None:
        """Verify equivalence of deeply nested fractions and roots in MATH-500."""
        cases = [
            # gold, pred, expected_match
            (r"\frac{\sqrt{3}}{2}", r"\frac{1}{2}\sqrt{3}", 1.0),
            (r"\frac{\sqrt{3}}{2}", r"\sqrt{3}/2", 1.0),
            (r"\frac{1}{\sqrt{2}}", r"\frac{\sqrt{2}}{2}", 1.0),
            (r"\frac{\sqrt{2} + \sqrt{6}}{4}", r"\frac{1}{4}(\sqrt{2} + \sqrt{6})", 1.0),
            (r"\frac{1}{1 + \frac{1}{1 + \frac{1}{2}}}", r"\frac{3}{5}", 1.0),
            (r"\sqrt{\frac{1 + \sqrt{5}}{2}}", r"\sqrt{(1 + \sqrt{5})/2}", 1.0),
            (r"\dfrac{\sqrt{3}}{2}", r"\tfrac{\sqrt{3}}{2}", 1.0),
            (r"\frac{\sqrt{3}}{2}", r"\frac{\sqrt{2}}{2}", 0.0),
        ]
        for gold, pred, expected in cases:
            with self.subTest(gold=gold, pred=pred):
                bench_score = self.math_bench.evaluate({"answer": gold}, f"\\boxed{{{pred}}}")
                self.assertEqual(bench_score, expected, f"MATH500 score failed for {pred} vs {gold}")

    def test_powers_with_negative_and_fractional_exponents(self) -> None:
        """Verify powers with negative, fractional, and nested exponents."""
        cases = [
            (r"10^{-9}", r"0.000000001", 1.0),
            (r"10^{-9}", r"1e-9", 1.0),
            (r"10^{-9}", r"1E-9", 1.0),
            (r"8^{\frac{2}{3}}", r"4", 1.0),
            (r"2^{-3}", r"\frac{1}{8}", 1.0),
            (r"2^{-3}", r"0.125", 1.0),
            (r"x^{-\frac{1}{2}}", r"\frac{1}{\sqrt{x}}", 1.0),
            (r"(x + 1)^{-2}", r"\frac{1}{(x + 1)^2}", 1.0),
            (r"x^{a+b}", r"x^a \cdot x^b", 1.0),
            (r"4^{-\frac{1}{2}}", r"0.5", 1.0),
            (r"27^{-\frac{1}{3}}", r"\frac{1}{3}", 1.0),
            (r"10^{-9}", r"10^{-8}", 0.0),
        ]
        for gold, pred, expected in cases:
            with self.subTest(gold=gold, pred=pred):
                score = self.math_bench.evaluate({"answer": gold}, f"\\boxed{{{pred}}}")
                self.assertEqual(score, expected, f"Power evaluation failed for {pred} vs {gold}")

    def test_trigonometric_logarithmic_and_exponential_identities(self) -> None:
        """Verify trigonometric, logarithmic, and exponential identities."""
        cases = [
            (r"1", r"\sin^2(x) + \cos^2(x)", 1.0),
            (r"\sin^2(x) + \cos^2(x)", r"1", 1.0),
            (r"\cos^2(\theta) + \sin^2(\theta)", r"1", 1.0),
            (r"\tan(x)", r"\frac{\sin(x)}{\cos(x)}", 1.0),
            (r"\sin^2{x}", r"(\sin(x))^2", 1.0),
            (r"2\sin(x)\cos(x)", r"\sin(2x)", 1.0),
            (r"\exp(x + y)", r"\exp(x) \cdot \exp(y)", 1.0),
            (r"\arcsin(x)", r"\asin(x)", 1.0),
            (r"\sin^2(x)", r"\cos^2(x)", 0.0),
            (r"\tan(x)", r"\cot(x)", 0.0),
        ]
        for gold, pred, expected in cases:
            with self.subTest(gold=gold, pred=pred):
                score = self.math_bench.evaluate({"answer": gold}, f"\\boxed{{{pred}}}")
                self.assertEqual(score, expected, f"Trig evaluation failed for {pred} vs {gold}")

    def test_scientific_notation_variations(self) -> None:
        """Verify scientific notation forms in LaTeX and plain text."""
        cases = [
            (r"1.5 \times 10^{-6}", r"0.0000015", 1.0),
            (r"1.5 \times 10^{-6}", r"1.5e-6", 1.0),
            (r"-3.2 \cdot 10^{4}", r"-32000", 1.0),
            (r"4.4 \times 10^{-9}", r"4.4e-9", 1.0),
            (r"6.022 \times 10^{23}", r"6.022e23", 1.0),
            (r"1.5 \times 10^{-6}", r"1.5 \times 10^{-5}", 0.0),
        ]
        for gold, pred, expected in cases:
            with self.subTest(gold=gold, pred=pred):
                score = self.math_bench.evaluate({"answer": gold}, f"\\boxed{{{pred}}}")
                self.assertEqual(score, expected, f"Scientific notation failed for {pred} vs {gold}")

    def test_latex_matrices_and_equations_safe_handling(self) -> None:
        """Ensure matrices, vectors, and equations do not crash and handle safely."""
        matrix_cases = [
            r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}",
            r"\begin{matrix} 1 & 0 \\ 0 & 1 \end{matrix}",
            r"\begin{bmatrix} a & b \\ c & d \end{bmatrix}",
            r"\begin{pmatrix} x \\ y \end{pmatrix}",
        ]
        for m in matrix_cases:
            with self.subTest(matrix=m):
                # Normalization and equivalence must fail safely without uncaught exception
                score = self.math_bench.evaluate({"answer": m}, f"\\boxed{{{m}}}")
                self.assertEqual(score, 1.0)  # normalized string match
                # Different matrix must be 0.0
                score_diff = self.math_bench.evaluate(
                    {"answer": m}, "\\boxed{\\begin{pmatrix}0\\end{pmatrix}}"
                )
                self.assertEqual(score_diff, 0.0)

        equation_cases = [
            ("x = 5", "\\boxed{x = 5}", 1.0),
            ("x + y = 10", "\\boxed{x + y = 10}", 1.0),
            ("x = 5", "\\boxed{x = 6}", 0.0),
        ]
        for gold, response, expected in equation_cases:
            with self.subTest(gold=gold, response=response):
                score = self.math_bench.evaluate({"answer": gold}, response)
                self.assertEqual(score, expected)

    # ══════════════════════════════════════════════════════════════════════════
    # 2. ADVERSARIAL MATH INJECTION & SECURITY DEFENSES
    # ══════════════════════════════════════════════════════════════════════════

    def test_adversarial_code_execution_payloads_completely_inert(self) -> None:
        """Comprehensive adversarial injection attacks against SymPy parser."""
        hostile_payloads = [
            # Direct code execution
            "__import__('os').system('echo pwned')",
            "__import__('subprocess').Popen('echo pwned', shell=True)",
            "open('pwned_marker.txt', 'w')",
            "eval('1+1')",
            "exec('x=1')",
            "compile('1', '', 'eval')",
            # Dunder introspection
            "().__class__.__bases__[0].__subclasses__()",
            "Symbol.__class__.__bases__[0].__subclasses__()",
            "''.__class__.__mro__[1].__subclasses__()",
            "Symbol.__new__.__globals__['sys'].modules",
            "Symbol.__new__.__globals__['__builtins__']['eval']('1')",
            # Builtins & control flow tampering
            "breakpoint()",
            "exit()",
            "quit()",
            "help()",
            "input()",
            "globals()",
            "locals()",
            "vars()",
            "dir()",
            # Attribute access and assignment
            "setattr(Symbol, 'x', 1)",
            "getattr(Symbol, '__class__')",
            "delattr(Symbol, 'x')",
            "math.sqrt(4)",
            "os.system('id')",
            # Syntax tricks and statement chaining
            "1; import os",
            "1\nimport os",
            "1; __import__('os').system('id')",
            "f'{__import__(\"os\")}'",
            "F'{1+1}'",
            "(lambda: 1)()",
            "[(y := 1)]",
            "[x for x in (1, 2)]",
            # Unicode homoglyphs & escapes
            "\\x5f\\x5fimport\\x5f\\x5f('os')",
            "__import__\\u0028'os'\\u0029",
        ]

        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                for payload in hostile_payloads:
                    with self.subTest(payload=payload):
                        # 1. Symbolic equivalent must return False
                        self.assertIs(_symbolic_equivalent(payload, "1"), False)
                        self.assertIs(_symbolic_equivalent("1", payload), False)
                        # 2. Math500 evaluate against a non-matching gold must return 0.0
                        score = self.math_bench.evaluate({"answer": "999"}, f"\\boxed{{{payload}}}")
                        self.assertEqual(score, 0.0)
                # Ensure no files were created by side effects
                self.assertEqual(os.listdir(tmp), [])
            finally:
                os.chdir(cwd)

    def test_sympy_namespace_builtins_are_strictly_isolated(self) -> None:
        """Namespace must have empty __builtins__ and no dangerous symbols."""
        ns = _sympy_parse_namespace()
        self.assertEqual(ns["__builtins__"], {})
        forbidden_symbols = [
            "__import__",
            "eval",
            "exec",
            "open",
            "compile",
            "breakpoint",
            "exit",
            "quit",
            "help",
            "input",
            "globals",
            "locals",
            "vars",
            "dir",
            "setattr",
            "getattr",
            "delattr",
            "os",
            "sys",
            "subprocess",
            "shutil",
            "socket",
            "ctypes",
            "io",
        ]
        for sym in forbidden_symbols:
            self.assertNotIn(sym, ns)

    def test_payload_length_and_recursion_limits(self) -> None:
        """Expressions longer than 120 chars or massive nesting must safely fail."""
        # Length limit test (>120 chars returns False immediately)
        long_expr = "1 + " * 40 + "1"  # > 120 chars
        self.assertGreater(len(long_expr), 120)
        self.assertIs(_symbolic_equivalent(long_expr, "41"), False)

        # Deeply nested parentheses <= 120 chars
        deep_parens = "(" * 40 + "1" + ")" * 40
        self.assertLessEqual(len(deep_parens), 120)
        self.assertIs(_symbolic_equivalent(deep_parens, "1"), True)

        # Huge exponent (must not hang or crash)
        large_exp = "2**1000"
        self.assertIs(_symbolic_equivalent(large_exp, "2**1000"), True)

    # ══════════════════════════════════════════════════════════════════════════
    # 3. ZERO SYMPY DEPRECATION WARNINGS VERIFICATION
    # ══════════════════════════════════════════════════════════════════════════

    def test_zero_sympy_deprecation_warnings(self) -> None:
        """Strictly verify zero DeprecationWarning or SymPyDeprecationWarning."""
        test_inputs = [
            (r"10^{-9}", r"0.000000001"),
            (r"10^{-9}", r"1e-9"),
            (r"x^{-2}", r"\frac{1}{x^2}"),
            (r"y^{1/2}", r"\sqrt{y}"),
            (r"a^{b}", r"a^b"),
            (r"2^5", r"32"),
            (r"\frac{1}{2}", r"0.5"),
            (r"\sqrt{4}", r"2"),
            (r"10^6", r"1000000"),
            (r"\dfrac{1}{2}", r"\frac{1}{2}"),
            (r"e^{-x}", r"\frac{1}{e^x}"),
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            for gold, pred in test_inputs:
                _symbolic_equivalent(_normalize_latex(pred), _normalize_latex(gold))
                self.math_bench.evaluate({"answer": gold}, f"\\boxed{{{pred}}}")

            dep_warnings = [
                w
                for w in caught
                if issubclass(w.category, (DeprecationWarning, UserWarning))
                and "sympy" in str(w.message).lower()
            ]
            self.assertEqual(
                dep_warnings,
                [],
                f"Unexpected SymPy warnings: {[str(w.message) for w in dep_warnings]}",
            )

    # ══════════════════════════════════════════════════════════════════════════
    # 4. NUMERIC VS SYMBOLIC FALLBACK PATHWAYS & MAGNITUDE BOUNDARIES
    # ══════════════════════════════════════════════════════════════════════════

    def test_symbolic_gold_never_falls_back_to_accidental_digit(self) -> None:
        """Symbolic gold must NOT match an unequal bare numeric answer."""
        symbolic_golds = [
            (r"\sqrt{2}", "2"),
            (r"3\sqrt{2}", "2"),
            (r"\frac{3}{5}", "2"),
            (r"\frac{3}{5}", "3"),
            (r"\frac{3}{5}", "5"),
            (r"2\pi", "2"),
            (r"\pi", "3.14"),  # \pi is symbolic, 3.14 is approximate
            (r"e", "2.718"),
        ]
        for gold, pred in symbolic_golds:
            with self.subTest(gold=gold, pred=pred):
                # Ensure parse_numeric_literal returns None for symbolic gold
                gold_num = _parse_numeric_literal(_normalize_latex(gold))
                self.assertIsNone(
                    gold_num, f"_parse_numeric_literal returned {gold_num} for {gold}"
                )
                # Math500 evaluate must be 0.0
                score = self.math_bench.evaluate({"answer": gold}, f"\\boxed{{{pred}}}")
                self.assertEqual(score, 0.0)

    def test_numeric_answer_matches_magnitude_boundaries(self) -> None:
        """Verify magnitude-aware float comparison at exact boundaries."""
        # Standard range (>= 1e-3): absolute tolerance 1e-6
        self.assertTrue(_numeric_answer_matches(1.0, 1.0))
        self.assertTrue(_numeric_answer_matches(1.0 + 5e-7, 1.0))
        self.assertTrue(_numeric_answer_matches(1.0 + 1e-6, 1.0))
        self.assertFalse(_numeric_answer_matches(1.0 + 2e-6, 1.0))

        # Boundary at 1e-3
        self.assertTrue(_numeric_answer_matches(1e-3 + 5e-7, 1e-3))
        self.assertFalse(_numeric_answer_matches(1e-3 + 2e-6, 1e-3))

        # Small magnitude (< 1e-3): relative 1e-6 with 1e-9 floor
        # At 1e-4: max(1e-9, 1e-6 * 1e-4) = 1e-9
        self.assertTrue(_numeric_answer_matches(1e-4 + 5e-10, 1e-4))
        self.assertFalse(_numeric_answer_matches(1e-4 + 2e-9, 1e-4))

        # At 1e-9: max(1e-9, 1e-6 * 1e-9) = 1e-9
        self.assertTrue(_numeric_answer_matches(1e-9, 1e-9))
        self.assertTrue(_numeric_answer_matches(1.5e-9, 1e-9))  # diff 0.5e-9 <= 1e-9
        self.assertFalse(_numeric_answer_matches(5e-9, 1e-9))  # 400% error rejected!

        # At 0.0
        self.assertTrue(_numeric_answer_matches(0.0, 0.0))
        self.assertTrue(_numeric_answer_matches(5e-10, 0.0))
        self.assertFalse(_numeric_answer_matches(2e-9, 0.0))

        # Non-finite values
        self.assertFalse(_numeric_answer_matches(float("inf"), float("inf")))
        self.assertFalse(_numeric_answer_matches(float("nan"), float("nan")))
        self.assertFalse(_numeric_answer_matches(1.0, float("nan")))

    def test_all_evaluator_classes_contract_compliance(self) -> None:
        """Verify GSM8K, SciBench, AIME, MATH500 evaluator contracts."""
        # GSM8K
        self.assertEqual(self.gsm8k.evaluate({"answer": "#### 42"}, "Result is #### 42"), 1.0)
        self.assertEqual(self.gsm8k.evaluate({"answer": "#### 42"}, "Result is #### 43"), 0.0)
        self.assertEqual(self.gsm8k.evaluate({"answer": "#### 42"}, "No answer here"), 0.0)

        # SciBench
        self.assertEqual(
            self.scibench.evaluate({"answer_number": 100.0}, "\\boxed{100.5}"), 1.0
        )  # 0.5% diff <= 1% rel tol
        self.assertEqual(
            self.scibench.evaluate({"answer_number": 100.0}, "\\boxed{102.0}"), 0.0
        )  # 2% diff > 1% rel tol

        # AIME (Exact integer match required)
        self.assertEqual(self.aime.evaluate({"answer": "42"}, "\\boxed{42}"), 1.0)
        self.assertEqual(self.aime.evaluate({"answer": "42"}, "\\boxed{42.0}"), 1.0)
        self.assertEqual(self.aime.evaluate({"answer": "42"}, "\\boxed{42.1}"), 0.0)
        self.assertEqual(self.aime.evaluate({"answer": "42"}, "\\boxed{43}"), 0.0)


if __name__ == "__main__":
    unittest.main()
