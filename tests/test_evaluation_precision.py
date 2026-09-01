"""Comprehensive tests for benchmark solution evaluation, precision, and verifier edge cases."""

from __future__ import annotations

import os
import string
import tempfile
import unittest

from lite_bench.benchmarks import (
    AIMEBenchmark,
    GPQABenchmark,
    MATH500Benchmark,
    SciBenchBenchmark,
    SuperGPQABenchmark,
    _extract_boxed,
    _extract_letter,
    _strip_code_blocks,
    _symbolic_equivalent,
    _sympy_parse_namespace,
)
from lite_bench.config import BenchmarkConfig, Settings
from lite_bench.ifeval_verifiers import (
    verify_forbidden_words,
    verify_json_format,
    verify_keyword_frequency,
    verify_keywords_existence,
    verify_number_paragraphs,
    verify_number_words,
)


class EvaluationPrecisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(code_exec_timeout=5)
        self.config = BenchmarkConfig(name="test", enabled=True, dataset="test", num_samples=10)

    def test_strip_code_blocks(self) -> None:
        raw = "Here is the solution:\n```python\ndef solution():\n    return 42\n```\nHope this helps!"
        stripped = _strip_code_blocks(raw)
        self.assertEqual(stripped, "def solution():\n    return 42")

    def test_extract_boxed_nested_braces(self) -> None:
        raw = "First try \\boxed{1}. Final answer: \\boxed{\\frac{x^2}{y + 1}}."
        boxed = _extract_boxed(raw)
        self.assertEqual(boxed, "\\frac{x^2}{y + 1}")

    def test_extract_letter_precision(self) -> None:
        raw = "A detailed analysis shows that option A is tempting, but the correct choice is (C)."
        letter = _extract_letter(raw, {"A", "B", "C", "D"})
        self.assertEqual(letter, "C")

    def test_gpqa_benchmark(self) -> None:
        bench = GPQABenchmark(self.config, self.settings)
        q = {
            "Question": "What is the capital of France?",
            "Correct Answer": "Paris",
            "Incorrect Answer 1": "London",
            "Incorrect Answer 2": "Berlin",
            "Incorrect Answer 3": "Madrid",
        }
        prompt = bench.format_prompt(q)
        self.assertIn("A.", prompt)
        self.assertIn("Paris", prompt)

        # Evaluating response giving the right letter option
        pred_letter = None
        for letter in ["A", "B", "C", "D"]:
            if bench.evaluate(q, f"The answer is {letter}.") == 1.0:
                pred_letter = letter
                break
        self.assertIsNotNone(pred_letter)

    def test_scibench_zero_answer(self) -> None:
        bench = SciBenchBenchmark(self.config, self.settings)
        q = {"problem_text": "Compute net flux.", "answer_number": 0.0, "solution": "Flux is zero."}
        self.assertEqual(bench.evaluate(q, "The result is \\boxed{0}."), 1.0)
        self.assertEqual(bench.evaluate(q, "The result is \\boxed{0.0}."), 1.0)

    def test_aime_boxed_extraction(self) -> None:
        bench = AIMEBenchmark(self.config, self.settings)
        q = {"problem": "Find n.", "solution": "Steps... Thus \\boxed{42}. (Ref 2024)"}
        self.assertEqual(bench.evaluate(q, "Answer: \\boxed{42}"), 1.0)

    def test_math500_fraction_and_latex_precision(self) -> None:
        bench = MATH500Benchmark(self.config, self.settings)
        q = {"problem": "Simplify.", "answer": "\\dfrac{3}{5}"}
        
        # Exact/normalized match
        self.assertEqual(bench.evaluate(q, "\\boxed{\\frac{3}{5}}"), 1.0)
        
        # Wrong fraction with same denominator must NOT evaluate to 1.0
        self.assertEqual(bench.evaluate(q, "\\boxed{\\frac{4}{5}}"), 0.0)

    def test_supergpqa_precision(self) -> None:
        bench = SuperGPQABenchmark(self.config, self.settings)
        q = {"difficulty": "hard", "options": ["A_val", "B_val", "C_val"], "answer_letter": "B"}
        self.assertEqual(bench.evaluate(q, "The correct choice is B."), 1.0)
        self.assertEqual(bench.evaluate(q, "Choice A is right."), 0.0)

    def test_ifeval_relation_verifiers(self) -> None:
        # "at most" relation
        self.assertTrue(verify_number_words("one two three", relation="at most", num_words=5))
        self.assertFalse(verify_number_words("one two three four five six", relation="at most", num_words=5))

        # "more than" relation
        self.assertTrue(verify_number_words("one two three four five six", relation="more than", num_words=5))

        # "equal to" relation
        self.assertTrue(verify_number_words("one two three", relation="equal to", num_words=3))

    def test_ifeval_paragraph_splitting(self) -> None:
        # Official IFEval: number_paragraphs counts paragraphs separated by the
        # "***" markdown divider (NOT blank lines).
        text = "Paragraph one is here. *** Paragraph two is here. *** Paragraph three is here."
        self.assertTrue(verify_number_paragraphs(text, num_paragraphs=3))
        # Blank-line separation alone is a single paragraph for this instruction.
        blank = "Para one.\n\nPara two.\n\nPara three."
        self.assertTrue(verify_number_paragraphs(blank, num_paragraphs=1))
        self.assertFalse(verify_number_paragraphs(blank, num_paragraphs=3))

    def test_ifeval_keyword_regex_escaping(self) -> None:
        text = "I love programming in C++!"
        self.assertTrue(verify_keywords_existence(text, keywords=["C++"]))
        self.assertTrue(verify_keyword_frequency(text, keyword="C++", frequency=1))
        self.assertFalse(verify_forbidden_words(text, forbidden_words=["C++"]))

    def test_ifeval_forbidden_words_word_boundaries(self) -> None:
        text = "This item belongs in the category."
        # Substring "cat" inside "category" should NOT trigger forbidden word "cat"
        self.assertTrue(verify_forbidden_words(text, forbidden_words=["cat"]))

    def test_ifeval_json_code_blocks(self) -> None:
        # Official IFEval semantics: only raw JSON passes; fences are NOT stripped.
        self.assertTrue(verify_json_format('{"status": "ok"}'))
        self.assertFalse(verify_json_format("```json\n{\"status\": \"ok\"}\n```"))

    # ── Multiple-choice extraction: prose false positives must not hijack ──

    def test_extract_letter_ignores_pronoun_i_in_extended_options(self) -> None:
        """With a 10-option (A–J) answer set the letter ``I`` is a *valid*
        option, so the English pronoun "I" (as in "I am sure") must NOT be
        extracted as the answer. Before the ``_PRONOUN_I`` filter, the reverse
        scan would pick "I" over the real answer "J" here."""
        valid_ten = set(string.ascii_uppercase[:10])  # {A..J}
        # "I" trails the real answer J and is the last bare letter token: a
        # naive reverse scan would return "I" (valid for A-J) -> wrong.
        self.assertEqual(_extract_letter("J is my answer. I am sure", valid_ten), "J")
        # The pronoun never wins even when no other letter is present yet an
        # explicit "answer is X" clause gives the real one.
        self.assertEqual(_extract_letter("I think the answer is F", valid_ten), "F")

    def test_extract_letter_lowercase_article_not_hijacked(self) -> None:
        """The lowercase articles ``a``/``i`` must never be promoted to an
        option letter, even when they are the only letter-shaped tokens in the
        last line — a real answer stated elsewhere must still win."""
        valid = {"A", "B", "C", "D"}
        # Prose "a nice day" must not become option A; the real answer is C.
        self.assertEqual(_extract_letter("It is a nice day. The answer is (C).", valid), "C")
        # A trailing lowercase article alone must not produce a false letter.
        self.assertIsNone(_extract_letter("i am unsure here", valid))

    # ── MATH-500: false positives stay blocked, true equivalences now pass ─

    def test_math500_symbolic_gold_not_matched_to_bare_number(self) -> None:
        r"""A symbolic gold must NOT be matched by an UNequal bare number. The
        sympy fallback proves equivalence, so it keeps the false-positive guards
        (\sqrt{2} != 2, 3\sqrt{2} != 2, \frac{3}{5} != 2) while now accepting
        answers that are genuinely equal (see the equivalence test below)."""
        bench = MATH500Benchmark(self.config, self.settings)

        # Symbolic gold vs. an unequal bare numeric boxed answer -> wrong.
        self.assertEqual(bench.evaluate({"answer": "\\sqrt{2}"}, "\\boxed{2}"), 0.0)
        self.assertEqual(bench.evaluate({"answer": "3\\sqrt{2}"}, "\\boxed{2}"), 0.0)
        # A LaTeX fraction gold vs. an unequal bare number -> wrong.
        self.assertEqual(bench.evaluate({"answer": "\\frac{3}{5}"}, "\\boxed{2}"), 0.0)
        self.assertEqual(bench.evaluate({"answer": "\\frac{3}{5}"}, "42"), 0.0)

    def test_math500_symbolic_equivalence_now_matches(self) -> None:
        """Factually-equal answers in different forms must score correct via the
        deterministic sympy fallback (no LLM). 2^5 == 32, \\frac{1}{2} == 0.5,
        \\sqrt{4} == 2 — these used to score 0.0 under pure string matching."""
        bench = MATH500Benchmark(self.config, self.settings)
        self.assertEqual(bench.evaluate({"answer": "2^5"}, "\\boxed{32}"), 1.0)
        self.assertEqual(bench.evaluate({"answer": "\\frac{1}{2}"}, "\\boxed{0.5}"), 1.0)
        self.assertEqual(bench.evaluate({"answer": "\\sqrt{4}"}, "\\boxed{2}"), 1.0)
        self.assertEqual(bench.evaluate({"answer": "10^6"}, "\\boxed{1000000}"), 1.0)
        # Still-equal symbolic forms match too.
        self.assertEqual(bench.evaluate({"answer": "\\dfrac{1}{2}"}, "\\boxed{\\frac{1}{2}}"), 1.0)

    def test_math500_plain_numeric_gold_still_matches(self) -> None:
        """Positive control: a plain numeric gold must still match a numeric
        boxed prediction (the no-false-positive guard did not break real
        numeric scoring)."""
        bench = MATH500Benchmark(self.config, self.settings)
        self.assertEqual(bench.evaluate({"answer": "42"}, "\\boxed{42}"), 1.0)
        self.assertEqual(bench.evaluate({"answer": "3.14"}, "The result is \\boxed{3.14}."), 1.0)
        # Comma-grouped numeric boxed still normalizes to the plain gold number.
        self.assertEqual(bench.evaluate({"answer": "1000000"}, "\\boxed{1,000,000}"), 1.0)
        # Wrong plain number -> 0.0
        self.assertEqual(bench.evaluate({"answer": "42"}, "\\boxed{43}"), 0.0)

    # ── Scientific-notation extraction (SciBench physics answers) ──────────

    def test_sci_notation_extraction(self) -> None:
        """_extract_number must understand e-notation and LaTeX \\times 10^n so
        SciBench answers like 4.4e-9 are not misread as their exponent."""
        from lite_bench.benchmarks import _extract_number

        self.assertEqual(_extract_number("\\boxed{4.4 \\times 10^{-9}}"), "4.4e-09")
        self.assertEqual(_extract_number("\\boxed{2.5 \\cdot 10^{3}}"), "2500.0")
        self.assertEqual(_extract_number("the flux is 4.4e-9 W"), "4.4e-09")
        self.assertEqual(_extract_number("\\boxed{5.07E1}"), "50.7")
        self.assertEqual(_extract_number("-1.5e-3 meters"), "-0.0015")
        # Plain numbers and markers are unaffected.
        self.assertEqual(_extract_number("#### 17"), "17")
        self.assertEqual(_extract_number("\\boxed{42}"), "42")

    def test_scibench_sci_notation_answer_matches(self) -> None:
        """A model answering in scientific notation must match a SciBench gold."""
        bench = SciBenchBenchmark(self.config, self.settings)
        q = {"problem_text": "Compute the flux.", "answer_number": 4.4e-9}
        self.assertEqual(bench.evaluate(q, "\\boxed{4.4 \\times 10^{-9}}"), 1.0)
        self.assertEqual(bench.evaluate(q, "\\boxed{4.4e-9}"), 1.0)
        # A genuinely wrong value still scores 0.
        self.assertEqual(bench.evaluate(q, "\\boxed{9.9 \\times 10^{-9}}"), 0.0)

    # ── Audit 1.1: sympy parsing must not execute model-controlled code ────

    def test_sympy_payload_cannot_execute_code(self) -> None:
        r"""Model output extracted from ``\boxed{...}`` is handed to
        ``sympy.parsing.sympy_parser.parse_expr``, which is built on ``eval``.
        With ``global_dict.update(sympy.__dict__)`` the parser re-exposed full
        builtins and an attribute-traversal payload reached ``__import__`` and
        ran ``os.system`` while scoring. The payload must now be rejected and
        stay completely inert."""
        bench = MATH500Benchmark(self.config, self.settings)
        payloads = [
            # Walks Symbol -> __globals__ -> __builtins__ -> __import__ -> os.
            "Symbol.__new__.__globals__['__builtins__']['__import__']('os')"
            ".system('echo>pwned_marker.txt')",
            "().__class__.__base__.__subclasses__()",
            "__import__('os').system('echo pwned')",
            "open('pwned_marker.txt','w')",
            "Symbol.__new__.__globals__['sys'].modules",
        ]

        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                for payload in payloads:
                    with self.subTest(payload=payload):
                        response = f"Answer: \\boxed{{{payload}}}"
                        self.assertEqual(bench.evaluate({"answer": "\\boxed{1}"}, response), 0.0)
                        self.assertIs(_symbolic_equivalent(payload, "1"), False)
                # A created file would mean the payload actually ran.
                self.assertEqual(os.listdir(tmp), [])
            finally:
                os.chdir(cwd)

    def test_sympy_statement_injection_and_bare_builtins_are_inert(self) -> None:
        """Two more rejection routes, both independent of the dunder guard.

        ``parse_expr`` compiles in ``eval`` mode, so a *statement* never parses
        even though ``;`` itself is an allowed operator token. And because the
        namespace is an allowlist with ``__builtins__`` pinned empty, naming
        any other builtin is simply a NameError rather than a call."""
        payloads = [
            "1;import os",
            "1;__import__('os')",
            "1\nimport os",
            "lambda: 1",
            "(lambda: 1)()",
            "[(y := 1)]",
            "F'{1}'",
            "exec('1')",
            "setattr(Symbol, 'x', 1)",
            "bytes(1)",
            "sorted([1])",
            "repr(1)",
            "id(1)",
            "iter([1])",
            "issubclass(Symbol, object)",
            "''.__class__.__mro__[1].__subclasses__()",
            "Symbol['__globals__']",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                self.assertIs(_symbolic_equivalent(payload, "1"), False)

    def test_hostile_payload_never_executes_even_when_it_scores(self) -> None:
        r"""Extraction leniency is not execution. A payload such as
        ``\boxed{eval('1')}`` can still *score* 1.0 against a gold of 1,
        because the numeric fallback pulls the digit out of the string — but
        the string must never reach ``eval``. This pins the property that
        actually matters: no side effect, ever, for any payload."""
        bench = MATH500Benchmark(self.config, self.settings)
        payloads = ["eval('1')", "1;import os", "(lambda: 1)()", "id(1)", "repr(1)"]
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                for payload in payloads:
                    with self.subTest(payload=payload):
                        bench.evaluate({"answer": "1"}, f"Answer: \\boxed{{{payload}}}")
                self.assertEqual(os.listdir(tmp), [])
            finally:
                os.chdir(cwd)

    def test_sympy_parse_namespace_exposes_no_escape_route(self) -> None:
        """Defence in depth: the evaluation namespace itself must be inert."""
        namespace = _sympy_parse_namespace()
        self.assertEqual(namespace["__builtins__"], {})
        for forbidden in ("__import__", "eval", "exec", "open", "globals", "locals", "os", "sys"):
            self.assertNotIn(forbidden, namespace)
        # Real mathematics still parses, so scoring does not silently regress.
        self.assertIs(_symbolic_equivalent("2**5", "32"), True)
        self.assertIs(_symbolic_equivalent("sqrt(4)", "2"), True)
        self.assertIs(_symbolic_equivalent("\\frac{1}{2}", "0.5"), True)

    # ── Audit 3.2: scientific notation must not be scored wrong ───────────

    def test_math500_scientific_notation_is_accepted(self) -> None:
        """Gold and prediction written in scientific notation are legitimate
        answers and must compare equal to their decimal form."""
        bench = MATH500Benchmark(self.config, self.settings)
        self.assertEqual(bench.evaluate({"answer": "1e-05"}, "\\boxed{0.00001}"), 1.0)
        self.assertEqual(bench.evaluate({"answer": "\\boxed{1e-05}"}, "So 0.00001."), 1.0)
        self.assertEqual(bench.evaluate({"answer": "0.00001"}, "\\boxed{1.0e-5}"), 1.0)
        self.assertEqual(
            bench.evaluate({"answer": "\\boxed{1.5 \\times 10^{-6}}"}, "\\boxed{0.0000015}"), 1.0
        )
        self.assertEqual(
            bench.evaluate({"answer": "4.4e-09"}, "\\boxed{4.4 \\times 10^{-9}}"), 1.0
        )

    def test_math500_scientific_notation_stays_strict(self) -> None:
        """Accepting scientific notation must not smuggle in a sloppy
        tolerance: a flat 1e-6 window would accept a 400% error at 1e-9."""
        bench = MATH500Benchmark(self.config, self.settings)
        self.assertEqual(bench.evaluate({"answer": "1e-05"}, "\\boxed{0.00005}"), 0.0)
        self.assertEqual(bench.evaluate({"answer": "1e-09"}, "\\boxed{5e-09}"), 0.0)
        # A symbolic gold is still never reduced to a bare digit.
        self.assertEqual(bench.evaluate({"answer": "2\\pi"}, "\\boxed{2}"), 0.0)
        self.assertEqual(bench.evaluate({"answer": "\\frac{3}{5}"}, "\\boxed{2}"), 0.0)

    def test_math500_extra_numeric_literal_forms_are_accepted(self) -> None:
        """Literal forms the old ``-?[\\d.]+`` fullmatch rejected: an uppercase
        exponent, a leading-dot mantissa, an explicit plus sign and a
        comma-grouped number."""
        bench = MATH500Benchmark(self.config, self.settings)
        self.assertEqual(bench.evaluate({"answer": "1E5"}, "\\boxed{100000}"), 1.0)
        self.assertEqual(bench.evaluate({"answer": ".5e2"}, "\\boxed{50}"), 1.0)
        self.assertEqual(bench.evaluate({"answer": "+1.5e3"}, "\\boxed{1500}"), 1.0)
        self.assertEqual(bench.evaluate({"answer": "1,000"}, "\\boxed{1000}"), 1.0)
        self.assertEqual(bench.evaluate({"answer": "1e-05"}, "\\boxed{1e-5}"), 1.0)
        # Genuine mathematical equivalence across formats is accepted.
        self.assertEqual(bench.evaluate({"answer": "10^{-9}"}, "\\boxed{0.000000001}"), 1.0)
        # A gold that is only *partly* numeric is still never truncated to a digit.
        self.assertEqual(bench.evaluate({"answer": "\\text{5}"}, "\\boxed{5}"), 0.0)
        self.assertEqual(bench.evaluate({"answer": "10^{-9}"}, "\\boxed{9}"), 0.0)
        self.assertEqual(bench.evaluate({"answer": "10^{-9}"}, "\\boxed{10}"), 0.0)

    def test_verify_json_format_malformed(self) -> None:
        self.assertFalse(verify_json_format("{malformed json"))
        self.assertFalse(verify_json_format("```json\n{bad: true}\n```"))
        self.assertFalse(verify_json_format(""))

    def test_toxic_syntax_unicode_corruption(self) -> None:
        toxic_str = "Toxic \x00 \xff \U0001f4a9 string"
        self.assertFalse(verify_json_format(toxic_str))
        self.assertFalse(verify_number_words(toxic_str, relation="equal to", num_words=100))
        self.assertEqual(_extract_boxed(f"\\boxed{{{toxic_str}}}"), toxic_str)
        self.assertEqual(_extract_letter(toxic_str, {"A", "B", "C"}), None)

    def test_infinite_loop_sandbox(self) -> None:
        from lite_bench.sandbox import execute_sandboxed
        # Infinite loop
        untrusted = "while True: pass"
        trusted = "assert True"
        passed, issues = execute_sandboxed(untrusted, trusted, timeout=1, allow_execution=True)
        self.assertFalse(passed)
        self.assertTrue(any("execution timed out" in issue for issue in issues))


if __name__ == "__main__":
    unittest.main()
