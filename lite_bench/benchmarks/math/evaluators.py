"""Math benchmark implementations: GSM8K, SciBench, AIME, and MATH-500."""

from __future__ import annotations

import math

from ..base import BenchmarkBase
from ..text_utils import _extract_boxed, _extract_number
from .parsing import _normalize_latex, _numeric_answer_matches, _parse_numeric_literal
from .symbolic import _symbolic_equivalent

__all__ = [
    "AIMEBenchmark",
    "GSM8KBenchmark",
    "MATH500Benchmark",
    "SciBenchBenchmark",
]


class GSM8KBenchmark(BenchmarkBase):
    """Grade-school word problems; the final number must match exactly.

    Scoring contract: extract the last number from the gold's ``#### n``
    marker and the last number from the response; 1.0 when they agree to
    within 1e-6 absolute, else 0.0. An unparseable side scores 0.0.
    """

    name = "gsm8k"
    display_name = "GSM8K"

    def format_prompt(self, q: dict) -> str:
        return (
            "Solve the following math problem step by step. "
            'End your response with "#### <number>" where <number> is your '
            "final numerical answer.\n\n"
            f"Question: {q['question']}"
        )

    def ground_truth_for_judge(self, q: dict) -> str:
        return f"Expected Final Answer: {q.get('answer', '')}"

    def evaluate(self, q: dict, response: str) -> float:
        gold = _extract_number(q["answer"])
        pred = _extract_number(response)
        if gold is None or pred is None:
            return 0.0
        try:
            return 1.0 if abs(float(gold) - float(pred)) < 1e-6 else 0.0
        except ValueError:
            return 0.0

    def evaluate_detailed(self, q: dict, response: str) -> dict:
        gold = _extract_number(q.get("answer", ""))
        pred = _extract_number(response)
        score = self.evaluate(q, response)
        verdict = "MATCHED (Correct answer)" if score == 1.0 else "MISMATCHED (Incorrect answer)"
        return {
            "score": score,
            "expected_answer": str(gold or q.get("answer", "")),
            "extracted_answer": str(pred or "None"),
            "judge_response": (
                f"GSM8K Numerical Verifier: Extracted number '{pred or 'None'}', "
                f"Target is '{gold or 'N/A'}'. {verdict}"
            ),
        }


class SciBenchBenchmark(BenchmarkBase):
    """College-level science problems with a numeric or symbolic gold value.

    Scoring contract: the response's final ``\\boxed{...}`` (or the whole
    response) is reduced to a number. It scores 1.0 when it equals the gold
    string, or when it is within 1% relative of the gold number (with a floor
    proportional to the gold magnitude so a gold of exactly 0 still matches 0).
    """

    name = "scibench"
    display_name = "SciBench"

    def format_prompt(self, q: dict) -> str:
        text = q.get("problem_text") or q.get("question", "")
        unit = q.get("unit", "")
        unit_str = f" Unit: {unit}." if unit else ""
        return (
            "Solve the following college-level science problem step-by-step.\n\n"
            f"{text}{unit_str}\n\n"
            "End your response with '\\boxed{<answer>}' containing your final numerical or symbol answer. "
            "Be concise. Give your final answer clearly."
        )

    def ground_truth_for_judge(self, q: dict) -> str:
        gold_val = q.get("answer_number")
        if gold_val is None:
            gold_val = q.get("answer_latex")
        if gold_val is None:
            gold_val = q.get("solution", "")
        unit = q.get("unit", "")
        return f"Target Value: {gold_val} (Unit: {unit or 'None'})"

    def evaluate(self, q: dict, response: str) -> float:
        gold_val = q.get("answer_number")
        if gold_val is None:
            gold_val = q.get("answer_latex")
        if gold_val is None:
            gold_val = q.get("solution", "")

        if gold_val is None or not str(gold_val).strip():
            return 0.0

        gold_str = str(gold_val).strip()
        boxed = _extract_boxed(response)
        pred = _extract_number(boxed) if boxed else _extract_number(response)
        if pred is None:
            return 0.0

        if pred.strip().lower() == gold_str.lower():
            return 1.0

        try:
            p = float(pred)
            g = float(gold_str)
        except ValueError:
            return 0.0
        abs_floor = 1e-9 * max(1.0, abs(g))
        return 1.0 if math.isclose(p, g, rel_tol=1e-2, abs_tol=abs_floor) else 0.0


class AIMEBenchmark(BenchmarkBase):
    """AIME 2024/2025; the gold is a single integer.

    Scoring contract: reduce both the gold and the response's boxed value to a
    number and require exact float equality. No tolerance — AIME answers are
    exact integers, and a near-miss is simply wrong.
    """

    name = "aime"
    display_name = "AIME 2024/2025"

    def format_prompt(self, q: dict) -> str:
        problem = q.get("problem") or q.get("question", "")
        return (
            "Solve the following competition math problem step-by-step.\n"
            "End your response with '\\boxed{<integer>}' containing your final integer answer.\n"
            "Be concise. Give your final answer clearly.\n\n"
            f"Problem: {problem}"
        )

    def ground_truth_for_judge(self, q: dict) -> str:
        return f"Target Integer Answer: {q.get('answer') or q.get('solution', '')}"

    def evaluate(self, q: dict, response: str) -> float:
        gold_raw = q.get("answer")
        if gold_raw is None:
            gold_raw = q.get("solution", "")

        gold_str = str(gold_raw).strip()
        gold_num = _extract_boxed(gold_str) or _extract_number(gold_str)
        if gold_num is None:
            return 0.0

        pred_boxed = _extract_boxed(response)
        pred_num = _extract_number(pred_boxed) if pred_boxed else _extract_number(response)
        if pred_num is None:
            return 0.0

        try:
            return 1.0 if float(gold_num) == float(pred_num) else 0.0
        except ValueError:
            return 0.0


class MATH500Benchmark(BenchmarkBase):
    """Hendrycks MATH level 1-5; answers may be numeric or symbolic.

    Scoring contract (first match wins, everything else scores 0.0):
      1. the boxed prediction equals the gold after LaTeX normalisation;
      2. the two are provably equal symbolically (hardened SymPy);
      3. the gold is *entirely* a number and the prediction parses to the same
         number within the magnitude-aware tolerance.
    A symbolic gold is deliberately excluded from step 3 so it can never be
    matched by a coincidental digit.
    """

    name = "math_500"
    display_name = "MATH-500"

    def format_prompt(self, q: dict) -> str:
        problem = q.get("problem") or q.get("question", "")
        return (
            "Solve the following math problem step-by-step.\n"
            "End your response with '\\boxed{<answer>}' containing your final answer.\n"
            "Be concise. Give your final answer clearly.\n\n"
            f"Problem: {problem}"
        )

    def ground_truth_for_judge(self, q: dict) -> str:
        return f"Target Mathematical Solution / Answer: {q.get('answer') or q.get('solution', '')}"

    def evaluate(self, q: dict, response: str) -> float:
        gold_raw = q.get("answer")
        if gold_raw is None:
            gold_raw = q.get("solution", "")
        gold_str = str(gold_raw).strip()
        gold_boxed = _extract_boxed(gold_str) or gold_str

        pred_boxed = _extract_boxed(response)
        if pred_boxed and _normalize_latex(pred_boxed) == _normalize_latex(gold_boxed):
            return 1.0

        if pred_boxed and _symbolic_equivalent(
            _normalize_latex(pred_boxed), _normalize_latex(gold_boxed)
        ):
            return 1.0

        gold_num = _parse_numeric_literal(gold_boxed)
        if gold_num is not None:
            pred_box = _extract_number(pred_boxed) if pred_boxed else None
            pred_raw = pred_box or _extract_number(response)
            pred_num = _parse_numeric_literal(pred_raw) if pred_raw else None
            if pred_num is not None and _numeric_answer_matches(pred_num, gold_num):
                return 1.0
        return 0.0
