"""Math benchmarks and the numeric / symbolic comparison they share.

Responsibility
--------------
Score free-form numeric and symbolic answers (GSM8K, SciBench, AIME,
MATH-500) plus the helpers those verifiers need: LaTeX normalisation, a
hardened SymPy comparison, and magnitude-aware float comparison.

Invariants
----------
* **Model output is untrusted input.** ``\\boxed{...}`` contents are fed to
  ``sympy.parsing.sympy_parser.parse_expr``, which is built on ``eval``. The
  guards in this module (allowlisted namespace + token-level rejection) are
  what keep that from becoming arbitrary code execution — see
  :func:`_symbolic_equivalent`. Do not widen either guard without re-reading
  the attack notes in the comment block above ``_SYMPY_ALLOWED_NAMES``.
* **Symbolic golds are never reduced to a stray digit.** A gold such as
  ``\\frac{3}{5}`` must not be compared against a bare "3" or "5"; that is why
  :func:`_parse_numeric_literal` uses ``fullmatch`` instead of ``search``.
* **Tolerances are magnitude-aware but never a blanket ``< 1e-6``.** A flat
  window would accept a 400% error once scientific notation is allowed, so
  :func:`_numeric_answer_matches` switches to a relative window for small
  magnitudes.
* No I/O, no randomness: identical inputs always produce identical scores.
"""

from __future__ import annotations

import math
import re
import tokenize

from .base import BenchmarkBase
from .text_utils import _extract_boxed, _extract_number, _extract_sci_number

__all__ = [
    "AIMEBenchmark",
    "GSM8KBenchmark",
    "MATH500Benchmark",
    "SciBenchBenchmark",
    "_SYMPY_ALLOWED_NAMES",
    "_SYMPY_BLOCKED_NAMES",
    "_SYMPY_NAMESPACE",
    "_SYMPY_TRANSFORMATIONS",
    "_PLAIN_NUMBER_RE",
    "_latex_to_sympy",
    "_normalize_latex",
    "_numeric_answer_matches",
    "_parse_numeric_literal",
    "_reject_unsafe_sympy_tokens",
    "_symbolic_equivalent",
    "_sympy_parse_namespace",
    "_sympy_transformations",
]


# ---------------------------------------------------------------------------
# GSM8K — numerical exact match
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# SciBench — college textbook science problems
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# AIME — competition math with an integer answer
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# MATH-500 — symbolic / numeric equivalence with a hardened SymPy fallback
# ---------------------------------------------------------------------------


def _normalize_latex(s: str) -> str:
    """Canonicalise a LaTeX answer so equal forms compare equal.

    Drops cosmetic differences only: surrounding ``$``, all whitespace,
    ``\\tfrac``/``\\dfrac`` vs ``\\frac``, ``\\left``/``\\right``, font
    commands, spacing macros, ``\\circ`` (degrees) and a trailing period.
    It must NOT change meaning — e.g. ``2\\pi`` stays distinguishable from
    ``2``, which is what keeps the numeric fallback honest.
    """
    s = s.strip()
    s = s.strip("$")
    s = re.sub(r"\s+", "", s)
    s = s.replace(r"\tfrac", r"\frac").replace(r"\dfrac", r"\frac")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\mathrm", "").replace(r"\mathbf", "").replace(r"\text", "")
    for sp in (r"\,", r"\!", r"\;", r"\:", r"\ "):
        s = s.replace(sp, "")
    s = s.replace(r"\circ", "")
    s = s.rstrip(".")
    return s


def _latex_to_sympy(s: str) -> str:
    """Translate the LaTeX subset MATH answers use into SymPy syntax.

    A regex rewriter, not a real LaTeX parser — deliberately so: it must stay
    total and cheap, and anything it cannot express simply fails to parse
    (scoring 0.0) instead of being misinterpreted.
    """
    t = s
    for _ in range(6):
        t2 = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", t)
        if t2 == t:
            break
        t = t2
    for _ in range(4):
        t2 = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", t)
        if t2 == t:
            break
        t = t2
    t = t.replace(r"\pi", "pi")
    t = t.replace(r"\ln", "ln")
    t = t.replace(r"\log", "log")
    t = t.replace(r"\cdot", "*").replace(r"\times", "*")
    t = t.replace("^", "**")
    t = re.sub(r"(\d)([A-Za-z(])", r"\1*\2", t)
    t = re.sub(r"\)(\d)", r")*\1", t)
    t = re.sub(r"\)([A-Za-z(])", r")*\1", t)
    return t


# ``sympy.parsing.sympy_parser.parse_expr`` is built on ``eval``, so the answer
# strings handed to it are untrusted code. Building the namespace from
# ``sympy.__dict__`` (the previous approach) was NOT safe: a module dict carries
# ``__builtins__``, so ``{"__builtins__": {}}`` was overwritten again and the
# parser could reach ``__import__`` through attribute traversal
# (``Symbol.__new__.__globals__['__builtins__']['__import__']('os')`` executed
# arbitrary commands). Two independent layers now prevent that:
#   1. the namespace is an explicit allowlist of pure-math SymPy names only,
#      with ``__builtins__`` pinned empty (no modules, no callables that can
#      touch the outside world);
#   2. a token-level guard rejects dunder names, blocked builtins, attribute
#      access (``.``) and f-strings before anything is compiled.
_SYMPY_ALLOWED_NAMES = frozenset(
    {
        # Names sympy's own parser machinery emits for numbers / symbols.
        "Symbol",
        "Function",
        "Integer",
        "Float",
        "Rational",
        # Operators injected by EvaluateFalseTransformer (evaluate=False).
        "Add",
        "Mul",
        "Pow",
        "Or",
        "And",
        "Not",
        "Ne",
        "Lt",
        "Le",
        "Gt",
        "Ge",
        "Eq",
        # Functions wrapped by EvaluateFalseTransformer.
        "Abs",
        "im",
        "re",
        "sign",
        "arg",
        "conjugate",
        "acos",
        "acot",
        "acsc",
        "asec",
        "asin",
        "atan",
        "acosh",
        "acoth",
        "acsch",
        "asech",
        "asinh",
        "atanh",
        "cos",
        "cot",
        "csc",
        "sec",
        "sin",
        "tan",
        "cosh",
        "coth",
        "csch",
        "sech",
        "sinh",
        "tanh",
        "exp",
        "ln",
        "log",
        "sqrt",
        "cbrt",
        # Constants and arithmetic helpers answers commonly need.
        "pi",
        "E",
        "I",
        "oo",
        "zoo",
        "nan",
        "factorial",
        "binomial",
        "gcd",
        "lcm",
        "floor",
        "ceiling",
        "Min",
        "Max",
        "root",
    }
)

# Names that must never survive into the parsed expression. Dunder names are
# rejected structurally (any ``__*`` / ``*__`` token) — this list catches the
# remaining builtins that are not dunder but still escape the sandbox.
_SYMPY_BLOCKED_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "bytearray",
        "bytes",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "hasattr",
        "help",
        "id",
        "input",
        "iter",
        "lambda",
        "locals",
        "memoryview",
        "next",
        "object",
        "open",
        "print",
        "quit",
        "setattr",
        "super",
        "type",
        "vars",
    }
)

_SYMPY_NAMESPACE: dict[str, object] | None = None
_SYMPY_TRANSFORMATIONS: tuple[object, ...] | None = None


def _reject_unsafe_sympy_tokens(
    tokens: list[tuple[int, str]], local_dict: dict, global_dict: dict
) -> list[tuple[int, str]]:
    """SymPy token transformation that refuses anything but pure mathematics.

    Runs first in the transformation chain, so it inspects exactly the tokens
    the model produced (before ``auto_symbol`` rewrites them).

    Note what this does NOT defend against: unbounded *computation*. A payload
    like ``factorial(10**7)`` is legal mathematics and passes every check
    above, but takes effectively forever to evaluate.
    """
    for token_type, token_value in tokens:
        if token_type == tokenize.NAME:
            if token_value.startswith("__") or token_value.endswith("__"):
                raise ValueError(f"dunder name rejected: {token_value}")
            if token_value in _SYMPY_BLOCKED_NAMES:
                raise ValueError(f"blocked name: {token_value}")
        elif token_type == tokenize.OP and token_value == ".":
            # Attribute access is the only route from an allowlisted object to
            # ``__globals__`` / ``__subclasses__`` / ``__builtins__``.
            raise ValueError("attribute access rejected")
        elif token_type == tokenize.STRING and token_value[:1] in ("f", "F"):
            # f-strings are evaluated as code and are tokenised as one opaque
            # string in 3.12+, so the checks above would never see inside.
            raise ValueError("f-string rejected")
    return tokens


def _sympy_parse_namespace() -> dict[str, object]:
    """Lazily build (and return a copy of) the allowlisted parse namespace."""
    global _SYMPY_NAMESPACE
    if _SYMPY_NAMESPACE is None:
        import sympy

        namespace: dict[str, object] = {"__builtins__": {}}
        for name in sorted(_SYMPY_ALLOWED_NAMES):
            obj = getattr(sympy, name, None)
            if obj is not None:
                namespace[name] = obj
        _SYMPY_NAMESPACE = namespace
    # parse_expr mutates the mapping it is handed (auto_symbol records neutral
    # definitions in it), so hand out a copy and keep the original pristine.
    return dict(_SYMPY_NAMESPACE)


def _sympy_transformations() -> tuple[object, ...]:
    """Return the cached transformation chain, guard first."""
    global _SYMPY_TRANSFORMATIONS
    if _SYMPY_TRANSFORMATIONS is None:
        from sympy.parsing.sympy_parser import standard_transformations

        _SYMPY_TRANSFORMATIONS = (_reject_unsafe_sympy_tokens,) + tuple(standard_transformations)
    return _SYMPY_TRANSFORMATIONS


def _symbolic_equivalent(pred: str, gold: str) -> bool:
    """True when ``pred`` and ``gold`` denote the same mathematical value.

    Parses both sides with ``evaluate=False`` (so nothing is simplified until
    we ask for it) inside the allowlisted namespace, then proves the
    difference is zero — symbolically when either side has free symbols,
    numerically to 20 digits otherwise. Any failure at all (parse error,
    guard rejection, overflow) returns False rather than raising: a hostile or
    malformed answer must never be able to break scoring.
    """
    if not pred or not gold or len(pred) > 120 or len(gold) > 120:
        return False
    # Cheap structural gate: dunder escapes cannot survive this, and it
    # short-circuits hostile payloads before any parsing work happens.
    if "__" in pred or "__" in gold:
        return False
    try:
        import sympy
        from sympy.parsing.sympy_parser import parse_expr

        transformations = _sympy_transformations()
        gp = parse_expr(
            _latex_to_sympy(gold),
            evaluate=False,
            global_dict=_sympy_parse_namespace(),
            transformations=transformations,
        )
        pp = parse_expr(
            _latex_to_sympy(pred),
            evaluate=False,
            global_dict=_sympy_parse_namespace(),
            transformations=transformations,
        )
        free = gp.free_symbols | pp.free_symbols
        if free:
            return bool(sympy.simplify(gp - pp) == 0)
        if sympy.simplify(gp - pp) == 0:
            return True
        diff = complex(sympy.N(gp - pp, 20))
        scale = max(1.0, abs(complex(sympy.N(gp, 20))))
        return abs(diff) <= 1e-9 * scale
    except Exception:
        return False


# A bare numeric literal, scientific notation included: "42", "-3.5", "1e-05",
# "5.07E1". Anything that is not *entirely* a number returns None, so a LaTeX
# gold such as "2\pi" or "\frac{3}{5}" is never reduced to a stray digit.
_PLAIN_NUMBER_RE = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")


def _parse_numeric_literal(text: str) -> float | None:
    """Parse an answer that is a plain number, honouring scientific notation.

    Falls back to :func:`_extract_sci_number` for the LaTeX form
    (``1.5 \\times 10^{-6}``). That helper only fires on an explicit
    mantissa+exponent pair, so symbolic golds keep falling through to the
    symbolic comparison instead of being truncated to a number.
    """
    if not text:
        return None
    stripped = text.strip().replace(",", "")
    if not stripped:
        return None
    if _PLAIN_NUMBER_RE.fullmatch(stripped):
        try:
            return float(stripped)
        except ValueError:
            return None
    sci = _extract_sci_number(stripped)
    if sci is not None:
        try:
            return float(sci)
        except ValueError:
            return None
    return None


def _numeric_answer_matches(pred: float, gold: float) -> bool:
    """Numeric comparison that stays meaningful at every magnitude.

    The historical window was a flat ``< 1e-6``. That is fine for ordinary
    answers but meaningless once scientific notation is accepted: a gold of
    ``1e-9`` would have matched ``5e-9`` (a 400% error). Below ``1e-3`` the
    window therefore switches to a relative one (1e-6 relative, 1e-9 absolute
    floor); at or above it the existing behaviour is unchanged.
    """
    if not (math.isfinite(pred) and math.isfinite(gold)):
        return False
    diff = abs(pred - gold)
    if diff > 1e-6:
        return False
    if abs(gold) < 1e-3:
        return diff <= max(1e-9, 1e-6 * abs(gold))
    return True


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
