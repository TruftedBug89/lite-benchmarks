"""LaTeX normalization, regex parsing, and magnitude-aware float comparisons.

Responsibility
--------------
Normalize LaTeX math expressions, translate LaTeX syntax to SymPy-compatible
syntax, parse plain/scientific numeric literals, and perform magnitude-aware
floating point comparisons.
"""

from __future__ import annotations

import math
import re

from ..text_utils import _extract_sci_number

__all__ = [
    "_PLAIN_NUMBER_RE",
    "_latex_to_sympy",
    "_normalize_latex",
    "_numeric_answer_matches",
    "_parse_numeric_literal",
]

_PLAIN_NUMBER_RE = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")


_ARC_MAP: dict[str, str] = {
    r"\arcsin": "asin",
    r"\arccos": "acos",
    r"\arctan": "atan",
    r"\arcsec": "asec",
    r"\arccsc": "acsc",
    r"\arccot": "acot",
    r"\asin": "asin",
    r"\acos": "acos",
    r"\atan": "atan",
    r"\asec": "asec",
    r"\acsc": "acsc",
    r"\acot": "acot",
    r"\arcsinh": "asinh",
    r"\arccosh": "acosh",
    r"\arctanh": "atanh",
    r"\arcsech": "asech",
    r"\arccsch": "acsch",
    r"\arccoth": "acoth",
    r"\asinh": "asinh",
    r"\acosh": "acosh",
    r"\atanh": "atanh",
    r"\asech": "asech",
    r"\acsch": "acsch",
    r"\acoth": "acoth",
}

_FUNC_PATTERN = (
    r"(?:sin|cos|tan|sec|csc|cot|sinh|cosh|tanh|sech|csch|coth|ln|log|exp|"
    r"asin|acos|atan|asec|acsc|acot)"
)


def _normalize_latex(s: str) -> str:
    """Canonicalise a LaTeX answer so equal forms compare equal.

    Drops cosmetic differences only: surrounding ``$``, all whitespace,
    ``\\tfrac``/``\\dfrac``/``\\cfrac`` vs ``\\frac``, ``\\left``/``\\right``, font
    commands, spacing macros, ``\\circ`` (degrees) and a trailing period.
    It must NOT change meaning — e.g. ``2\\pi`` stays distinguishable from
    ``2``, which is what keeps the numeric fallback honest.
    """
    s = s.strip()
    s = s.strip("$")
    s = re.sub(r"\s+", "", s)
    s = s.replace(r"\tfrac", r"\frac").replace(r"\dfrac", r"\frac").replace(r"\cfrac", r"\frac")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\mathrm", "").replace(r"\mathbf", "").replace(r"\text", "")
    for sp in (r"\,", r"\!", r"\;", r"\:", r"\ "):
        s = s.replace(sp, "")
    s = s.replace(r"\circ", "")
    s = s.rstrip(".")
    return s


def _latex_to_sympy(s: str) -> str:
    """Translate the LaTeX subset MATH answers use into SymPy syntax.

    A regex rewriter that translates fractions, square roots, power braces,
    constants, trigonometric functions, and multiplication into pure SymPy expressions.
    """
    t = s.strip()
    t = t.strip("$")
    t = t.replace(r"\tfrac", r"\frac").replace(r"\dfrac", r"\frac").replace(r"\cfrac", r"\frac")
    t = t.replace(r"\left", "").replace(r"\right", "")
    t = t.replace(r"\mathrm", "").replace(r"\mathbf", "").replace(r"\text", "")
    for sp in (r"\,", r"\!", r"\;", r"\:", r"\ "):
        t = t.replace(sp, "")
    t = t.replace(r"\circ", "")

    for _ in range(8):
        t_prev = t
        t = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", t)
        t = re.sub(r"\\sqrt\[([^{}]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", t)
        t = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", t)
        t = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", t)
        if t == t_prev:
            break

    for k, v in _ARC_MAP.items():
        t = t.replace(k, v)

    # Trigonometric/transcendental powers: e.g. \sin^2(x) -> (sin(x))**2
    t = re.sub(r"\\?(" + _FUNC_PATTERN + r")\s*\*\*\((\d+)\)\s*\(([^()]+)\)", r"(\1(\3)**(\2))", t)
    t = re.sub(r"\\?(" + _FUNC_PATTERN + r")\s*\*\*\((\d+)\)\s*\{([^{}]+)\}", r"(\1(\3)**(\2))", t)
    t = re.sub(
        r"\\?(" + _FUNC_PATTERN + r")\s*\*\*\((\d+)\)\s*([A-Za-z])(?![A-Za-z])",
        r"(\1(\3)**(\2))",
        t,
    )
    t = re.sub(r"\\?(" + _FUNC_PATTERN + r")\s*\^\{([^{}]+)\}\s*\(([^()]+)\)", r"(\1(\3)**(\2))", t)
    t = re.sub(r"\\?(" + _FUNC_PATTERN + r")\s*\^\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1(\3)**(\2))", t)
    t = re.sub(
        r"\\?(" + _FUNC_PATTERN + r")\s*\^\{([^{}]+)\}\s*([A-Za-z])(?![A-Za-z])",
        r"(\1(\3)**(\2))",
        t,
    )
    t = re.sub(r"\\?(" + _FUNC_PATTERN + r")\s*\^([A-Za-z\d])\s*\(([^()]+)\)", r"(\1(\3)**\2)", t)
    t = re.sub(r"\\?(" + _FUNC_PATTERN + r")\s*\^([A-Za-z\d])\s*\{([^{}]+)\}", r"(\1(\3)**\2)", t)
    t = re.sub(
        r"\\?(" + _FUNC_PATTERN + r")\s*\^([A-Za-z\d])\s*([A-Za-z])(?![A-Za-z])",
        r"(\1(\3)**\2)",
        t,
    )

    # Functions with curly braces: e.g. \sin{x} -> sin(x)
    t = re.sub(r"\\?(" + _FUNC_PATTERN + r")\s*\{([^{}]+)\}", r"\1(\2)", t)

    # Convert function macro backslashes (\sin -> sin) and standard symbols
    t = re.sub(r"\\(" + _FUNC_PATTERN + r")\b", r"\1", t)
    t = t.replace(r"\pi", "pi")
    t = t.replace(r"\theta", "theta")
    t = t.replace(r"\cdot", "*").replace(r"\times", "*")
    t = t.replace("^", "**")

    # Implicit multiplication: protect scientific notation numbers (1e-9, 1E-9, 1.5e-6)
    t = re.sub(r"(\d)(?!(?:[eE][+-]?\d))([A-Za-z(])", r"\1*\2", t)
    t = re.sub(r"\)(\d)", r")*\1", t)
    t = re.sub(r"\)([A-Za-z(])", r")*\1", t)
    return t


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
