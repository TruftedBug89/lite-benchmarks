"""Math evaluation subpackage: LaTeX parsing, SymPy verification, and evaluators."""

from __future__ import annotations

from .evaluators import (
    AIMEBenchmark,
    GSM8KBenchmark,
    MATH500Benchmark,
    SciBenchBenchmark,
)
from .parsing import (
    _PLAIN_NUMBER_RE,
    _latex_to_sympy,
    _normalize_latex,
    _numeric_answer_matches,
    _parse_numeric_literal,
)
from .symbolic import (
    _SYMPY_ALLOWED_NAMES,
    _SYMPY_BLOCKED_NAMES,
    _SYMPY_NAMESPACE,
    _SYMPY_TRANSFORMATIONS,
    _reject_unsafe_sympy_tokens,
    _symbolic_equivalent,
    _sympy_parse_namespace,
    _sympy_transformations,
)

__all__ = [
    "AIMEBenchmark",
    "GSM8KBenchmark",
    "MATH500Benchmark",
    "SciBenchBenchmark",
    "_PLAIN_NUMBER_RE",
    "_SYMPY_ALLOWED_NAMES",
    "_SYMPY_BLOCKED_NAMES",
    "_SYMPY_NAMESPACE",
    "_SYMPY_TRANSFORMATIONS",
    "_latex_to_sympy",
    "_normalize_latex",
    "_numeric_answer_matches",
    "_parse_numeric_literal",
    "_reject_unsafe_sympy_tokens",
    "_symbolic_equivalent",
    "_sympy_parse_namespace",
    "_sympy_transformations",
]
