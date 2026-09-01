"""Backward-compatible facade for math scoring, parsing, and benchmarks.

This module re-exports all symbols from `lite_bench.benchmarks.math`.
"""

from __future__ import annotations

from .math import (
    _PLAIN_NUMBER_RE,
    _SYMPY_ALLOWED_NAMES,
    _SYMPY_BLOCKED_NAMES,
    _SYMPY_NAMESPACE,
    _SYMPY_TRANSFORMATIONS,
    AIMEBenchmark,
    GSM8KBenchmark,
    MATH500Benchmark,
    SciBenchBenchmark,
    _latex_to_sympy,
    _normalize_latex,
    _numeric_answer_matches,
    _parse_numeric_literal,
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
