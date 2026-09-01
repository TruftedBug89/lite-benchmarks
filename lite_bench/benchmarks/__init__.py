"""Benchmark implementations using real datasets with built-in verification.

This package is the decomposed form of the former single-file
``lite_bench/benchmarks.py``. Everything importable from that module is still
importable from here, with identical semantics — the split is navigational only.

Layout
------
``base``
    :class:`BenchmarkBase` — the shared load / prompt / score lifecycle.
``text_utils``
    Pure extraction helpers: ``\\boxed{}``, numbers, option letters.
``math``
    Numeric + symbolic comparison and the math benchmarks (GSM8K, SciBench,
    AIME, MATH-500). Also owns the SymPy sandbox guards.
``code_bench``
    Sandbox-executed benchmarks (HumanEval, MBPP, BigCodeBench, SciCode).
``choice_bench``
    Multiple-choice benchmarks (GPQA, ARC, MMLU-Pro, SuperGPQA).
``qa_bench``
    Instruction-following and tool-use benchmarks (IFEval, Tau-Bench).
``registry``
    ``BenchmarkRegistry``, ``REGISTRY``, ``BENCHMARK_CLASSES``, and :func:`create_benchmark`.

Invariants
----------
* **Determinism.** No scoring path may use randomness, wall-clock time or I/O
  beyond the (sandboxed) execution of a dataset's own tests. A run must be
  replayable.
* **Deterministic grading by default.** ``evaluate_detailed`` resolves to the
  programmatic verifier unless a class sets ``uses_judge = True``.
* **Model output is untrusted.** It is parsed, never trusted; see
  ``math`` for why the SymPy namespace is an allowlist.

Note on the ``_SYMPY_*`` cache globals: they are read through
``_sympy_parse_namespace()`` / ``_sympy_transformations()``. Rebinding the name
here would not clear the submodule's cache — use the accessor functions.
"""

from __future__ import annotations

# Re-exported because the original single-file module exposed them at module
# level (incidental imports other code may have relied on).
from ..config import BenchmarkConfig, Settings
from ..datasets import load_questions
from ..ifeval_verifiers import verify_all
from ..sandbox import execute_sandboxed, scan_code
from .base import BenchmarkBase
from .choice_bench import (
    _LETTERS,
    ARCBenchmark,
    GPQABenchmark,
    MMLUProBenchmark,
    SuperGPQABenchmark,
    _arc_gold_letter,
    _mmlu_pro_answer_index,
    _mmlu_pro_gold_letter,
    _options_block,
    _shuffled_choices,
)
from .code_bench import (
    _UNITTEST_RUNNER,
    BigCodeBenchBenchmark,
    BigCodeBenchHardBenchmark,
    HumanEvalBenchmark,
    HumanEvalPlusBenchmark,
    MBPPBenchmark,
    MBPPPlusBenchmark,
    SciCodeBenchmark,
    _bigcodebench_gradeable,
    _canonical_solution_gradeable,
    _execute_code,
    _execute_code_with_details,
    console,
)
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
from .qa_bench import (
    TAU_ARGUMENT_MISMATCH,
    TAU_INVALID_ARGUMENTS,
    TAU_NO_TOOL_CALL,
    TAU_TEXT_MATCH,
    TAU_TEXT_MISMATCH,
    TAU_TOOL_CALL_MATCH,
    TAU_UNGRADEABLE,
    TAU_WRONG_TOOL,
    IFEvalBenchmark,
    TauBenchBenchmark,
    _coerce_tool_arguments,
    _extract_tool_json,
    _norm_arg_value,
    _tau_tool_call_verdict,
)
from .registry import (
    BENCHMARK_CLASSES,
    REGISTRY,
    BenchmarkRegistry,
    BenchmarkSpec,
    create_benchmark,
    get_benchmark_class,
    get_benchmark_spec,
    list_benchmarks,
    register_benchmark,
)
from .text_utils import (
    _NEGATION_HINTS,
    _PRONOUN_I,
    _candidate_letter_matches,
    _candidate_letters,
    _clean_latex,
    _extract_boxed,
    _extract_letter,
    _extract_number,
    _extract_sci_number,
    _negation_before,
    _strip_code_blocks,
)

__all__ = [
    # Registry / factory
    "BENCHMARK_CLASSES",
    "REGISTRY",
    "BenchmarkRegistry",
    "BenchmarkSpec",
    "create_benchmark",
    "get_benchmark_class",
    "get_benchmark_spec",
    "list_benchmarks",
    "register_benchmark",
    # Base class
    "BenchmarkBase",
    # Benchmarks
    "AIMEBenchmark",
    "ARCBenchmark",
    "BigCodeBenchBenchmark",
    "BigCodeBenchHardBenchmark",
    "GPQABenchmark",
    "GSM8KBenchmark",
    "HumanEvalBenchmark",
    "HumanEvalPlusBenchmark",
    "IFEvalBenchmark",
    "MATH500Benchmark",
    "MBPPBenchmark",
    "MBPPPlusBenchmark",
    "MMLUProBenchmark",
    "SciBenchBenchmark",
    "SciCodeBenchmark",
    "SuperGPQABenchmark",
    "TauBenchBenchmark",
    # Text extraction helpers
    "_clean_latex",
    "_strip_code_blocks",
    "_extract_boxed",
    "_extract_sci_number",
    "_extract_number",
    "_extract_letter",
    "_candidate_letters",
    "_candidate_letter_matches",
    "_negation_before",
    "_NEGATION_HINTS",
    "_PRONOUN_I",
    # Code-execution helpers
    "_canonical_solution_gradeable",
    "_bigcodebench_gradeable",
    "_execute_code",
    "_execute_code_with_details",
    "_UNITTEST_RUNNER",
    # Math / symbolic helpers
    "_normalize_latex",
    "_latex_to_sympy",
    "_symbolic_equivalent",
    "_parse_numeric_literal",
    "_numeric_answer_matches",
    "_PLAIN_NUMBER_RE",
    "_reject_unsafe_sympy_tokens",
    "_sympy_parse_namespace",
    "_sympy_transformations",
    "_SYMPY_ALLOWED_NAMES",
    "_SYMPY_BLOCKED_NAMES",
    "_SYMPY_NAMESPACE",
    "_SYMPY_TRANSFORMATIONS",
    # Multiple-choice helpers
    "_LETTERS",
    "_shuffled_choices",
    "_options_block",
    "_arc_gold_letter",
    "_mmlu_pro_answer_index",
    "_mmlu_pro_gold_letter",
    # Tool-use helpers
    "_extract_tool_json",
    "_norm_arg_value",
    "_coerce_tool_arguments",
    "_tau_tool_call_verdict",
    "TAU_UNGRADEABLE",
    "TAU_NO_TOOL_CALL",
    "TAU_WRONG_TOOL",
    "TAU_INVALID_ARGUMENTS",
    "TAU_ARGUMENT_MISMATCH",
    "TAU_TOOL_CALL_MATCH",
    "TAU_TEXT_MATCH",
    "TAU_TEXT_MISMATCH",
    # Incidental module-level names kept for import compatibility
    "load_questions",
    "BenchmarkConfig",
    "Settings",
    "verify_all",
    "execute_sandboxed",
    "scan_code",
    "console",
]
