"""Mechanical regression tests for the invariants listed in ``AGENTS.md``.

These exist so that a future change (or a future agent) cannot silently weaken
a security or scoring guarantee without a test failing. Every test here is
hermetic: no network, no model calls, no dataset downloads, no wall-clock
dependence, no writes outside ``tmp_path``.

If one of these fails, the correct response is almost never to change the test
— it is to restore the invariant.
"""

from __future__ import annotations

import importlib
import io
import json
import math
import re
import tokenize

import pytest

from lite_bench import benchmarks as bench_pkg
from lite_bench.benchmarks import (
    MATH500Benchmark,
    _bigcodebench_gradeable,
    _canonical_solution_gradeable,
    _reject_unsafe_sympy_tokens,
    _symbolic_equivalent,
    _sympy_parse_namespace,
    _sympy_transformations,
)
from lite_bench.config import BenchmarkConfig, Config, Settings
from lite_bench.datasets import _filter_fingerprint
from lite_bench.results_store import _sanitize_json, save_results
from lite_bench.sandbox import _BLOCKED_BUILTINS, _BLOCKED_MODULES, scan_code

# Modules whose whole purpose is escaping the interpreter. No runtime
# confinement can make these safe, so they must stay on the AST blocklist.
DANGEROUS_MODULES = (
    "subprocess",
    "multiprocessing",
    "ctypes",
    "importlib",
    "pickle",
    "psutil",
    "sys",
)

# Reflection / dynamic-execution builtins: the route from an allowlisted object
# to ``__globals__`` / ``__subclasses__`` / the import machinery.
REFLECTION_BUILTINS = (
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
)

# Names other modules and tests import from ``lite_bench.benchmarks``. The
# package was split out of a single module; this guards the re-exports.
EXPECTED_PUBLIC_NAMES = (
    "BENCHMARK_CLASSES",
    "create_benchmark",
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
    # Passable-task prefiltering (num_samples must stay honest)
    "_canonical_solution_gradeable",
    "_bigcodebench_gradeable",
    # Extraction / scoring helpers
    "_clean_latex",
    "_extract_boxed",
    "_extract_letter",
    "_extract_number",
    "_normalize_latex",
    # Sandbox entry points re-exported for compatibility
    "execute_sandboxed",
    "scan_code",
)

BENCHMARK_SUBMODULES = (
    "base",
    "choice_bench",
    "code_bench",
    "math_scoring",
    "qa_bench",
    "registry",
    "text_utils",
)

# The payload from the audit that used to reach ``parse_expr`` and execute.
HOSTILE_SYMPY_PAYLOAD = "__import__('os').system('id')"


def _tokenize(source: str) -> list[tuple[int, str]]:
    """Tokenize the way sympy does: ``(type, string)`` 2-tuples.

    Stdlib ``tokenize`` yields 5-field ``TokenInfo`` records, which is *not*
    what the parser hands to a transformation.
    """
    return [
        (tok.type, tok.string)
        for tok in tokenize.generate_tokens(io.StringIO(source).readline)
    ]


# ---------------------------------------------------------------------------
# 1. Sandbox AST blocklist
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module", DANGEROUS_MODULES)
def test_dangerous_module_is_on_the_ast_blocklist(module):
    """Removing a dangerous module from ``_BLOCKED_MODULES`` is a security
    regression, not a refactoring."""
    assert module in _BLOCKED_MODULES


@pytest.mark.parametrize("module", DANGEROUS_MODULES)
def test_scan_rejects_dangerous_module_imports(module):
    assert scan_code(f"import {module}"), f"`import {module}` was allowed through the scan"
    assert scan_code(f"from {module} import x"), f"`from {module} import x` was allowed"


@pytest.mark.parametrize("builtin", REFLECTION_BUILTINS)
def test_scan_rejects_reflection_builtins(builtin):
    assert builtin in _BLOCKED_BUILTINS
    assert scan_code(f"r = {builtin}(x)"), f"call to blocked builtin {builtin}() was allowed"


def test_scan_rejects_dunder_escape_crawl():
    """``().__class__.__base__.__subclasses__()`` and friends must not parse."""
    assert scan_code("s = ().__class__.__base__.__subclasses__()")
    assert scan_code("f = (lambda: 0).__globals__")


# ---------------------------------------------------------------------------
# 2. SymPy guard (math answers are untrusted input)
# ---------------------------------------------------------------------------


def test_sympy_token_guard_rejects_hostile_payload():
    with pytest.raises(ValueError, match="dunder"):
        _reject_unsafe_sympy_tokens(_tokenize(HOSTILE_SYMPY_PAYLOAD), {}, {})


def test_sympy_token_guard_rejects_attribute_access():
    with pytest.raises(ValueError, match="attribute access"):
        _reject_unsafe_sympy_tokens(_tokenize("Symbol('x').__class__"), {}, {})


def test_sympy_parse_rejects_hostile_payload():
    """End-to-end: the guard must run first in the real transformation chain."""
    from sympy.parsing.sympy_parser import parse_expr

    with pytest.raises(ValueError):
        parse_expr(
            HOSTILE_SYMPY_PAYLOAD,
            evaluate=False,
            global_dict=_sympy_parse_namespace(),
            transformations=_sympy_transformations(),
        )


def test_symbolic_equivalent_never_executes_hostile_payload():
    assert _symbolic_equivalent(HOSTILE_SYMPY_PAYLOAD, "1") is False
    # Sanity check that the guard did not disable legitimate comparison.
    assert _symbolic_equivalent("2", "2") is True


def test_math500_scores_hostile_boxed_answer_zero():
    bench = MATH500Benchmark(
        BenchmarkConfig(name="math_500", enabled=True, dataset="HuggingFaceH4/MATH-500", num_samples=1),
        Settings(code_exec_timeout=5),
    )
    hostile = rf"\boxed{{{HOSTILE_SYMPY_PAYLOAD}}}"
    assert bench.evaluate({"answer": "1"}, hostile) == 0.0
    assert bench.evaluate({"answer": "1"}, r"\boxed{1}") == 1.0  # control


# ---------------------------------------------------------------------------
# 3. Passable-task prefiltering (num_samples must stay an honest count)
# ---------------------------------------------------------------------------


def test_prefilter_drops_tasks_the_sandbox_would_reject():
    assert _canonical_solution_gradeable("def f():\n    return 1\n") is True
    assert _canonical_solution_gradeable("import subprocess\ndef f():\n    return 1\n") is False
    assert _canonical_solution_gradeable(None) is True  # missing reference code is not a drop


def test_bigcodebench_prefilter_scans_header_and_body():
    gradeable = {"code_prompt": "import math\n\ndef task(x):\n    pass", "canonical_solution": "return math.sqrt(x)"}
    ungradeable = {
        "code_prompt": "import subprocess\n\ndef task(x):\n    pass",
        "canonical_solution": "return subprocess.run(x)",
    }
    assert _bigcodebench_gradeable(gradeable) is True
    assert _bigcodebench_gradeable(ungradeable) is False


# ---------------------------------------------------------------------------
# 4. Serialized JSON must be strict RFC 8259
# ---------------------------------------------------------------------------


def test_sanitize_json_replaces_non_finite_values():
    cleaned = _sanitize_json(
        {
            "score": float("nan"),
            "nested": [float("inf")],
            "tuple": (float("-inf"), 1.0),
            "keep": 1.5,
        }
    )
    assert cleaned["score"] is None
    assert cleaned["nested"] == [None]
    assert cleaned["tuple"] == [None, 1.0]
    assert cleaned["keep"] == 1.5
    assert not any(isinstance(v, float) and (math.isnan(v) or math.isinf(v)) for v in cleaned.values())


def test_saved_results_contain_no_non_finite_tokens(tmp_path):
    """A non-finite float anywhere in a result makes ``latest.json``
    unparseable by the browser's ``JSON.parse`` for every model at once."""
    results = {
        "Model A": {
            "math_500": {
                "score": float("nan"),
                "total_cost_usd": float("inf"),
                "input_tokens": 10,
                "output_tokens": 20,
            }
        }
    }
    path = save_results(results, Config(settings=Settings()), results_dir=str(tmp_path / "results"))
    text = open(path, encoding="utf-8").read()

    assert not re.search(r"\bNaN\b|\bInfinity\b|\b-Infinity\b", text)
    json.loads(text)  # strict parsers must accept it


# ---------------------------------------------------------------------------
# 5. Dataset cache keys must distinguish row filters
# ---------------------------------------------------------------------------


def test_row_filter_fingerprint_differs_per_predicate():
    """Two benchmarks sharing a dataset must never be served each other's
    questions just because both filters are named ``<lambda>``."""
    keep_even = lambda row: row["n"] % 2 == 0  # noqa: E731
    keep_big = lambda row: row["n"] > 10  # noqa: E731

    assert _filter_fingerprint(keep_even) != _filter_fingerprint(keep_big)


def test_row_filter_fingerprint_is_stable_for_the_same_predicate():
    """Textually identical predicates must share one cache entry — the digest
    covers bytecode and constants, deliberately not ``co_firstlineno``."""
    keep_even = lambda row: row["n"] % 2 == 0  # noqa: E731
    same_predicate_other_line = lambda row: row["n"] % 2 == 0  # noqa: E731

    assert _filter_fingerprint(keep_even) == _filter_fingerprint(same_predicate_other_line)


# ---------------------------------------------------------------------------
# 6. The benchmarks package must keep re-exporting everything
# ---------------------------------------------------------------------------


def test_benchmarks_package_exports_expected_public_names():
    missing = [name for name in EXPECTED_PUBLIC_NAMES if not hasattr(bench_pkg, name)]
    assert not missing, f"lite_bench.benchmarks no longer exports: {missing}"


def test_benchmarks_package_declares_no_missing_names():
    missing = [name for name in bench_pkg.__all__ if not hasattr(bench_pkg, name)]
    assert not missing, f"lite_bench.benchmarks.__all__ advertises missing names: {missing}"


@pytest.mark.parametrize("submodule", BENCHMARK_SUBMODULES)
def test_benchmarks_package_reexports_submodule_public_names(submodule):
    module = importlib.import_module(f"lite_bench.benchmarks.{submodule}")
    missing = [name for name in getattr(module, "__all__", []) if not hasattr(bench_pkg, name)]
    assert not missing, f"lite_bench.benchmarks dropped re-export(s) from {submodule}: {missing}"
