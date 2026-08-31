"""Code-execution benchmarks (HumanEval, MBPP, BigCodeBench, SciCode).

Responsibility
--------------
Ask for a Python implementation and grade it by actually running the dataset's
own tests inside the sandbox — never by string comparison.

Invariants
----------
* **Execution is opt-in and fails closed.** ``allow_execution`` is threaded
  from ``settings.allow_unsafe_code_execution`` and enforced *inside* the
  sandbox, so even a direct ``evaluate()`` call cannot run model code by
  accident. With the flag off every response scores 0.0.
* **Scores are 1.0 / 0.0** — the tests either all pass or they do not.
* **Ungradeable tasks are dropped before sampling**, not after. Every
  ``row_filter`` here checks that the dataset's own reference solution passes
  the sandbox AST scan; a task whose canonical solution is blocked would score
  0 no matter what the model does, so leaving it in would silently deflate the
  score and make ``num_samples`` a lie.
* Only these four need ``_strip_code_blocks``; the prose around a code block is
  never executed.
"""

from __future__ import annotations

import re
import textwrap

from rich.console import Console

from ..sandbox import execute_sandboxed, scan_code
from .base import BenchmarkBase
from .text_utils import _strip_code_blocks

__all__ = [
    "BigCodeBenchBenchmark",
    "BigCodeBenchHardBenchmark",
    "HumanEvalBenchmark",
    "HumanEvalPlusBenchmark",
    "MBPPBenchmark",
    "MBPPPlusBenchmark",
    "SciCodeBenchmark",
    "_bigcodebench_gradeable",
    "_canonical_solution_gradeable",
    "_execute_code",
    "_execute_code_with_details",
]

console = Console()


def _canonical_solution_gradeable(code: str | None) -> bool:
    """True iff a dataset's reference solution passes the sandbox AST scan.

    Used as a pre-sampling ``row_filter`` for code-execution benchmarks so we
    never ask a model to solve a task whose own canonical solution the sandbox
    would reject (e.g. a forced ``import subprocess``). Such rows are
    ungradeable by construction — every correct answer scores 0 — so excluding
    them BEFORE sampling keeps ``num_samples`` an honest count of passable tasks
    instead of silently deflating the score. File-I/O, ``os``/``shutil``, and
    loopback-network tasks are NOT excluded: the runtime confinement shim
    (sandbox_child.py) makes those safe, so their solutions scan clean.

    ``code`` may be an indented function-body fragment (HumanEval/MBPP store the
    body only), so it is dedented before scanning.
    """
    if not code or not str(code).strip():
        return True  # nothing to scan -> don't drop on missing reference code
    return not scan_code(textwrap.dedent(str(code)))


def _bigcodebench_gradeable(raw: dict) -> bool:
    """BigCodeBench ships the imports + signature in ``code_prompt`` and the
    reference *body* in ``canonical_solution``; the model is given code_prompt
    and its completion is executed with code_prompt's header prepended. A task
    is therefore passable only if that FULL reconstructed solution scans clean —
    scanning the body alone would miss a blocked import forced by the preamble
    (e.g. ``import subprocess``/``import psutil``), which the model can never
    avoid emitting."""
    prompt = str(raw.get("code_prompt") or "")
    header = prompt.split("\ndef ", 1)[0] if "\ndef " in prompt else prompt
    body = textwrap.dedent(str(raw.get("canonical_solution") or ""))
    full = (header + "\n" + body).strip()
    if not full:
        return True
    return not scan_code(full)


def _execute_code(
    untrusted_code: str, trusted_code: str, timeout: int, *, allow_execution: bool = False
) -> bool:
    """Run model-generated code + trusted test harness in the sandbox.

    ``allow_execution`` is the opt-in gate, threaded from
    ``settings.allow_unsafe_code_execution``. It is enforced INSIDE the sandbox
    (``execute_sandboxed`` fails closed when False), so even a direct
    ``evaluate()`` call cannot run model code by accident. The untrusted
    portion is AST-scanned first; on Windows the child is additionally confined
    by a Job Object, and it always runs with a scrubbed env in a throwaway dir.
    """
    ok, violations = execute_sandboxed(
        untrusted_code, trusted_code, timeout, allow_execution=allow_execution
    )
    if violations:
        console.print(f"[yellow]Sandbox rejected generated code: {violations[0]}[/yellow]")
    return ok


def _execute_code_with_details(
    untrusted_code: str, trusted_code: str, timeout: int, *, allow_execution: bool = False
) -> tuple[bool, str]:
    """Run sandboxed code execution and return (passed, detailed_log_message)."""
    ok, violations = execute_sandboxed(
        untrusted_code, trusted_code, timeout, allow_execution=allow_execution
    )
    if not ok:
        if violations:
            reason = f"Sandbox test execution failed: {'; '.join(violations)}"
        else:
            reason = "Sandbox execution failed: unit tests or assertions failed."
        console.print(f"[yellow]{reason}[/yellow]")
        return False, reason
    return True, "Sandboxed execution succeeded. All assertions and unit tests passed cleanly."


# ---------------------------------------------------------------------------
# HumanEval — code execution against built-in unit tests
# ---------------------------------------------------------------------------


class HumanEvalBenchmark(BenchmarkBase):
    """HumanEval: complete one function, graded by the dataset's own tests.

    Scoring contract: the response is reduced to code
    (:func:`_strip_code_blocks`). If it already opens with ``def ``, the
    dataset's import/helper header is re-attached; otherwise the full prompt is
    prepended (models often emit only a body). 1.0 iff the dataset's ``test``
    passes in the sandbox, else 0.0.
    """

    name = "humaneval"
    display_name = "HumanEval"
    requires_code_execution = True

    def row_filter(self, raw: dict) -> bool:
        # Drop tasks whose reference solution the sandbox would reject (e.g.
        # HumanEval/160 uses eval()), so every sampled task is passable.
        return _canonical_solution_gradeable(raw.get("canonical_solution"))

    def format_prompt(self, q: dict) -> str:
        return (
            "Complete the following Python function. "
            "Return ONLY the complete function code (including the def line). "
            "No explanations, no markdown code blocks.\n\n"
            f"{q['prompt']}"
        )

    def ground_truth_for_judge(self, q: dict) -> str:
        parts = []
        if q.get("canonical_solution"):
            parts.append(f"Canonical Reference Solution:\n{q['canonical_solution']}")
        if q.get("test"):
            parts.append(f"Test Cases / Assertions:\n{q['test']}")
        return "\n\n".join(parts) if parts else str(q.get("prompt", ""))

    def evaluate_detailed(self, q: dict, response: str) -> dict:
        code = _strip_code_blocks(response)
        header = q["prompt"].split("\ndef ", 1)[0] if "\ndef " in q["prompt"] else ""
        if code.lstrip().startswith("def "):
            full_code = header + "\n" + code if header.strip() else code
        else:
            full_code = q["prompt"] + "\n" + code
        ok, judge_log = _execute_code_with_details(
            full_code,
            q["test"],
            self.settings.code_exec_timeout,
            allow_execution=self.settings.allow_unsafe_code_execution,
        )
        score = 1.0 if ok else 0.0
        return {
            "score": score,
            "expected_answer": q.get("test", "Unit test assertions"),
            "extracted_answer": code,
            "judge_response": judge_log,
        }


# ---------------------------------------------------------------------------
# MBPP — code execution against assert-based tests
# ---------------------------------------------------------------------------


class MBPPBenchmark(BenchmarkBase):
    """MBPP: write a named function, graded by the dataset's assert statements.

    Scoring contract: the response is reduced to code and run with the row's
    ``test_imports`` + ``test_list`` appended as the trusted harness. 1.0 iff
    every assertion passes, else 0.0. The function must use the exact name
    demanded by the prompt — that requirement is stated in the prompt, not
    enforced by the verifier.
    """

    name = "mbpp"
    display_name = "MBPP"
    requires_code_execution = True

    def row_filter(self, raw: dict) -> bool:
        # Drop tasks whose reference solution the sandbox would reject (e.g.
        # MBPP/596 imports sys), so every sampled task is passable.
        return _canonical_solution_gradeable(raw.get("code"))

    def format_prompt(self, q: dict) -> str:
        prompt = q.get("prompt") or q.get("text", "")
        code = q.get("code", "")
        m = re.search(r"def\s+(\w+)\s*\(([^)]*)\)", code)
        if m:
            sig = f"def {m.group(1)}({m.group(2)}):"
            return (
                "Write a Python function to solve the following problem. "
                "Return ONLY the code, no explanations, no markdown code blocks.\n"
                f"Your function MUST be named exactly `{m.group(1)}`.\n\n"
                f"{prompt}\n\n"
                f"Function signature:\n{sig}"
            )
        return (
            "Write a Python function to solve the following problem. "
            "Return ONLY the code, no explanations, no markdown code blocks.\n\n"
            f"{prompt}"
        )

    def ground_truth_for_judge(self, q: dict) -> str:
        parts = []
        if q.get("code"):
            parts.append(f"Canonical Reference Code:\n{q['code']}")
        if q.get("test_list"):
            tests_str = (
                "\n".join(q["test_list"]) if isinstance(q["test_list"], list) else str(q["test_list"])
            )
            parts.append(f"Test Cases:\n{tests_str}")
        return "\n\n".join(parts) if parts else str(q.get("text", ""))

    def evaluate_detailed(self, q: dict, response: str) -> dict:
        code = _strip_code_blocks(response)
        imports = "\n".join(q.get("test_imports", []))
        tests = "\n".join(q.get("test_list", []))
        trusted = "\n\n".join(p for p in [imports, tests] if p.strip())
        ok, judge_log = _execute_code_with_details(
            code,
            trusted,
            self.settings.code_exec_timeout,
            allow_execution=self.settings.allow_unsafe_code_execution,
        )
        score = 1.0 if ok else 0.0
        return {
            "score": score,
            "expected_answer": tests or "Assert tests",
            "extracted_answer": code,
            "judge_response": judge_log,
        }


# ---------------------------------------------------------------------------
# BigCodeBench — practical Python with real libraries, unittest verification
# ---------------------------------------------------------------------------

# Appended to the dataset's ``test`` so a unittest.TestCase actually runs.
# ``sys.exit`` is the contract with the sandbox: a non-zero exit means failure.
_UNITTEST_RUNNER = (
    "\n\nimport sys, unittest\n"
    "suite = unittest.TestLoader().loadTestsFromTestCase(TestCases)\n"
    "result = unittest.TextTestRunner(verbosity=0).run(suite)\n"
    "sys.exit(0 if result.wasSuccessful() else 1)\n"
)


class BigCodeBenchBenchmark(BenchmarkBase):
    """BigCodeBench: practical Python tasks graded by the dataset's TestCases.

    Scoring contract: the response is reduced to code and run against the
    row's ``test`` (a ``unittest.TestCase``) with :data:`_UNITTEST_RUNNER`
    appended. 1.0 iff the unittest run is successful, else 0.0.
    """

    name = "bigcodebench"
    display_name = "BigCodeBench"
    requires_code_execution = True

    def row_filter(self, raw: dict) -> bool:
        # Drop tasks whose FULL reference solution (forced code_prompt header +
        # body) the sandbox would reject even with the runtime confinement shim
        # — i.e. tasks that force an unconfineable import like subprocess/psutil/
        # sys. File-I/O, os/shutil, and loopback-network tasks scan clean and
        # stay in the pool.
        return _bigcodebench_gradeable(raw)

    def format_prompt(self, q: dict) -> str:
        entry = q.get("entry_point", "task_func")
        prompt = q.get("instruct_prompt") or q.get("complete_prompt", "")
        return (
            f"Write a Python function named `{entry}` to solve the following task. "
            "Return ONLY the code (including any needed imports). "
            "No explanations, no markdown code blocks.\n\n"
            f"{prompt}"
        )

    def ground_truth_for_judge(self, q: dict) -> str:
        parts = []
        if q.get("instruct_prompt") or q.get("complete_prompt"):
            parts.append(f"Prompt / Spec:\n{q.get('instruct_prompt') or q.get('complete_prompt')}")
        if q.get("canonical_solution"):
            parts.append(f"Canonical Reference Solution:\n{q['canonical_solution']}")
        if q.get("test"):
            parts.append(f"Unit Tests / TestCases:\n{q['test']}")
        return "\n\n".join(parts) if parts else "N/A"

    def evaluate_detailed(self, q: dict, response: str) -> dict:
        code = _strip_code_blocks(response)
        test = q.get("test", "")
        ok, judge_log = _execute_code_with_details(
            code,
            test + _UNITTEST_RUNNER,
            self.settings.code_exec_timeout,
            allow_execution=self.settings.allow_unsafe_code_execution,
        )
        score = 1.0 if ok else 0.0
        return {
            "score": score,
            "expected_answer": test or "Unittest cases",
            "extracted_answer": code,
            "judge_response": judge_log,
        }


# ---------------------------------------------------------------------------
# EvalPlus / hard variants — same verifier, different dataset rows
# ---------------------------------------------------------------------------


class HumanEvalPlusBenchmark(HumanEvalBenchmark):
    """HumanEval+ — HumanEval with EvalPlus's augmented test suite."""

    name = "humanevalplus"
    display_name = "HumanEval+"


class MBPPPlusBenchmark(MBPPBenchmark):
    """MBPP+ — MBPP with EvalPlus's augmented test suite."""

    name = "mbppplus"
    display_name = "MBPP+"


class BigCodeBenchHardBenchmark(BigCodeBenchBenchmark):
    """BigCodeBench-Hard — the complex-library subset of BigCodeBench."""

    name = "bigcodebench_hard"
    display_name = "BigCodeBench-Hard"


# ---------------------------------------------------------------------------
# SciCode — scientific Python programming problem solving
# ---------------------------------------------------------------------------


class SciCodeBenchmark(BenchmarkBase):
    """SciCode: implement the required function signatures for a science task.

    Scoring contract: the response is reduced to code and run with the row's
    ``required_dependencies`` and ``general_tests`` as the trusted harness.
    1.0 iff every test passes in the sandbox, else 0.0.
    """

    name = "scicode"
    display_name = "SciCode"
    requires_code_execution = True

    def format_prompt(self, q: dict) -> str:
        desc = q.get("problem_description_main") or q.get("prompt", "")
        background = q.get("problem_background_main") or ""
        deps = q.get("required_dependencies", "")
        deps_str = "\n".join(deps) if isinstance(deps, list) else str(deps)

        skeleton = q.get("skeleton") or ""
        if not skeleton:
            headers = []
            for step in q.get("sub_steps", []) or []:
                if isinstance(step, dict):
                    hdr = step.get("function_header") or ""
                    if hdr:
                        headers.append(hdr)
            if headers:
                skeleton = "\n".join(headers)

        parts = [
            "Write a Python script to solve the following scientific problem.",
            "Return ONLY the complete Python code (including imports). "
            "Implement the functions with the exact names and signatures shown. "
            "No explanations, no markdown code blocks.",
            "",
        ]
        if deps_str.strip():
            parts.append(f"Required dependencies:\n{deps_str}\n")
        if background.strip():
            parts.append(f"Background:\n{background}\n")
        parts.append(str(desc))
        if skeleton.strip():
            parts.append(f"\nYou must implement exactly these function signatures:\n{skeleton}")
        return "\n".join(parts)

    def ground_truth_for_judge(self, q: dict) -> str:
        parts = []
        if q.get("required_dependencies"):
            deps = q["required_dependencies"]
            deps_str = "\n".join(deps) if isinstance(deps, list) else str(deps)
            parts.append(f"Required Dependencies:\n{deps_str}")
        if q.get("skeleton"):
            parts.append(f"Expected Function Skeletons:\n{q['skeleton']}")
        if q.get("general_tests"):
            tests = q["general_tests"]
            tests_str = "\n\n".join(tests) if isinstance(tests, list) else str(tests)
            parts.append(f"General Tests:\n{tests_str}")
        return "\n\n".join(parts) if parts else "Scientific code tests"

    def evaluate(self, q: dict, response: str) -> float:
        code = _strip_code_blocks(response)
        deps = q.get("required_dependencies", "")
        deps_str = "\n".join(deps) if isinstance(deps, list) else str(deps)
        tests = q.get("general_tests", "")
        tests_str = "\n\n".join(tests) if isinstance(tests, list) else str(tests)

        trusted = "\n\n".join(p for p in [deps_str, tests_str] if p.strip())
        return (
            1.0
            if _execute_code(
                code,
                trusted,
                self.settings.code_exec_timeout,
                allow_execution=self.settings.allow_unsafe_code_execution,
            )
            else 0.0
        )
