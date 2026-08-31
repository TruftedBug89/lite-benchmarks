"""The abstract contract every benchmark implements.

Responsibility
--------------
Hold the shared lifecycle of a benchmark: loading and filtering dataset rows,
formatting the prompt shown to the model, and turning a model response into a
score. Subclasses supply the dataset-specific parts.

Invariants
----------
* **Deterministic by default.** ``evaluate_detailed`` resolves to the
  programmatic ``evaluate`` verifier. LLM-as-judge scoring is strictly opt-in
  via ``uses_judge = True`` because it is non-deterministic, costs money per
  question, and must never silently replace a programmatic grader.
* **One row in, one float out.** ``evaluate`` always returns 0.0 or 1.0; there
  is no partial credit at this layer.
* **Filtering happens before sampling.** ``row_filter`` runs over the FULL
  dataset so ``num_samples`` stays an honest count of gradeable tasks.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod

from ..config import BenchmarkConfig, Settings
from ..datasets import load_questions

__all__ = ["BenchmarkBase", "load_questions"]


def _resolve_load_questions():
    """Return the dataset loader to use, looked up on the public package.

    Why the indirection: ``BenchmarkBase.load`` logically belongs to
    ``lite_bench.benchmarks``, and callers/tests inject a fake dataset by
    monkeypatching ``lite_bench.benchmarks.load_questions``. A plain
    ``from ..datasets import load_questions`` here would bind a second, private
    name that such a patch could never reach, silently breaking the injection.
    Resolving through the package namespace keeps one authoritative name.
    The fallback covers the (unlikely) case of this module being imported
    directly, before the package finishes initialising.
    """
    package = sys.modules.get(__package__)
    return getattr(package, "load_questions", None) or load_questions


class BenchmarkBase(ABC):
    """Base class for a benchmark: loads rows, formats prompts, scores answers."""

    name: str = ""
    display_name: str = ""
    requires_code_execution = False
    # LLM-as-judge scoring is strictly opt-in. The default evaluation path is
    # the deterministic evaluate() verifier so scores are reproducible and
    # never depend on (or pay for) a judge model. A subclass that genuinely
    # needs the judge must set ``uses_judge = True`` explicitly.
    uses_judge = False

    def __init__(self, config: BenchmarkConfig, settings: Settings):
        self.config = config
        self.settings = settings
        self._questions: list[dict] | None = None
        self._filter_stats: dict | None = None

    @property
    def excluded_count(self) -> int:
        """Number of dataset rows dropped by ``row_filter`` before sampling."""
        return int((self._filter_stats or {}).get("excluded", 0))

    def exclusion_note(self) -> str | None:
        """Human-readable note about pre-sampling exclusions, or None if none."""
        n = self.excluded_count
        if not n:
            return None
        return (
            f"{self.display_name or self.name}: excluded {n} ungradeable task(s) "
            "before sampling (reference solution requires sandbox-blocked "
            "constructs, e.g. subprocess/psutil/sys); the graded pool is passable by construction."
        )

    def prepare(self, raw: dict) -> dict:
        """Hook to normalize/prepare a raw question dict once upon loading."""
        return dict(raw)

    def row_filter(self, raw: dict) -> bool:
        """Optional predicate applied to the FULL dataset before sampling.

        Override to restrict sampling to a subset (e.g. SuperGPQA's "hard"
        rows) so ``num_samples`` is the true sample size. Default keeps all rows.
        """
        return True

    def load(self) -> list[dict]:
        """Load (once), prepare and filter this benchmark's questions."""
        if self._questions is None:
            # Only pass a filter when a subclass actually overrides row_filter,
            # so unrestricted benchmarks skip the full-dataset scan. The cache
            # key uses the class qualname (stable per benchmark), never the
            # bound method's id().
            rf = None if type(self).row_filter is BenchmarkBase.row_filter else self.row_filter
            stats: dict | None = {} if rf is not None else None
            raw_qs = _resolve_load_questions()(
                self.config,
                self.settings,
                row_filter=rf,
                filter_stats=stats,
                bench_key=type(self).__qualname__,
            )
            self._filter_stats = stats
            prepared = [self.prepare(q) for q in raw_qs]
            self._questions = [q for q in prepared if not q.get("_skip", False)]
        return self._questions

    @abstractmethod
    def format_prompt(self, question: dict) -> str: ...

    def ground_truth_for_judge(self, question: dict) -> str:
        """Return the formatted ground truth / criteria string for the LLM judge."""
        return str(
            question.get("gold_letter")
            or question.get("canonical_solution")
            or question.get("test")
            or question.get("answer")
            or question.get("target")
            or question.get("solution")
            or "N/A"
        )

    def evaluate_detailed(self, question: dict, response: str) -> dict:
        """Detailed evaluation. Default: wrap the deterministic ``evaluate()``
        verifier. The LLM judge is only used when a subclass opts in via
        ``uses_judge = True`` — it is non-deterministic, costs money per
        question, and must never silently replace a programmatic grader."""
        if self.uses_judge:
            return self._judge_evaluate_detailed(question, response)
        score = float(self.evaluate(question, response))
        expected = str(
            question.get("gold_letter")
            or question.get("answer_letter")
            or question.get("answer")
            or question.get("answer_number")
            or question.get("target")
            or "N/A"
        )
        return {
            "score": score,
            "expected_answer": expected,
            "extracted_answer": "N/A",
            "judge_response": f"Deterministic verifier ({self.name}): score {score}",
        }

    def _judge_evaluate_detailed(self, question: dict, response: str) -> dict:
        """Opt-in LLM-judge path (``uses_judge = True``)."""
        from ..llm_verifier import GLOBAL_JUDGE

        prompt = self.format_prompt(question)
        ground_truth = self.ground_truth_for_judge(question)

        judge_res = GLOBAL_JUDGE.verify(
            bench_name=self.name,
            prompt=prompt,
            candidate_response=response,
            ground_truth=ground_truth,
        )
        return {
            "score": judge_res.score,
            "expected_answer": ground_truth,
            "extracted_answer": judge_res.extracted_answer,
            "judge_response": f"[{judge_res.provider_used}] {judge_res.judge_response} | {judge_res.reasoning}",
            "is_correct": judge_res.is_correct,
            "eval_time_ms": judge_res.time_ms,
            "judge_input_tokens": judge_res.input_tokens,
            "judge_output_tokens": judge_res.output_tokens,
            "judge_total_tokens": judge_res.total_tokens,
            "judge_used": True,
        }

    def evaluate(self, question: dict, response: str) -> float:
        """Return 1.0 for a correct answer and 0.0 otherwise."""
        res = self.evaluate_detailed(question, response)
        return float(res.get("score", 0.0))
