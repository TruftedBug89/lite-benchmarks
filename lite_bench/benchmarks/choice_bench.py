"""Multiple-choice benchmarks: GPQA, ARC, MMLU-Pro, SuperGPQA.

Responsibility
--------------
Render a question plus its shuffled options and grade the single letter the
model answers with.

Invariants
----------
* **Scoring is exact letter equality, no partial credit.** All four benchmarks
  funnel through :func:`_extract_letter`, so extraction never happens twice in
  two different ways.
* **Option order is shuffled deterministically**, seeded from
  ``settings.seed`` + the question text, so a re-run reproduces the same
  prompt and the same gold letter. The gold is tracked through the shuffle
  mapping rather than by looking the answer text back up, because a distractor
  can be textually identical to the correct option.
* **Ungradeable rows are dropped, not zeroed.** A row with a missing gold, or a
  gold letter outside the option range, is marked ``_skip`` during ``prepare``
  so it never enters the sample; scoring it would permanently poll the pool
  with a 0.
"""

from __future__ import annotations

import json
import random
import re

from .base import BenchmarkBase
from .text_utils import _extract_letter

__all__ = [
    "ARCBenchmark",
    "GPQABenchmark",
    "MMLUProBenchmark",
    "SuperGPQABenchmark",
]

_LETTERS = "ABCDEFGHIJ"


def _shuffled_choices(raw_choices: list[str], seed_key: str) -> tuple[list[str], str]:
    """Shuffle answer choices deterministically and report the gold slot.

    Returns ``(options, gold_letter)``. The gold letter comes from the shuffle
    mapping — NOT from ``options.index(correct_text)`` — because a distractor
    may be textually identical to the correct answer, in which case ``.index()``
    would pin the wrong slot and permanently mislabel the row.
    """
    rng = random.Random(seed_key)
    indices = list(range(len(raw_choices)))
    rng.shuffle(indices)
    options = [raw_choices[i] for i in indices]
    return options, chr(65 + indices.index(0))


def _options_block(options: list[str]) -> str:
    """Render ``A. ...`` lines, capped at the ten letters this project uses."""
    return "\n".join(
        f"{_LETTERS[i]}. {o}" for i, o in enumerate(options) if i < len(_LETTERS)
    )


# ---------------------------------------------------------------------------
# GPQA Diamond — graduate-level science multiple choice (community mirror)
# ---------------------------------------------------------------------------


class GPQABenchmark(BenchmarkBase):
    """GPQA Diamond: 4-option graduate science questions.

    Scoring contract: extract the model's answer letter and compare it to the
    gold letter for exact equality. Rows whose gold cannot be recovered from
    either supported schema are dropped at load time (see module docstring).
    """

    name = "gpqa"
    display_name = "GPQA Diamond"

    def prepare(self, raw: dict) -> dict:
        q = raw
        question_text = q.get("question") or q.get("Question", "")
        options = q.get("options") or q.get("choices")
        gold_letter = None

        # The original Idavidrein/gpqa exposes "Correct Answer" / "Incorrect
        # Answer N" columns; the nichenshun/gpqa_diamond mirror instead packs the
        # answer choices into a JSON-encoded `metadata` string. Support both so
        # the option-shuffle + gold-letter logic works on either schema.
        meta = q.get("metadata")
        if not options and isinstance(meta, str) and meta.strip():
            try:
                meta_d = json.loads(meta)
            except (json.JSONDecodeError, TypeError):
                meta_d = None
            if isinstance(meta_d, dict) and meta_d.get("Correct Answer"):
                correct = meta_d.get("Correct Answer", "")
                raw_choices = [
                    correct,
                    meta_d.get("Incorrect Answer 1", ""),
                    meta_d.get("Incorrect Answer 2", ""),
                    meta_d.get("Incorrect Answer 3", ""),
                ]
                if correct and all(raw_choices):
                    options, gold_letter = _shuffled_choices(
                        raw_choices, f"{self.settings.seed}:{question_text}"
                    )

        if not options and "Correct Answer" in q:
            raw_choices = [
                q["Correct Answer"],
                q.get("Incorrect Answer 1", ""),
                q.get("Incorrect Answer 2", ""),
                q.get("Incorrect Answer 3", ""),
            ]
            options, gold_letter = _shuffled_choices(
                raw_choices, f"{self.settings.seed}:{question_text}"
            )

        if not gold_letter:
            solution = str(q.get("solution") or q.get("answer") or "")
            m = re.search(r"[Aa]nswer:\s*([A-Da-d])", solution)
            if m:
                gold_letter = m.group(1).upper()
            elif solution.strip().upper() in {"A", "B", "C", "D"}:
                gold_letter = solution.strip().upper()

        q["options"] = options
        q["gold_letter"] = gold_letter
        if not gold_letter:
            # No recoverable gold answer -> ungradeable; drop rather than score 0.
            q["_skip"] = True
        return q

    def format_prompt(self, q: dict) -> str:
        if "options" not in q or q.get("options") is None:
            q = self.prepare(q)
        question = q.get("question") or q.get("Question", "")
        options = q.get("options")

        if options and isinstance(options, list):
            opts_str = _options_block(options)
            return (
                "Answer the following graduate-level science question.\n\n"
                f"{question}\n\n{opts_str}\n\n"
                "Reply with ONLY the letter (A, B, C, or D) of the correct answer. "
                "State your final answer letter clearly at the end."
            )

        return (
            "Answer the following graduate-level science question.\n\n"
            f"{question}\n\n"
            "Reply with ONLY the letter (A, B, C, or D) of the correct answer. "
            "State your final answer letter clearly at the end."
        )

    def ground_truth_for_judge(self, q: dict) -> str:
        gold = q.get("gold_letter")
        if not gold:
            q = self.prepare(q)
            gold = q.get("gold_letter")
        opts = q.get("options", [])
        opts_str = _options_block(opts) if opts else ""
        return f"Correct Answer Option: {gold}\nOptions:\n{opts_str}"

    def evaluate(self, q: dict, response: str) -> float:
        gold = q.get("gold_letter")
        if not gold:
            q = self.prepare(q)
            gold = q.get("gold_letter")
        if not gold:
            return 0.0
        pred = _extract_letter(response, {"A", "B", "C", "D"})
        return 1.0 if pred == gold else 0.0

    def evaluate_detailed(self, q: dict, response: str) -> dict:
        gold = q.get("gold_letter")
        if not gold:
            q = self.prepare(q)
            gold = q.get("gold_letter")
        if not gold:
            return {
                "score": 0.0,
                "expected_answer": "N/A",
                "extracted_answer": "None",
                "judge_response": "Gold answer letter missing.",
            }
        pred = _extract_letter(response, {"A", "B", "C", "D"})
        score = 1.0 if pred == gold else 0.0
        verdict = "MATCHED (Correct answer)" if score == 1.0 else "MISMATCHED (Incorrect answer)"
        return {
            "score": score,
            "expected_answer": str(gold),
            "extracted_answer": str(pred or "None"),
            "judge_response": (
                f"Multiple Choice Verifier: Extracted '{pred or 'None'}', "
                f"Expected target is '{gold}'. {verdict}"
            ),
        }


# ---------------------------------------------------------------------------
# ARC-Challenge — grade-school science multiple choice
# ---------------------------------------------------------------------------


def _arc_gold_letter(q: dict) -> str | None:
    """Gold option letter for an ARC row, or None when the answer key is unknown.

    ARC labels need not be "A".."D" (they are sometimes "1".."4"), so the gold
    is the *position* of ``answerKey`` within the label list, not the key text.
    """
    labels = q["choices"]["label"]
    try:
        return chr(65 + labels.index(q["answerKey"]))
    except ValueError:
        return None


class ARCBenchmark(BenchmarkBase):
    """ARC-Challenge: grade-school science multiple choice.

    Scoring contract: the model's extracted letter must equal the letter at the
    position of ``answerKey`` in ``choices.label``. An unknown answer key scores
    0.0 (there is nothing to compare against).
    """

    name = "arc"
    display_name = "ARC-Challenge"

    def format_prompt(self, q: dict) -> str:
        texts = q["choices"]["text"]
        options = "\n".join(f"{chr(65 + i)}. {t}" for i, t in enumerate(texts))
        return (
            f"Question: {q['question']}\n{options}\n\n"
            "Reply with ONLY the letter of the correct answer."
        )

    def ground_truth_for_judge(self, q: dict) -> str:
        texts = q["choices"]["text"]
        answer_key = q["answerKey"]
        gold = _arc_gold_letter(q) or str(answer_key)
        opts_str = "\n".join(f"{chr(65 + i)}. {t}" for i, t in enumerate(texts))
        return f"Correct Option: {gold} (Key: {answer_key})\nOptions:\n{opts_str}"

    def evaluate(self, q: dict, response: str) -> float:
        gold = _arc_gold_letter(q)
        if gold is None:
            return 0.0
        valid = {chr(65 + i) for i in range(len(q["choices"]["label"]))}
        pred = _extract_letter(response, valid)
        return 1.0 if pred == gold else 0.0

    def evaluate_detailed(self, q: dict, response: str) -> dict:
        labels = q["choices"]["label"]
        answer_key = q["answerKey"]
        gold = _arc_gold_letter(q) or str(answer_key)
        valid = {chr(65 + i) for i in range(len(labels))}
        pred = _extract_letter(response, valid)
        score = 1.0 if pred == gold else 0.0
        verdict = "MATCHED (Correct answer)" if score == 1.0 else "MISMATCHED (Incorrect answer)"
        return {
            "score": score,
            "expected_answer": str(gold),
            "extracted_answer": str(pred or "None"),
            "judge_response": (
                f"ARC Verifier: Extracted '{pred or 'None'}', "
                f"Expected target is '{gold}'. {verdict}"
            ),
        }


# ---------------------------------------------------------------------------
# MMLU-Pro — 10-choice multiple choice
# ---------------------------------------------------------------------------


def _mmlu_pro_answer_index(q: dict) -> int | None:
    """Resolve an MMLU-Pro gold answer to a 0-based option index, or None.

    Both schemas occur in the wild: an integer index, a digit string, or a bare
    letter A-J. Returns None for anything unrecognisable so the caller can drop
    the row instead of guessing.
    """
    ans_raw = q.get("answer")
    if ans_raw is None:
        ans_raw = q.get("answer_index")
    if isinstance(ans_raw, int):
        return ans_raw
    s = str(ans_raw).strip()
    if s.isdigit():
        return int(s)
    if len(s) == 1 and s.upper() in _LETTERS:
        return ord(s.upper()) - 65
    return None


def _mmlu_pro_gold_letter(q: dict) -> str:
    """Gold option letter for an MMLU-Pro row.

    An unresolvable gold is returned upper-cased as-is rather than raising, so
    it simply fails to match (scoring 0.0) instead of crashing a run.
    """
    idx = _mmlu_pro_answer_index(q)
    if idx is not None:
        return chr(65 + idx)
    ans_raw = q.get("answer")
    if ans_raw is None:
        ans_raw = q.get("answer_index")
    return str(ans_raw).strip().upper()


class MMLUProBenchmark(BenchmarkBase):
    """MMLU-Pro: up to 10 options across many subjects.

    Scoring contract: the model's extracted letter must equal the gold letter
    derived from ``answer``/``answer_index``. Rows whose gold is missing or
    beyond the option count are dropped at load time.
    """

    name = "mmlu_pro"
    display_name = "MMLU-Pro"

    def prepare(self, raw: dict) -> dict:
        q = raw
        # Drop rows whose gold answer is missing or out of range for the options;
        # they can never be graded and would otherwise silently score 0.
        idx = _mmlu_pro_answer_index(q)
        if idx is None or not (0 <= idx < len(q.get("options") or [])):
            q["_skip"] = True
        return q

    def format_prompt(self, q: dict) -> str:
        options = q["options"]
        opts = "\n".join(f"{_LETTERS[i]}. {o}" for i, o in enumerate(options))
        category = q.get("category", "")
        header = f"Subject: {category}\n\n" if category else ""
        return (
            f"{header}Question: {q['question']}\n{opts}\n\n"
            f"Reply with ONLY the letter ({_LETTERS[0]}-{_LETTERS[len(options) - 1]}) "
            "of the correct answer. "
            "State your final answer letter clearly at the end."
        )

    def ground_truth_for_judge(self, q: dict) -> str:
        gold = _mmlu_pro_gold_letter(q)
        opts_str = _options_block(q.get("options", []))
        return f"Correct Option: {gold}\nOptions:\n{opts_str}"

    def evaluate(self, q: dict, response: str) -> float:
        gold = _mmlu_pro_gold_letter(q)
        n = len(q.get("options", [])) or 10
        pred = _extract_letter(response, {chr(65 + i) for i in range(n)})
        return 1.0 if pred == gold else 0.0

    def evaluate_detailed(self, q: dict, response: str) -> dict:
        gold = _mmlu_pro_gold_letter(q)
        n = len(q.get("options", [])) or 10
        pred = _extract_letter(response, {chr(65 + i) for i in range(n)})
        score = 1.0 if pred == gold else 0.0
        verdict = "MATCHED (Correct answer)" if score == 1.0 else "MISMATCHED (Incorrect answer)"
        return {
            "score": score,
            "expected_answer": str(gold),
            "extracted_answer": str(pred or "None"),
            "judge_response": (
                f"MMLU-Pro Choice Verifier: Extracted '{pred or 'None'}', "
                f"Expected target is '{gold}'. {verdict}"
            ),
        }


# ---------------------------------------------------------------------------
# SuperGPQA — scaled graduate-level multiple choice (hard subset)
# ---------------------------------------------------------------------------


class SuperGPQABenchmark(BenchmarkBase):
    """SuperGPQA: the "hard" subset of a scaled 10-option science benchmark.

    Scoring contract: the model's extracted letter must equal ``gold_letter``.
    Only rows whose ``difficulty`` is exactly "hard" are sampled, and rows whose
    gold letter exceeds the option count are dropped like MMLU-Pro's.
    """

    name = "supergpqa"
    display_name = "SuperGPQA"

    def row_filter(self, raw: dict) -> bool:
        return str(raw.get("difficulty", "")).strip().lower() == "hard"

    def prepare(self, raw: dict) -> dict:
        q = raw
        diff = str(q.get("difficulty", "")).strip().lower()
        if diff != "hard":
            q["_skip"] = True
            return q

        options = q.get("options") or q.get("choices")
        if not options:
            opts = []
            for code in range(65, 75):
                letter = chr(code)
                val = (
                    q.get(f"option_{letter.lower()}")
                    or q.get(f"option_{letter}")
                    or q.get(letter)
                )
                if val:
                    opts.append(val)
            options = opts

        gold_letter = str(
            q.get("answer_letter") or q.get("answer") or q.get("gold") or ""
        ).strip().upper()
        q["options"] = options or []
        q["gold_letter"] = gold_letter
        # A gold letter beyond the option count (e.g. "J" with 3 options) is
        # ungradeable — scoring it would poll the pool with a permanent 0, so
        # drop it from the sample like MMLU-Pro's out-of-range gold handling.
        n_opts = len(q["options"]) or 10
        valid = {chr(65 + i) for i in range(min(n_opts, 10))}
        if gold_letter and gold_letter not in valid:
            q["_skip"] = True
        return q

    def format_prompt(self, q: dict) -> str:
        if "options" not in q or q.get("options") is None:
            q = self.prepare(q)
        question = q.get("question") or q.get("Question", "")
        options = q.get("options", [])

        if options and isinstance(options, list):
            opts_str = _options_block(options)
            max_letter = _LETTERS[min(len(options), len(_LETTERS)) - 1]
            return (
                "Answer the following graduate-level multiple-choice question.\n\n"
                f"{question}\n\n{opts_str}\n\n"
                f"Reply with ONLY the letter (A-{max_letter}) of the correct answer. "
                "State your final answer letter clearly at the end."
            )

        return (
            "Answer the following graduate-level multiple-choice question.\n\n"
            f"{question}\n\n"
            "Reply with ONLY the letter of the correct answer. "
            "State your final answer letter clearly at the end."
        )

    def ground_truth_for_judge(self, q: dict) -> str:
        return f"Correct Option Letter: {q.get('gold_letter')}"

    def evaluate(self, q: dict, response: str) -> float:
        gold = q.get("gold_letter")
        if not gold:
            q = self.prepare(q)
            gold = q.get("gold_letter")
        if not gold:
            return 0.0

        n_opts = len(q.get("options", [])) or 10
        valid = {chr(65 + i) for i in range(min(n_opts, 10))}
        pred = _extract_letter(response, valid)
        return 1.0 if pred == gold else 0.0
