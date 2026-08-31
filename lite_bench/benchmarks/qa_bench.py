"""Instruction-following and agentic tool-use benchmarks: IFEval, Tau-Bench.

Responsibility
--------------
Score responses that are not a number and not a letter: a body of text that
must satisfy instruction constraints (IFEval), or a JSON tool call that must
match the expected call (Tau-Bench).

Invariants
----------
* **IFEval is all-or-nothing.** Every instruction in ``instruction_id_list``
  must pass; one violation scores 0.0. There is no per-rule partial credit.
* **A malformed tool call is never rewarded.** Tau-Bench scores 1.0 only for a
  call whose name matches AND whose arguments normalise to exactly the gold
  arguments. In particular a corrupt ``arguments`` value must NOT be collapsed
  to ``{}`` — that used to turn any malformed call into a 1.0 whenever the gold
  tool took no arguments.
* **Both failure modes stay distinguishable.** "No tool was called" and "a tool
  was called wrongly" both score 0.0, so the reason travels alongside the score
  in the ``TAU_*`` verdict codes rather than being flattened into a float.
"""

from __future__ import annotations

import json

from ..ifeval_verifiers import verify_all
from .base import BenchmarkBase

__all__ = [
    "IFEvalBenchmark",
    "TAU_ARGUMENT_MISMATCH",
    "TAU_INVALID_ARGUMENTS",
    "TAU_NO_TOOL_CALL",
    "TAU_TEXT_MATCH",
    "TAU_TEXT_MISMATCH",
    "TAU_TOOL_CALL_MATCH",
    "TAU_UNGRADEABLE",
    "TAU_WRONG_TOOL",
    "TauBenchBenchmark",
    "_coerce_tool_arguments",
    "_extract_tool_json",
    "_norm_arg_value",
    "_tau_tool_call_verdict",
]


# ---------------------------------------------------------------------------
# IFEval — programmatic instruction verifiers
# ---------------------------------------------------------------------------


class IFEvalBenchmark(BenchmarkBase):
    """IFEval: satisfy every verifiable instruction in the prompt.

    Scoring contract: 1.0 iff ``verify_all`` passes for the whole
    ``instruction_id_list`` with its per-rule ``kwargs``; 0.0 otherwise,
    including when a row somehow carries no instructions.
    """

    name = "ifeval"
    display_name = "IFEval"

    def format_prompt(self, q: dict) -> str:
        return q["prompt"]

    def ground_truth_for_judge(self, q: dict) -> str:
        ids = q.get("instruction_id_list", [])
        kwargs = q.get("kwargs", [])
        return (
            f"Instruction Rules to Verify ({len(ids)} rules):\n"
            f"Rules: {', '.join(ids)}\n"
            f"Rule Constraints & Arguments: {json.dumps(kwargs, ensure_ascii=False)}"
        )

    def evaluate(self, q: dict, response: str) -> float:
        ids = q.get("instruction_id_list", [])
        kwargs = q.get("kwargs", [])
        if not ids:
            return 0.0
        return 1.0 if verify_all(ids, response, kwargs) else 0.0

    def evaluate_detailed(self, q: dict, response: str) -> dict:
        ids = q.get("instruction_id_list", [])
        kwargs = q.get("kwargs", [])
        if not ids:
            return {
                "score": 0.0,
                "expected_answer": "No instruction rules",
                "extracted_answer": "N/A",
                "judge_response": "Instruction list empty.",
            }
        passed = verify_all(ids, response, kwargs)
        score = 1.0 if passed else 0.0
        rules_str = f"IFEval Rules ({len(ids)}): {', '.join(ids)}"
        if passed:
            verdict = "PASS (All instruction rules satisfied)"
        else:
            verdict = "FAIL (One or more instruction constraints violated)"
        return {
            "score": score,
            "expected_answer": rules_str,
            "extracted_answer": response[:150] + ("..." if len(response) > 150 else ""),
            "judge_response": (
                f"IFEval Rule Verifier: Checked {len(ids)} rule constraints. Result: {verdict}"
            ),
        }


# ---------------------------------------------------------------------------
# Tau-Bench — agentic tool use and multi-turn workflow
# ---------------------------------------------------------------------------


def _extract_tool_json(response: str) -> dict | None:
    """Return the response's first plausible tool-call JSON object.

    Brace-matched spans are preferred over a naive regex so that nested objects
    inside ``arguments`` do not truncate the outer call. A span carrying
    ``name``/``function``/``arguments`` wins; otherwise the first object is
    returned so the caller can still report a wrong/missing tool.
    """
    spans: list[str] = []
    depth = 0
    start = None
    for i, ch in enumerate(response):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    spans.append(response[start : i + 1])
                    start = None

    parsed: list[dict] = []
    for span in spans:
        try:
            obj = json.loads(span)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            parsed.append(obj)
    for obj in parsed:
        if "name" in obj or "function" in obj or "arguments" in obj:
            return obj
    return parsed[0] if parsed else None


def _norm_arg_value(v: object) -> str:
    """Normalise one argument value for comparison.

    Numeric-looking values are compared numerically (so ``1`` and ``"1.0"``
    agree) and everything else is compared as a lower-cased string, because
    tool arguments arrive as both JSON scalars and JSON-encoded strings.
    """
    s = str(v).strip().lower()
    try:
        return repr(float(s))
    except ValueError:
        return s


# Verdict codes for :func:`_tau_tool_call_verdict`. Both "the model never called
# a tool" and "the model called a tool badly" score 0.0, but they are different
# failures, so the reason travels next to the score instead of being flattened
# into a bare float.
TAU_UNGRADEABLE = "ungradeable"
TAU_NO_TOOL_CALL = "no_tool_call"
TAU_WRONG_TOOL = "wrong_tool_name"
TAU_INVALID_ARGUMENTS = "invalid_arguments"
TAU_ARGUMENT_MISMATCH = "argument_mismatch"
TAU_TOOL_CALL_MATCH = "tool_call_match"
TAU_TEXT_MATCH = "text_match"
TAU_TEXT_MISMATCH = "text_mismatch"


def _coerce_tool_arguments(raw: object) -> dict | None:
    """Normalise a tool-call ``arguments`` field, or None when it is invalid.

    ``arguments`` is a JSON object, or a string holding one. Anything else — an
    unparseable string, ``null``, a number, an array — is a malformed call and
    must never be silently collapsed to ``{}``: that turned a corrupt call into
    a 1.0 whenever the gold tool expected no arguments (audit 3.1).
    """
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _tau_tool_call_verdict(q: dict, response: str) -> tuple[float, str]:
    """Score one Tau-Bench tool call and explain *why* it scored that way.

    Returns ``(score, verdict_code)``; see the ``TAU_*`` constants. The order of
    checks matters: a malformed *gold* row is ungradeable and scores 0.0, and a
    malformed *prediction* is a failure rather than a match.
    """
    gold_answers = q.get("answer", [])
    if not gold_answers or not isinstance(gold_answers, list):
        return 0.0, TAU_UNGRADEABLE

    first_ans = gold_answers[0]
    if not isinstance(first_ans, dict):
        return 0.0, TAU_UNGRADEABLE

    gold_tool_calls = first_ans.get("tool_calls", [])
    if not gold_tool_calls:
        gold_text = str(first_ans.get("content") or "")
        if not gold_text.strip():
            return 0.0, TAU_UNGRADEABLE
        hit = gold_text.strip().lower() in response.strip().lower()
        return (1.0, TAU_TEXT_MATCH) if hit else (0.0, TAU_TEXT_MISMATCH)

    if not isinstance(gold_tool_calls[0], dict):
        return 0.0, TAU_UNGRADEABLE
    gold_func = gold_tool_calls[0].get("function", {})
    if not isinstance(gold_func, dict):
        return 0.0, TAU_UNGRADEABLE
    gold_name = str(gold_func.get("name", "")).strip()
    # A gold call with no tool name cannot be satisfied by any specific call, so
    # it is ungradeable rather than "any JSON matches" — otherwise a degenerate
    # row would award 1.0 to an arbitrary object (audit 3.1).
    if not gold_name:
        return 0.0, TAU_UNGRADEABLE
    gold_args = _coerce_tool_arguments(gold_func.get("arguments", {}))
    if gold_args is None:
        return 0.0, TAU_UNGRADEABLE

    pred_json = _extract_tool_json(response)
    if not isinstance(pred_json, dict):
        return 0.0, TAU_NO_TOOL_CALL

    pred_name = str(pred_json.get("name") or pred_json.get("function", "")).strip()
    if pred_name.lower() != gold_name.lower():
        return 0.0, TAU_WRONG_TOOL

    # A missing "arguments" key is a well-formed zero-argument call. An
    # explicitly null / non-object / undecodable one is a malformed call and
    # scores 0.0 instead of being coerced into "no arguments" (audit 3.1).
    if pred_json.get("arguments", None) is None and "arguments" in pred_json:
        return 0.0, TAU_INVALID_ARGUMENTS
    pred_args = _coerce_tool_arguments(pred_json.get("arguments", {}))
    if pred_args is None:
        return 0.0, TAU_INVALID_ARGUMENTS

    p_norm = {str(k).lower(): _norm_arg_value(v) for k, v in pred_args.items()}
    g_norm = {str(k).lower(): _norm_arg_value(v) for k, v in gold_args.items()}
    return (1.0, TAU_TOOL_CALL_MATCH) if g_norm == p_norm else (0.0, TAU_ARGUMENT_MISMATCH)


class TauBenchBenchmark(BenchmarkBase):
    """Tau-Bench (Retail): emit the next correct tool call in a conversation.

    Scoring contract: 1.0 iff the response's JSON tool call names the same tool
    (case-insensitively) AND its arguments normalise to exactly the gold
    arguments. When the gold turn has no tool call, the gold text must appear
    in the response instead. Malformed arguments, a wrong tool, and no tool
    call at all are three distinct 0.0 verdicts — see
    :func:`_tau_tool_call_verdict`.
    """

    name = "tau_bench"
    display_name = "Tau-Bench (Retail)"

    def format_prompt(self, q: dict) -> str:
        convs = q.get("conversations", [])
        formatted = []
        for turn in convs:
            role = str(turn.get("role", ""))
            content = turn.get("content")
            tool_calls = turn.get("tool_calls")
            if content:
                formatted.append(f"{role.capitalize()}: {content}")
            elif tool_calls:
                formatted.append(f"Assistant (Tool Call): {tool_calls}")

        prompt_text = "\n\n".join(formatted)
        return (
            "You are an AI assistant in a multi-turn customer service environment.\n"
            "Based on the conversation history below, output the next required tool call or response.\n"
            'If calling a tool, reply with JSON format: {"name": "<tool_name>", "arguments": {<args>}}.\n\n'
            f"Conversation History:\n{prompt_text}\n\n"
            "Next Action:"
        )

    def ground_truth_for_judge(self, q: dict) -> str:
        return f"Expected Tool Call / Action:\n{json.dumps(q.get('answer', []), indent=2)}"

    def evaluate(self, q: dict, response: str) -> float:
        return _tau_tool_call_verdict(q, response)[0]

    def evaluate_verdict(self, q: dict, response: str) -> tuple[float, str]:
        """Score plus a machine-readable reason (see ``TAU_*`` constants).

        Used to tell "no tool was called" apart from "a tool was called with
        invalid arguments" — both score 0.0 but they are different failures.
        """
        return _tau_tool_call_verdict(q, response)
