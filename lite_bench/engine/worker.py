"""Per-question worker processing generation, retry backoff, and evaluation."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from rich.console import Console

from ..config import ModelConfig, Settings
from ..llm_verifier import PAUSE_CONTROLLER, VerifierUnavailableError
from ..logging_utils import get_logger, log_ref
from ..providers import GenerationResult, generate, redact_secrets
from ..results_store import is_fatal_error
from .callbacks import FatalModelError, _interruptible_sleep
from .scoring import _error_signature, _is_retryable_error, _retry_backoff, is_http_error

console = Console()
log = get_logger("engine")


def _engine_attr(name: str, default: Any) -> Any:
    eng = sys.modules.get("lite_bench.engine")
    if eng is not None and hasattr(eng, name):
        return getattr(eng, name)
    return default


def process_question(
    qi: int,
    q: dict,
    bench_obj: Any,
    model: ModelConfig,
    settings: Settings,
    should_stop: Callable[[], bool] | None = None,
    on_retry: Callable[[str, str, dict], None] | None = None,
    on_start: Callable[[str, str, int, int], None] | None = None,
    total_questions: int = 50,
    on_verifier_pause: Callable[[str, str, dict], None] | None = None,
    on_verifier_resume: Callable[[str, str], None] | None = None,
    on_token: Callable[[str], None] | None = None,
) -> dict:
    """Process a single question with provider retry backoff and evaluation."""
    if should_stop and should_stop():
        return {
            "question_id": qi,
            "status": "cancelled",
            "score": 0.0,
            "prompt": "",
            "response": "",
        }

    bench_name = getattr(bench_obj, "name", "?")
    prompt = bench_obj.format_prompt(q)
    if on_start:
        try:
            on_start(model.name, bench_name, qi, total_questions)
        except Exception:
            pass

    log.debug(
        f"[{model.name}] [{bench_name}] Q#{qi} start: prompt_len={len(prompt)} chars"
    )
    # settings.max_retries caps TOTAL generate attempts per question.
    # 0 (the default) means unlimited — retry a transient failure until a good
    # response arrives or Force Stop is pressed. The 3x circuit breaker below
    # still protects an unattended run from one hard-down failure repeating.
    _raw_max = getattr(settings, "max_retries", 0)
    try:
        _raw_max = int(_raw_max)
    except (TypeError, ValueError):
        _raw_max = 0
    max_attempts: int | None = _raw_max if _raw_max > 0 else None
    gen_result: GenerationResult | None = None
    gen_error: Exception | None = None
    stopped = False
    attempt = 0
    consecutive_same_error = 0
    last_error_sig = ""

    _gen = _engine_attr("generate", generate)

    while True:
        if should_stop and should_stop():
            stopped = True
            break
        try:
            gen_result = _gen(model, prompt, settings, on_token=on_token)
            gen_error = None
            break
        except Exception as e:
            gen_error = e
            if is_fatal_error(e):
                log.error(
                    f"[{model.name}] [{bench_name}] Q#{qi} FATAL provider error: "
                    f"{redact_secrets(str(e))[:500]}"
                )
                raise FatalModelError(f"Fatal error for {model.name}: {redact_secrets(str(e))[:500]}") from e

            # Permanent non-HTTP errors (bad request, context too long, content filter)
            if not _is_retryable_error(e) and not is_http_error(e):
                log.warning(
                    f"[{model.name}] [{bench_name}] Q#{qi} permanent error "
                    f"(no retry): {redact_secrets(str(e))[:500]}"
                )
                break

            # Circuit breaker: the SAME failure 3x in a row gives up instead of
            # burning retries forever. Matches on a stable signature (volatile
            # request ids / timings stripped) and applies to every exception
            # type, including HTTP/rate-limit errors from a hard-down upstream.
            err_sig = _error_signature(e)
            if err_sig == last_error_sig:
                consecutive_same_error += 1
            else:
                consecutive_same_error = 1
                last_error_sig = err_sig
            if consecutive_same_error >= 3:
                log.warning(
                    f"[{model.name}] [{bench_name}] Q#{qi} same error 3x "
                    f"in a row (circuit breaker), giving up: {redact_secrets(str(e))[:500]}"
                )
                break

            attempt += 1
            if max_attempts is not None and attempt >= max_attempts:
                break

            err_str = str(e).lower()
            backoff = _retry_backoff(attempt, err_str)
            max_label = max_attempts if max_attempts is not None else "∞"
            log.warning(
                f"[{model.name}] [{bench_name}] Q#{qi} attempt {attempt}/{max_label} failed "
                f"({redact_secrets(str(e))[:250]}); retrying after {backoff:.0f}s..."
            )
            if on_retry:
                on_retry(
                    model.name,
                    bench_obj.name,
                    {
                        "question_id": qi,
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                        "backoff": backoff,
                        "error": redact_secrets(str(e))[:200],
                    },
                )
            _sleep = _engine_attr("_interruptible_sleep", _interruptible_sleep)
            if _sleep(backoff, should_stop):
                stopped = True
                break

    if gen_result is None:
        if stopped:
            log.debug(f"[{model.name}] [{bench_name}] Q#{qi} cancelled")
            return {
                "question_id": qi,
                "status": "cancelled",
                "score": 0.0,
                "prompt": prompt[:8000],
                "response": "",
            }
        err_msg = redact_secrets(str(gen_error)) if gen_error else "Max retries exceeded"
        err_type = type(gen_error).__name__ if gen_error else "ProviderError"
        log.warning(
            f"[{model.name}] [{bench_name}] Q#{qi} gave up after "
            f"{attempt} attempt(s): {err_msg[:500]}"
        )
        # A question that never got a usable completion scores 0.0 as a
        # provider "error" (never silently dropped from the leaderboard).
        # Transient-outage protection lives one level up: the 3x circuit
        # breaker ends a hopeless question fast, and the orchestrator aborts
        # the benchmark after 10 consecutive provider errors.
        return {
            "question_id": qi,
            "status": "error",
            "error_type": err_type,
            "error_msg": err_msg[:2000],
            "score": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "total_tokens": 0,
            "total_time_ms": None,
            "tokens_per_second": None,
            "cost_usd": None,
            "prompt": prompt[:8000],
            "response": f"[Error: {err_msg[:500]}]",
        }

    # Evaluate via the LLM Judge / benchmark verifier with Admin Pause support.
    while True:
        if should_stop and should_stop():
            return {
                "question_id": qi,
                "status": "cancelled",
                "score": 0.0,
                "prompt": prompt[:8000],
                "response": gen_result.text[:8000],
            }
        try:
            eval_info = None
            if hasattr(bench_obj, "evaluate_detailed"):
                candidate = bench_obj.evaluate_detailed(q, gen_result.text)
                if isinstance(candidate, dict):
                    eval_info = candidate
                elif isinstance(candidate, (int, float)):
                    eval_info = {"score": float(candidate)}

            if eval_info is not None:
                score = float(eval_info.get("score", 0.0))
                expected_answer = str(
                    eval_info.get("expected_answer")
                    or q.get("answer") or q.get("target") or "N/A"
                )
                extracted_answer = str(eval_info.get("extracted_answer", "N/A"))
                judge_response = str(
                    eval_info.get("judge_response", f"Evaluated score: {score}")
                )
            else:
                score = float(bench_obj.evaluate(q, gen_result.text))
                expected_answer = str(q.get("answer") or q.get("target") or "N/A")
                extracted_answer = "N/A"
                judge_response = f"Evaluated score: {score}"

            status = "success"
            err_msg = None
            break
        except VerifierUnavailableError as vue:
            PAUSE_CONTROLLER.trigger_pause(
                primary_err=vue.primary_error,
                fallback_err=vue.fallback_error,
                model=model.name,
                benchmark=bench_name,
            )
            pause_dict = {
                "question_id": qi,
                "model": model.name,
                "benchmark": bench_name,
                "primary_error": vue.primary_error,
                "fallback_error": vue.fallback_error,
            }
            if on_verifier_pause:
                try:
                    on_verifier_pause(model.name, bench_name, pause_dict)
                except Exception:
                    pass
            console.print(
                f"[bold red]⚠️ VERIFIER OFFLINE for {model.name} [{bench_name}] Q#{qi + 1}: "
                f"{redact_secrets(vue)}. Benchmark execution is PAUSED awaiting "
                f"admin intervention.[/bold red]{log_ref()}"
            )
            stopped = PAUSE_CONTROLLER.wait_if_paused(should_stop)
            if stopped or (should_stop and should_stop()):
                return {
                    "question_id": qi,
                    "status": "cancelled",
                    "score": 0.0,
                    "prompt": prompt[:8000],
                    "response": gen_result.text[:8000],
                }
            if on_verifier_resume:
                try:
                    on_verifier_resume(model.name, bench_name)
                except Exception:
                    pass
            console.print(
                f"[bold green]✅ Verifier resumed by admin. Retrying evaluation for {model.name} [{bench_name}] Q#{qi + 1}...[/bold green]"
            )
            continue
        except Exception as eval_exc:
            score = 0.0
            expected_answer = str(q.get("answer") or q.get("target") or "")
            extracted_answer = "N/A"
            judge_response = f"Evaluator Error: {redact_secrets(eval_exc)}"
            status = "eval_error"
            err_msg = redact_secrets(str(eval_exc))
            log.exception(
                f"[{model.name}] [{bench_name}] Q#{qi} scorer error: {err_msg[:500]}"
            )
            console.print(
                f"[bold red]Scorer error on benchmark {bench_obj.name} Q#{qi + 1}: "
                f"{redact_secrets(eval_exc)}[/bold red]{log_ref()}"
            )
            break

    res_dict: dict = {
        "question_id": qi,
        "status": status,
        "score": score,
        "expected_answer": expected_answer,
        "extracted_answer": extracted_answer,
        "judge_response": judge_response,
        "input_tokens": gen_result.input_tokens,
        "output_tokens": gen_result.output_tokens,
        "thinking_tokens": gen_result.thinking_tokens,
        "total_tokens": gen_result.total_tokens,
        "total_time_ms": gen_result.total_time_ms,
        "tokens_per_second": gen_result.tokens_per_second,
        "cost_usd": gen_result.cost_usd,
        "finish_reason": gen_result.finish_reason,
        "is_truncated": gen_result.is_truncated,
        "prompt": prompt[:8000],
        "response": gen_result.text[:8000],
    }
    attempts = int(getattr(gen_result, "attempts", 1) or 1)
    if attempts > 1:
        res_dict["generate_attempts"] = attempts
    if getattr(gen_result, "params_dropped", None):
        res_dict["params_dropped"] = list(gen_result.params_dropped)
    if getattr(gen_result, "params_adjusted", False):
        res_dict["max_tokens_effective"] = getattr(gen_result, "max_tokens_effective", None)
    if isinstance(eval_info, dict):
        for key in ("eval_time_ms", "judge_input_tokens", "judge_output_tokens",
                    "judge_total_tokens", "judge_used"):
            val = eval_info.get(key)
            if val is not None:
                res_dict[key] = val
    if err_msg:
        res_dict["error_msg"] = err_msg[:2000]
    return res_dict
