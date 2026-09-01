"""The unified benchmark execution engine."""

from __future__ import annotations

import json
import random
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Protocol

from rich.console import Console

from .benchmarks import create_benchmark
from .config import BenchmarkConfig, Config, ModelConfig, Settings
from .continue_run import (
    build_run_manifest,
    compute_conditions_fingerprint,
    finalize_manifest,
    save_run_manifest,
    update_manifest_progress,
)
from .llm_verifier import PAUSE_CONTROLLER, VerifierUnavailableError, preflight_judge
from .logging_utils import get_logger, log_ref, run_log_rel
from .metadata import detect_local_model_metadata
from .providers import GenerationResult, generate, is_local_api_base, redact_secrets
from .results_store import (
    aggregate,
    append_run_history,
    compute_question_hash,
    is_fatal_error,
    save_results,
)

console = Console()
log = get_logger("engine")

# Permanent client/context errors that will never succeed on retry. Auth/quota
# errors are handled separately as fatal (they abort the whole model). Word
# boundaries keep e.g. "4000 tokens" from matching the "400" status code.
_NON_RETRYABLE_STATUS = re.compile(r"\b(?:400|402|403|404|405|406|409|410|413|415|422)\b")
_NON_RETRYABLE_HINTS = (
    "context_length_exceeded",
    "maximum context length",
    "context length",
    "context_window",
    "too many tokens",
    "reduce the length",
    "content_filter",
    "content_policy",
    "content policy",
    "responsibleaipolicy",
    "invalid_request_error",
    "invalid request",
    # A CoT that consumed the entire (already doubled) token budget produced no
    # answer text — deterministic, so retrying cannot help.
    "truncated: no content generated",
)


def _is_retryable_error(e: Exception) -> bool:
    """False for errors that can never succeed (bad request, prompt too long,
    content filter, refusals) so we don't burn retries + backoff on them."""
    s = str(e).lower()
    if _NON_RETRYABLE_STATUS.search(s):
        return False
    return not any(hint in s for hint in _NON_RETRYABLE_HINTS)


# --- Retry backoff ---------------------------------------------------------
#
# Rate limits are the one case where a fixed wait is actively harmful: every
# worker that tripped the same 429 would wake on the same millisecond and
# re-hit the limit together (thundering herd). So a rate-limit retry gets a
# 60s floor PLUS a full random window on top, spreading the workers across
# 60-120s instead of stacking them at 60s.
_RETRY_BACKOFF_CAP = 60.0
_RETRY_JITTER_WINDOW = 5.0
_RATE_LIMIT_BACKOFF_FLOOR = 60.0
_RATE_LIMIT_JITTER_WINDOW = 60.0


def _retry_backoff(attempt: int, err_text: str) -> float:
    """Seconds to wait before retry number ``attempt`` (1-based) of a failure
    whose lower-cased text is ``err_text``.

    Non-rate-limit errors keep the old exponential ramp (capped at 60s) with a
    small wobble; rate-limit errors get full jitter over the window above."""
    if "429" in err_text or "rate limit" in err_text:
        return _RATE_LIMIT_BACKOFF_FLOOR + random.uniform(0.0, _RATE_LIMIT_JITTER_WINDOW)
    backoff = min(_RETRY_BACKOFF_CAP, 5.0 * (2 ** min(attempt - 1, 4)))
    return backoff + random.uniform(0.0, _RETRY_JITTER_WINDOW)


# Volatile fields that differ on every attempt of the SAME underlying failure:
# request/correlation ids, UUIDs, long hex ids and fractional seconds. Without
# normalising them the circuit breaker's equality test never fires.
_VOLATILE_ERROR_TEXT = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|(?:request|correlation|trace|x-)[\s_-]?id['\"\s:=]+\S+"
    r"|\b[0-9a-f]{16,}\b"
    r"|\d+\.\d+",
    re.IGNORECASE,
)


def _error_signature(e: Exception) -> str:
    """Stable identity for a repeated failure, used by the circuit breaker.

    Type-agnostic by construction: provider SDK errors
    (``openai.APIError``, ``httpx.HTTPStatusError``, ``litellm.APIError``) are
    not :class:`RuntimeError` subclasses, so gating the breaker on one
    exception type lets a hard-down upstream retry forever. Text is redacted
    first (so a key echoed by the SDK is never retained here) and then
    normalised, so two attempts of the same failure compare equal."""
    stable = _VOLATILE_ERROR_TEXT.sub("#", redact_secrets(e))
    return f"{type(e).__name__}:{stable[:300]}"


# --- Executor teardown -----------------------------------------------------
#
# shutdown(wait=False, cancel_futures=True) returns while workers are still
# inside a provider call: cancel_futures only drops QUEUED items, it cannot
# touch what is already running. Those orphans keep their sockets, threads and
# in-flight requests alive for the rest of the process — one leaked pool per
# (model, benchmark). Drain the futures first, then join the threads.
_EXECUTOR_DRAIN_TIMEOUT = 30.0
# Force Stop must still feel immediate, so a stop unwind gets a much shorter
# grace before genuinely hung work is abandoned.
_EXECUTOR_STOP_GRACE = 2.0


def _shutdown_executor(
    executor: ThreadPoolExecutor,
    pending: set,
    timeout: float = _EXECUTOR_DRAIN_TIMEOUT,
) -> bool:
    """Wind ``executor`` down deterministically. Returns True when everything
    it was running finished.

    Futures still running are awaited for up to ``timeout``; only then is the
    pool shut down without waiting, so a genuinely hung provider call can never
    wedge the process forever. Anything abandoned is logged, never silent."""
    running = [f for f in pending if not f.done()]
    if running:
        _, still_running = wait(running, timeout=timeout)
        if still_running:
            log.warning(
                f"{len(still_running)} task(s) still running after the "
                f"{timeout:.0f}s shutdown grace period; abandoning them"
            )
            executor.shutdown(wait=False, cancel_futures=True)
            return False
    # Nothing of ours is running, so the workers exit as soon as they drain the
    # (already cancelled) queue — joining here is bounded and reaps the threads
    # immediately instead of leaving them until interpreter exit.
    executor.shutdown(wait=True, cancel_futures=True)
    return True


class EngineCallbacks(Protocol):
    def on_event(self, model_name: str, message: str) -> None: ...
    def on_benchmark_start(self, model_name: str, bench_name: str, total_questions: int) -> None: ...
    def on_question_start(self, model_name: str, bench_name: str, question_id: int, total_questions: int) -> None: ...
    def on_question_retry(self, model_name: str, bench_name: str, info: dict) -> None: ...
    def on_question_done(self, model_name: str, bench_name: str, detail: dict) -> None: ...
    def on_benchmark_done(self, model_name: str, bench_name: str, summary: dict) -> None: ...
    def on_model_done(self, model_name: str) -> None: ...
    def on_verifier_paused(self, model_name: str, bench_name: str, info: dict) -> None: ...
    def on_verifier_resumed(self, model_name: str, bench_name: str) -> None: ...
    # Optional live token stream (Compute Forge). Implementations receive each
    # streamed content delta as it is generated; absence is fine.
    def on_token(self, model_name: str, token_text: str) -> None: ...


class DefaultEngineCallbacks:
    def on_event(self, model_name: str, message: str) -> None:
        console.print(f"[{model_name}] {message}{log_ref()}")
        log.info(f"[{model_name}] {redact_secrets(message)}")

    def on_benchmark_start(self, model_name: str, bench_name: str, total_questions: int) -> None:
        log.info(
            f"[{model_name}] benchmark {bench_name} starting: {total_questions} questions"
        )

    def on_question_start(self, model_name: str, bench_name: str, question_id: int, total_questions: int) -> None:
        pass

    def on_question_retry(self, model_name: str, bench_name: str, info: dict) -> None:
        # Question ids are 0-based internally; every user-facing line is 1-based.
        q_num = int(info.get("question_id", 0)) + 1
        console.print(
            f"[dim][{model_name}] Q#{q_num} attempt "
            f"{info.get('attempt', '?')} failed ({info.get('error', '')}); "
            f"retrying in {info.get('backoff', 0):.0f}s…[/dim]{log_ref()}"
        )
        log.warning(
            f"[{model_name}] [{bench_name}] Q#{q_num} retry "
            f"{info.get('attempt', '?')}/{info.get('max_attempts') or '∞'} after "
            f"{info.get('backoff', 0):.0f}s: {redact_secrets(info.get('error', ''))}"
        )

    def on_question_done(self, model_name: str, bench_name: str, detail: dict) -> None:
        log.debug(
            f"[{model_name}] [{bench_name}] Q#{int(detail.get('question_id', 0)) + 1} "
            f"status={detail.get('status')} score={detail.get('score')} "
            f"in/out/think={detail.get('input_tokens', 0)}/{detail.get('output_tokens', 0)}/"
            f"{detail.get('thinking_tokens', 0)} time={detail.get('total_time_ms')}ms "
            f"tps={detail.get('tokens_per_second')} cost={detail.get('cost_usd')} "
            f"trunc={bool(detail.get('is_truncated'))} finish={detail.get('finish_reason')} "
            f"err={redact_secrets(detail.get('error_msg', ''))}"
        )

    def on_benchmark_done(self, model_name: str, bench_name: str, summary: dict) -> None:
        console.print(
            f"[bold][{model_name}] {bench_name} done: score {summary.get('score')} "
            f"({summary.get('correct')}/{summary.get('total')}, "
            f"provider_err={summary.get('provider_error_count', 0)}, "
            f"eval_err={summary.get('eval_error_count', 0)}, "
            f"trunc={summary.get('truncated_count', 0)})[/bold]{log_ref()}"
        )

    def on_verifier_paused(self, model_name: str, bench_name: str, info: dict) -> None:
        console.print(
            f"[bold red]⚠️ [{model_name}] Verifier paused on {bench_name} (Q#{info.get('question_id', 0)}): "
            f"{info.get('primary_error', '')} — awaiting admin update...[/bold red]{log_ref()}"
        )
        log.warning(f"[{model_name}] verifier paused on {bench_name}: {redact_secrets(info)}")

    def on_verifier_resumed(self, model_name: str, bench_name: str) -> None:
        console.print(
            f"[bold green]✅ [{model_name}] Verifier resumed on {bench_name} — continuing execution.[/bold green]{log_ref()}"
        )
        log.info(f"[{model_name}] verifier resumed on {bench_name}")

    def on_model_done(self, model_name: str) -> None:
        log.info(f"[{model_name}] model run finished")


class FatalModelError(Exception):
    """Raised when an unrecoverable account/auth error occurs for a model."""


def _interruptible_sleep(seconds: float, should_stop: Callable[[], bool] | None) -> bool:
    """Sleep in 0.5s slices so Force Stop is honored mid-backoff.

    Returns True if the sleep was cut short by a stop request."""
    deadline = time.monotonic() + seconds
    while True:
        if should_stop and should_stop():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.5, remaining))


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
    """Process a single question with separate provider-retry and evaluation logic.

    ``on_token`` (optional) receives each streamed token of the generation as
    it arrives (live Compute Forge visualization); never invoked on the
    buffered fallback path.

    Retry policy: transient provider errors (timeouts, 429s, 5xx, connection
    drops, empty responses) are retried with exponential backoff —
    ``max_retries`` caps the number of attempts (0 = wait indefinitely until
    Force Stop). Two bailouts exist so a hard-down upstream can't burn retries
    forever: (a) permanent errors (prompt too long, content filter) give up
    immediately, and (b) the circuit breaker gives up after the SAME error
    repeating 3 times in a row, provider errors included. Fatal auth/quota
    errors abort the whole model. Force Stop cancels the wait at any point."""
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
    max_attempts: int | None = settings.max_retries if settings.max_retries > 0 else None
    gen_result: GenerationResult | None = None
    gen_error: Exception | None = None
    stopped = False
    attempt = 0
    consecutive_same_error = 0
    last_error_sig = ""

    while True:
        if should_stop and should_stop():
            stopped = True
            break
        try:
            gen_result = generate(model, prompt, settings, on_token=on_token)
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

            # Permanent errors (bad request, context too long, content filter)
            # will never succeed no matter how long we wait — record and move on.
            if not _is_retryable_error(e):
                log.warning(
                    f"[{model.name}] [{bench_name}] Q#{qi} permanent error "
                    f"(no retry): {redact_secrets(str(e))[:500]}"
                )
                break

            # Circuit breaker: the SAME error repeating 3 times in a row will
            # never succeed — this covers the engine's own deterministic
            # RuntimeErrors (empty completion) AND provider failures, so a
            # hard-down upstream cannot burn max_retries per question forever.
            # Matching is on a normalised signature rather than the raw text:
            # provider SDKs stamp a fresh request id / elapsed time on every
            # attempt, so raw equality never fires and the breaker never trips.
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
            log.debug(
                f"[{model.name}] [{bench_name}] Q#{qi} attempt {attempt} failed "
                f"({redact_secrets(str(e))[:500]}); backing off {backoff:.0f}s"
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
                        # Rendered on the console and stored in results —
                        # redact before it leaves this function.
                        "error": redact_secrets(str(e))[:200],
                    },
                )
            if _interruptible_sleep(backoff, should_stop):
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
                    # A subclass may return a bare score; treat it as the result
                    # rather than falling through and re-running evaluate().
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
            # A scorer error is persisted into results AND printed, so the key
            # an upstream judge echoed back must be scrubbed here too.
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
    # Generation telemetry: how many provider calls this answer cost, and
    # whether the request parameters had to be adjusted along the way.
    attempts = int(getattr(gen_result, "attempts", 1) or 1)
    if attempts > 1:
        res_dict["generate_attempts"] = attempts
    if getattr(gen_result, "params_dropped", None):
        res_dict["params_dropped"] = list(gen_result.params_dropped)
    if getattr(gen_result, "params_adjusted", False):
        res_dict["max_tokens_effective"] = getattr(gen_result, "max_tokens_effective", None)
    # Judge telemetry (only present when the benchmark opted into the judge).
    if isinstance(eval_info, dict):
        for key in ("eval_time_ms", "judge_input_tokens", "judge_output_tokens",
                    "judge_total_tokens", "judge_used"):
            val = eval_info.get(key)
            if val is not None:
                res_dict[key] = val
    if err_msg:
        res_dict["error_msg"] = err_msg[:2000]
    return res_dict


# ---------------------------------------------------------------------------
# Per-question checkpoint journal (crash recovery)
# ---------------------------------------------------------------------------


def _journal_path(results_dir: str, model_name: str, bench_name: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{model_name}__{bench_name}").strip("_")[:150]
    return Path(results_dir) / "checkpoints" / f"{safe}.jsonl"


def _journal_start(path: Path, q_hash: str) -> bool:
    """Create (or reset) the journal for a fresh benchmark run. Returns False
    when the checkpoint directory is unwritable — journaling is then disabled
    for this benchmark, never fatal."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as jf:
            jf.write(json.dumps({"question_hash": q_hash}) + "\n")
        return True
    except OSError as e:
        log.warning(f"checkpoint journal unavailable at {path}: {e}")
        return False


def _journal_append(path: Path, q_hash: str, detail: dict) -> None:
    """Append one completed question to the journal (caller holds the results
    lock). Every line repeats the hash so a stale journal can never be
    misread after a config/dataset change."""
    try:
        with path.open("a", encoding="utf-8") as jf:
            jf.write(
                json.dumps(
                    {
                        "question_hash": q_hash,
                        "question_id": detail.get("question_id"),
                        "detail": detail,
                    },
                    default=str,
                )
                + "\n"
            )
            jf.flush()
    except OSError as e:
        log.warning(f"checkpoint journal append failed for {path}: {e}")


def _journal_replay(path: Path, q_hash: str) -> dict[int, dict]:
    """Replay a journal into {question_id: detail}. Cancelled questions are
    NOT replayed (they must be retried); a hash mismatch on any line marks
    the whole journal stale and returns {}."""
    done: dict[int, dict] = {}
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn final line after a crash — ignore it
                if not isinstance(rec, dict):
                    continue
                if rec.get("question_hash") != q_hash:
                    return {}
                qi = rec.get("question_id")
                d = rec.get("detail")
                if (
                    isinstance(qi, int)
                    and isinstance(d, dict)
                    and d.get("status") != "cancelled"
                ):
                    done[qi] = d
    except OSError:
        return {}
    return done


def _warn_if_judge_matches_model(models: list[ModelConfig], callbacks: Any) -> None:
    """Warn loudly when the judge is one of the models under test (or shares
    its endpoint) — self-judging biases scores."""
    try:
        from .llm_verifier import GLOBAL_JUDGE

        identities = GLOBAL_JUDGE.identity()
    except Exception:
        return
    for ident in identities:
        jm = str(ident.get("model") or "").lower().strip("/")
        jb = str(ident.get("api_base") or "").lower().rstrip("/")
        for m in models:
            mid = m.id.lower().strip("/")
            base_match = bool(jb) and bool(m.api_base) and m.api_base.lower().rstrip("/") == jb
            id_match = bool(jm) and (jm == mid or jm.endswith("/" + mid) or mid.endswith("/" + jm))
            if id_match or base_match:
                callbacks.on_event(
                    m.name,
                    f"WARNING: LLM judge '{ident.get('model')}' is the same model "
                    f"(or endpoint) as {m.id} — self-judging biases scores",
                )


def run_engine(
    config: Config,
    models: list[ModelConfig],
    benchmarks: dict[str, BenchmarkConfig],
    callbacks: EngineCallbacks | None = None,
    should_stop: Callable[[], bool] | None = None,
    allow_unsafe: bool = False,
    existing_results: dict | None = None,
    run_id: str | int | None = None,
    retry_question_ids: set[int] | None = None,
) -> dict:
    """Execute benchmarks with parallel models and sequential benchmarks.

    Up to ``settings.max_concurrent_models`` models run at once; extra models
    queue. Each model works through its benchmarks one at a time, using
    ``settings.max_concurrency`` workers for a benchmark's questions.
    ``should_stop`` is polled every ~0.5s: queued work is cancelled
    immediately and running models unwind without waiting for in-flight
    requests.
    """
    if callbacks is None:
        callbacks = DefaultEngineCallbacks()

    names = [m.name for m in models]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate model names detected; each model must have a unique name")

    results: dict = dict(existing_results) if existing_results else {}
    settings = config.settings

    log.info(
        f"Engine run starting: {len(models)} models, {len(benchmarks)} benchmarks, "
        f"max_concurrency={settings.max_concurrency}, "
        f"max_concurrent_models={settings.max_concurrent_models} "
        f"(details → {run_log_rel()})"
    )
    for m in models:
        log.debug(
            f"model: id={m.id!r} name={m.name!r} thinking_effort={m.thinking_effort} "
            f"max_tokens={m.max_tokens} api_base={m.api_base} "
            f"api_key_env={m.api_key_env} extra_params={list(m.extra_params)}"
        )
    for bk, bc in benchmarks.items():
        log.debug(
            f"benchmark: {bk} enabled={bc.enabled} dataset={bc.dataset} "
            f"split={bc.split} subset={bc.subset} revision={bc.revision} "
            f"num_samples={bc.num_samples}"
        )
    log.debug(f"settings: seed={settings.seed} temperature={settings.temperature} "
              f"max_tokens={settings.max_tokens} request_timeout={settings.request_timeout} "
              f"code_exec_timeout={settings.code_exec_timeout} max_retries={settings.max_retries} "
              f"results_dir={settings.results_dir} hf_token_env={settings.hf_token_env} "
              f"allow_unsafe_code_execution={settings.allow_unsafe_code_execution}")

    # Fail fast when a judge-dependent benchmark runs without a reachable
    # judge — before 50 candidate answers have been generated and paid for.
    preflight_judge(benchmarks.keys())
    _warn_if_judge_matches_model(models, callbacks)

    # Run manifest: the durable record of THIS run's conditions, so a later
    # "continue" can prove it is resuming under identical conditions. Writing
    # it is best-effort — a manifest failure never aborts the run.
    if models:
        save_run_manifest(
            build_run_manifest(config, models, benchmarks, run_id=run_id),
            settings.results_dir,
        )

    def _stopped() -> bool:
        return bool(should_stop and should_stop())

    # Pre-create per-model result containers single-threaded (no races later).
    for model in models:
        meta = detect_local_model_metadata(
            model_id=model.id,
            model_name=model.name,
            api_base=model.api_base,
            explicit_quant=model.quantization,
            explicit_kv_quant=model.kv_quant,
            explicit_flash_attn=model.flash_attention,
        )
        entry = results.setdefault(
            model.name,
            {
                "model_id": model.id,
                "thinking_effort": model.thinking_effort,
            },
        )
        if meta.get("quantization"):
            entry["quantization"] = meta["quantization"]
        if meta.get("kv_quant"):
            entry["kv_quant"] = meta["kv_quant"]
        if meta.get("flash_attention") is not None:
            entry["flash_attention"] = meta["flash_attention"]

        callbacks.on_event(model.name, f"Starting model run for {model.name}")

    results_lock = threading.Lock()  # guards results mutation + checkpoint saves
    done_lock = threading.Lock()  # guards done_models
    done_models: set[str] = set()

    def _run_model(model: ModelConfig) -> None:
        """Run all benchmarks for one model, sequentially. Owns its exceptions."""
        try:
            fatal_encountered = False

            for bench_name, bench_cfg in benchmarks.items():
                if _stopped() or fatal_encountered:
                    break

                try:
                    bench_obj = create_benchmark(bench_name, bench_cfg, settings)
                except ValueError as e:
                    callbacks.on_event(
                        model.name,
                        f"Skipping benchmark {bench_name}: {redact_secrets(e)}",
                    )
                    continue

                # Code execution safety check
                if bench_obj.requires_code_execution and not (
                    allow_unsafe or settings.allow_unsafe_code_execution
                ):
                    callbacks.on_event(
                        model.name,
                        f"Skipping {bench_name} (sandboxed code execution requires explicit opt-in)",
                    )
                    continue

                try:
                    questions = bench_obj.load()
                except Exception as e:
                    callbacks.on_event(
                        model.name,
                        f"Failed to load dataset for {bench_name}: {redact_secrets(e)}",
                    )
                    continue

                if not questions:
                    callbacks.on_event(model.name, f"No questions loaded for {bench_name}")
                    continue

                # Surface pre-sampling exclusions (e.g. code tasks the sandbox
                # cannot run) so a score is auditable in the log and results.
                exclusion_note = getattr(bench_obj, "exclusion_note", lambda: None)()
                if exclusion_note:
                    callbacks.on_event(model.name, exclusion_note)

                q_hash = compute_question_hash(questions, bench_cfg, settings)
                cond_hash = compute_conditions_fingerprint(model, bench_cfg, settings)

                existing_b = results.get(model.name, {}).get(bench_name)
                ex_details = existing_b.get("details", []) if isinstance(existing_b, dict) else []
                retrying = (retry_question_ids is not None)
                if (not retrying
                    and isinstance(existing_b, dict) and "details" in existing_b
                    and existing_b.get("question_hash") == q_hash
                    and len(ex_details) >= len(questions)
                    and not any(d.get("status") == "cancelled" for d in ex_details if isinstance(d, dict))):
                    # Same questions — but were they answered under the SAME
                    # conditions? A legacy result without a conditions hash is
                    # trusted (best effort); a mismatched one is re-run so a
                    # continue never silently mixes providers/settings.
                    prior_cond = existing_b.get("conditions_hash")
                    if prior_cond is not None and prior_cond != cond_hash:
                        callbacks.on_event(
                            model.name,
                            f"Re-running {bench_name}: prior result was generated under "
                            f"different conditions (provider/settings changed)",
                        )
                    else:
                        callbacks.on_event(
                            model.name,
                            f"Skipping {bench_name} (already completed in loaded results)",
                        )
                        callbacks.on_benchmark_done(model.name, bench_name, existing_b)
                        continue
                callbacks.on_benchmark_start(model.name, bench_name, len(questions))
                callbacks.on_event(
                    model.name,
                    f"Running {bench_obj.display_name} ({len(questions)} questions)...",
                )

                # Per-question checkpoint journal: replay crash-recovered work
                # so a mid-benchmark crash doesn't redo (and re-pay for) 50
                # answered questions. Partial details from loaded results with
                # a matching hash seed the same replay.
                #
                # Conditions gate: replayed work is only reused when it was
                # generated under the SAME conditions. If the provider/settings
                # drifted, both the journal and the loaded partial details are
                # discarded so the benchmark starts clean (never mixed).
                journal_path: Path | None = _journal_path(settings.results_dir, model.name, bench_name)
                prior_cond = existing_b.get("conditions_hash") if isinstance(existing_b, dict) else None
                conditions_match = prior_cond is None or prior_cond == cond_hash
                replayed = _journal_replay(journal_path, q_hash) if conditions_match else {}
                if conditions_match and ex_details and existing_b.get("question_hash") == q_hash:
                    for d in ex_details:
                        if isinstance(d, dict) and d.get("status") != "cancelled":
                            try:
                                replayed.setdefault(int(d.get("question_id", -1)), d)
                            except (TypeError, ValueError):
                                continue
                replayed = {qi: d for qi, d in replayed.items() if 0 <= qi < len(questions)}
                # When retrying specific question IDs, remove them from the
                # replayed set so they are regenerated fresh.
                if retrying:
                    for _qi in retry_question_ids:
                        replayed.pop(_qi, None)
                journal_ok = _journal_start(journal_path, q_hash)
                if not journal_ok:
                    journal_path = None
                elif replayed:
                    # _journal_start reset the file to a fresh header, so re-seed
                    # it with the replayed answers. Without this, a SECOND crash
                    # during the resume would lose the replayed work (it lives only
                    # in memory until the benchmark completes) and re-bill it.
                    # The journal must always be a complete record of everything
                    # answered so far for this (model, benchmark, question_hash).
                    with results_lock:
                        for qi in sorted(replayed):
                            _journal_append(journal_path, q_hash, replayed[qi])
                if replayed:
                    callbacks.on_event(
                        model.name,
                        f"Resuming {bench_obj.display_name} from checkpoint "
                        f"({len(replayed)}/{len(questions)} questions already answered)",
                    )
                update_manifest_progress(
                    settings.results_dir,
                    model.name,
                    bench_name,
                    status="running",
                    done=len(replayed),
                    total=len(questions),
                    question_hash=q_hash,
                    conditions_hash=cond_hash,
                )

                details: list[dict] = [replayed[qi] for qi in sorted(replayed)]
                eval_error_count = 0
                harness_problem = False
                # Local GPU rigs (LM Studio / Ollama) default to sequential questions unless explicit
                is_local_model = model.id.startswith(("lm_studio/", "ollama/")) or (
                    isinstance(model.api_base, str) and is_local_api_base(model.api_base)
                )
                if is_local_model and "concurrency" not in model.extra_params:
                    effective_concurrency = min(settings.max_concurrency, 1)
                else:
                    effective_concurrency = max(1, settings.max_concurrency)

                # Manual executor (no `with`) so stop never waits on in-flight calls.
                executor = ThreadPoolExecutor(max_workers=effective_concurrency)
                # Not every callbacks object implements on_question_retry or on_question_start
                _on_retry = getattr(callbacks, "on_question_retry", None)
                _on_start = getattr(callbacks, "on_question_start", None)
                _on_vpause = getattr(callbacks, "on_verifier_paused", None)
                _on_vresume = getattr(callbacks, "on_verifier_resumed", None)
                # Optional per-token live stream (Compute Forge). Bound to this
                # model's name so the dashboard can route deltas per worker.
                _raw_on_token = getattr(callbacks, "on_token", None)
                _on_token: Callable[[str], None] | None
                if callable(_raw_on_token):
                    def _on_token(text: str, _mn: str = model.name, _cb: Any = _raw_on_token) -> None:
                        try:
                            _cb(_mn, text)
                        except Exception:
                            pass
                else:
                    _on_token = None
                futures = {
                    executor.submit(
                        process_question,
                        qi,
                        q,
                        bench_obj,
                        model,
                        settings,
                        should_stop,
                        _on_retry,
                        _on_start,
                        len(questions),
                        _on_vpause,
                        _on_vresume,
                        _on_token,
                    ): (qi, q)
                    for qi, q in enumerate(questions)
                    if qi not in replayed
                }
                pending = set(futures)
                try:
                    while pending:
                        if _stopped() or fatal_encountered:
                            for f in list(pending):
                                if f.done():
                                    try:
                                        detail = f.result()
                                        details.append(detail)
                                    except Exception:
                                        pass
                                    pending.discard(f)
                            for f in pending:
                                f.cancel()
                            running = {f for f in pending if f.running()}
                            if running:
                                finished, _still = wait(
                                    running, timeout=5.0
                                )
                                for f in finished:
                                    try:
                                        detail = f.result()
                                    except Exception:
                                        continue
                                    details.append(detail)
                                    if journal_path is not None:
                                        with results_lock:
                                            _journal_append(journal_path, q_hash, detail)
                                    try:
                                        callbacks.on_question_done(model.name, bench_name, detail)
                                    except Exception:
                                        pass
                            break
                        done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                        abort_benchmark = False
                        for future in done:
                            try:
                                detail = future.result()
                            except FatalModelError as fe:
                                callbacks.on_event(model.name, f"[CRITICAL] {redact_secrets(fe)}")
                                fatal_encountered = True
                                continue  # collect the other done futures first
                            except Exception as exc:
                                qi, _ = futures[future]
                                err_detail = {
                                    "question_id": qi,
                                    "status": "error",
                                    # Persisted to the journal and to
                                    # latest.json — never store raw provider
                                    # text that may carry the API key.
                                    "error_msg": redact_secrets(exc),
                                    "score": 0.0,
                                }
                                details.append(err_detail)
                                if journal_path is not None:
                                    with results_lock:
                                        _journal_append(journal_path, q_hash, err_detail)
                                try:
                                    callbacks.on_question_done(model.name, bench_name, err_detail)
                                except Exception:
                                    pass
                                continue
                            details.append(detail)
                            if journal_path is not None:
                                with results_lock:
                                    _journal_append(journal_path, q_hash, detail)
                            try:
                                callbacks.on_question_done(model.name, bench_name, detail)
                            except Exception:
                                pass
                            # Scorer failures are a harness problem, not the
                            # model's — past 25% of the benchmark, stop burning
                            # spend and surface it loudly instead.
                            if detail.get("status") == "eval_error":
                                eval_error_count += 1
                                if eval_error_count > 0.25 * len(questions):
                                    callbacks.on_event(
                                        model.name,
                                        f"[HARNESS ERROR] {bench_name}: {eval_error_count} scorer "
                                        f"failures (>25% of {len(questions)} questions) — aborting "
                                        f"the remaining questions; fix the scorer before re-running",
                                    )
                                    harness_problem = True
                                    abort_benchmark = True
                        if fatal_encountered or abort_benchmark:
                            for f in pending:
                                f.cancel()
                            pending = {f for f in pending if not f.done()}
                            break
                except Exception as loop_err:
                    callbacks.on_event(
                        model.name,
                        f"Execution error in benchmark pool: {redact_secrets(loop_err)}",
                    )
                finally:
                    _shutdown_executor(
                        executor,
                        pending,
                        _EXECUTOR_STOP_GRACE if _stopped() else _EXECUTOR_DRAIN_TIMEOUT,
                    )

                if fatal_encountered:
                    callbacks.on_event(
                        model.name,
                        f"Aborting remaining benchmarks for {model.name} due to fatal error",
                    )

                # Audit-friendly ordering: question order, not completion order.
                details.sort(key=lambda d: d.get("question_id", 0))

                # Summarize benchmark metrics cleanly.
                answered = [d for d in details if d["status"] == "success"]
                eval_errors = [d for d in details if d["status"] == "eval_error"]
                provider_errors = [d for d in details if d["status"] == "error"]
                truncated_items = [d for d in details if d.get("is_truncated")]

                # Denominator policy:
                # - headline ``score``: correct / every attempted question except
                #   scorer failures. Provider errors count as WRONG (score 0) so a
                #   flaky model cannot inflate its score by failing.
                # - ``answered_score``: correct / successfully graded questions
                #   only (transparent view, unaffected by harness failures).
                # - eval_error rows are excluded from BOTH: a broken scorer says
                #   nothing about the model and is counted separately.
                # - cancelled rows are excluded from BOTH too: a Force-Stopped
                #   run shouldn't be penalised in its headline score for questions
                #   that were deliberately abandoned mid-flight.
                graded = [d for d in details if d["status"] not in ("eval_error", "cancelled")]
                correct_count = sum(d["score"] for d in answered)
                total_count = len(graded)
                score = (correct_count / total_count) if total_count > 0 else None
                answered_score = (correct_count / len(answered)) if answered else None

                b_summary: dict = {
                    "score": round(score, 4) if score is not None else None,
                    "answered_score": round(answered_score, 4) if answered_score is not None else None,
                    "correct": correct_count,
                    "total": total_count,
                    "attempted": len(details),
                    "total_questions": len(questions),
                    "excluded_count": getattr(bench_obj, "excluded_count", 0),
                    "eval_error_count": len(eval_errors),
                    "provider_error_count": len(provider_errors),
                    "truncated_count": len(truncated_items),
                    "question_hash": q_hash,
                    "conditions_hash": cond_hash,
                    "input_tokens": sum(d.get("input_tokens", 0) for d in details),
                    "output_tokens": sum(d.get("output_tokens", 0) for d in details),
                    "thinking_tokens": sum(d.get("thinking_tokens", 0) for d in details),
                    "total_tokens": sum(d.get("total_tokens", 0) for d in details),
                    "details": details,
                }
                if harness_problem:
                    b_summary["harness_error"] = True
                if fatal_encountered or _stopped() or len(details) < len(questions):
                    b_summary["partial"] = True

                tps_vals = [d["tokens_per_second"] for d in details if d.get("tokens_per_second") is not None]
                if tps_vals:
                    b_summary["avg_tokens_per_second"] = round(sum(tps_vals) / len(tps_vals), 2)

                time_vals = [d["total_time_ms"] for d in details if d.get("total_time_ms") is not None]
                if time_vals:
                    b_summary["avg_time_ms"] = round(sum(time_vals) / len(time_vals), 1)
                    b_summary["total_time_ms"] = round(sum(time_vals), 1)

                cost_vals = [d["cost_usd"] for d in details if d.get("cost_usd") is not None]
                if cost_vals:
                    b_summary["total_cost_usd"] = round(sum(cost_vals), 6)

                # Judge telemetry (only non-zero when the benchmark opted in).
                judge_tokens = sum(int(d.get("judge_total_tokens") or 0) for d in details)
                if judge_tokens:
                    b_summary["judge_total_tokens"] = judge_tokens
                eval_ms = sum(d["eval_time_ms"] for d in details if d.get("eval_time_ms"))
                if eval_ms:
                    b_summary["total_eval_time_ms"] = round(eval_ms, 1)
                gen_retries = sum(max(0, int(d.get("generate_attempts", 1) or 1) - 1) for d in details)
                if gen_retries:
                    b_summary["total_generate_retries"] = gen_retries

                # Critical section: save_results iterates the whole results tree
                # while other model threads mutate their own mdata.
                with results_lock:
                    mdata = results[model.name]
                    mdata[bench_name] = b_summary
                    # A checkpoint/persistence failure (read-only or full results dir,
                    # a transient Windows file lock) must NOT abort the model's
                    # remaining benchmarks — record the score, log, and continue.
                    try:
                        aggregate(mdata, config)
                        save_results(results, config, settings.results_dir, "latest.json")
                        # The benchmark is fully persisted in latest.json — the
                        # per-question journal has served its purpose.
                        if journal_path is not None:
                            try:
                                journal_path.unlink(missing_ok=True)
                            except OSError:
                                pass
                        log.info(
                            f"[{model.name}] checkpoint saved for {bench_name} "
                            f"({len(details)} details)"
                        )
                    except Exception as persist_err:
                        callbacks.on_event(
                            model.name,
                            f"Warning: checkpoint save failed after {bench_name}: "
                            f"{redact_secrets(persist_err)}",
                        )
                update_manifest_progress(
                    settings.results_dir,
                    model.name,
                    bench_name,
                    status="partial" if b_summary.get("partial") else "complete",
                    done=len(details),
                    total=len(questions),
                    question_hash=q_hash,
                    conditions_hash=cond_hash,
                )
                callbacks.on_benchmark_done(model.name, bench_name, b_summary)

        except Exception as model_err:
            callbacks.on_event(model.name, f"Model run error: {redact_secrets(model_err)}")
        finally:
            with done_lock:
                done_models.add(model.name)
            callbacks.on_model_done(model.name)

    if not models:
        return results

    workers = max(1, min(settings.max_concurrent_models, len(models)))
    pool = ThreadPoolExecutor(max_workers=workers)
    pending_models: set = set()
    try:
        model_futures = [pool.submit(_run_model, m) for m in models]
        pending_models = set(model_futures)
        while pending_models:
            done_m, pending_models = wait(
                pending_models, timeout=0.5, return_when=FIRST_COMPLETED
            )
            for f in done_m:
                try:
                    f.result()
                except Exception:
                    pass  # _run_model owns and logs its exceptions
            if _stopped():
                for f in pending_models:
                    f.cancel()
                pending_models = {f for f in pending_models if not f.done()}
    finally:
        _shutdown_executor(
            pool,
            pending_models,
            _EXECUTOR_STOP_GRACE if _stopped() else _EXECUTOR_DRAIN_TIMEOUT,
        )

    # Queued models cancelled on stop never reached on_model_done — close them
    # out so the UI doesn't leave them "Running".
    for model in models:
        with done_lock:
            fire = model.name not in done_models
            if fire:
                done_models.add(model.name)
        if fire:
            callbacks.on_model_done(model.name)

    # Persist a run snapshot to history.json. The engine owns this so CLI runs
    # (not just dashboard runs) leave a history trail; a wrapper appending
    # again for the same run is deduped inside append_run_history.
    if models:
        try:
            append_run_history(results, config, settings.results_dir)
        except Exception as hist_err:
            log.warning(f"Failed to append run history: {redact_secrets(hist_err)}")
        try:
            finalize_manifest(
                settings.results_dir,
                "stopped" if _stopped() else "completed",
            )
        except Exception as man_err:
            log.warning(f"Failed to finalize run manifest: {redact_secrets(man_err)}")

    return results
