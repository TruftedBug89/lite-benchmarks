"""Benchmark execution runner for a single (model, benchmark) pair."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from ..benchmarks import create_benchmark
from ..config import BenchmarkConfig, Config, ModelConfig
from ..continue_run import compute_conditions_fingerprint, update_manifest_progress
from ..logging_utils import get_logger
from ..providers import is_local_api_base, redact_secrets
from ..results_store import aggregate, compute_question_hash, save_results
from .callbacks import EngineCallbacks, FatalModelError
from .journal import (
    _journal_append,
    _journal_path,
    _journal_replay,
    _journal_start,
)
from .worker import process_question

log = get_logger("engine")


def _engine_attr(name: str, default: Any) -> Any:
    eng = sys.modules.get("lite_bench.engine")
    if eng is not None and hasattr(eng, name):
        return getattr(eng, name)
    return default


def run_single_benchmark(
    model: ModelConfig,
    bench_name: str,
    bench_cfg: BenchmarkConfig,
    config: Config,
    results: dict,
    results_lock: threading.Lock,
    callbacks: EngineCallbacks,
    should_stop: Callable[[], bool] | None,
    allow_unsafe: bool,
    retry_question_ids: set[int] | None,
    shutdown_executor_fn: Callable[[ThreadPoolExecutor, set, float], bool],
    drain_timeout: float,
    stop_grace: float,
) -> tuple[bool, bool]:
    """Execute one benchmark for a model. Returns (fatal_encountered, skipped)."""
    settings = config.settings

    def _stopped() -> bool:
        return bool(should_stop and should_stop())

    _create_bench = _engine_attr("create_benchmark", create_benchmark)
    _proc_q = _engine_attr("process_question", process_question)
    _agg = _engine_attr("aggregate", aggregate)
    _save_res = _engine_attr("save_results", save_results)

    try:
        bench_obj = _create_bench(bench_name, bench_cfg, settings)
    except ValueError as e:
        callbacks.on_event(
            model.name,
            f"Skipping benchmark {bench_name}: {redact_secrets(e)}",
        )
        return False, True

    if bench_obj.requires_code_execution and not (
        allow_unsafe or settings.allow_unsafe_code_execution
    ):
        callbacks.on_event(
            model.name,
            f"Skipping {bench_name} (sandboxed code execution requires explicit opt-in)",
        )
        return False, True

    try:
        questions = bench_obj.load()
    except Exception as e:
        callbacks.on_event(
            model.name,
            f"Failed to load dataset for {bench_name}: {redact_secrets(e)}",
        )
        return False, True

    if not questions:
        callbacks.on_event(model.name, f"No questions loaded for {bench_name}")
        return False, True

    exclusion_note = getattr(bench_obj, "exclusion_note", lambda: None)()
    if exclusion_note:
        callbacks.on_event(model.name, exclusion_note)

    q_hash = compute_question_hash(questions, bench_cfg, settings)
    cond_hash = compute_conditions_fingerprint(model, bench_cfg, settings)

    existing_b = results.get(model.name, {}).get(bench_name)
    ex_details = existing_b.get("details", []) if isinstance(existing_b, dict) else []
    retrying = retry_question_ids is not None
    ex_has_retryable = any(
        isinstance(d, dict)
        and (d.get("status") in ("cancelled", "http_error", "network_error") or d.get("is_http_error"))
        for d in ex_details
    )
    if (
        not retrying
        and isinstance(existing_b, dict)
        and "details" in existing_b
        and existing_b.get("question_hash") == q_hash
        and len(ex_details) >= len(questions)
        and not ex_has_retryable
        and not any(d.get("status") == "cancelled" for d in ex_details if isinstance(d, dict))
    ):
        callbacks.on_event(
            model.name,
            f"Skipping {bench_name} (already completed in loaded results)",
        )
        callbacks.on_benchmark_done(model.name, bench_name, existing_b)
        return False, True

    callbacks.on_benchmark_start(model.name, bench_name, len(questions))
    callbacks.on_event(
        model.name,
        f"Running {bench_obj.display_name} ({len(questions)} questions)...",
    )

    journal_path: Path | None = _journal_path(settings.results_dir, model.name, bench_name)
    prior_cond = existing_b.get("conditions_hash") if isinstance(existing_b, dict) else None
    conditions_match = prior_cond is None or prior_cond == cond_hash
    replayed = _journal_replay(journal_path, q_hash) if conditions_match else {}
    if conditions_match and ex_details and existing_b.get("question_hash") == q_hash:
        for d in ex_details:
            if (
                isinstance(d, dict)
                and d.get("status") not in ("cancelled", "http_error", "network_error")
                and not d.get("is_http_error")
            ):
                try:
                    replayed.setdefault(int(d.get("question_id", -1)), d)
                except (TypeError, ValueError):
                    continue
    replayed = {qi: d for qi, d in replayed.items() if 0 <= qi < len(questions)}
    if retrying:
        for _qi in retry_question_ids:
            replayed.pop(_qi, None)
    journal_ok = _journal_start(journal_path, q_hash)
    if not journal_ok:
        journal_path = None
    elif replayed:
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
    consec_provider_errors = 0
    harness_problem = False
    fatal_encountered = False

    # Endpoint 57 / remote gateways (e.g. 192.168.50.57:8787) are remote proxy endpoints,
    # not single-batch local GPU inference engines. Do not throttle them to concurrency=1.
    is_endpoint_57 = isinstance(model.api_base, str) and (
        "192.168.50.57" in model.api_base or ":8787" in model.api_base
    )
    is_local_model = not is_endpoint_57 and (
        model.id.startswith(("lm_studio/", "ollama/"))
        or (isinstance(model.api_base, str) and is_local_api_base(model.api_base))
    )
    if is_local_model and "concurrency" not in model.extra_params:
        effective_concurrency = min(settings.max_concurrency, 1)
    elif "concurrency" in model.extra_params:
        try:
            effective_concurrency = max(1, int(model.extra_params["concurrency"]))
        except (ValueError, TypeError):
            effective_concurrency = max(1, settings.max_concurrency)
    else:
        effective_concurrency = max(1, settings.max_concurrency)

    executor = ThreadPoolExecutor(max_workers=effective_concurrency)
    _on_retry = getattr(callbacks, "on_question_retry", None)
    _on_start = getattr(callbacks, "on_question_start", None)
    _on_vpause = getattr(callbacks, "on_verifier_paused", None)
    _on_vresume = getattr(callbacks, "on_verifier_resumed", None)
    _raw_on_token = getattr(callbacks, "on_token", None)
    _on_token: Callable[..., None] | None
    if callable(_raw_on_token):
        def _on_token(text: str, *args: Any, _mn: str = model.name, _cb: Any = _raw_on_token) -> None:
            try:
                _cb(_mn, text, *args)
            except Exception:
                pass
    else:
        _on_token = None

    futures = {
        executor.submit(
            _proc_q,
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
                    finished, _still = wait(running, timeout=5.0)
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
                    continue
                except Exception as exc:
                    qi, _ = futures[future]
                    err_detail = {
                        "question_id": qi,
                        "status": "error",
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
                    consec_provider_errors += 1
                    if consec_provider_errors >= 10:
                        callbacks.on_event(
                            model.name,
                            f"[PROVIDER ERROR] {bench_name}: {consec_provider_errors} "
                            f"consecutive provider failures — aborting the remaining "
                            f"questions; fix the model/endpoint before re-running",
                        )
                        abort_benchmark = True
                    continue
                details.append(detail)
                if journal_path is not None:
                    with results_lock:
                        _journal_append(journal_path, q_hash, detail)
                try:
                    callbacks.on_question_done(model.name, bench_name, detail)
                except Exception:
                    pass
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
                elif detail.get("status") == "error":
                    # Repetitive permanent provider failures (auth drift, dead
                    # local server, content filter on every prompt) can never
                    # score — stop burning the remaining questions. Transient
                    # http/network and harness-side eval errors don't count.
                    consec_provider_errors += 1
                    if consec_provider_errors >= 10:
                        callbacks.on_event(
                            model.name,
                            f"[PROVIDER ERROR] {bench_name}: {consec_provider_errors} "
                            f"consecutive provider failures — aborting the remaining "
                            f"questions; fix the model/endpoint before re-running",
                        )
                        abort_benchmark = True
                elif detail.get("status") == "success":
                    consec_provider_errors = 0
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
        shutdown_executor_fn(
            executor,
            pending,
            stop_grace if _stopped() else drain_timeout,
        )

    if fatal_encountered:
        callbacks.on_event(
            model.name,
            f"Aborting remaining benchmarks for {model.name} due to fatal error",
        )

    details.sort(key=lambda d: d.get("question_id", 0))

    answered = [d for d in details if d.get("status") == "success"]
    eval_errors = [d for d in details if d.get("status") == "eval_error"]
    provider_errors = [d for d in details if d.get("status") == "error"]
    http_errors = [d for d in details if d.get("status") in ("http_error", "network_error") or d.get("is_http_error")]
    truncated_items = [d for d in details if d.get("is_truncated")]

    # Graded excludes eval_errors, cancelled, and http_errors (which are saved for retry on next run)
    graded = [d for d in details if d.get("status") not in ("eval_error", "cancelled", "http_error", "network_error") and not d.get("is_http_error")]
    correct_count = sum(d.get("score") or 0.0 for d in answered)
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
        "http_error_count": len(http_errors),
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
    if fatal_encountered or _stopped() or len(details) < len(questions) or http_errors:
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

    judge_tokens = sum(int(d.get("judge_total_tokens") or 0) for d in details)
    if judge_tokens:
        b_summary["judge_total_tokens"] = judge_tokens
    eval_ms = sum(d["eval_time_ms"] for d in details if d.get("eval_time_ms"))
    if eval_ms:
        b_summary["total_eval_time_ms"] = round(eval_ms, 1)
    gen_retries = sum(max(0, int(d.get("generate_attempts", 1) or 1) - 1) for d in details)
    if gen_retries:
        b_summary["total_generate_retries"] = gen_retries

    with results_lock:
        mdata = results[model.name]
        mdata[bench_name] = b_summary
        try:
            _agg(mdata, config)
            _save_res(results, config, settings.results_dir, "latest.json")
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
    successful_count = len([d for d in details if d.get("status") == "success"])
    update_manifest_progress(
        settings.results_dir,
        model.name,
        bench_name,
        status="partial" if b_summary.get("partial") else "complete",
        done=successful_count if b_summary.get("partial") else len(details),
        total=len(questions),
        question_hash=q_hash,
        conditions_hash=cond_hash,
    )
    callbacks.on_benchmark_done(model.name, bench_name, b_summary)
    return fatal_encountered, False
