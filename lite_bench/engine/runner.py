"""Top-level engine runner coordinating models and orchestrating execution."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Any

from ..config import BenchmarkConfig, Config, ModelConfig
from ..continue_run import (
    build_run_manifest,
    finalize_manifest,
    save_run_manifest,
)
from ..llm_verifier import preflight_judge
from ..logging_utils import get_logger, run_log_rel
from ..metadata import detect_local_model_metadata
from ..providers import redact_secrets
from ..results_store import append_run_history
from .callbacks import DefaultEngineCallbacks, EngineCallbacks
from .orchestrator import run_single_benchmark

log = get_logger("engine")

_EXECUTOR_DRAIN_TIMEOUT = 30.0
_EXECUTOR_STOP_GRACE = 2.0


def _engine_attr(name: str, default: Any) -> Any:
    eng = sys.modules.get("lite_bench.engine")
    if eng is not None and hasattr(eng, name):
        return getattr(eng, name)
    return default


def _shutdown_executor(
    executor: ThreadPoolExecutor,
    pending: set,
    timeout: float = _EXECUTOR_DRAIN_TIMEOUT,
) -> bool:
    """Wind executor down deterministically. Returns True when finished."""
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
    executor.shutdown(wait=True, cancel_futures=True)
    return True


def _warn_if_judge_matches_model(models: list[ModelConfig], callbacks: Any) -> None:
    """Warn loudly when the judge is one of the models under test."""
    try:
        from ..llm_verifier import GLOBAL_JUDGE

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
    """Execute benchmarks with parallel models and sequential benchmarks."""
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

    preflight_judge(benchmarks.keys())
    _warn_if_judge_matches_model(models, callbacks)

    if models:
        save_run_manifest(
            build_run_manifest(config, models, benchmarks, run_id=run_id),
            settings.results_dir,
        )

    def _stopped() -> bool:
        return bool(should_stop and should_stop())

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

    results_lock = threading.Lock()
    done_lock = threading.Lock()
    done_models: set[str] = set()

    def _run_model(model: ModelConfig) -> None:
        try:
            fatal_encountered = False

            for bench_name, bench_cfg in benchmarks.items():
                if _stopped() or fatal_encountered:
                    break

                fatal_encountered, _ = run_single_benchmark(
                    model=model,
                    bench_name=bench_name,
                    bench_cfg=bench_cfg,
                    config=config,
                    results=results,
                    results_lock=results_lock,
                    callbacks=callbacks,
                    should_stop=should_stop,
                    allow_unsafe=allow_unsafe,
                    retry_question_ids=retry_question_ids,
                    shutdown_executor_fn=_shutdown_executor,
                    drain_timeout=_EXECUTOR_DRAIN_TIMEOUT,
                    stop_grace=_EXECUTOR_STOP_GRACE,
                )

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
                    pass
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

    for model in models:
        with done_lock:
            fire = model.name not in done_models
            if fire:
                done_models.add(model.name)
        if fire:
            callbacks.on_model_done(model.name)

    if models:
        try:
            _app_hist = _engine_attr("append_run_history", append_run_history)
            _app_hist(results, config, settings.results_dir)
        except Exception as hist_err:
            log.warning(f"Failed to append run history: {redact_secrets(hist_err)}")
        try:
            finalize_manifest(
                settings.results_dir,
                "stopped" if _stopped() else "completed",
            )
        except Exception as man_err:
            log.warning(f"Failed to finalize run manifest: {redact_secrets(man_err)}")

        # Saturation check: a 100% score means the benchmark no longer
        # discriminates models - surface the replace/rerun guidance.
        try:
            from ..saturation import saturation_report

            report = saturation_report(results, config)
            if report:
                callbacks.on_event("engine", report)
                log.warning(report)
        except Exception as sat_err:
            log.warning(f"Saturation check failed: {redact_secrets(sat_err)}")

    return results
