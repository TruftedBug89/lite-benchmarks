"""Dashboard run orchestrator and live state snapshot builder."""

from __future__ import annotations

import threading
import time
import traceback
from dataclasses import asdict

from ..config import Config, ModelConfig
from ..engine import run_engine
from ..llm_verifier import PAUSE_CONTROLLER
from ..logging_utils import get_logger, log_ref, open_run_log, scrub
from ..results_store import append_run_history, load_latest_results
from .callbacks import EngineCallbacksBridge
from .models import LiveModelState
from .run_config import build_run_config
from .utils import latest_results_path, scrub_secrets

log = get_logger("web")


class DashboardEngine:
    """Manages background benchmark runs and live SSE/poll snapshots."""

    def __init__(self) -> None:
        self.is_running: bool = False
        self.stop_requested: bool = False
        self.start_time: float = 0.0
        self.finish_time: float | None = None
        self.states: dict[str, LiveModelState] = {}
        self.results: dict[str, dict] = {}
        self.logs: list[str] = []
        self.current_config: Config | None = None
        self.worker_thread: threading.Thread | None = None
        self.state_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._run_id: int = 0
        self._log_counter: int = 0  # monotonic; lets the UI detect new log lines

    def _log_locked(self, msg: str) -> None:
        """Append a single-line scrubbed log entry. Caller must hold state_lock."""
        ts = time.strftime("%H:%M:%S")
        msg = str(msg).replace("\n", " ")
        log.info(f"ui: {scrub(msg)}")
        msg = scrub(msg)
        if len(msg) > 800:
            msg = msg[:800] + "…"
        entry = f"[{ts}] {msg}"
        self.logs.append(entry)
        self._log_counter += 1
        if len(self.logs) > 100:
            self.logs.pop(0)

    def log(self, msg: str) -> None:
        with self.state_lock:
            self._log_locked(msg)

    def stop(self) -> None:
        """Force stop: cancel everything queued and reset state immediately."""
        with self.state_lock:
            if not self.is_running:
                return
            self._stop_event.set()
            self.stop_requested = True
            self._log_locked("⛔ Force stop — cancelling all queued work immediately.")
            log.warning("Force stop requested — cancelling queued work")
            self.is_running = False
            self.finish_time = time.time()
            for st in self.states.values():
                if not st.is_finished:
                    st.status = "Stopped"
                    st.is_finished = True

    def _build_run_config(
        self, run_payload: dict, base_config: Config
    ) -> tuple[list[ModelConfig], dict, Config, bool, str]:
        return build_run_config(run_payload, base_config)

    def run_async(
        self,
        run_payload: dict,
        base_config: Config,
        retry_question_ids: set[int] | None = None,
        retry_benchmark: str | None = None,
    ) -> bool:
        """Start a benchmark run in a background worker.

        Returns False if a run is already in progress.
        """
        models, benchmarks, cfg_for_run, allow_unsafe, mode = self._build_run_config(
            run_payload, base_config
        )
        if retry_benchmark and retry_benchmark in benchmarks:
            benchmarks = {retry_benchmark: benchmarks[retry_benchmark]}

        with self.state_lock:
            if self.is_running:
                return False
            self.is_running = True
            self.stop_requested = False
            self._stop_event = threading.Event()
            self._run_id += 1
            run_id = self._run_id
            stop_event = self._stop_event
            self.start_time = time.time()
            self.finish_time = None
            self.states = {}
            self._run_mode = mode

        settings = cfg_for_run.settings
        log.info(
            f"Run #{run_id} config ({mode}): {len(models)} models × {len(benchmarks)} benchmarks "
            f"(max_concurrency={settings.max_concurrency}, "
            f"max_concurrent_models={settings.max_concurrent_models})"
        )
        for m in models:
            log.debug(
                f"Run #{run_id} model: id={m.id!r} name={m.name!r} "
                f"thinking_effort={m.thinking_effort} max_tokens={m.max_tokens} "
                f"api_base={m.api_base} api_key_env={m.api_key_env}"
            )
        for bk, bv in benchmarks.items():
            log.debug(
                f"Run #{run_id} benchmark: {bk} dataset={bv.dataset} "
                f"split={bv.split} subset={bv.subset} revision={bv.revision} "
                f"num_samples={bv.num_samples}"
            )
        log.debug(
            f"Run #{run_id} settings: seed={settings.seed} "
            f"temperature={settings.temperature} max_tokens={settings.max_tokens} "
            f"request_timeout={settings.request_timeout} "
            f"code_exec_timeout={settings.code_exec_timeout} "
            f"max_retries={settings.max_retries} allow_unsafe={allow_unsafe}"
        )

        with self.state_lock:
            self.current_config = cfg_for_run
            for m in models:
                self.states[m.name] = LiveModelState(
                    id=m.id,
                    name=m.name,
                    thinking_effort=m.thinking_effort,
                    quantization=m.quantization,
                    kv_quant=m.kv_quant,
                    flash_attention=m.flash_attention,
                    status="Queued",
                )
            self.results = {}
            self.logs = []
        self.log("🚀 Initializing benchmark run...")
        run_log_path = open_run_log(f"r{run_id}")
        log.info(f"Run #{run_id} started — detail log: {run_log_path}")
        self.log(f"📝 Detail log: {run_log_path}{log_ref()}")

        def _worker() -> None:
            try:
                callbacks = EngineCallbacksBridge(self)
                existing = load_latest_results(
                    self.current_config, latest_results_path(self.current_config)
                )
                if existing and mode == "fresh":
                    for m in models:
                        existing.pop(m.name, None)
                        existing.pop(m.id, None)
                self.results = run_engine(
                    config=self.current_config,
                    models=models,
                    benchmarks=benchmarks,
                    callbacks=callbacks,
                    should_stop=stop_event.is_set,
                    allow_unsafe=allow_unsafe,
                    existing_results=existing,
                    run_id=run_id,
                    retry_question_ids=retry_question_ids,
                )
                with self.state_lock:
                    if self._run_id == run_id:
                        if stop_event.is_set():
                            self._log_locked("⛔ Benchmark run force-stopped.")
                            log.info(f"Run #{run_id} force-stopped")
                        else:
                            self._log_locked("✅ Benchmark run finished.")
                            for mname, mdata in self.results.items():
                                if not isinstance(mdata, dict):
                                    continue
                                sm = (
                                    mdata.get("summary")
                                    if isinstance(mdata.get("summary"), dict)
                                    else {}
                                )
                                log.info(
                                    f"Run #{run_id} result: model={mname!r} "
                                    f"overall={sm.get('overall_score')} "
                                    f"completed={sm.get('completed_benchmarks')} "
                                    f"tokens={sm.get('total_tokens')}"
                                )
                            log.info(f"Run #{run_id} finished (results in results/latest.json)")
                            try:
                                append_run_history(
                                    self.results,
                                    self.current_config,
                                    self.current_config.settings.results_dir,
                                )
                                self._log_locked("📜 Run snapshot saved to history.")
                            except Exception as hist_err:
                                self._log_locked(
                                    f"⚠️ Failed to save run history: {hist_err}"
                                )
            except Exception as e:
                err_tb = scrub_secrets(traceback.format_exc())
                log.error(f"Run #{run_id} failed: {scrub_secrets(str(e))}")
                log.debug(f"Run #{run_id} traceback:\n{err_tb}")
                self.log(f"❌ Error during benchmark execution: {e}")
                with self.state_lock:
                    if self._run_id == run_id:
                        for st in self.states.values():
                            if not st.is_finished:
                                st.status = "Failed"
                                st.is_finished = True
                                st.is_failed = True
                                st.fatal_error = str(e)
            finally:
                with self.state_lock:
                    if self._run_id == run_id:
                        self.is_running = False
                        self.finish_time = time.time()

        self.worker_thread = threading.Thread(target=_worker, daemon=True)
        self.worker_thread.start()
        return True

    def get_status_dict(self) -> dict:
        elapsed = (
            (self.finish_time or time.time()) - self.start_time if self.start_time > 0 else 0
        )

        with self.state_lock:
            now_mono = time.monotonic()
            model_states_json = {}
            for mname, s in self.states.items():
                d = asdict(s)
                d.pop("questions", None)
                d["_token_times"] = None
                recent = sum(1 for t in s._token_times if now_mono - t <= 4.0)
                last_age = (now_mono - s._token_times[-1]) if s._token_times else None
                d["stream"] = {
                    "text": s.stream_text,
                    "reasoning": s.stream_reasoning,
                    "tokens": s.stream_tokens,
                    "rate": round(recent / 4.0, 1),
                    "active": last_age is not None and last_age <= 2.0,
                }
                if s.fatal_error or s.is_failed:
                    phase = "failed"
                elif s.is_finished:
                    phase = "done"
                elif s.is_paused:
                    phase = "paused"
                elif s.in_flight <= 0:
                    phase = "idle"
                elif not s._q_token_started:
                    phase = "prefill"
                elif last_age is not None and last_age <= 5.0:
                    phase = "generating"
                else:
                    phase = "judging"
                d["phase"] = phase
                d["accuracy"] = s.accuracy
                model_states_json[mname] = d

            return {
                "is_running": self.is_running,
                "is_paused": PAUSE_CONTROLLER.is_paused,
                "pause_info": PAUSE_CONTROLLER.pause_info,
                "stop_requested": self.stop_requested,
                "elapsed_seconds": round(elapsed, 1),
                "logs": self.logs[-30:],
                "logs_total": self._log_counter,
                "models": model_states_json,
            }
