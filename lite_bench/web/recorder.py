"""Fast Recorder web backend: run state, live streams, progress/ETA, judge jobs.

Runs :class:`FastRecorderEngine` in a background thread and exposes a
JSON-safe snapshot for the dashboard app at ``/recorder``. All mutation is
guarded by a single re-entrant lock; engine callbacks run on worker threads
and only append to capped buffers so the status poll stays cheap.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

from ..config import Config, ModelConfig
from ..fast_recorder.feeder import BenchmarkFeeder
from ..fast_recorder.recorder_engine import FastRecorderEngine
from ..fast_recorder.session_store import (
    RecordingSession,
    find_latest_session_for_model,
    load_session,
)
from ..logging_utils import get_logger, scrub
from .recorder_state import (
    PROMPT_CAP,
    RESP_TAIL,
    TEXT_CAP,
    THINK_TAIL,
    JudgeState,
    RecorderCallbacksBridge,
    WorkerLive,
    _append_capped,
    format_session_detail,
)

__all__ = [
    "THINK_TAIL",
    "RESP_TAIL",
    "PROMPT_CAP",
    "TEXT_CAP",
    "_append_capped",
    "WorkerLive",
    "JudgeState",
    "RecorderService",
]

log = get_logger("web.recorder")


class RecorderService:
    """Owns one fast-recorder run and its live snapshot."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.is_running = False
        self.engine: FastRecorderEngine | None = None
        self.thread: threading.Thread | None = None
        self.session: RecordingSession | None = None
        self.session_id = ""
        self.model_name = ""
        self.model_id = ""
        self.workers = 2
        self.benchmarks: list[str] = []
        self.sample_limit: int | None = None
        self.start_time = 0.0
        self.live: dict[int, WorkerLive] = {w: WorkerLive(id=w) for w in (1, 2, 3, 4)}
        self.bench_totals: dict[str, int] = {}
        self.bench_done: dict[str, int] = {}
        self.skipped: list[dict[str, Any]] = []
        self.total_done = 0
        self.durations: deque[float] = deque(maxlen=20)
        self.judge = JudgeState()
        self.last_error: str = ""
        self.last_q: dict[str, Any] = {"think": 0, "out": 0, "tps": 0.0, "elapsed": 0.0}
        self._run_token: int = 0
        # Per-worker locks: token appends must never block on the global
        # service lock (which status_dict also needs). Global lock guards
        # run/bench bookkeeping; per-worker locks guard stream buffers.
        self._live_locks: dict[int, threading.Lock] = {
            w: threading.Lock() for w in (1, 2, 3, 4)
        }

    # -- lifecycle ------------------------------------------------------
    def start(
        self,
        config: Config,
        model: ModelConfig,
        benchmarks: list[str],
        sample_limit: int | None,
        workers: int,
        resume: bool,
        session_id: str | None = None,
    ) -> str:
        """Start a recording run. Returns the session id once known.

        Raises ``ValueError`` on invalid input and ``RuntimeError`` if a run
        or judge job is already active.
        """
        if not benchmarks:
            raise ValueError("At least one benchmark is required.")
        workers = max(1, min(4, int(workers)))
        if sample_limit is not None and not 1 <= sample_limit <= 500:
            raise ValueError("limit must be between 1 and 500 (or null for All).")
        with self.lock:
            if self.is_running:
                raise RuntimeError("A recorder run is already in progress.")
            if self.judge.active:
                raise RuntimeError("A judge job is already running.")
            self.is_running = True
            self.workers = workers
            self.benchmarks = list(benchmarks)
            self.sample_limit = sample_limit
            self.start_time = time.time()
            self.model_name = model.name or model.id
            self.model_id = model.id
            self.bench_totals = {}
            self.bench_done = {}
            self.skipped = []
            self.total_done = 0
            self.durations.clear()
            self.last_error = ""
            self.last_q = {"think": 0, "out": 0, "tps": 0.0, "elapsed": 0.0}
            now = time.perf_counter()
            for w in self.live.values():
                w.active = False
                w.bench = ""
                w.prompt = ""
                w.think = ""
                w.resp = ""
                w.chars = 0
                w.t0 = now
                w.live_tps = 0.0
                w.final_tps = 0.0
            run_id = time.monotonic_ns()

        existing = None
        rec_dir = config.settings.results_dir + "/recordings"
        if session_id:
            try:
                existing = load_session(session_id, recordings_dir=rec_dir)
            except FileNotFoundError as e:
                with self.lock:
                    self.is_running = False
                raise ValueError(f"Session not found: {session_id}") from e
        elif resume:
            # Mirror the engine's auto-resume rule (only unfinished sessions)
            # so the service knows the resumed session up front.
            try:
                prev = find_latest_session_for_model(model.name or model.id, rec_dir)
            except Exception:
                prev = None
            if prev is not None and prev.status in ("recording", "interrupted"):
                existing = prev

        if existing is not None:
            # Resume in the SESSION's benchmark order (incomplete benches keep
            # their original position) instead of the request's order — a
            # reordered request would otherwise start an untouched bench while
            # the half-done one waits at the back of the queue.
            ordered = [b for b in existing.benchmarks if b in benchmarks]
            ordered += [b for b in benchmarks if b not in ordered]
            benchmarks = ordered
            with self.lock:
                self.benchmarks = list(benchmarks)

        with self.lock:
            self._run_token = run_id
            self.engine = FastRecorderEngine(
                config=config,
                model=model,
                benchmarks=list(benchmarks),
                sample_limit=sample_limit,
                callbacks=RecorderCallbacksBridge(self, run_id),
                existing_session=existing,
                resume=resume,
                workers=workers,
            )

            def _run() -> None:
                try:
                    self.engine.run()
                except Exception as e:  # never wedge is_running on crash
                    log.error(f"recorder run failed: {scrub(str(e))}")
                    with self.lock:
                        if run_id == self._run_token:
                            self.last_error = scrub(str(e))[:500]
                            self.is_running = False
                            for w in self.live.values():
                                w.active = False

            self.thread = threading.Thread(target=_run, daemon=True)
            self.thread.start()
        # Session id is assigned synchronously inside engine.run(); poll
        # briefly so the response can include it (outside the lock).
        deadline = time.time() + 5.0
        while time.time() < deadline:
            with self.lock:
                if self.session_id:
                    break
            time.sleep(0.05)
        with self.lock:
            return self.session_id

    def stop(self) -> None:
        with self.lock:
            if self.engine is not None:
                self.engine.request_stop()

    # -- progress -------------------------------------------------------
    def _progress_locked(self) -> dict[str, Any]:
        elapsed = round(time.time() - self.start_time, 1) if self.start_time else 0.0
        known = sum(self.bench_totals.get(b, 0) for b in self.benchmarks)
        unknown = [b for b in self.benchmarks if b not in self.bench_totals]
        estimated = bool(unknown)
        if unknown:
            if self.sample_limit:
                guess = self.sample_limit
            elif self.bench_totals:
                guess = round(sum(self.bench_totals.values()) / len(self.bench_totals))
            else:
                guess = 0
            planned = known + guess * len(unknown)
        else:
            planned = known
        done = self.total_done
        pct = round(done / planned * 100, 1) if planned > 0 else 0.0
        eta: float | None = None
        if self.durations and planned > done and self.is_running:
            avg = sum(self.durations) / len(self.durations)
            eta = round((planned - done) * avg / max(1, self.workers), 1)
        elif not self.is_running and planned and done >= planned:
            eta = 0.0
        cur_bench = ""
        cur_total = 0
        for b in self.benchmarks:
            if b in self.bench_totals and self.bench_done.get(b, 0) < self.bench_totals[b]:
                cur_bench = b
                cur_total = self.bench_totals[b]
                break
        return {
            "done": done,
            "planned": planned,
            "estimated": estimated,
            "pct": pct,
            "eta_secs": eta,
            "elapsed": elapsed,
            "bench": cur_bench,
            "bench_done": self.bench_done.get(cur_bench, 0) if cur_bench else 0,
            "bench_total": cur_total,
            "bench_idx": self.benchmarks.index(cur_bench) + 1 if cur_bench else 0,
            "bench_count": len(self.benchmarks),
        }

    # -- snapshots ------------------------------------------------------
    def status_dict(self) -> dict[str, Any]:
        now = time.perf_counter()
        with self.lock:
            live_refs = [(wid, self.live.get(wid)) for wid in range(1, self.workers + 1)]
            session = self.session
            is_running = self.is_running
            session_id = self.session_id
            model_name = self.model_name
            model_id = self.model_id
            workers_n = self.workers
            last_q = dict(self.last_q)
            judge_active = self.judge.active
            judge_bench = self.judge.bench
            judge_done = self.judge.done
            judge_total = self.judge.total
            judge_score = self.judge.score
            judge_result = dict(self.judge.result)
            judge_error = self.judge.error
            last_error = self.last_error
            skipped = list(self.skipped)
            progress = self._progress_locked()
            judge_session_id = self.judge.session_id
        workers = []
        total = 0.0
        for wid, w in live_refs:
            if w is None:
                continue
            wlock = self._live_locks.get(wid)
            if wlock is None:
                continue
            with wlock:
                think = "".join(w.think_parts)
                resp = "".join(w.resp_parts)
                w.think = think
                w.resp = resp
                chars = w.chars
                active = w.active
                t0 = w.t0
                bench = w.bench
                qi = w.qi
                qtotal = w.total
                prompt = w.prompt
                final_tps = w.final_tps
                think_seq = w.think_seq
                resp_seq = w.resp_seq
                think_len = w.think_len
                resp_len = w.resp_len
            live = 0.0
            if active:
                live = round((chars / 4.0) / max(0.05, now - t0), 1)
                with wlock:
                    w.live_tps = live
                total += live
            workers.append({
                "id": wid,
                "active": active,
                "bench": bench,
                "qi": qi,
                "total": qtotal,
                "tps": live if active else round(final_tps, 1),
                "think": think,
                "resp": resp,
                "think_seq": think_seq,
                "resp_seq": resp_seq,
                "think_len": think_len,
                "resp_len": resp_len,
                "prompt": prompt,
                "q_info": f"{bench}: Q#{qi + 1} / {qtotal}" if bench else "",
            })
        questions = []
        if session is not None:
            for r in session.records[-500:]:
                status = "recorded"
                score = None
                if r.judged:
                    status = "judged"
                    score = (r.judgment or {}).get("score")
                elif isinstance(r.judgment, dict) and r.judgment.get("status") == "http_error":
                    status = "http_error"
                elif r.finish_reason == "error":
                    status = "error"
                questions.append({
                    "qid": r.question_id,
                    "bench": r.benchmark,
                    "think_tok": r.thinking_tokens,
                    "out_tok": r.output_tokens,
                    "tps": r.tokens_per_second or 0.0,
                    "score": score,
                    "status": status,
                })
        return {
            "is_running": is_running,
            "session_id": session_id,
            "model": model_name,
            "model_id": model_id,
            "workers": workers_n,
            "total_tps": round(total, 1),
            "progress": progress,
            "workers_live": workers,
            "last": last_q,
            "questions": questions,
            "judge": {
                "active": judge_active,
                "session_id": judge_session_id,
                "bench": judge_bench,
                "done": judge_done,
                "total": judge_total,
                "score": judge_score,
            },
            "skipped": skipped,
            "judge_result": judge_result,
            "judge_error": judge_error,
            "error": last_error,
        }

    def session_detail(self, session_id: str, recordings_dir: str) -> dict[str, Any]:
        sess = load_session(session_id, recordings_dir=recordings_dir)
        return format_session_detail(sess)

    # -- judge ----------------------------------------------------------
    def judge_start(self, config: Config, session_id: str) -> None:
        with self.lock:
            if self.is_running:
                raise RuntimeError("Stop the recording run before judging.")
            if self.judge.active:
                raise RuntimeError("A judge job is already running.")
            self.judge = JudgeState(active=True, session_id=session_id)
        service = self

        def _run() -> None:
            try:
                feeder = BenchmarkFeeder(config)

                def _progress(bench: str, cur: int, tot: int, score: float, q_id: int = 0) -> None:
                    with service.lock:
                        service.judge.bench = bench
                        service.judge.done = cur
                        service.judge.total = tot
                        service.judge.score = round(score, 4)

                res = feeder.judge_and_confirm(session_id, on_progress=_progress)
                with service.lock:
                    service.judge.active = False
                    service.judge.result = {
                        "model": res.get("model_name"),
                        "overall": res.get("overall_score"),
                        "benchmarks": {
                            b: {"score": v.get("score"), "correct": v.get("correct"), "total": v.get("total")}
                            for b, v in (res.get("benchmarks") or {}).items()
                        },
                        "saved_path": res.get("saved_path"),
                    }
            except Exception as e:
                log.error(f"recorder judge failed: {scrub(str(e))}")
                with service.lock:
                    service.judge.active = False
                    service.judge.error = scrub(str(e))[:500]

        threading.Thread(target=_run, daemon=True).start()
