"""State dataclasses, ring buffer helpers, and callbacks for Fast Recorder."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..fast_recorder.recorder_engine import FastRecorderCallbacks
from ..fast_recorder.session_store import RecordedQuestion, RecordingSession
from ..logging_utils import scrub

if TYPE_CHECKING:
    from .recorder import RecorderService

THINK_TAIL = 8000
RESP_TAIL = 8000
PROMPT_CAP = 4000
TEXT_CAP = 6000


def _append_capped(parts: deque[str], token: str, cap: int, cur_len: int) -> int:
    """Append one token piece to a capped ring buffer. O(1) amortized."""
    parts.append(token)
    cur_len += len(token)
    while cur_len > cap and parts:
        dropped = parts.popleft()
        overflow = cur_len - cap
        if len(dropped) > overflow:
            parts.appendleft(dropped[overflow:])
            cur_len = cap
        else:
            cur_len -= len(dropped)
    return cur_len


@dataclass
class WorkerLive:
    """Live per-worker stream state (mutated under its per-worker lock)."""

    id: int
    active: bool = False
    bench: str = ""
    qi: int = 0
    total: int = 0
    prompt: str = ""
    think: str = ""
    resp: str = ""
    chars: int = 0
    t0: float = 0.0
    live_tps: float = 0.0
    final_tps: float = 0.0
    # Incremental ring buffers: per-token append is O(1); the capped tail
    # string is joined lazily on snapshot instead of re-slicing an 8k
    # string on every token (which was O(n^2) + GC churn at high tok/s).
    think_parts: deque[str] = field(default_factory=deque)
    resp_parts: deque[str] = field(default_factory=deque)
    think_len: int = 0
    resp_len: int = 0
    think_seq: int = 0
    resp_seq: int = 0


@dataclass
class JudgeState:
    """Background judge-and-confirm job progress."""

    active: bool = False
    session_id: str = ""
    bench: str = ""
    done: int = 0
    total: int = 0
    score: float = 0.0
    error: str = ""
    result: dict[str, Any] = field(default_factory=dict)


class RecorderCallbacksBridge(FastRecorderCallbacks):
    """Bridges FastRecorderEngine worker callbacks into RecorderService state."""

    def __init__(self, service: RecorderService, run_id: int) -> None:
        self.service = service
        self.run_id = run_id

    def on_session_start(
        self,
        session: RecordingSession,
        resumed: bool = False,
        total_existing: int = 0,
    ) -> None:
        svc = self.service
        with svc.lock:
            if self.run_id != svc._run_token:
                return
            svc.session = session
            svc.session_id = session.session_id
            svc.total_done = total_existing

    def on_benchmark_start(
        self,
        bench_name: str,
        total_questions: int,
        already_recorded: int = 0,
    ) -> None:
        svc = self.service
        with svc.lock:
            if self.run_id != svc._run_token:
                return
            eff = min(total_questions, svc.sample_limit) if svc.sample_limit else total_questions
            svc.bench_totals[bench_name] = eff
            svc.bench_done[bench_name] = already_recorded

    def on_benchmark_skipped(
        self,
        bench_name: str,
        recorded_count: int,
        total_questions: int,
    ) -> None:
        svc = self.service
        with svc.lock:
            if self.run_id != svc._run_token:
                return
            eff = min(total_questions, svc.sample_limit) if svc.sample_limit else total_questions
            svc.bench_totals[bench_name] = eff
            svc.bench_done[bench_name] = eff
            svc.skipped.append({"bench": bench_name, "done": eff, "total": eff})

    def on_question_start(
        self,
        q_idx: int,
        total_questions: int,
        bench_name: str,
        prompt: str,
        worker_id: int = 1,
    ) -> None:
        svc = self.service
        with svc.lock:
            if self.run_id != svc._run_token:
                return
            w = svc.live.get(worker_id)
            if w is None:
                return
            w.active = True
            w.bench = bench_name
            w.qi = q_idx
            w.total = total_questions
            w.prompt = prompt[:PROMPT_CAP]
            w.chars = 0
            w.t0 = time.perf_counter()
            w.live_tps = 0.0
            eff = min(total_questions, svc.sample_limit) if svc.sample_limit else total_questions
            svc.bench_totals.setdefault(bench_name, eff)
        wlock = svc._live_locks.get(worker_id)
        if wlock is None:
            return
        with wlock:
            w.think_parts.clear()
            w.resp_parts.clear()
            w.think_len = 0
            w.resp_len = 0
            w.think = ""
            w.resp = ""

    def on_token(self, token: str, is_thinking: bool, worker_id: int = 1) -> None:
        if not token:
            return
        svc = self.service
        with svc.lock:
            if self.run_id != svc._run_token:
                return
            w = svc.live.get(worker_id)
            if w is None:
                return
        wlock = svc._live_locks.get(worker_id)
        if wlock is None:
            return
        with wlock:
            if is_thinking:
                w.think_len = _append_capped(w.think_parts, token, THINK_TAIL, w.think_len)
                w.think_seq += 1
            else:
                w.resp_len = _append_capped(w.resp_parts, token, RESP_TAIL, w.resp_len)
                w.resp_seq += 1
            w.chars += len(token)

    def on_question_done(self, record: RecordedQuestion, worker_id: int = 1) -> None:
        svc = self.service
        with svc.lock:
            if self.run_id != svc._run_token:
                return
            w = svc.live.get(worker_id)
            elapsed = 0.0
            if w is not None:
                elapsed = time.perf_counter() - w.t0 if w.t0 else 0.0
                w.active = False
                w.live_tps = 0.0
                w.final_tps = record.tokens_per_second or 0.0
            if elapsed > 0:
                svc.durations.append(elapsed)
            svc.bench_done[record.benchmark] = svc.bench_done.get(record.benchmark, 0) + 1
            svc.total_done += 1
            svc.last_q = {
                "think": record.thinking_tokens,
                "out": record.output_tokens,
                "tps": record.tokens_per_second or 0.0,
                "elapsed": round(elapsed, 1),
            }

    def on_session_done(self, session: RecordingSession) -> None:
        svc = self.service
        with svc.lock:
            if self.run_id != svc._run_token:
                return
            svc.session = session
            svc.session_id = session.session_id
            svc.is_running = False
            for w in svc.live.values():
                w.active = False
                w.live_tps = 0.0

    def on_error(self, message: str) -> None:
        with self.service.lock:
            self.service.last_error = scrub(message)[:500]

    def on_retry(
        self,
        q_idx: int,
        attempt: int,
        max_attempts: int,
        backoff: float,
        error: str,
        worker_id: int = 1,
    ) -> None:
        pass


def format_session_detail(sess: RecordingSession) -> dict[str, Any]:
    """Format a RecordingSession into a JSON-safe, text-capped detail dict."""
    records = []
    for r in sess.records:
        q = r.q or {}
        expected = str(q.get("answer") or q.get("target") or q.get("gold_letter") or "")
        records.append(
            {
                "qid": r.question_id,
                "bench": r.benchmark,
                "prompt": r.prompt[:TEXT_CAP],
                "expected": expected[:2000],
                "thinking": r.thinking_text[:TEXT_CAP],
                "response": r.response[:TEXT_CAP],
                "think_tok": r.thinking_tokens,
                "out_tok": r.output_tokens,
                "tps": r.tokens_per_second or 0.0,
                "judged": r.judged,
                "score": (r.judgment or {}).get("score") if r.judgment else None,
                "status": (r.judgment or {}).get("status") if isinstance(r.judgment, dict) else None,
            }
        )
    return {
        "session_id": sess.session_id,
        "model": sess.model,
        "benchmarks": sess.benchmarks,
        "status": sess.status,
        "records": records,
    }
