"""Engine callback bridge feeding live dashboard state."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ..engine import DefaultEngineCallbacks
from ..metadata import BENCHMARK_INFO
from .utils import scrub_secrets

if TYPE_CHECKING:
    from .engine import DashboardEngine


class EngineCallbacksBridge(DefaultEngineCallbacks):
    """Bridges :class:`lite_bench.engine` callbacks to :class:`DashboardEngine`."""

    def __init__(self, engine: DashboardEngine) -> None:
        self.engine = engine
        self._run_id = engine._run_id

    def on_event(self, model_name: str, message: str) -> None:
        if self.engine._run_id != self._run_id:
            return
        clean = scrub_secrets(message)
        with self.engine.state_lock:
            self.engine._log_locked(f"[{model_name}] {clean}")
            state = self.engine.states.get(model_name)
            if state:
                state.add_event(clean)

    def on_token(self, model_name: str, token_text: str, is_reasoning: bool = False) -> None:
        """Live per-token hook. Buffers separate rolling tails of the model's
        thinking (reasoning_content) and response content, plus arrival
        timestamps for a rolling tok/s."""
        if self.engine._run_id != self._run_id:
            return
        with self.engine.state_lock:
            state = self.engine.states.get(model_name)
            if not state:
                return
            try:
                if is_reasoning:
                    state.stream_reasoning = (state.stream_reasoning + token_text)[-3000:]
                else:
                    state.stream_text = (state.stream_text + token_text)[-3000:]
            except TypeError:
                return
            state.stream_tokens += 1
            state._q_token_started = True
            state._token_times.append(time.monotonic())

    def on_verifier_paused(self, model_name: str, bench_name: str, info: dict) -> None:
        if self.engine._run_id != self._run_id:
            return
        with self.engine.state_lock:
            state = self.engine.states.get(model_name)
            if state:
                state.status = "Paused"
                state.is_paused = True
            err_msg = info.get("primary_error", "Verifier connection failed")
            self.engine._log_locked(
                f"[{model_name}] ⚠️ VERIFIER OFFLINE on {bench_name}: {err_msg} — execution paused awaiting admin fix"
            )

    def on_verifier_resumed(self, model_name: str, bench_name: str) -> None:
        if self.engine._run_id != self._run_id:
            return
        with self.engine.state_lock:
            state = self.engine.states.get(model_name)
            if state:
                state.is_paused = False
                if state.status == "Paused":
                    state.status = "Running"
            self.engine._log_locked(
                f"[{model_name}] ✅ Verifier resumed on {bench_name} — continuing benchmark"
            )

    def on_benchmark_start(self, model_name: str, bench_name: str, total_questions: int) -> None:
        if self.engine._run_id != self._run_id:
            return
        with self.engine.state_lock:
            state = self.engine.states.get(model_name)
            if state:
                state.q_total += total_questions
                state.current_benchmark = bench_name
                info = BENCHMARK_INFO.get(bench_name, {})
                state.current_benchmark_display = info.get("display", bench_name)
                state.status = "Running"

    def on_question_start(
        self, model_name: str, bench_name: str, question_id: int, total_questions: int
    ) -> None:
        if self.engine._run_id != self._run_id:
            return
        with self.engine.state_lock:
            state = self.engine.states.get(model_name)
            if state:
                state.current_benchmark = bench_name
                info = BENCHMARK_INFO.get(bench_name, {})
                state.current_benchmark_display = info.get("display", bench_name)
                state.active_question_id = question_id
                state.in_flight += 1
                state.status = "Running"
                # New question: reset the live stream so the visualizer can
                # show PREFILL until the first token arrives, then the fresh
                # thinking/response for exactly this question.
                state.stream_text = ""
                state.stream_reasoning = ""
                state.stream_tokens = 0
                state._token_times.clear()
                state._q_token_started = False
                disp = state.current_benchmark_display or bench_name
                self.engine._log_locked(
                    f"[{model_name}] ⏳ Q#{question_id + 1}/{total_questions} ({disp}): Generating response..."
                )

    def on_question_retry(self, model_name: str, bench_name: str, info: dict) -> None:
        if self.engine._run_id != self._run_id:
            return
        with self.engine.state_lock:
            state = self.engine.states.get(model_name)
            err_clean = scrub_secrets(str(info.get("error", "")))
            if state:
                if "429" in err_clean.lower() or "rate limit" in err_clean.lower():
                    state.rate_limit_count += 1
                state.retry_note = (
                    f"⏳ Q#{info.get('question_id', 0)} attempt {info.get('attempt', '?')} failed "
                    f"({err_clean}); retrying in {info.get('backoff', 0):.0f}s"
                )
            attempt = info.get("attempt", 0)
            if attempt <= 3 or attempt % 5 == 0:
                max_str = info.get("max_attempts") or "∞"
                self.engine._log_locked(
                    f"[{model_name}] Q#{info.get('question_id', 0)} retry {attempt}/{max_str}: "
                    f"{err_clean} — waiting {info.get('backoff', 0):.0f}s for a good response"
                )

    def on_question_done(self, model_name: str, bench_name: str, detail: dict) -> None:
        if self.engine._run_id != self._run_id:
            return
        with self.engine.state_lock:
            state = self.engine.states.get(model_name)
            if not state:
                return

            state.current_benchmark = bench_name
            info = BENCHMARK_INFO.get(bench_name, {})
            state.current_benchmark_display = info.get("display", bench_name)
            if state.in_flight > 0:
                state.in_flight -= 1

            qi = detail.get("question_id", 0)
            status = detail.get("status", "error")
            score = float(detail.get("score", 0.0))

            state.q_index += 1
            state.retry_note = None
            if detail.get("is_truncated"):
                state.truncated_count += 1

            if status in ("success", "eval_error"):
                state.scored += 1
                state.correct += score
            if status == "eval_error":
                state.eval_error_count += 1
            if status == "error":
                state.failed += 1
                state.provider_error_count += 1

            state.input_tokens += detail.get("input_tokens", 0)
            state.output_tokens += detail.get("output_tokens", 0)
            state.thinking_tokens += detail.get("thinking_tokens", 0)
            state.total_tokens += detail.get("total_tokens", 0)

            tps = detail.get("tokens_per_second")
            if tps is not None:
                if state.avg_tps is None:
                    state.avg_tps = tps
                else:
                    state.avg_tps = (state.avg_tps * 0.8) + (tps * 0.2)

            resp = detail.get("response", "")
            if resp and status != "error":
                state.latest_snippet = resp[:150].replace("\n", " ")

            error_msg = scrub_secrets(detail.get("error_msg", ""))
            if status in ("error", "eval_error") and error_msg:
                state.last_error = f"Q#{qi}: {error_msg[:4000]}"
            elif status == "success":
                state.last_error = None

            q_entry = {
                "index": qi,
                "benchmark": bench_name,
                "prompt": detail.get("prompt", "")[:8000],
                "status": status,
                "score": score,
                "expected_answer": detail.get("expected_answer", ""),
                "extracted_answer": detail.get("extracted_answer", ""),
                "judge_response": detail.get("judge_response", ""),
                "response_text": resp[:8000],
                "error_msg": error_msg[:2000],
                "input_tokens": detail.get("input_tokens", 0),
                "output_tokens": detail.get("output_tokens", 0),
                "thinking_tokens": detail.get("thinking_tokens", 0),
                "total_tokens": detail.get("total_tokens", 0),
                "finish_reason": detail.get("finish_reason"),
                "is_truncated": bool(detail.get("is_truncated")),
                "time_ms": detail.get("total_time_ms"),
                "tps": tps,
                "cost_usd": detail.get("cost_usd"),
            }
            state.questions.append(q_entry)

    def on_benchmark_done(self, model_name: str, bench_name: str, summary: dict) -> None:
        if self.engine._run_id != self._run_id:
            return
        with self.engine.state_lock:
            state = self.engine.states.get(model_name)
            if state:
                state.benchmark_scores[bench_name] = summary.get("score", 0.0)

    def on_model_done(self, model_name: str, reason: str = "completed") -> None:
        if self.engine._run_id != self._run_id:
            return
        with self.engine.state_lock:
            state = self.engine.states.get(model_name)
            if state:
                if state.status in ("Stopped", "Failed"):
                    return
                state.is_finished = True
                if reason == "stopped":
                    state.status = "Stopped"
                elif reason == "fatal":
                    state.is_failed = True
                    state.fatal_error = "Provider fatal error"
                    state.status = "Failed"
                else:
                    state.status = "Completed"
