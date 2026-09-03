"""High-speed benchmark question execution engine without judging.

Queries models rapidly, captures streamed thinking and response tokens,
and progressively appends records to a RecordingSession on disk.
"""

from __future__ import annotations

import queue
import threading
import time
from datetime import datetime, timezone
from typing import Any

from ..benchmarks import create_benchmark
from ..config import BenchmarkConfig, Config, ModelConfig
from ..engine.callbacks import _interruptible_sleep
from ..engine.scoring import _is_retryable_error, _retry_backoff, is_http_error
from ..logging_utils import get_logger
from ..providers import GenerationResult, generate, redact_secrets
from .session_store import (
    RecordedQuestion,
    RecordingSession,
    create_session,
    find_latest_session_for_model,
    load_session,
)

log = get_logger("fast_recorder.engine")


class FastRecorderCallbacks:
    """Callbacks for live GUI and CLI streaming telemetry."""

    def on_session_start(self, session: RecordingSession, resumed: bool = False, total_existing: int = 0) -> None: ...
    def on_benchmark_start(self, bench_name: str, total_questions: int, already_recorded: int = 0) -> None: ...
    def on_benchmark_skipped(self, bench_name: str, recorded_count: int, total_questions: int) -> None: ...
    def on_question_start(self, q_idx: int, total_questions: int, bench_name: str, prompt: str, worker_id: int = 1) -> None: ...
    def on_token(self, token: str, is_thinking: bool, worker_id: int = 1) -> None: ...
    def on_question_done(self, record: RecordedQuestion, worker_id: int = 1) -> None: ...
    def on_benchmark_done(self, bench_name: str, count: int) -> None: ...
    def on_session_done(self, session: RecordingSession) -> None: ...
    def on_error(self, message: str) -> None: ...
    def on_retry(self, q_idx: int, attempt: int, max_attempts: int, backoff: float, error: str, worker_id: int = 1) -> None: ...


class FastRecorderEngine:
    """Orchestrates fast benchmark recording without waiting for judges."""

    def __init__(
        self,
        config: Config,
        model: ModelConfig,
        benchmarks: list[str],
        sample_limit: int | None = None,
        callbacks: FastRecorderCallbacks | None = None,
        session_id: str | None = None,
        existing_session: RecordingSession | None = None,
        resume: bool = True,
        workers: int = 1,
    ):
        self.config = config
        self.model = model
        self.benchmark_names = benchmarks
        self.sample_limit = sample_limit
        self.callbacks = callbacks or FastRecorderCallbacks()
        self.session_id = session_id
        self.existing_session = existing_session
        self.resume = resume
        self.workers = max(1, workers)

        self._session_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._is_running = False
        self._current_session: RecordingSession | None = None

    @property
    def is_running(self) -> bool:
        return self._is_running

    def request_stop(self) -> None:
        """Signal the engine to stop gracefully."""
        self._stop_event.set()

    def should_stop(self) -> bool:
        return self._stop_event.is_set()

    def run(self) -> RecordingSession:
        """Run the recording loop sequentially across requested benchmarks."""
        self._is_running = True
        self._stop_event.clear()

        # Enforce max thinking effort on model if not specified
        if not self.model.thinking_effort:
            self.model = ModelConfig(
                id=self.model.id,
                name=self.model.name,
                thinking_effort="max",
                max_tokens=self.model.max_tokens or self.config.settings.max_tokens,
                api_base=self.model.api_base,
                api_key_env=self.model.api_key_env,
                quantization=self.model.quantization,
                kv_quant=self.model.kv_quant,
                flash_attention=self.model.flash_attention,
                extra_params=self.model.extra_params,
            )

        rec_dir = self.config.settings.results_dir + "/recordings"
        resumed = False

        if self.existing_session is not None:
            self._current_session = self.existing_session
            resumed = True
            for b in self.benchmark_names:
                if b not in self._current_session.benchmarks:
                    self._current_session.benchmarks.append(b)
            self._current_session.mark_status("recording")
        elif self.session_id:
            try:
                self._current_session = load_session(self.session_id, recordings_dir=rec_dir)
                resumed = True
                for b in self.benchmark_names:
                    if b not in self._current_session.benchmarks:
                        self._current_session.benchmarks.append(b)
                self._current_session.mark_status("recording")
            except Exception:
                self._current_session = create_session(
                    model=self.model,
                    benchmarks=self.benchmark_names,
                    recordings_dir=rec_dir,
                    session_id=self.session_id,
                )
        elif self.resume:
            prev = find_latest_session_for_model(
                self.model.name or self.model.id,
                recordings_dir=rec_dir,
                must_have_records=True,
            )
            if prev and prev.status in ("recording", "interrupted"):
                self._current_session = prev
                resumed = True
                for b in self.benchmark_names:
                    if b not in self._current_session.benchmarks:
                        self._current_session.benchmarks.append(b)
                self._current_session.mark_status("recording")
                log.info(
                    f"Resuming previous session {prev.session_id} with "
                    f"{prev.recorded_count} existing records."
                )
            else:
                self._current_session = create_session(
                    model=self.model,
                    benchmarks=self.benchmark_names,
                    recordings_dir=rec_dir,
                )
        else:
            self._current_session = create_session(
                model=self.model,
                benchmarks=self.benchmark_names,
                recordings_dir=rec_dir,
            )

        try:
            self.callbacks.on_session_start(
                self._current_session,
                resumed=resumed,
                total_existing=self._current_session.recorded_count,
            )
        except TypeError:
            self.callbacks.on_session_start(self._current_session)
        except Exception as e:
            log.warning(f"Error in on_session_start: {e}")

        try:
            for bench_name in self.benchmark_names:
                if self.should_stop():
                    break

                bench_cfg = self.config.benchmarks.get(bench_name)
                if not bench_cfg:
                    # Fallback benchmark config if not in config.yaml
                    bench_cfg = BenchmarkConfig(name=bench_name, enabled=True, num_samples=50)

                self._record_benchmark(bench_name, bench_cfg)

            if self.should_stop():
                self._current_session.mark_status("interrupted")
            else:
                self._current_session.mark_status("completed")

        except Exception as exc:
            log.exception(f"Unexpected engine failure: {exc}")
            self.callbacks.on_error(f"Engine failure: {redact_secrets(str(exc))}")
            if self._current_session:
                self._current_session.mark_status("interrupted")
        finally:
            self._is_running = False
            try:
                self.callbacks.on_session_done(self._current_session)
            except Exception as e:
                log.warning(f"Error in on_session_done: {e}")

        return self._current_session

    def _record_benchmark(self, bench_name: str, bench_cfg: BenchmarkConfig) -> None:
        """Run question generation for a single benchmark with skip support."""
        settings = self.config.settings

        try:
            bench_obj = create_benchmark(bench_name, bench_cfg, settings)
            questions = bench_obj.load()
        except Exception as load_err:
            msg = f"Failed to load benchmark {bench_name}: {redact_secrets(str(load_err))}"
            log.error(msg)
            self.callbacks.on_error(msg)
            return

        if self.sample_limit and self.sample_limit > 0:
            questions = questions[: self.sample_limit]

        total_qs = len(questions)

        # Check which questions are already answered in this session for this benchmark
        already_done_qids = (
            self._current_session.get_recorded_qids(bench_name)
            if self._current_session
            else set()
        )

        # If all questions in this benchmark are already answered, skip the benchmark!
        if len(already_done_qids) >= total_qs and total_qs > 0:
            log.info(
                f"Skipping benchmark {bench_name}: all {len(already_done_qids)}/{total_qs} "
                "questions already recorded in this session."
            )
            try:
                self.callbacks.on_benchmark_skipped(bench_name, len(already_done_qids), total_qs)
            except Exception:
                pass
            return

        try:
            self.callbacks.on_benchmark_start(bench_name, total_qs, len(already_done_qids))
        except TypeError:
            self.callbacks.on_benchmark_start(bench_name, total_qs)
        except Exception:
            pass

        # Build queue of remaining questions
        q_queue: queue.Queue[tuple[int, Any]] = queue.Queue()
        for qi, q in enumerate(questions):
            if qi not in already_done_qids:
                q_queue.put((qi, q))

        recorded_in_bench = len(already_done_qids)
        rec_lock = threading.Lock()
        actual_workers = min(self.workers, max(1, q_queue.qsize()))

        def _worker_loop(worker_id: int) -> None:
            nonlocal recorded_in_bench
            while not q_queue.empty() and not self.should_stop():
                try:
                    qi, q = q_queue.get_nowait()
                except queue.Empty:
                    break

                try:
                    record = self._record_single_question(
                        qi, q, bench_obj, bench_name, total_qs, worker_id=worker_id
                    )
                    if record:
                        with self._session_lock:
                            if self._current_session:
                                self._current_session.append_record(record)
                        with rec_lock:
                            recorded_in_bench += 1
                        try:
                            self.callbacks.on_question_done(record, worker_id=worker_id)
                        except TypeError:
                            self.callbacks.on_question_done(record)
                        except Exception:
                            pass
                finally:
                    q_queue.task_done()

        if actual_workers <= 1:
            _worker_loop(1)
        else:
            threads = [
                threading.Thread(target=_worker_loop, args=(w + 1,), daemon=True)
                for w in range(actual_workers)
            ]
            for t in threads:
                t.start()

            for t in threads:
                while t.is_alive():
                    t.join(timeout=0.2)
                    if self.should_stop():
                        break

        try:
            self.callbacks.on_benchmark_done(bench_name, recorded_in_bench)
        except Exception:
            pass

    def _record_single_question(
        self,
        qi: int,
        q: dict[str, Any],
        bench_obj: Any,
        bench_name: str,
        total_qs: int,
        worker_id: int = 1,
    ) -> RecordedQuestion | None:
        """Query the model for one question with streaming & retry backoff."""
        prompt = bench_obj.format_prompt(q)

        try:
            self.callbacks.on_question_start(qi, total_qs, bench_name, prompt, worker_id=worker_id)
        except TypeError:
            self.callbacks.on_question_start(qi, total_qs, bench_name, prompt)
        except Exception:
            pass

        # Buffers for streaming
        thinking_buffer: list[str] = []
        response_buffer: list[str] = []
        in_think_tag = False

        def _handle_token(token_text: str, is_thinking: bool = False) -> None:
            nonlocal in_think_tag
            if not token_text:
                return

            if is_thinking:
                thinking_buffer.append(token_text)
                try:
                    self.callbacks.on_token(token_text, True, worker_id=worker_id)
                except TypeError:
                    self.callbacks.on_token(token_text, True)
                except Exception:
                    pass
                return

            # Check for <think> and </think> tags in the regular stream
            if "<think>" in token_text:
                parts = token_text.split("<think>", 1)
                if parts[0]:
                    response_buffer.append(parts[0])
                    try:
                        self.callbacks.on_token(parts[0], False, worker_id=worker_id)
                    except TypeError:
                        self.callbacks.on_token(parts[0], False)
                    except Exception:
                        pass
                in_think_tag = True
                if "</think>" in parts[1]:
                    tparts = parts[1].split("</think>", 1)
                    thinking_buffer.append(tparts[0])
                    try:
                        self.callbacks.on_token(tparts[0], True, worker_id=worker_id)
                    except TypeError:
                        self.callbacks.on_token(tparts[0], True)
                    except Exception:
                        pass
                    in_think_tag = False
                    if tparts[1]:
                        response_buffer.append(tparts[1])
                        try:
                            self.callbacks.on_token(tparts[1], False, worker_id=worker_id)
                        except TypeError:
                            self.callbacks.on_token(tparts[1], False)
                        except Exception:
                            pass
                else:
                    thinking_buffer.append(parts[1])
                    try:
                        self.callbacks.on_token(parts[1], True, worker_id=worker_id)
                    except TypeError:
                        self.callbacks.on_token(parts[1], True)
                    except Exception:
                        pass
                return

            if in_think_tag:
                if "</think>" in token_text:
                    parts = token_text.split("</think>", 1)
                    thinking_buffer.append(parts[0])
                    try:
                        self.callbacks.on_token(parts[0], True, worker_id=worker_id)
                    except TypeError:
                        self.callbacks.on_token(parts[0], True)
                    except Exception:
                        pass
                    in_think_tag = False
                    if parts[1]:
                        response_buffer.append(parts[1])
                        try:
                            self.callbacks.on_token(parts[1], False, worker_id=worker_id)
                        except TypeError:
                            self.callbacks.on_token(parts[1], False)
                        except Exception:
                            pass
                else:
                    thinking_buffer.append(token_text)
                    try:
                        self.callbacks.on_token(token_text, True, worker_id=worker_id)
                    except TypeError:
                        self.callbacks.on_token(token_text, True)
                    except Exception:
                        pass
                return

            response_buffer.append(token_text)
            try:
                self.callbacks.on_token(token_text, False, worker_id=worker_id)
            except TypeError:
                self.callbacks.on_token(token_text, False)
            except Exception:
                pass

        max_attempts: int | None
        try:
            _raw_max = int(getattr(self.config.settings, "max_retries", 0))
        except (TypeError, ValueError):
            _raw_max = 0
        # 0 = unlimited until Force Stop (same semantics as the main engine);
        # positive values cap total generate attempts per question.
        max_attempts = _raw_max if _raw_max > 0 else None
        attempt = 0
        gen_result: GenerationResult | None = None
        gen_error: Exception | None = None
        start_time = time.perf_counter()

        while (max_attempts is None or attempt < max_attempts) and not self.should_stop():
            try:
                thinking_buffer.clear()
                response_buffer.clear()
                in_think_tag = False

                gen_result = generate(
                    self.model,
                    prompt,
                    self.config.settings,
                    on_token=_handle_token,
                )
                gen_error = None
                break
            except Exception as e:
                gen_error = e
                attempt += 1

                # If non-retryable and not http error, don't loop
                if not _is_retryable_error(e) and not is_http_error(e):
                    log.warning(f"Q#{qi} permanent non-retryable error: {redact_secrets(str(e))[:250]}")
                    break

                if max_attempts is not None and attempt >= max_attempts:
                    break

                # Backoff with jitter (rate limits wait out a 60s+ floor).
                backoff = _retry_backoff(attempt, str(e).lower())
                log.warning(
                    f"Q#{qi} attempt {attempt}/{max_attempts} failed ({redact_secrets(str(e))[:200]}); "
                    f"retrying in {backoff:.0f}s..."
                )
                try:
                    self.callbacks.on_retry(qi, attempt, max_attempts, backoff, redact_secrets(str(e))[:200], worker_id=worker_id)
                except TypeError:
                    self.callbacks.on_retry(qi, attempt, max_attempts, backoff, redact_secrets(str(e))[:200])
                except Exception:
                    pass

                if _interruptible_sleep(backoff, self.should_stop):
                    break

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        now_iso = datetime.now(timezone.utc).isoformat()

        if self.should_stop() and gen_result is None:
            return None

        # Assemble thinking text
        combined_thinking = "".join(thinking_buffer).strip()

        if gen_result is None:
            err_str = redact_secrets(str(gen_error)) if gen_error else "Generation aborted"
            is_http = is_http_error(gen_error or "")
            return RecordedQuestion(
                question_id=qi,
                benchmark=bench_name,
                q=q,
                prompt=prompt,
                response=f"[{'HTTP Error' if is_http else 'Error'}: {err_str[:400]}]",
                thinking_text=combined_thinking,
                input_tokens=0,
                output_tokens=0,
                thinking_tokens=0,
                total_tokens=0,
                total_time_ms=elapsed_ms,
                tokens_per_second=0.0,
                finish_reason="error",
                is_truncated=False,
                recorded_at=now_iso,
                judged=False,
                judgment={"status": "http_error" if is_http else "error", "error": err_str[:1000]},
            )

        # Successful generation
        full_response = gen_result.text
        # If response was empty but tokens were buffered in response_buffer
        if not full_response and response_buffer:
            full_response = "".join(response_buffer)

        # If thinking tokens were not counted by provider, estimate from thinking_buffer
        thinking_tokens = gen_result.thinking_tokens
        if not thinking_tokens and combined_thinking:
            thinking_tokens = max(1, int(len(combined_thinking.split()) * 1.33))

        total_tokens = gen_result.total_tokens or (gen_result.input_tokens + gen_result.output_tokens + thinking_tokens)
        tps = gen_result.tokens_per_second
        if not tps and elapsed_ms > 0 and gen_result.output_tokens:
            tps = round(gen_result.output_tokens / (elapsed_ms / 1000.0), 2)

        return RecordedQuestion(
            question_id=qi,
            benchmark=bench_name,
            q=q,
            prompt=prompt,
            response=full_response,
            thinking_text=combined_thinking,
            input_tokens=gen_result.input_tokens,
            output_tokens=gen_result.output_tokens,
            thinking_tokens=thinking_tokens,
            total_tokens=total_tokens,
            total_time_ms=gen_result.total_time_ms or elapsed_ms,
            tokens_per_second=tps,
            finish_reason=gen_result.finish_reason,
            is_truncated=gen_result.is_truncated,
            recorded_at=now_iso,
            judged=False,
            judgment=None,
        )
