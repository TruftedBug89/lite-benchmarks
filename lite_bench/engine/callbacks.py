"""Engine event protocols, callback implementations, and interruptible sleep."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

from rich.console import Console

from ..logging_utils import get_logger, log_ref
from ..providers import redact_secrets

console = Console()
log = get_logger("engine")


class EngineCallbacks(Protocol):
    """Protocol for receiving engine lifecycle and telemetry events."""

    def on_event(self, model_name: str, message: str) -> None: ...
    def on_benchmark_start(self, model_name: str, bench_name: str, total_questions: int) -> None: ...
    def on_question_start(self, model_name: str, bench_name: str, question_id: int, total_questions: int) -> None: ...
    def on_question_retry(self, model_name: str, bench_name: str, info: dict) -> None: ...
    def on_question_done(self, model_name: str, bench_name: str, detail: dict) -> None: ...
    def on_benchmark_done(self, model_name: str, bench_name: str, summary: dict) -> None: ...
    def on_model_done(self, model_name: str) -> None: ...
    def on_verifier_paused(self, model_name: str, bench_name: str, info: dict) -> None: ...
    def on_verifier_resumed(self, model_name: str, bench_name: str) -> None: ...
    def on_token(self, model_name: str, token_text: str) -> None: ...


class DefaultEngineCallbacks:
    """Standard console and log event handler."""

    def on_event(self, model_name: str, message: str) -> None:
        console.print(f"[{model_name}] {message}{log_ref()}")
        log.info(f"[{model_name}] {redact_secrets(message)}")

    def on_benchmark_start(self, model_name: str, bench_name: str, total_questions: int) -> None:
        log.info(f"[{model_name}] benchmark {bench_name} starting: {total_questions} questions")

    def on_question_start(self, model_name: str, bench_name: str, question_id: int, total_questions: int) -> None:
        pass

    def on_question_retry(self, model_name: str, bench_name: str, info: dict) -> None:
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
    """Sleep in 0.5s slices so Force Stop is honored mid-backoff."""
    deadline = time.monotonic() + seconds
    while True:
        if should_stop and should_stop():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.5, remaining))
