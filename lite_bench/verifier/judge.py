"""LLM Judge configuration dataclasses, results, and pause controllers."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..logging_utils import get_logger

log = get_logger("llm_verifier")


class VerifierPauseController:
    """Thread-safe controller for Admin Pause and Resume during benchmark runs."""

    def __init__(self) -> None:
        self._is_paused = False
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._lock = threading.Lock()
        self._pause_info: dict[str, Any] = {}

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._is_paused

    @property
    def pause_info(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._pause_info)

    def trigger_pause(
        self,
        primary_err: str,
        fallback_err: str | None = None,
        model: str = "",
        benchmark: str = "",
    ) -> None:
        with self._lock:
            if not self._is_paused:
                self._is_paused = True
                self._resume_event.clear()
                self._pause_info = {
                    "primary_error": primary_err,
                    "fallback_error": fallback_err,
                    "model": model,
                    "benchmark": benchmark,
                    "timestamp": time.time(),
                }
                log.warning(
                    f"ADMIN PAUSE triggered for model '{model}' on benchmark '{benchmark}': "
                    f"primary_err={primary_err}, fallback_err={fallback_err}"
                )

    def get_pause_info(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._pause_info)

    def resume(self) -> None:
        with self._lock:
            self._is_paused = False
            self._pause_info = {}
            self._resume_event.set()
            log.info("ADMIN RESUME triggered: all benchmark worker threads released.")

    def wait_if_paused(self, should_stop: Callable[[], bool] | None = None) -> bool:
        """Wait until resumed or force-stopped. Returns True if stopped."""
        while self._is_paused:
            if should_stop and should_stop():
                return True
            self._resume_event.wait(timeout=0.5)
        return False


PAUSE_CONTROLLER = VerifierPauseController()


class VerifierUnavailableError(Exception):
    """Raised when both primary and secondary verifier providers fail."""

    def __init__(self, primary_error: str, fallback_error: str | None = None):
        msg = f"Primary verifier failed: {primary_error}"
        if fallback_error:
            msg += f" | Fallback verifier failed: {fallback_error}"
        super().__init__(msg)
        self.primary_error = primary_error
        self.fallback_error = fallback_error


@dataclass
class VerifierEndpointConfig:
    """Configuration for a single verifier model endpoint."""

    model: str = "openai/gpt-4o"
    api_base: str | None = None
    api_key_env: str = "VERIFIER_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 4096
    # Reasoning effort for the judge itself ("max", "high", "medium", "low",
    # or None to send nothing). The judge must think hard about every
    # verdict, so this defaults to "high". Sent as ``reasoning_effort``
    # (mapped to the provider wire value); endpoints that reject the
    # parameter fall back to a single un-thinking call.
    thinking: str | None = "high"
    extra_params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.temperature = max(0.0, min(2.0, float(self.temperature)))
        if self.thinking is not None:
            t = str(self.thinking).strip().lower()
            self.thinking = t if t in ("max", "high", "medium", "low") else None

    def resolve_api_key(self) -> str | None:
        """Resolve the API key securely from the environment variable."""
        if not self.api_key_env:
            return None
        return os.environ.get(self.api_key_env, "").strip() or None


@dataclass
class VerifierConfig:
    """Top-level configuration for the LLM judge system."""

    enabled: bool = True
    primary: VerifierEndpointConfig = field(default_factory=VerifierEndpointConfig)
    fallback: VerifierEndpointConfig | None = None
    timeout: int = 60
    max_retries: int = 3


@dataclass
class JudgeResult:
    """Structured evaluation output returned by the LLM Judge."""

    score: float
    is_correct: bool
    extracted_answer: str
    reasoning: str
    judge_response: str
    provider_used: str
    time_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass
class HealthCheckResult:
    """Results of a pre-flight verifier connection check."""

    ok: bool
    provider: str
    model: str
    api_base: str | None
    api_key_env: str
    key_found: bool
    status_message: str
    latency_ms: float | None = None
    sample_response: str | None = None


@dataclass
class SpeedTestResult:
    """Results of a pre-flight model speed benchmark."""

    ok: bool
    model: str
    api_base: str | None
    ttft_ms: float | None = None
    total_time_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_per_second: float | None = None
    output_text: str = ""
    error_msg: str | None = None


PARTIAL_CREDIT_BENCHMARKS: frozenset[str] = frozenset()
PLACEHOLDER_LOCAL_API_KEY = "local-verifier"
_PAUSE_AFTER_CONSECUTIVE_FAILURES = 5
