"""Backward-compatible facade for lite_bench.verifier."""

from __future__ import annotations

import time
from pathlib import Path

import litellm

from .verifier import (
    _PAUSE_AFTER_CONSECUTIVE_FAILURES,
    _RUBRICS,
    _SYSTEM_PROMPT,
    GLOBAL_JUDGE,
    KNOWN_LITELLM_PROVIDERS,
    PARTIAL_CREDIT_BENCHMARKS,
    PAUSE_CONTROLLER,
    PLACEHOLDER_LOCAL_API_KEY,
    HealthCheckResult,
    JudgeResult,
    LLMJudge,
    SpeedTestResult,
    VerifierConfig,
    VerifierEndpointConfig,
    VerifierPauseController,
    VerifierUnavailableError,
    _as_bool,
    _get_benchmark_domain,
    _is_transient_judge_error,
    _math_tolerance_note,
    _normalize_model_for_litellm,
    _parse_judge_json,
    _sanitize_for_rubric,
    load_saved_verifier_config,
    measure_model_speed,
    preflight_judge,
    save_verifier_config,
)

__all__ = [
    "GLOBAL_JUDGE",
    "HealthCheckResult",
    "JudgeResult",
    "KNOWN_LITELLM_PROVIDERS",
    "LLMJudge",
    "PARTIAL_CREDIT_BENCHMARKS",
    "PAUSE_CONTROLLER",
    "PLACEHOLDER_LOCAL_API_KEY",
    "Path",
    "SpeedTestResult",
    "VerifierConfig",
    "VerifierEndpointConfig",
    "VerifierPauseController",
    "VerifierUnavailableError",
    "_PAUSE_AFTER_CONSECUTIVE_FAILURES",
    "_RUBRICS",
    "_SYSTEM_PROMPT",
    "_as_bool",
    "_get_benchmark_domain",
    "_is_transient_judge_error",
    "_math_tolerance_note",
    "_normalize_model_for_litellm",
    "_parse_judge_json",
    "_sanitize_for_rubric",
    "litellm",
    "load_saved_verifier_config",
    "measure_model_speed",
    "preflight_judge",
    "save_verifier_config",
    "time",
]
