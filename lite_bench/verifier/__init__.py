"""LLM-as-a-Judge verification subsystem."""

from __future__ import annotations

import time
from pathlib import Path

import litellm

from .client import (
    GLOBAL_JUDGE,
    LLMJudge,
    _is_transient_judge_error,
)
from .evaluators import (
    KNOWN_LITELLM_PROVIDERS,
    _as_bool,
    _normalize_model_for_litellm,
    _parse_judge_json,
    load_saved_verifier_config,
    save_verifier_config,
)
from .judge import (
    _PAUSE_AFTER_CONSECUTIVE_FAILURES,
    PARTIAL_CREDIT_BENCHMARKS,
    PAUSE_CONTROLLER,
    PLACEHOLDER_LOCAL_API_KEY,
    HealthCheckResult,
    JudgeResult,
    SpeedTestResult,
    VerifierConfig,
    VerifierEndpointConfig,
    VerifierPauseController,
    VerifierUnavailableError,
)
from .prompts import (
    _RUBRICS,
    _SYSTEM_PROMPT,
    _get_benchmark_domain,
    _math_tolerance_note,
    _sanitize_for_rubric,
)
from .speed import (
    measure_model_speed,
    preflight_judge,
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
