"""LLM-as-a-Judge client class coordinating primary and fallback verification."""

from __future__ import annotations

import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import litellm

from ..logging_utils import get_logger, scrub
from .evaluators import (
    _as_bool,
    _normalize_model_for_litellm,
    _parse_judge_json,
    load_saved_verifier_config,
    save_verifier_config,
)
from .judge import (
    _PAUSE_AFTER_CONSECUTIVE_FAILURES,
    PARTIAL_CREDIT_BENCHMARKS,
    PLACEHOLDER_LOCAL_API_KEY,
    HealthCheckResult,
    JudgeResult,
    VerifierConfig,
    VerifierEndpointConfig,
    VerifierUnavailableError,
)
from .prompts import (
    _RUBRICS,
    _SYSTEM_PROMPT,
    _get_benchmark_domain,
    _math_tolerance_note,
    _sanitize_for_rubric,
)

log = get_logger("llm_verifier")


def _judge_sleep(seconds: float) -> None:
    mod = sys.modules.get("lite_bench.llm_verifier")
    if mod and hasattr(mod, "time"):
        mod.time.sleep(seconds)
    else:
        time.sleep(seconds)

_TRANSIENT_STATUS = re.compile(r"\b(?:429|500|502|503|504)\b")
_TRANSIENT_HINTS = (
    "rate limit",
    "ratelimit",
    "timeout",
    "timed out",
    "server error",
    "bad gateway",
    "service unavailable",
    "overloaded",
    "connection",
    "temporarily",
)

_UNSUPPORTED_PARAM_HINTS = (
    "unsupported",
    "unexpected keyword",
    "not supported",
    "invalid parameter",
    "unrecognized",
    "unknown parameter",
)


def _map_judge_effort(effort: str) -> str:
    """Map a judge thinking level to the provider wire value."""
    e = (effort or "").strip().lower()
    if e in ("max", "high"):
        return "high"
    if e in ("medium", "mid"):
        return "medium"
    if e in ("low", "min"):
        return "low"
    return "high"


def _is_unsupported_param_error(e: Exception) -> bool:
    s = str(e).lower()
    return any(h in s for h in _UNSUPPORTED_PARAM_HINTS)


def _is_transient_judge_error(e: Exception) -> bool:
    s = str(e).lower()
    return bool(_TRANSIENT_STATUS.search(s)) or any(h in s for h in _TRANSIENT_HINTS)


class LLMJudge:
    """Thread-safe Multi-Provider LLM-as-a-Judge system."""

    def __init__(
        self,
        config: VerifierConfig | None = None,
        persistence_path: str | Path = "results/verifier_config.json",
    ) -> None:
        self.config = config or load_saved_verifier_config(persistence_path)
        self.persistence_path = Path(persistence_path)
        self._lock = threading.Lock()
        self._consecutive_failures = 0

    def save(self) -> None:
        with self._lock:
            save_verifier_config(self.config, self.persistence_path)

    def identity(self) -> list[dict[str, str | None]]:
        with self._lock:
            endpoints = [self.config.primary]
            if self.config.fallback and self.config.fallback.model:
                endpoints.append(self.config.fallback)
            return [
                {"model": ep.model, "api_base": ep.api_base, "api_key_env": ep.api_key_env}
                for ep in endpoints
            ]

    def update_config(
        self,
        primary_model: str | None = None,
        primary_api_base: str | None = None,
        primary_key_env: str | None = None,
        primary_thinking: str | None = None,
        fallback_model: str | None = None,
        fallback_api_base: str | None = None,
        fallback_key_env: str | None = None,
        fallback_thinking: str | None = None,
        enabled: bool | None = None,
        persist: bool = True,
    ) -> None:
        with self._lock:
            if enabled is not None:
                self.config.enabled = bool(enabled)
            if primary_model:
                self.config.primary.model = primary_model.strip()
            if primary_api_base is not None:
                self.config.primary.api_base = primary_api_base.strip() or None
            if primary_key_env is not None:
                self.config.primary.api_key_env = primary_key_env.strip() or None
            if primary_thinking is not None:
                t = primary_thinking.strip().lower()
                self.config.primary.thinking = t if t in ("max", "high", "medium", "low") else None

            if fallback_model is not None:
                if fallback_model.strip():
                    if self.config.fallback is None:
                        self.config.fallback = VerifierEndpointConfig(
                            model=fallback_model.strip(),
                            api_base=fallback_api_base.strip() if fallback_api_base else None,
                            api_key_env=fallback_key_env if fallback_key_env is not None else "VERIFIER_API_KEY",
                        )
                        if fallback_key_env is not None:
                            self.config.fallback.api_key_env = fallback_key_env.strip() or None
                    else:
                        self.config.fallback.model = fallback_model.strip()
                        if fallback_api_base is not None:
                            self.config.fallback.api_base = fallback_api_base.strip() or None
                        if fallback_key_env is not None:
                            self.config.fallback.api_key_env = fallback_key_env.strip() or None
                else:
                    self.config.fallback = None

            if fallback_thinking is not None and self.config.fallback is not None:
                t = fallback_thinking.strip().lower()
                self.config.fallback.thinking = t if t in ("max", "high", "medium", "low") else None

            if persist:
                try:
                    save_verifier_config(self.config, self.persistence_path)
                except Exception as e:
                    log.warning(f"Could not persist verifier config: {e}")

    def _call_provider(
        self, endpoint: VerifierEndpointConfig, messages: list[dict[str, str]]
    ) -> tuple[str, dict[str, int], float]:
        api_key = endpoint.resolve_api_key()
        api_base = endpoint.api_base.strip().rstrip("/") if endpoint.api_base else None
        model = _normalize_model_for_litellm(endpoint.model, api_base)
        if not api_key and api_base:
            api_key = PLACEHOLDER_LOCAL_API_KEY
        with self._lock:
            timeout = self.config.timeout
            retries = max(0, int(self.config.max_retries))

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": endpoint.temperature,
            "max_tokens": endpoint.max_tokens,
            "timeout": timeout,
            "num_retries": 0,
        }
        if api_base:
            kwargs["api_base"] = api_base
        if api_key:
            kwargs["api_key"] = api_key
        # The judge itself reasons at high effort (Gemini Flash Lite included):
        # LiteLLM translates reasoning_effort for providers that support it
        # (o-series, Anthropic, Gemini thinkingBudget via proxy). Endpoints
        # that reject the parameter get one fallback call without it.
        thinking = (endpoint.thinking or "high").strip().lower()
        if thinking:
            kwargs["reasoning_effort"] = _map_judge_effort(thinking)
        if endpoint.extra_params:
            for k, v in endpoint.extra_params.items():
                if k not in ("model", "messages", "api_key", "api_base", "timeout"):
                    kwargs[k] = v

        start = time.perf_counter()
        resp: Any = None
        for attempt in range(retries + 1):
            try:
                resp = litellm.completion(**kwargs)
                break
            except Exception as e:
                if "reasoning_effort" in kwargs and _is_unsupported_param_error(e):
                    log.warning(
                        f"Judge endpoint {model} rejected reasoning_effort; "
                        f"retrying once without it ({scrub(str(e))[:150]})"
                    )
                    kwargs.pop("reasoning_effort", None)
                    try:
                        resp = litellm.completion(**kwargs)
                        break
                    except Exception as e2:
                        raise e2
                if attempt < retries and _is_transient_judge_error(e):
                    backoff = min(8.0, 1.5 * (2 ** attempt))
                    log.warning(
                        f"Judge endpoint {model} transient error (attempt {attempt + 1}/"
                        f"{retries + 1}): {scrub(str(e))}; retrying in {backoff:.0f}s"
                    )
                    _judge_sleep(backoff)
                    continue
                raise
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        choices = getattr(resp, "choices", None)
        if not choices:
            raise RuntimeError("Verifier returned no choices.")
        message = getattr(choices[0], "message", None)
        content = str(getattr(message, "content", "") or "")
        if not content.strip():
            reasoning = str(getattr(message, "reasoning_content", "") or "")
            parsed = _parse_judge_json(reasoning) if reasoning else None
            if isinstance(parsed, dict) and ("is_correct" in parsed or "score" in parsed):
                log.warning(
                    "Judge returned empty content; extracted a verdict JSON from reasoning_content"
                )
                content = reasoning
            else:
                finish = getattr(choices[0], "finish_reason", None)
                hint = (
                    " (finish_reason=length — the judge model spent its whole token "
                    "budget reasoning; increase max_tokens in results/verifier_config.json)"
                    if finish == "length"
                    else ""
                )
                raise RuntimeError(f"Verifier returned empty content.{hint}")

        usage = getattr(resp, "usage", None)
        token_info = {
            "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }
        return content, token_info, elapsed_ms

    def _parse_with_retries(
        self, endpoint: VerifierEndpointConfig, messages: list[dict[str, str]]
    ) -> tuple[dict[str, Any], dict[str, int], float]:
        retries = max(0, int(self.config.max_retries))
        last_err = "unparseable judge output"
        for attempt in range(retries + 1):
            content, tokens, elapsed_ms = self._call_provider(endpoint, messages)
            parsed = _parse_judge_json(content)
            if parsed is not None:
                return parsed, tokens, elapsed_ms
            last_err = f"unparseable judge output: {content[:200]}"
            if attempt < retries:
                _judge_sleep(min(4.0, 1.0 * (attempt + 1)))
        raise RuntimeError(last_err)

    def _result_from_parsed(
        self,
        parsed: dict[str, Any],
        tokens: dict[str, int],
        elapsed_ms: float,
        provider_label: str,
        domain: str,
        bench_name: str,
        verdict_suffix: str = "",
    ) -> JudgeResult:
        is_correct = _as_bool(parsed.get("is_correct"))
        _raw = parsed.get("score", 1.0 if is_correct else 0.0)
        try:
            score = float(_raw)
        except (TypeError, ValueError):
            score = 1.0 if is_correct else 0.0
        if score != score or score == float("inf") or score == float("-inf"):
            score = 1.0 if is_correct else 0.0
        score = max(0.0, min(1.0, score))
        if domain == "math" and (bench_name or "").lower() not in PARTIAL_CREDIT_BENCHMARKS:
            score = 1.0 if score >= 0.5 else 0.0
        return JudgeResult(
            score=score,
            is_correct=bool(is_correct if is_correct is not None else score >= 0.5),
            extracted_answer=str(parsed.get("extracted_answer", "N/A")),
            reasoning=str(parsed.get("reasoning", "")),
            judge_response=str(parsed.get("verdict", f"Score: {score}")) + verdict_suffix,
            provider_used=provider_label,
            time_ms=elapsed_ms,
            input_tokens=tokens.get("input_tokens", 0),
            output_tokens=tokens.get("output_tokens", 0),
            total_tokens=tokens.get("total_tokens", 0),
        )

    def verify(
        self,
        bench_name: str,
        prompt: str,
        candidate_response: str,
        ground_truth: str,
        domain_override: str | None = None,
    ) -> JudgeResult:
        """Evaluate a model candidate response using LLM Judge with failover."""
        with self._lock:
            if not self.config.enabled:
                return JudgeResult(
                    score=0.0,
                    is_correct=False,
                    extracted_answer="[Judge Disabled]",
                    reasoning="LLM Judge is disabled in configuration.",
                    judge_response="LLM Judge disabled by user.",
                    provider_used="Disabled",
                    time_ms=0.0,
                )
        domain = domain_override or _get_benchmark_domain(bench_name)
        rubric = _RUBRICS.get(domain, _RUBRICS["general"])

        user_content = rubric.format(
            prompt=_sanitize_for_rubric(prompt, 6000),
            ground_truth=_sanitize_for_rubric(ground_truth, 4000),
            candidate_response=_sanitize_for_rubric(candidate_response, 8000),
            tolerance_note=_math_tolerance_note(bench_name),
        )
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        primary_error: str | None = None
        fallback_error: str | None = None

        try:
            with self._lock:
                primary = self.config.primary
            log.debug(f"Judge invoking primary: {primary.model}")
            parsed, tokens, elapsed_ms = self._parse_with_retries(primary, messages)
            with self._lock:
                self._consecutive_failures = 0
            return self._result_from_parsed(
                parsed, tokens, elapsed_ms, f"Primary ({primary.model})", domain, bench_name
            )
        except Exception as e_prim:
            primary_error = scrub(str(e_prim))
            log.warning(f"Primary judge provider failed: {primary_error}")

        with self._lock:
            fallback = self.config.fallback
        if fallback and fallback.model:
            try:
                log.info(f"Judge falling back to: {fallback.model}")
                parsed, tokens, elapsed_ms = self._parse_with_retries(fallback, messages)
                with self._lock:
                    self._consecutive_failures = 0
                return self._result_from_parsed(
                    parsed, tokens, elapsed_ms, f"Fallback ({fallback.model})", domain, bench_name,
                    verdict_suffix=" [Fallback Judge]",
                )
            except Exception as e_fb:
                fallback_error = scrub(str(e_fb))
                log.warning(f"Fallback judge provider ({fallback.model}) failed: {fallback_error}")

        with self._lock:
            self._consecutive_failures += 1
            failures = self._consecutive_failures
        if failures >= _PAUSE_AFTER_CONSECUTIVE_FAILURES:
            raise VerifierUnavailableError(
                primary_error=primary_error or "Unknown error", fallback_error=fallback_error
            )
        raise RuntimeError(
            f"Judge verification failed ({failures}/{_PAUSE_AFTER_CONSECUTIVE_FAILURES} "
            f"consecutive failures before pause): primary={primary_error} | fallback={fallback_error}"
        )

    def check_health(self, which: str = "primary") -> HealthCheckResult:
        with self._lock:
            if not self.config.enabled:
                return HealthCheckResult(
                    ok=True,
                    provider=which,
                    model="Disabled",
                    api_base=None,
                    api_key_env="",
                    key_found=True,
                    status_message="LLM Judge is disabled in configuration.",
                    latency_ms=0.0,
                    sample_response="Disabled",
                )
            endpoint = self.config.primary if which == "primary" else self.config.fallback
        if not endpoint or not endpoint.model:
            return HealthCheckResult(
                ok=False,
                provider=which,
                model="None",
                api_base=None,
                api_key_env="",
                key_found=False,
                status_message="Provider endpoint is not configured.",
            )

        api_key = endpoint.resolve_api_key()
        key_found = bool(api_key)
        clean_base = endpoint.api_base.strip().rstrip("/") if endpoint.api_base else None

        if endpoint.api_key_env and not key_found and not clean_base:
            return HealthCheckResult(
                ok=False,
                provider=which,
                model=endpoint.model,
                api_base=clean_base,
                api_key_env=endpoint.api_key_env,
                key_found=False,
                status_message=(
                    f"Environment variable '{endpoint.api_key_env}' is not set or empty in Windows. "
                    f"Please set it with: $env:{endpoint.api_key_env}='your_key' in PowerShell or in Windows Environment Variables."
                ),
            )

        test_messages = [
            {"role": "system", "content": "You are a test probe."},
            {"role": "user", "content": "Respond with exact JSON: {\"status\": \"ok\"}"},
        ]
        try:
            content, _, elapsed_ms = self._call_provider(endpoint, test_messages)
            return HealthCheckResult(
                ok=True,
                provider=which,
                model=endpoint.model,
                api_base=clean_base,
                api_key_env=endpoint.api_key_env,
                key_found=key_found,
                status_message=f"Connection verified successfully in {elapsed_ms:.0f}ms.",
                latency_ms=elapsed_ms,
                sample_response=content.strip()[:100],
            )
        except Exception as e:
            err = scrub(str(e))
            return HealthCheckResult(
                ok=False,
                provider=which,
                model=endpoint.model,
                api_base=clean_base,
                api_key_env=endpoint.api_key_env,
                key_found=key_found,
                status_message=f"Connection test failed: {err}",
            )


GLOBAL_JUDGE = LLMJudge()
