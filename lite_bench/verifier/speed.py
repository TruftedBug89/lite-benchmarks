"""Pre-flight latency, decode speed benchmarking, and judge health preflight."""

from __future__ import annotations

import os
import time
from typing import Any

import litellm

from ..logging_utils import scrub
from .evaluators import _normalize_model_for_litellm
from .judge import PLACEHOLDER_LOCAL_API_KEY, SpeedTestResult


def measure_model_speed(
    model_id: str,
    api_base: str | None = None,
    api_key_env: str | None = None,
    prompt: str | None = None,
    max_tokens: int = 128,
) -> SpeedTestResult:
    """Pre-flight speed test measuring TTFT and decode tok/s."""
    test_prompt = prompt or (
        "Write a concise 4-sentence explanation of why benchmark evaluations "
        "must be deterministic and reproducible."
    )
    api_key = os.environ.get(api_key_env, "").strip() if api_key_env else None
    clean_base = api_base.strip().rstrip("/") if api_base else None
    if not api_key and clean_base:
        api_key = PLACEHOLDER_LOCAL_API_KEY
    model = _normalize_model_for_litellm(model_id, clean_base)

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": test_prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "timeout": 60,
        "num_retries": 0,
    }
    if clean_base:
        kwargs["api_base"] = clean_base
    if api_key:
        kwargs["api_key"] = api_key

    start = time.perf_counter()
    try:
        resp = litellm.completion(**kwargs)
        total_time_ms = (time.perf_counter() - start) * 1000.0

        choices = getattr(resp, "choices", None)
        if not choices:
            return SpeedTestResult(
                ok=False,
                model=model_id,
                api_base=clean_base,
                total_time_ms=total_time_ms,
                error_msg="No completion choices returned.",
            )

        content = str(getattr(choices[0].message, "content", ""))
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)

        tps = round(out_tok / (total_time_ms / 1000.0), 2) if total_time_ms > 0 and out_tok > 0 else 0.0

        return SpeedTestResult(
            ok=True,
            model=model_id,
            api_base=clean_base,
            total_time_ms=round(total_time_ms, 1),
            input_tokens=in_tok,
            output_tokens=out_tok,
            tokens_per_second=tps,
            output_text=content[:200],
        )
    except Exception as e:
        return SpeedTestResult(
            ok=False,
            model=model_id,
            api_base=clean_base,
            total_time_ms=(time.perf_counter() - start) * 1000.0,
            error_msg=scrub(str(e)),
        )


def preflight_judge(bench_names: list[str] | set[str]) -> None:
    """Fail fast when an enabled benchmark needs the LLM judge but no judge is reachable."""
    from ..benchmarks import BENCHMARK_CLASSES
    from .client import GLOBAL_JUDGE

    needing = sorted(
        name for name in bench_names
        if getattr(BENCHMARK_CLASSES.get(name), "uses_judge", False)
    )
    if not needing:
        return

    if not GLOBAL_JUDGE.config.enabled:
        raise RuntimeError(
            f"LLM judge is required by benchmark(s) {needing} but the verifier is "
            f"disabled (results/verifier_config.json sets \"enabled\": false). "
            f"Enable it or remove those benchmarks before running."
        )

    health = GLOBAL_JUDGE.check_health("primary")
    identities = GLOBAL_JUDGE.identity()
    if not health.ok and len(identities) > 1:
        health = GLOBAL_JUDGE.check_health("fallback")
    if not health.ok:
        key_env = (identities or [{}])[0].get("api_key_env") or "VERIFIER_API_KEY"
        raise RuntimeError(
            f"LLM judge is required by benchmark(s) {needing} but the verifier "
            f"endpoint is unreachable: {health.status_message}. Fix the judge "
            f"configuration (results/verifier_config.json, env var {key_env}) "
            f"before running benchmarks."
        )
