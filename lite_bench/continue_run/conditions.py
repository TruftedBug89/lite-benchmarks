"""Conditions fingerprint and action constants for continue runs."""

from __future__ import annotations

import hashlib
import json

from ..config import BenchmarkConfig, ModelConfig, Settings

# Actions a continue plan can assign to a (model, benchmark) pair.
SKIP_COMPLETE = "skip_complete"          # already finished under same conditions
RESUME_PARTIAL = "resume_partial"        # some questions done; replay + finish
RERUN_DRIFT = "rerun_condition_drift"    # done/partial but conditions changed
RUN_NEW = "run_new"                      # never started


def compute_conditions_fingerprint(
    model: ModelConfig,
    bench: BenchmarkConfig | None = None,
    settings: Settings | None = None,
) -> str:
    """Hash the generation conditions for a (model, benchmark) pair.

    This deliberately captures everything that changes *how* a question is
    answered, complementing ``question_hash`` (which captures *which* questions
    are asked). A continue only reuses prior results when both match.
    """
    parts: list[str] = [f"model={model.id}"]
    parts.append(f"api_base={(model.api_base or '').rstrip('/')}")
    parts.append(f"api_key_env={model.api_key_env or ''}")
    # Unspecified thinking_effort runs as max (providers/runner.py), so
    # normalize None -> "max": otherwise the same effective conditions
    # fingerprint differently and a continue needlessly re-runs.
    parts.append(f"thinking={model.thinking_effort or 'max'}")
    parts.append(f"model_max_tokens={model.max_tokens if model.max_tokens is not None else ''}")
    parts.append(f"quant={model.quantization or ''}")
    parts.append(f"kv_quant={model.kv_quant or ''}")
    parts.append(f"flash_attn={model.flash_attention!r}")
    if model.extra_params:
        try:
            extra = json.dumps(model.extra_params, sort_keys=True, default=str)
        except (TypeError, ValueError):
            extra = str(sorted(model.extra_params))
        parts.append(f"extra={extra}")
    if settings is not None:
        parts.append(f"temperature={settings.temperature}")
        parts.append(f"settings_max_tokens={settings.max_tokens}")
        parts.append(f"seed={settings.seed}")
        # code_exec_timeout changes whether sandboxed code solutions pass or
        # time out, so it is part of the generation conditions for code benches.
        parts.append(f"code_exec_timeout={settings.code_exec_timeout}")
    if bench is not None:
        # num_samples/split/etc. are already in question_hash, but keeping the
        # dataset identity here makes the fingerprint self-describing.
        parts.append(f"dataset={bench.dataset}|{bench.subset or ''}|{bench.split}|{bench.revision or ''}")
    # The LLM judge (model + endpoint) determines how judge-scored questions are
    # graded; changing it must invalidate prior results so a continue never
    # mixes scores produced under a different judge.
    try:
        from ..llm_verifier import GLOBAL_JUDGE

        for ident in GLOBAL_JUDGE.identity():
            parts.append(f"judge={ident.get('model')}|{ident.get('api_base')}")
    except Exception:
        pass
    raw = "|".join(parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
