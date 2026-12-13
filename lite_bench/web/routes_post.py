"""HTTP POST route handlers for the Lite Benchmarks web dashboard."""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any

from ..charts import generate_all as generate_charts
from ..config import load_config
from ..continue_run import load_run_manifest, plan_continue, recorded_benchmark_totals
from ..llm_verifier import (
    GLOBAL_JUDGE,
    PAUSE_CONTROLLER,
    LLMJudge,
    VerifierConfig,
    VerifierEndpointConfig,
    measure_model_speed,
)
from ..metadata import detect_local_model_metadata
from ..readme_gen import write_readme
from ..results_store import load_latest_results
from . import runtime, utils
from .routes_recorder import handle_recorder_post


def _handle_run(handler: Any, payload: dict) -> None:
    try:
        base_config = load_config(utils.CONFIG_FILE)
    except Exception as e:
        handler._send_json({"error": f"Failed to load config: {e}"}, status=500)
        return
    try:
        started = runtime.ENGINE.run_async(payload, base_config)
    except ValueError as ve:
        handler._send_json({"error": str(ve)}, status=400)
        return
    if not started:
        handler._send_json({"error": "A benchmark run is already in progress."}, status=400)
        return
    handler._send_json({"status": "started"})


def _handle_continue_plan(handler: Any, payload: dict) -> None:
    try:
        base_config = load_config(utils.CONFIG_FILE)
    except Exception as e:
        handler._send_json({"error": f"Failed to load config: {e}"}, status=500)
        return
    try:
        models, benchmarks, cfg_for_run, _allow, _mode = runtime.ENGINE._build_run_config(
            payload, base_config
        )
    except ValueError as ve:
        handler._send_json({"error": str(ve)}, status=400)
        return
    settings = cfg_for_run.settings
    existing = load_latest_results(cfg_for_run, utils.latest_results_path(cfg_for_run))
    manifest = load_run_manifest(settings.results_dir)
    plan = plan_continue(cfg_for_run, models, benchmarks, existing, manifest=manifest)
    handler._send_json(
        {
            "plans": [
                {
                    "model": bp.model,
                    "benchmark": bp.benchmark,
                    "action": bp.action,
                    "done": bp.done,
                    "total": bp.total,
                    "reason": bp.reason,
                    "prior_num_samples": bp.prior_num_samples,
                    "requested_num_samples": bp.requested_num_samples,
                }
                for bp in plan.plans
            ],
            "summary": plan.summary(),
            "has_work": plan.has_work(),
            "prior_benchmark_totals": recorded_benchmark_totals(manifest, existing),
        }
    )


def _handle_retry_questions(handler: Any, payload: dict) -> None:
    model_name = str(payload.get("model", "")).strip()
    bench_name = str(payload.get("benchmark", "")).strip()
    qids_raw = payload.get("question_ids", [])
    if not model_name or not bench_name:
        handler._send_json({"error": "model and benchmark are required."}, status=400)
        return
    if not isinstance(qids_raw, list) or not qids_raw:
        handler._send_json({"error": "question_ids must be a non-empty list."}, status=400)
        return
    try:
        qids = {int(x) for x in qids_raw}
    except (TypeError, ValueError):
        handler._send_json({"error": "question_ids must be integers."}, status=400)
        return
    if len(qids) > 100:
        handler._send_json({"error": "Too many question IDs (max 100)."}, status=400)
        return
    try:
        base_config = load_config(utils.CONFIG_FILE)
    except Exception as e:
        handler._send_json({"error": f"Failed to load config: {e}"}, status=500)
        return
    run_payload = {
        "models": [{"id": model_name, "name": model_name}],
        "benchmarks": [bench_name],
        "mode": "continue",
    }
    try:
        started = runtime.ENGINE.run_async(
            run_payload,
            base_config,
            retry_question_ids=qids,
            retry_benchmark=bench_name,
        )
    except ValueError as ve:
        handler._send_json({"error": str(ve)}, status=400)
        return
    if not started:
        handler._send_json({"error": "A benchmark run is already in progress."}, status=400)
        return
    handler._send_json(
        {
            "status": "started",
            "model": model_name,
            "benchmark": bench_name,
            "retrying": sorted(qids),
        }
    )


def _handle_custom_models(handler: Any, payload: dict) -> None:
    models = utils.load_custom_models()
    action = payload.get("action", "add")
    if action == "add":
        mid = str(payload.get("id", "")).strip()
        mname = str(payload.get("name", "")).strip() or mid
        api_base = payload.get("api_base") or None
        if api_base is not None:
            if not isinstance(api_base, str) or not (
                api_base.startswith("http://") or api_base.startswith("https://")
            ):
                handler._send_json({"error": "api_base must be an http(s) URL."}, status=400)
                return
            api_base = api_base.strip() or None
        api_key_env = payload.get("api_key_env") or None
        if api_key_env is not None:
            if not isinstance(api_key_env, str) or not re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_]*", api_key_env.strip()
            ):
                handler._send_json(
                    {"error": "api_key_env must be a valid environment variable name."},
                    status=400,
                )
                return
            api_key_env = api_key_env.strip() or None
        quant = payload.get("quantization") or payload.get("quant") or None
        kv_q = payload.get("kv_quant") or None
        fa = payload.get("flash_attention")
        if fa is not None and not isinstance(fa, bool):
            fa = str(fa).strip().lower() in ("1", "true", "yes")

        meta = detect_local_model_metadata(
            model_id=mid,
            model_name=mname,
            api_base=api_base,
            explicit_quant=quant,
            explicit_kv_quant=kv_q,
            explicit_flash_attn=fa,
        )

        model_entry = {
            "id": mid,
            "name": mname,
            "thinking_effort": payload.get("thinking_effort") or None,
            "max_tokens": payload.get("max_tokens") or 16384,
            "quantization": meta.get("quantization"),
            "kv_quant": meta.get("kv_quant"),
            "flash_attention": meta.get("flash_attention"),
            "api_base": api_base,
            "api_key_env": api_key_env,
        }
        if not model_entry["id"]:
            handler._send_json({"error": "Model ID is required."}, status=400)
            return
        if len(model_entry["id"]) > 300 or len(model_entry["name"]) > 300:
            handler._send_json({"error": "Model ID/name too long."}, status=400)
            return
        models = [m for m in models if m.get("id") != model_entry["id"]]
        models.append(model_entry)
        utils.save_custom_models(models)
        handler._send_json({"status": "added", "models": models})
    elif action == "delete":
        mid = str(payload.get("id", "")).strip()
        models = [m for m in models if m.get("id") != mid]
        utils.save_custom_models(models)
        handler._send_json({"status": "deleted", "models": models})
    else:
        handler._send_json({"error": "Unknown action."}, status=400)


def _handle_verifier_check(handler: Any, payload: dict) -> None:
    which = payload.get("provider", "primary")
    test_model = payload.get("model")
    test_api_base = payload.get("api_base")
    test_key_env = payload.get("api_key_env")
    if test_api_base is not None and not isinstance(test_api_base, str):
        handler._send_json({"error": "api_base must be a string."}, status=400)
        return
    if test_key_env is not None and not isinstance(test_key_env, str):
        handler._send_json({"error": "api_key_env must be a string."}, status=400)
        return
    if test_model:
        bases, key_envs = utils.allowed_endpoint_registry()
        test_api_base = test_api_base.strip() if test_api_base else None
        test_key_env = test_key_env.strip() if test_key_env else None
        if test_api_base and test_api_base not in bases:
            handler._send_json(
                {
                    "error": "api_base is not in the server-side registry. "
                    "Save the endpoint (verifier config / custom model) first."
                },
                status=400,
            )
            return
        if test_key_env and test_key_env not in key_envs:
            handler._send_json({"error": "api_key_env is not in the server-side registry."}, status=400)
            return
        ep = VerifierEndpointConfig(
            model=test_model.strip(),
            api_base=test_api_base,
            api_key_env=test_key_env,
        )
        temp_judge = LLMJudge(VerifierConfig(primary=ep))
        result = temp_judge.check_health("primary")
    else:
        result = GLOBAL_JUDGE.check_health(which)
    handler._send_json(asdict(result))


def _handle_verifier_update(handler: Any, payload: dict) -> None:
    bases, key_envs = utils.allowed_endpoint_registry()
    for field_name in ("primary_api_base", "fallback_api_base"):
        val = payload.get(field_name)
        if val is not None:
            if not isinstance(val, str):
                handler._send_json({"error": f"{field_name} must be a string."}, status=400)
                return
            val = val.strip() or None
            if val and val not in bases:
                handler._send_json(
                    {
                        "error": f"{field_name} is not in the server-side registry. "
                        "Save the endpoint (custom model) first."
                    },
                    status=400,
                )
                return
    for field_name in ("primary_key_env", "fallback_key_env"):
        val = payload.get(field_name)
        if val is not None:
            if not isinstance(val, str):
                handler._send_json({"error": f"{field_name} must be a string."}, status=400)
                return
            val = val.strip() or None
            if val and val not in key_envs:
                handler._send_json(
                    {"error": f"{field_name} is not in the server-side registry."}, status=400
                )
                return
    enabled_val = payload.get("enabled")
    GLOBAL_JUDGE.update_config(
        primary_model=payload.get("primary_model"),
        primary_api_base=payload.get("primary_api_base"),
        primary_key_env=payload.get("primary_key_env"),
        fallback_model=payload.get("fallback_model"),
        fallback_api_base=payload.get("fallback_api_base"),
        fallback_key_env=payload.get("fallback_key_env"),
        enabled=bool(enabled_val) if enabled_val is not None else None,
    )
    handler._send_json({"status": "updated", "enabled": GLOBAL_JUDGE.config.enabled})


def _handle_speed_test(handler: Any, payload: dict) -> None:
    mid = str(payload.get("model", "")).strip()
    api_base = payload.get("api_base") or None
    api_key_env = payload.get("api_key_env") or None
    prompt = payload.get("prompt") or None
    if not mid:
        handler._send_json({"error": "Model ID is required."}, status=400)
        return

    bases, key_envs = utils.allowed_endpoint_registry()
    if api_base is not None:
        if not isinstance(api_base, str):
            handler._send_json({"error": "api_base must be a string."}, status=400)
            return
        api_base = api_base.strip() or None
        if api_base and api_base not in bases:
            handler._send_json(
                {
                    "error": "api_base is not in the server-side registry. "
                    "Add the model in config.yaml / custom models first."
                },
                status=400,
            )
            return
    if api_key_env is not None:
        if not isinstance(api_key_env, str):
            handler._send_json({"error": "api_key_env must be a string."}, status=400)
            return
        api_key_env = api_key_env.strip() or None
        if api_key_env and api_key_env not in key_envs:
            handler._send_json({"error": "api_key_env is not in the server-side registry."}, status=400)
            return
    if prompt is not None:
        if not isinstance(prompt, str) or len(prompt) > 20_000:
            handler._send_json(
                {"error": "prompt must be a string of at most 20000 characters."}, status=400
            )
            return
    res = measure_model_speed(
        model_id=mid,
        api_base=api_base,
        api_key_env=api_key_env,
        prompt=prompt,
    )
    handler._send_json(asdict(res))


def _handle_reports(handler: Any) -> None:
    try:
        from refresh_site import refresh_site

        config = load_config(utils.CONFIG_FILE)
        latest = load_latest_results(config, utils.latest_results_path(config))
        if not latest:
            handler._send_json({"error": "No results found to generate reports."}, status=400)
            return
        charts_dir = utils.abs_path(config.settings.charts_dir)
        chart_paths = generate_charts(latest, config, str(charts_dir))
        write_readme(latest, config, chart_paths, path=str(utils.ROOT_DIR / "README.md"))
        try:
            refresh_site(config, latest)
        except Exception as site_err:
            print(f"[warn] site snapshot refresh failed: {site_err}")
        handler._send_json({"status": "success", "chart_paths": chart_paths})
    except Exception as e:
        handler._send_json({"error": f"Failed to generate reports: {e}"}, status=500)


def handle_post(handler: Any, path: str, payload: dict) -> None:
    """Dispatch a validated JSON POST request."""
    if path == "/api/run":
        _handle_run(handler, payload)
        return
    if path == "/api/continue-plan":
        _handle_continue_plan(handler, payload)
        return
    if path == "/api/stop":
        runtime.ENGINE.stop()
        handler._send_json({"status": "stopping"})
        return
    if handle_recorder_post(handler, path, payload):
        return
    if path == "/api/retry-questions":
        _handle_retry_questions(handler, payload)
        return
    if path == "/api/custom-models":
        _handle_custom_models(handler, payload)
        return
    if path == "/api/verifier/check":
        _handle_verifier_check(handler, payload)
        return
    if path == "/api/verifier/update":
        _handle_verifier_update(handler, payload)
        return
    if path == "/api/verifier/resume":
        PAUSE_CONTROLLER.resume()
        runtime.ENGINE.log("✅ Admin resumed benchmark execution.")
        handler._send_json({"status": "resumed"})
        return
    if path == "/api/speed-test":
        _handle_speed_test(handler, payload)
        return
    if path == "/api/reports":
        _handle_reports(handler)
        return

    handler.send_error(404, "Not Found")
