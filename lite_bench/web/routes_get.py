"""HTTP GET route handlers for the Lite Benchmarks web dashboard."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from typing import Any
from urllib.parse import parse_qs

from ..config import load_config
from ..fast_recorder.session_store import list_sessions
from ..llm_verifier import GLOBAL_JUDGE, PAUSE_CONTROLLER
from ..logging_utils import get_logger
from ..metadata import BENCHMARK_INFO, CATEGORY_ICONS, CATEGORY_LABELS
from ..results_store import load_latest_results, load_run_history
from . import runtime, utils
from .run_config import recorder_recordings_dir

log = get_logger("web")

_HTML_ROUTES: dict[str, str] = {
    "/": "index.html",
    "/index.html": "index.html",
    "/inspector": "inspector.html",
    "/inspector.html": "inspector.html",
    "/visualizer": "visualizer.html",
    "/visualizer.html": "visualizer.html",
    "/recorder": "recorder.html",
    "/recorder.html": "recorder.html",
}

_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".json": "application/json",
}


def _handle_get_config(handler: Any) -> None:
    try:
        config = load_config(utils.CONFIG_FILE)
    except Exception as e:
        handler._send_json({"error": f"Failed to load config: {e}"}, status=500)
        return

    models_list = []
    for m in config.models:
        extra = {
            k: v
            for k, v in m.extra_params.items()
            if not any(term in k.lower() for term in ("key", "token", "secret", "password", "auth"))
        }
        models_list.append(
            {
                "id": m.id,
                "name": m.name,
                "thinking_effort": m.thinking_effort,
                "max_tokens": m.max_tokens,
                "extra_params": extra,
            }
        )

    benchmarks_dict = {}
    for k, v in config.benchmarks.items():
        info = BENCHMARK_INFO.get(k, {})
        benchmarks_dict[k] = {
            "name": v.name,
            "enabled": v.enabled,
            "dataset": v.dataset,
            "num_samples": v.num_samples,
            "split": v.split,
            "subset": v.subset,
            "display": info.get("display", v.name),
            "category": info.get("category", "Other"),
            "verification": info.get("verification", "Auto"),
            "description": info.get("description", ""),
        }

    handler._send_json(
        {
            "models": models_list,
            "benchmarks": benchmarks_dict,
            "categories": config.categories,
            "settings": asdict(config.settings),
            "metadata": {
                "category_labels": CATEGORY_LABELS,
                "category_icons": CATEGORY_ICONS,
                "benchmark_info": BENCHMARK_INFO,
            },
        }
    )


def _handle_model_questions(handler: Any, query: str) -> None:
    params = parse_qs(query)
    model_name = params.get("model", [None])[0]
    bench_name = params.get("benchmark", [None])[0]
    if not model_name:
        handler._send_json({"error": "Missing model parameter"}, status=400)
        return
    if len(model_name) > 500 or (bench_name and len(bench_name) > 500):
        handler._send_json({"error": "Parameter too long."}, status=400)
        return

    questions_list = []
    with runtime.ENGINE.state_lock:
        state = runtime.ENGINE.states.get(model_name)
        if state:
            questions_list = list(state.questions)

    if not questions_list:
        try:
            config = load_config(utils.CONFIG_FILE)
            latest = load_latest_results(config, utils.latest_results_path(config))
            mdata = latest.get(model_name, {})
            if bench_name and bench_name in mdata:
                candidates = {bench_name: mdata[bench_name]}
            elif not bench_name:
                candidates = {
                    k: v for k, v in mdata.items() if isinstance(v, dict) and "details" in v
                }
            else:
                candidates = {}
            for bk, bv in candidates.items():
                details = bv.get("details", []) if isinstance(bv, dict) else []
                for d in details:
                    if not isinstance(d, dict):
                        continue
                    entry = dict(d)
                    entry.setdefault("benchmark", bk)
                    if "index" not in entry and "question_id" in entry:
                        entry["index"] = entry["question_id"]
                    if "response_text" not in entry and "response" in entry:
                        entry["response_text"] = entry["response"]
                    if "time_ms" not in entry and "total_time_ms" in entry:
                        entry["time_ms"] = entry["total_time_ms"]
                    if "tps" not in entry and "tokens_per_second" in entry:
                        entry["tps"] = entry["tokens_per_second"]
                    questions_list.append(entry)
        except Exception as e:
            log.debug(f"/api/model-questions fallback load failed for {model_name!r}: {e}")

    if bench_name:
        questions_list = [q for q in questions_list if q.get("benchmark") == bench_name]

    handler._send_json(
        {"model": model_name, "benchmark": bench_name, "questions": questions_list}
    )


def _handle_verifier_config(handler: Any) -> None:
    cfg = GLOBAL_JUDGE.config
    prim_key_found = bool(cfg.primary.resolve_api_key())
    fb_key_found = bool(cfg.fallback.resolve_api_key()) if cfg.fallback else False
    handler._send_json(
        {
            "primary": {
                "model": cfg.primary.model,
                "api_base": cfg.primary.api_base,
                "api_key_env": cfg.primary.api_key_env,
                "key_found": prim_key_found,
            },
            "fallback": {
                "model": cfg.fallback.model if cfg.fallback else None,
                "api_base": cfg.fallback.api_base if cfg.fallback else None,
                "api_key_env": cfg.fallback.api_key_env if cfg.fallback else "VERIFIER_API_KEY",
                "key_found": fb_key_found,
            }
            if cfg.fallback
            else None,
            "is_paused": PAUSE_CONTROLLER.is_paused,
            "pause_info": PAUSE_CONTROLLER.pause_info,
            "enabled": cfg.enabled,
        }
    )


def _handle_sse_events(handler: Any) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "keep-alive")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()

    try:
        while True:
            status_json = json.dumps(runtime.ENGINE.get_status_dict())
            handler.wfile.write(f"data: {status_json}\n\n".encode())
            handler.wfile.flush()
            time.sleep(0.3)
    except (BrokenPipeError, ConnectionResetError, OSError):
        pass


def handle_get(handler: Any, path: str, query: str) -> None:
    """Dispatch a GET request after Host-header validation."""
    html_file = _HTML_ROUTES.get(path)
    if html_file is not None:
        handler._send_file(utils.WEB_DIR / html_file, "text/html; charset=utf-8")
        return

    if path == "/api/recorder/status":
        handler._send_json(runtime.RECORDER.status_dict())
        return

    if path == "/api/recorder/sessions":
        try:
            config = load_config(utils.CONFIG_FILE)
            sessions = list_sessions(recorder_recordings_dir(config))
            for s in sessions:
                s.pop("path", None)
            handler._send_json({"sessions": sessions})
        except Exception as e:
            handler._send_json({"error": str(e)}, status=500)
        return

    if path == "/api/recorder/session":
        params = parse_qs(query)
        sess_id = params.get("id", [None])[0]
        if not sess_id or len(sess_id) > 200:
            handler._send_json({"error": "Missing or invalid id parameter"}, status=400)
            return
        try:
            config = load_config(utils.CONFIG_FILE)
            handler._send_json(
                runtime.RECORDER.session_detail(sess_id, recorder_recordings_dir(config))
            )
        except FileNotFoundError:
            handler._send_json({"error": "Session not found."}, status=404)
        except Exception as e:
            handler._send_json({"error": str(e)}, status=500)
        return

    if path == "/api/config":
        _handle_get_config(handler)
        return

    if path == "/api/status":
        handler._send_json(runtime.ENGINE.get_status_dict())
        return

    if path == "/api/model-questions":
        _handle_model_questions(handler, query)
        return

    if path == "/api/results":
        try:
            config = load_config(utils.CONFIG_FILE)
            latest = load_latest_results(config, utils.latest_results_path(config))
            handler._send_json({"models": latest})
        except Exception as e:
            handler._send_json({"error": str(e)}, status=500)
        return

    if path == "/api/history":
        try:
            config = load_config(utils.CONFIG_FILE)
            runs = load_run_history(str(utils.abs_path(config.settings.results_dir)))
            handler._send_json({"runs": runs})
        except Exception as e:
            handler._send_json({"error": str(e)}, status=500)
        return

    if path == "/api/custom-models":
        handler._send_json({"models": utils.load_custom_models()})
        return

    if path == "/api/verifier/config":
        _handle_verifier_config(handler)
        return

    if path == "/api/env-keys":
        known_keys = sorted(
            key
            for key, val in os.environ.items()
            if val
            and ("API_KEY" in key.upper() or "APIKEY" in key.upper() or key.upper().endswith("_KEY"))
        )
        handler._send_json({"keys": known_keys})
        return

    if path == "/api/events":
        _handle_sse_events(handler)
        return

    if path.startswith("/charts/"):
        rel_name = path[len("/charts/") :]
        target_path = (utils.CHARTS_DIR / rel_name).resolve()
        if not target_path.is_file() or not target_path.is_relative_to(utils.CHARTS_DIR.resolve()):
            handler.send_error(404, "File not found")
            return
        handler._send_file(target_path, "image/png")
        return

    rel_path = path.lstrip("/")
    target = (utils.WEB_DIR / rel_path).resolve()
    if target.is_file() and target.is_relative_to(utils.WEB_DIR.resolve()):
        ct = _MIME_TYPES.get(target.suffix.lower(), "text/plain")
        handler._send_file(target, ct)
        return

    handler.send_error(404, "Not Found")
