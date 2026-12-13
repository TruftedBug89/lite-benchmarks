#!/usr/bin/env python
"""Lite Benchmarks — Web Dashboard & API Server facade.

All implementation lives under ``lite_bench/web/``. This top-level script
re-exports the public API and runs ``main()`` when invoked directly.

Usage:
    py web_app.py                          # starts server on 127.0.0.1:8000
    py web_app.py --port 8080              # custom port
    py web_app.py --no-browser             # start without launching browser
    py web_app.py --host 0.0.0.0           # custom host (warning on non-local)
"""

from __future__ import annotations

from lite_bench.web import (
    CHARTS_DIR,
    CONFIG_FILE,
    CSP,
    CUSTOM_MODELS_FILE,
    ENGINE,
    RECORDER,
    ROOT_DIR,
    WEB_DIR,
    DashboardEngine,
    DashboardRequestHandler,
    EngineCallbacksBridge,
    JudgeState,
    LiveModelState,
    QuestionStatus,
    RecorderService,
    WorkerLive,
    abs_path,
    allowed_endpoint_registry,
    build_run_config,
    check_sandbox_deps,
    configure_stdio,
    env_truthy,
    get_bound_host,
    host_header_allowed,
    is_same_origin,
    latest_results_path,
    load_custom_models,
    load_env_file,
    main,
    recorder_recordings_dir,
    resolve_recorder_model,
    save_custom_models,
    scrub_secrets,
    set_bound_host,
)

# Preserve import-time stdio UTF-8 configuration and .env loading.
configure_stdio()
load_env_file()

__all__ = [
    "CHARTS_DIR",
    "CONFIG_FILE",
    "CSP",
    "CUSTOM_MODELS_FILE",
    "DashboardEngine",
    "DashboardRequestHandler",
    "ENGINE",
    "EngineCallbacksBridge",
    "JudgeState",
    "LiveModelState",
    "QuestionStatus",
    "RECORDER",
    "ROOT_DIR",
    "RecorderService",
    "WEB_DIR",
    "WorkerLive",
    "abs_path",
    "allowed_endpoint_registry",
    "build_run_config",
    "check_sandbox_deps",
    "configure_stdio",
    "env_truthy",
    "get_bound_host",
    "host_header_allowed",
    "is_same_origin",
    "latest_results_path",
    "load_custom_models",
    "load_env_file",
    "main",
    "recorder_recordings_dir",
    "resolve_recorder_model",
    "save_custom_models",
    "scrub_secrets",
    "set_bound_host",
]

if __name__ == "__main__":
    main()
