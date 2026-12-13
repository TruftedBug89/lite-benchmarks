"""Lite Benchmarks web dashboard & Fast Recorder package."""

from __future__ import annotations

from .callbacks import EngineCallbacksBridge
from .engine import DashboardEngine
from .handler import DashboardRequestHandler
from .models import LiveModelState, QuestionStatus
from .recorder import RecorderService
from .recorder_state import JudgeState, WorkerLive
from .run_config import build_run_config, recorder_recordings_dir, resolve_recorder_model
from .runtime import ENGINE, RECORDER
from .server import main
from .utils import (
    CHARTS_DIR,
    CONFIG_FILE,
    CSP,
    CUSTOM_MODELS_FILE,
    ROOT_DIR,
    WEB_DIR,
    abs_path,
    allowed_endpoint_registry,
    check_sandbox_deps,
    configure_stdio,
    env_truthy,
    get_bound_host,
    host_header_allowed,
    is_same_origin,
    latest_results_path,
    load_custom_models,
    load_env_file,
    save_custom_models,
    scrub_secrets,
    set_bound_host,
)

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
