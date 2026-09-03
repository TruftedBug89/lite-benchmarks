"""Fast benchmark recorder package for high-speed questioning and live visualizer."""

from __future__ import annotations

from .feeder import BenchmarkFeeder
from .model_discovery import discover_lm_studio_models
from .recorder_engine import FastRecorderCallbacks, FastRecorderEngine
from .session_store import (
    RECORDINGS_DIR,
    RecordedQuestion,
    RecordingSession,
    create_session,
    delete_session,
    find_latest_session_for_model,
    list_sessions,
    load_session,
)

__all__ = [
    "BenchmarkFeeder",
    "FastRecorderCallbacks",
    "FastRecorderEngine",
    "RecordedQuestion",
    "RecordingSession",
    "create_session",
    "load_session",
    "list_sessions",
    "delete_session",
    "find_latest_session_for_model",
    "discover_lm_studio_models",
    "RECORDINGS_DIR",
    "launch_gui",
]


def launch_gui(config_path: str = "config.yaml") -> None:
    """Launch the standalone Tkinter visualizer GUI."""
    from .gui import main as gui_main

    gui_main(config_path=config_path)
