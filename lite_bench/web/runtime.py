"""Shared singleton instances for the web dashboard and fast recorder."""

from __future__ import annotations

from .engine import DashboardEngine
from .recorder import RecorderService

ENGINE = DashboardEngine()
RECORDER = RecorderService()
