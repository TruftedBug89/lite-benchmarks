"""HTTP POST route handlers for the Fast Recorder endpoints."""

from __future__ import annotations

from typing import Any

from ..config import load_config
from ..fast_recorder.session_store import delete_session
from . import runtime, utils
from .run_config import recorder_recordings_dir, resolve_recorder_model


def _handle_recorder_start(handler: Any, payload: dict) -> None:
    try:
        base_config = load_config(utils.CONFIG_FILE)
    except Exception as e:
        handler._send_json({"error": f"Failed to load config: {e}"}, status=500)
        return

    try:
        if runtime.ENGINE.is_running:
            handler._send_json({"error": "A benchmark run is already in progress."}, status=400)
            return
        model = resolve_recorder_model(base_config, str(payload.get("model_id", "")))
        benches_raw = payload.get("benchmarks", [])
        if isinstance(benches_raw, str):
            benches_raw = [benches_raw] if benches_raw.strip() else []
        if not isinstance(benches_raw, list) or not benches_raw:
            handler._send_json({"error": "benchmarks must be a non-empty list."}, status=400)
            return
        if len(benches_raw) > 100:
            handler._send_json({"error": "Too many benchmarks selected."}, status=400)
            return
        known = set(base_config.benchmarks.keys())
        benchmarks: list[str] = []
        for b in benches_raw:
            if not isinstance(b, str):
                handler._send_json({"error": "benchmarks must be a list of benchmark IDs."}, status=400)
                return
            b = b.strip()
            if not b or len(b) > 200:
                handler._send_json({"error": f"Invalid benchmark id: {b[:50]!r}"}, status=400)
                return
            if b not in known:
                handler._send_json({"error": f"Unknown benchmark: {b!r}"}, status=400)
                return
            if b not in benchmarks:
                benchmarks.append(b)

        limit = payload.get("limit", 50)
        sample_limit: int | None = None
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int):
                handler._send_json({"error": "limit must be an integer or null."}, status=400)
                return
            if not 1 <= limit <= 500:
                handler._send_json({"error": "limit out of range (1-500)."}, status=400)
                return
            sample_limit = limit

        workers = payload.get("workers", 2)
        if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 4:
            handler._send_json({"error": "workers must be an integer 1-4."}, status=400)
            return

        resume = payload.get("resume", True)
        if not isinstance(resume, bool):
            handler._send_json({"error": "resume must be a boolean."}, status=400)
            return

        sess_arg = payload.get("session_id")
        session_id = None
        if sess_arg:
            if not isinstance(sess_arg, str) or len(sess_arg) > 200:
                handler._send_json({"error": "Invalid session_id."}, status=400)
                return
            session_id = sess_arg.strip() or None

        sid = runtime.RECORDER.start(
            config=base_config,
            model=model,
            benchmarks=benchmarks,
            sample_limit=sample_limit,
            workers=workers,
            resume=resume,
            session_id=session_id,
        )
    except (ValueError, RuntimeError) as exc:
        handler._send_json({"error": str(exc)}, status=400)
        return
    handler._send_json({"status": "started", "session_id": sid})


def _handle_recorder_judge(handler: Any, payload: dict) -> None:
    try:
        base_config = load_config(utils.CONFIG_FILE)
    except Exception as e:
        handler._send_json({"error": f"Failed to load config: {e}"}, status=500)
        return
    sess_id = payload.get("session_id", "")
    if not isinstance(sess_id, str) or not sess_id.strip() or len(sess_id) > 200:
        handler._send_json({"error": "session_id is required."}, status=400)
        return
    try:
        runtime.RECORDER.judge_start(base_config, sess_id.strip())
    except RuntimeError as exc:
        handler._send_json({"error": str(exc)}, status=400)
        return
    handler._send_json({"status": "judging", "session_id": sess_id.strip()})


def _handle_recorder_session_delete(handler: Any, payload: dict) -> None:
    sess_id = payload.get("session_id", "")
    if not isinstance(sess_id, str) or not sess_id.strip() or len(sess_id) > 200:
        handler._send_json({"error": "session_id is required."}, status=400)
        return
    try:
        config = load_config(utils.CONFIG_FILE)
        ok = delete_session(sess_id.strip(), recordings_dir=recorder_recordings_dir(config))
    except Exception as e:
        handler._send_json({"error": str(e)}, status=500)
        return
    if not ok:
        handler._send_json({"error": "Session not found."}, status=404)
        return
    handler._send_json({"status": "deleted"})


def handle_recorder_post(handler: Any, path: str, payload: dict) -> bool:
    """Handle ``/api/recorder/*`` POST routes. Returns True if handled."""
    if path == "/api/recorder/start":
        _handle_recorder_start(handler, payload)
        return True
    if path == "/api/recorder/stop":
        runtime.RECORDER.stop()
        handler._send_json({"status": "stopping"})
        return True
    if path == "/api/recorder/judge":
        _handle_recorder_judge(handler, payload)
        return True
    if path == "/api/recorder/session/delete":
        _handle_recorder_session_delete(handler, payload)
        return True
    return False
