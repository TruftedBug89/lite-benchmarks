"""HTTP request handler with security headers, Host validation, and CSRF checks."""

from __future__ import annotations

import json
import traceback
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..logging_utils import get_logger
from . import utils
from .routes_get import handle_get
from .routes_post import handle_post

log = get_logger("web")


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """Serves the Lite Benchmarks web dashboard and JSON/SSE APIs."""

    def log_message(self, format: str, *args: Any) -> None:
        pass  # Quiet HTTP request logging

    def _send_json(self, data: Any, status: int = 200) -> None:
        content = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self.send_error(404, "File not found")
            return
        content = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if content_type.startswith("text/html"):
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", utils.CSP)
        self.end_headers()
        self.wfile.write(content)

    def _host_header_allowed(self) -> bool:
        return utils.host_header_allowed(self.headers.get("Host") or "")

    def _is_same_origin(self, origin: str) -> bool:
        return utils.is_same_origin(origin, self.headers.get("Host") or "")

    def do_GET(self) -> None:
        if not self._host_header_allowed():
            self._send_json({"error": "Host header not allowed."}, status=403)
            return
        url = urlparse(self.path)
        handle_get(self, url.path, url.query)

    def do_POST(self) -> None:
        if not self._host_header_allowed():
            self._send_json({"error": "Host header not allowed."}, status=403)
            return
        url = urlparse(self.path)
        path = url.path

        # Guard every mutating API endpoint against CSRF:
        # require application/json Content-Type and same-origin Origin header.
        if path.startswith("/api/"):
            ctype = self.headers.get("Content-Type", "")
            if "application/json" not in ctype.lower():
                self._send_json({"error": "Content-Type must be application/json."}, status=415)
                return
            origin = self.headers.get("Origin", "")
            if origin and not self._is_same_origin(origin):
                self._send_json({"error": "Cross-origin request rejected."}, status=403)
                return

        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            self._send_json({"error": "Invalid Content-Length."}, status=400)
            return
        if content_length < 0:
            self._send_json({"error": "Invalid Content-Length."}, status=400)
            return
        if content_length > 5_000_000:
            self._send_json({"error": "Payload too large."}, status=413)
            return

        body = self.rfile.read(content_length) if content_length > 0 else b""
        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except (ValueError, UnicodeDecodeError):
            self._send_json({"error": "Invalid JSON body."}, status=400)
            return

        if not isinstance(payload, dict):
            self._send_json({"error": "Request body must be a JSON object"}, status=400)
            return

        try:
            handle_post(self, path, payload)
        except Exception as e:
            log.error(f"HTTP POST failed ({path}): {utils.scrub_secrets(str(e))}")
            log.debug(
                f"HTTP POST traceback ({path}):\n{utils.scrub_secrets(traceback.format_exc())}"
            )
            self._send_json({"error": "Internal server error"}, status=500)
