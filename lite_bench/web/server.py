"""CLI entry point and HTTP server lifecycle for the Lite Benchmarks web dashboard."""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from http.server import ThreadingHTTPServer

from .. import logging_utils
from ..llm_verifier import GLOBAL_JUDGE, measure_model_speed
from ..logging_utils import get_logger, log_ref, open_run_log
from .handler import DashboardRequestHandler
from .utils import (
    check_sandbox_deps,
    configure_stdio,
    load_env_file,
    set_bound_host,
)

log = get_logger("web")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lite Benchmarks Web Dashboard")
    parser.add_argument(
        "--port", type=int, default=8000, help="Port to listen on (default: 8000)"
    )
    parser.add_argument(
        "--host", type=str, default="127.0.0.1", help="Host address to bind (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not automatically open the browser"
    )
    parser.add_argument(
        "--check-verifier",
        action="store_true",
        help="Run pre-flight health check on LLM judge verifier and exit",
    )
    parser.add_argument(
        "--speed-test",
        type=str,
        default=None,
        metavar="MODEL_ID",
        help="Run pre-flight speed benchmark (tok/s and TTFT) on a model ID and exit",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="Custom API Base URL for --speed-test (e.g. http://localhost:1234/v1)",
    )
    parser.add_argument(
        "--api-key-env",
        type=str,
        default=None,
        help="API key environment variable name for --speed-test",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    configure_stdio()
    load_env_file()
    args = _build_parser().parse_args(argv)

    if args.check_verifier:
        print("🔍 Checking LLM Judge / Verifier health...")
        res_primary = GLOBAL_JUDGE.check_health("primary")
        status_sym = "✅" if res_primary.ok else "❌"
        print(
            f"{status_sym} Primary Judge ({res_primary.model}): "
            f"{res_primary.status_message} (latency: {res_primary.latency_ms:.1f}ms)"
        )
        if GLOBAL_JUDGE.config.fallback:
            res_fb = GLOBAL_JUDGE.check_health("fallback")
            fb_sym = "✅" if res_fb.ok else "❌"
            print(
                f"{fb_sym} Fallback Judge ({res_fb.model}): "
                f"{res_fb.status_message} (latency: {res_fb.latency_ms:.1f}ms)"
            )
        sys.exit(0 if res_primary.ok else 1)

    if args.speed_test:
        print(f"⚡ Running pre-flight speed benchmark for '{args.speed_test}'...")
        res_speed = measure_model_speed(
            model_id=args.speed_test,
            api_base=args.api_base,
            api_key_env=args.api_key_env,
        )
        if res_speed.ok:
            print("✅ Speed test successful:")
            print(
                f"   TTFT (Prompt Prefill): {res_speed.ttft_ms:.1f} ms"
                if res_speed.ttft_ms
                else "   TTFT: N/A"
            )
            print(f"   Continuous Output:     {res_speed.tokens_per_second:.1f} tok/s")
            print(
                f"   Total Time:            {res_speed.total_time_ms:.1f} ms "
                f"({res_speed.output_tokens} tokens)"
            )
            print(f"   Output Sample:\n   {res_speed.output_text}")
            sys.exit(0)
        else:
            print(f"❌ Speed test failed: {res_speed.error_msg}")
            sys.exit(1)

    if args.host != "127.0.0.1":
        print(
            f"\033[91mWARNING: Binding to non-local address {args.host}. "
            "Ensure network access is secure!\033[0m"
        )

    set_bound_host(args.host)
    server_address = (args.host, args.port)
    try:
        httpd = ThreadingHTTPServer(server_address, DashboardRequestHandler)
    except OSError as e:
        sys.exit(f"❌ Cannot bind {args.host}:{args.port} — is the port already in use? ({e})")

    httpd.daemon_threads = True

    browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{browser_host}:{args.port}/"
    server_log = open_run_log("server")
    log.info(f"Web server starting on {url}")
    print(f"✨ Lite Benchmarks Web Dashboard running at: {url}")
    print(f"📝 Server log: {server_log}{log_ref()}")
    print(f"   (each benchmark run gets its own file in {logging_utils.LOG_DIR})")
    check_sandbox_deps()

    if not args.no_browser:
        threading.Thread(
            target=lambda: (time.sleep(0.5), webbrowser.open(url)), daemon=True
        ).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    except SystemExit:
        print("\nConsole closed — shutting down.")
    finally:
        try:
            httpd.shutdown()
        finally:
            httpd.server_close()
    sys.exit(0)
