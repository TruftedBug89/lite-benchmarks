"""Lite Benchmarks — Web Dashboard utilities, constants, and security helpers."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import sys
from pathlib import Path

from lite_bench.config import load_config
from lite_bench.llm_verifier import GLOBAL_JUDGE
from lite_bench.logging_utils import get_logger

log = get_logger("web")


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
WEB_DIR = ROOT_DIR / "web"
CHARTS_DIR = ROOT_DIR / "charts"
CUSTOM_MODELS_FILE = ROOT_DIR / "custom_models.json"
CONFIG_FILE = ROOT_DIR / "config.yaml"

# Host the server actually bound to (set in main()). Used to validate request
# Host headers against DNS-rebinding domains.
_BOUND_HOST = "127.0.0.1"


def set_bound_host(host: str) -> None:
    """Update the bound-host used by the Host-header check."""
    global _BOUND_HOST
    _BOUND_HOST = host


def get_bound_host() -> str:
    """Return the current bound host value."""
    return _BOUND_HOST


# Tightest workable CSP for the single-file dashboard: inline <script>/<style>
# plus Google Fonts (linked in web/index.html). SSE and fetch are same-origin.
CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'"
)

# Sandbox code-execution benchmarks require these Python packages inside the
# child process (BigCodeBench/SciCode import them). If any are missing the
# harness fails with ModuleNotFoundError and every sandboxed answer scores 0.
# Checked at server startup so a missing install is surfaced immediately
# instead of silently deflating scores hours into a run.
SANDBOX_REQUIRED_MODULES = [
    "numpy",
    "pandas",
    "matplotlib",
    "sklearn",
    "scipy",
    "seaborn",
    "flask",
    "nltk",
    "sympy",
]


_SECRET_PATTERNS = re.compile(
    r"Bearer\s+\S+"
    r"|api[_-]?key[=:]\s*\S+"
    r"|token[=:]\s*\S+"
    r"|sk-(?:ant-|proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{10,}\S*"
    r"|xai-[A-Za-z0-9_\-]{10,}\S*"
    r"|AIza[0-9A-Za-z_\-]{10,}\S*"
    r"|1//[0-9A-Za-z_\-]{20,}\S*"
    r"|gh[pousr]_[A-Za-z0-9]{10,}\S*"
    r"|hf_[A-Za-z0-9]{10,}\S*"
    r"|gsk_[A-Za-z0-9]{10,}\S*"
    r"|AKIA[0-9A-Z]{16,}\S*"
    r"|eyJ[A-Za-z0-9_\-]{10,}\S*",
    re.IGNORECASE,
)


def scrub_secrets(text: str) -> str:
    """Remove secret-like patterns from *text*."""
    return _SECRET_PATTERNS.sub("[REDACTED]", text)


def configure_stdio() -> None:
    """Force UTF-8 stdout/stderr so emoji and rich log output never crash on a
    non-UTF-8 console (e.g. Windows cp1252) or when output is redirected to a
    file/service. Without this, the very first ``print("✨ …")`` raises
    ``UnicodeEncodeError`` and the server never starts on a default console."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def abs_path(path: str | Path) -> Path:
    """Resolve a configured path against the repo root.

    All file access is anchored to ``ROOT_DIR`` (not the process CWD) so the
    app behaves identically no matter which directory it is launched from."""
    p = Path(path)
    return p if p.is_absolute() else (ROOT_DIR / p)


def env_truthy(name: str) -> bool:
    """Robust env flag check: tolerates trailing spaces from cmd's `set X=1 `
    and common truthy spellings. Values are never logged."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def load_env_file() -> None:
    """Load ``.env`` from the repo root if present (without overriding env vars)."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT_DIR / ".env")
    except ImportError:
        pass


def load_custom_models() -> list[dict]:
    """Load custom models from the JSON file."""
    if CUSTOM_MODELS_FILE.is_file():
        try:
            return json.loads(CUSTOM_MODELS_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
    return []


def save_custom_models(models: list[dict]) -> None:
    """Persist custom models to the JSON file."""
    CUSTOM_MODELS_FILE.write_text(
        json.dumps(models, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def allowed_endpoint_registry() -> tuple[set[str], set[str]]:
    """Server-side allowlist of ``api_base`` URLs and ``api_key_env`` names that
    appear in config.yaml, custom_models.json, or the saved verifier config.

    Payload-supplied endpoints may only reference entries in this registry —
    never an arbitrary URL — so a request can never direct a resolved env
    secret (API key) at an attacker-controlled host."""
    bases: set[str] = set()
    key_envs: set[str] = {"VERIFIER_API_KEY"}
    try:
        config = load_config(CONFIG_FILE)
        for m in config.models:
            if isinstance(m.api_base, str) and m.api_base.strip():
                bases.add(m.api_base.strip())
            if isinstance(m.api_key_env, str) and m.api_key_env.strip():
                key_envs.add(m.api_key_env.strip())
    except Exception as e:
        log.debug(f"endpoint registry: config.yaml unavailable: {e}")
    for cm in load_custom_models():
        b = cm.get("api_base")
        if isinstance(b, str) and b.strip():
            bases.add(b.strip())
        k = cm.get("api_key_env")
        if isinstance(k, str) and k.strip():
            key_envs.add(k.strip())
    try:
        vcfg = GLOBAL_JUDGE.config
        for ep in (vcfg.primary, vcfg.fallback):
            if ep is None:
                continue
            if isinstance(ep.api_base, str) and ep.api_base.strip():
                bases.add(ep.api_base.strip())
            if isinstance(ep.api_key_env, str) and ep.api_key_env.strip():
                key_envs.add(ep.api_key_env.strip())
    except Exception as e:
        log.debug(f"endpoint registry: verifier config unavailable: {e}")
    return bases, key_envs


def check_sandbox_deps() -> None:
    """Verify the sandbox child's Python dependencies are importable.

    Uses ``importlib.util.find_spec`` (locates the module without executing
    it) so the server process doesn't pay the multi-second numpy/pandas/
    matplotlib import cost just to check for their presence."""
    import importlib.util

    missing: list[str] = []
    for mod in SANDBOX_REQUIRED_MODULES:
        try:
            if importlib.util.find_spec(mod) is None:
                missing.append(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        log.warning(
            "Sandbox dependencies missing: %s — sandboxed benchmarks (BigCodeBench/SciCode) "
            "will score 0 for tasks requiring them. Install with: "
            "py -m pip install %s",
            ", ".join(missing),
            " ".join(missing),
        )
        print(
            f"⚠️  Sandbox dependencies missing: {', '.join(missing)} — "
            f"code benchmarks will fail. Run: py -m pip install {' '.join(missing)}"
        )
    else:
        log.info("Sandbox dependencies OK: %s", ", ".join(SANDBOX_REQUIRED_MODULES))


def latest_results_path(config: object) -> Path:
    """Return the path to the latest results JSON for *config*."""
    return abs_path(config.settings.results_dir) / "latest.json"


def host_header_allowed(host_header: str) -> bool:
    """Reject requests whose Host header is not a local name or private IP.

    A DNS-rebinding page (attacker domain resolving to 127.0.0.1) makes
    Origin and Host both the attacker's domain, defeating the same-origin
    check alone. Only loopback names, the bound host, and private-IP
    literals pass; public hostnames are always rejected. Hostnames are
    parsed as real IPs so prefix tricks like ``127.evil.com`` (which
    starts with ``"127."``) are NOT treated as loopback."""
    raw = (host_header or "").strip()
    if not raw:
        return False
    if raw.startswith("["):  # IPv6 literal: [::1]:8000
        host = raw[1:].split("]", 1)[0]
    else:
        host = raw.split(":", 1)[0]
    host = host.lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return True
    if host == _BOUND_HOST.lower():
        return True
    # Parse numeric hosts as real IPs and test the address class. A string
    # like "127.evil.com" is not a valid IP and is rejected.
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(addr.is_loopback or addr.is_private or addr.is_link_local)


def is_same_origin(origin: str, host_header: str) -> bool:
    """True if an ``Origin`` header refers to the local dashboard itself."""
    try:
        from urllib.parse import urlparse
        host = (urlparse(origin).hostname or "").lower()
    except ValueError:
        return False
    if host in ("127.0.0.1", "localhost", "::1"):
        return True
    our_host = (host_header or "").split(":")[0].lower()
    return bool(our_host) and host == our_host
