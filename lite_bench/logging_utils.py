"""Run logging: short console lines + full-detail per-run log files with refs.

Design
------
- One detailed log file per benchmark run (and one for the web server itself):
  ``logs/run_<timestamp>[_<suffix>].log``, written at DEBUG level by every
  module via :func:`get_logger`. Every line carries timestamp, level, thread,
  logger name and ``module.py:line`` so anything printed on the console can be
  traced back to the exact code path.
- Console output stays short: Rich prints (engine/UI) are the primary console
  stream and carry a ``→ logs/<file>`` suffix pointing at the detail file;
  the stdlib handler here only surfaces ERROR-level records (with the same
  suffix) so nothing critical is ever file-only.
- Secret safety: loggers never receive API key values (modules only pass
  env-var *names*); :func:`scrub` can be applied to free-text before logging.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT_DIR / "logs"

_NS = "litebench"
_RUN_LOG: Path | None = None
_RUN_LOG_LOCK = __import__("threading").Lock()

_SECRET_PATTERNS = re.compile(
    # Generic headers / assignments
    r"Bearer\s+\S+"
    r"|api[_-]?key[=:]\s*\S+"
    r"|token[=:]\s*\S+"
    # OpenAI-style keys, incl. the sk-ant- (Anthropic), sk-proj- (OpenAI
    # project) and sk-svcacct- (OpenAI service account) variants
    r"|sk-(?:ant-|proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{10,}\S*"
    # xAI keys
    r"|xai-[A-Za-z0-9_\-]{10,}\S*"
    # Google API keys / OAuth refresh tokens
    r"|AIza[0-9A-Za-z_\-]{10,}\S*"
    r"|1//[0-9A-Za-z_\-]{20,}\S*"
    # GitHub tokens
    r"|gh[pousr]_[A-Za-z0-9]{10,}\S*"
    # HuggingFace / Groq tokens
    r"|hf_[A-Za-z0-9]{10,}\S*"
    r"|gsk_[A-Za-z0-9]{10,}\S*"
    # AWS access key IDs
    r"|AKIA[0-9A-Z]{16,}\S*"
    # JWT (three dot-separated base64url segments)
    r"|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",
    re.IGNORECASE,
)


def scrub(text: str) -> str:
    """Redact api-key-looking substrings before a message touches a log file."""
    return _SECRET_PATTERNS.sub("[REDACTED]", str(text))


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger (``litebench.<name>``) with the shared file
    handler attached by :func:`open_run_log`."""
    return logging.getLogger(f"{_NS}.{name}")


def run_log_path() -> Path | None:
    """Absolute path of the currently open run log, or None."""
    with _RUN_LOG_LOCK:
        return _RUN_LOG


def run_log_rel() -> str:
    """Short relative pointer (``logs/run_....log``) for console lines, or ''."""
    return f"logs/{_RUN_LOG.name}" if _RUN_LOG is not None else ""


def log_ref() -> str:
    """Suffix to append to short console lines, e.g. `` → logs/run_x.log``."""
    rel = run_log_rel()
    return f" → {rel}" if rel else ""


class ScrubbingFormatter(logging.Formatter):
    def __init__(self, fmt: str, datefmt: str | None = None, append_log_ref: bool = False):
        super().__init__(fmt, datefmt)
        self.append_log_ref = append_log_ref

    def format(self, record: logging.LogRecord) -> str:
        s = super().format(record)
        if self.append_log_ref:
            s += log_ref()
        return scrub(s)


def _console_handler() -> logging.Handler:
    """Static console handler: ERROR+ only, each line ends with the run-log ref
    so a critical line on the console always says where the details live."""
    handler = logging.StreamHandler()
    handler.setLevel(logging.ERROR)
    handler.setFormatter(ScrubbingFormatter("%(levelname)s %(message)s", append_log_ref=True))
    handler._lb_console = True  # type: ignore[attr-defined]
    return handler


def open_run_log(suffix: str = "") -> Path:
    """(Re)point the ``litebench`` file handler at a fresh detail log file.

    Called once at web-server startup (``suffix="server"``) and again for every
    benchmark run (``suffix="r<N>"``). Only the file handler is replaced; the
    console handler is registered once at first import.
    """
    global _RUN_LOG
    # Sanitize suffix to avoid path traversal / injection
    if suffix:
        suffix = re.sub(r"[^A-Za-z0-9_\-]", "_", suffix)[:32]
    with _RUN_LOG_LOCK:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = f"run_{stamp}" + (f"_{suffix}" if suffix else "") + ".log"
        path = LOG_DIR / name
        # Ensure unique file if two calls within same second (avoid handler aliasing)
        counter = 0
        while path.exists():
            counter += 1
            name = f"run_{stamp}" + (f"_{suffix}" if suffix else "") + f"_{counter}.log"
            path = LOG_DIR / name
        _RUN_LOG = path

        logger = logging.getLogger(_NS)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False

        for h in list(logger.handlers):
            if getattr(h, "_lb_console", False):
                continue
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass

        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler._lb_file = True  # type: ignore[attr-defined]
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            ScrubbingFormatter(
                "%(asctime)s.%(msecs)03d | %(levelname)-5s | %(threadName)-12s | "
                "%(name)s | %(filename)s:%(lineno)d | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(file_handler)

        if not any(getattr(h, "_lb_console", False) for h in logger.handlers):
            logger.addHandler(_console_handler())
        return path
