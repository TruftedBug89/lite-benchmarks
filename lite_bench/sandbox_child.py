"""Child runtime security shim facade."""

from __future__ import annotations

from .sandbox.child_hooks import (
    _ROOT_ENV,
    _RUNTIME_BLOCKED_MODULES,
    _check_send_address,
    _host_of,
    _ImportBlocker,
    _is_loopback_host,
    _loopback_or_any_literal,
    _mode_is_write,
    _PathGate,
    _SandboxViolation,
    install,
)

__all__ = [
    "_ImportBlocker",
    "_PathGate",
    "_ROOT_ENV",
    "_RUNTIME_BLOCKED_MODULES",
    "_SandboxViolation",
    "_check_send_address",
    "_host_of",
    "_is_loopback_host",
    "_loopback_or_any_literal",
    "_mode_is_write",
    "install",
]
