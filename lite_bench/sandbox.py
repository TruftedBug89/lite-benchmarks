"""Backward-compatible facade for lite_bench.sandbox."""

from __future__ import annotations

import os

from .sandbox.ast_scan import (
    _BLOCKED_ATTR_CALLS,
    _BLOCKED_ATTRS,
    _BLOCKED_BUILTINS,
    _BLOCKED_FROM_NAMES,
    _BLOCKED_MODULES,
    _UNCONDITIONAL_BUILTINS,
    _Scanner,
    _Scope,
    scan_code,
)
from .sandbox.base import (
    ExecutionResult,
    IConfinedChild,
    SandboxPolicy,
    SandboxResult,
    SandboxSecurityError,
    SandboxViolation,
)
from .sandbox.child_shim import (
    _SHIM_PREAMBLE,
    _SHIM_SOURCE,
    _build_script,
    _verdict_ok,
)
from .sandbox.posix_fallback import (
    PosixConfinedChild as _PosixChild,
)
from .sandbox.runner import (
    _drain_capped,
    _issues_from,
    _sandbox_env,
    _supervise,
    execute_sandboxed,
    run_in_sandbox,
    run_source_in_sandbox,
)
from .sandbox.windows_confinement import (
    ConfinedChild,
)

_SHIM_PATH = os.path.join(os.path.dirname(__file__), "sandbox", "child_hooks.py")


def _windows_sandbox():
    try:
        import windows_sandbox

        return windows_sandbox
    except ImportError:
        return None


__all__ = [
    "ExecutionResult",
    "IConfinedChild",
    "SandboxPolicy",
    "SandboxResult",
    "SandboxSecurityError",
    "SandboxViolation",
    "ConfinedChild",
    "_PosixChild",
    "_Scanner",
    "_Scope",
    "_BLOCKED_ATTRS",
    "_BLOCKED_ATTR_CALLS",
    "_BLOCKED_BUILTINS",
    "_BLOCKED_FROM_NAMES",
    "_BLOCKED_MODULES",
    "_UNCONDITIONAL_BUILTINS",
    "_SHIM_PATH",
    "_SHIM_PREAMBLE",
    "_SHIM_SOURCE",
    "_build_script",
    "_drain_capped",
    "_issues_from",
    "_sandbox_env",
    "_supervise",
    "_verdict_ok",
    "_windows_sandbox",
    "execute_sandboxed",
    "run_in_sandbox",
    "run_source_in_sandbox",
    "scan_code",
]
