"""Unified sandbox framework supporting Windows, Linux, and POSIX confinement."""

from __future__ import annotations

import os
import sys

from .ast_scan import (
    _BLOCKED_ATTRS,
    _BLOCKED_BUILTINS,
    _BLOCKED_MODULES,
    _UNCONDITIONAL_BUILTINS,
    scan_code,
)
from .base import (
    ExecutionResult,
    IConfinedChild,
    SandboxPolicy,
    SandboxResult,
    SandboxSecurityError,
    SandboxViolation,
)
from .linux_confinement import (
    confinement_support_reason_linux,
    spawn_confined_child_linux,
)
from .posix_fallback import (
    confinement_support_reason_posix,
    spawn_confined_child_posix,
)
from .runner import execute_sandboxed, run_in_sandbox, run_source_in_sandbox
from .windows_confinement import (
    ConfinedChild,
    confinement_support_reason_windows,
    diagnose_confinement_failure,
    is_confinement_supported,
    spawn_confined_child_windows,
)
from .windows_hooks import set_path_low_integrity
from .windows_job import create_child_job


def spawn_confined_child(
    command_line: list[str] | str,
    *,
    cwd: str,
    env: dict[str, str],
    memory_mb: int = 2048,
    low_integrity: bool = True,
) -> IConfinedChild:
    """Spawn a confined child process on the current host platform."""
    if os.name == "nt":
        return spawn_confined_child_windows(
            command_line,
            cwd=cwd,
            env=env,
            memory_mb=memory_mb,
            low_integrity=low_integrity,
        )
    if sys.platform.startswith("linux"):
        return spawn_confined_child_linux(
            command_line,
            cwd=cwd,
            env=env,
            memory_mb=memory_mb,
            low_integrity=low_integrity,
        )
    return spawn_confined_child_posix(
        command_line,
        cwd=cwd,
        env=env,
        memory_mb=memory_mb,
        low_integrity=low_integrity,
    )


def confinement_support_reason() -> str | None:
    """None if this host can confine spawned children; else the reason."""
    if os.name == "nt":
        return confinement_support_reason_windows()
    if sys.platform.startswith("linux"):
        return confinement_support_reason_linux()
    return confinement_support_reason_posix()


__all__ = [
    "ExecutionResult",
    "IConfinedChild",
    "SandboxPolicy",
    "SandboxResult",
    "SandboxSecurityError",
    "SandboxViolation",
    "ConfinedChild",
    "confinement_support_reason",
    "create_child_job",
    "diagnose_confinement_failure",
    "execute_sandboxed",
    "is_confinement_supported",
    "run_in_sandbox",
    "run_source_in_sandbox",
    "scan_code",
    "set_path_low_integrity",
    "spawn_confined_child",
    "_BLOCKED_ATTRS",
    "_BLOCKED_BUILTINS",
    "_BLOCKED_MODULES",
    "_UNCONDITIONAL_BUILTINS",
]
