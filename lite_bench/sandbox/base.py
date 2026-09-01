"""Base abstractions, types, and configurations for the sandbox subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


class SandboxSecurityError(PermissionError):
    """Raised when untrusted code attempts a restricted operation."""


class SandboxViolation(PermissionError):
    """Raised when confined child runtime attempts an unauthorized operation."""


@dataclass
class SandboxPolicy:
    """Policy configuration for sandbox execution."""

    root_dir: str = ""
    sandbox_root: str = ""
    extra_read_paths: tuple[str, ...] | list[str] = ()
    extra_blocked_modules: frozenset[str] | set[str] = field(default_factory=frozenset)
    redirect_temp: bool = True
    scrub_env: bool = False
    env_allowlist: tuple[str, ...] | list[str] = ()
    use_job: bool = True
    use_token: bool = True
    use_python_hooks: bool = True
    limit_child_processes: bool = True
    restrict_ui: bool = True
    job_memory_mb: int | None = None
    job_time_seconds: float | None = None
    low_integrity: bool = False
    block_introspection: bool = True
    allow_network: bool = False
    allow_subprocess: bool = False
    allow_ctypes: bool = False
    memory_mb: int = 2048
    timeout: float = 30.0
    max_output_bytes: int = 65536

    def __post_init__(self) -> None:
        if self.root_dir and not self.sandbox_root:
            self.sandbox_root = self.root_dir
        elif self.sandbox_root and not self.root_dir:
            self.root_dir = self.sandbox_root


@dataclass
class ExecutionResult:
    """Result of sandboxed execution."""

    passed: bool
    status: str
    output: str
    returncode: int | None = None
    duration_s: float = 0.0
    peak_memory_mb: float = 0.0
    issues: list[str] = field(default_factory=list)


@dataclass
class SandboxResult:
    """Result of in-process Windows sandbox execution."""

    ok: bool = False
    value: Any = None
    return_value: Any = None
    exception: BaseException | None = None
    timed_out: bool = False
    timeout_error: BaseException | None = None
    thread_hung: bool = False
    wall_time: float = 0.0
    wall_clock_s: float = 0.0
    cpu_time: float = 0.0
    thread_time: float = 0.0
    peak_working_set_bytes: int = 0
    layers: dict[str, Any] = field(default_factory=dict)
    failed_hooks: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        state = "OK" if self.ok else ("TIMEOUT" if self.timed_out else "BLOCKED/ERROR")
        return (
            f"[{state}] wall={self.wall_time:.4f}s cpu={self.cpu_time:.4f}s "
            f"thread={self.thread_time:.4f}s peak_ws={self.peak_working_set_bytes / 1e6:.1f}MB "
            f"exception={self.exception!r} timeout_error={self.timeout_error!r} "
            f"layers={self.layers}"
        )


@runtime_checkable
class IConfinedChild(Protocol):
    """Protocol for OS-confined child process wrappers."""

    pid: int
    stdout_fd: int | None
    stderr_fd: int | None

    def wait(self, timeout: float | None = None) -> int | None:
        """Wait for child exit; return exit code or None if timed out."""
        ...

    def kill(self) -> None:
        """Kill child process and its process tree."""
        ...

    def close(self) -> None:
        """Release all OS handles and file descriptors idempotently."""
        ...
