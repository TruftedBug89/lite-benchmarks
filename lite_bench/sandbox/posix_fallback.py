"""POSIX process group and resource limit fallback confinement."""

from __future__ import annotations

import os
import signal
import subprocess
from typing import Any

from .base import IConfinedChild

try:
    import resource
except ImportError:
    resource = None

_POSIX_NPROC = 256
_POSIX_FSIZE_BYTES = 512 << 20
SIGKILL = getattr(signal, "SIGKILL", 9)


class PosixConfinedChild(IConfinedChild):
    """Common child interface over subprocess.Popen on generic POSIX platforms."""

    def __init__(self, proc: subprocess.Popen):
        self._proc = proc
        self.pid = proc.pid
        self._stdout_fd = proc.stdout.fileno() if proc.stdout else None
        self._stderr_fd = proc.stderr.fileno() if proc.stderr else None
        self._closed = False

    @property
    def stdout_fd(self) -> int | None:
        return self._stdout_fd

    @stdout_fd.setter
    def stdout_fd(self, val: int | None) -> None:
        self._stdout_fd = val

    @property
    def stderr_fd(self) -> int | None:
        return self._stderr_fd

    @stderr_fd.setter
    def stderr_fd(self, val: int | None) -> None:
        self._stderr_fd = val

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> PosixConfinedChild:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def wait(self, timeout: float | None = None) -> int | None:
        try:
            return self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    def kill(self) -> None:
        try:
            os.killpg(self._proc.pid, SIGKILL)
        except OSError:
            try:
                self._proc.kill()
            except OSError:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._proc.poll() is None:
            self.kill()
            try:
                self._proc.wait(timeout=5)
            except Exception:
                pass
        for stream in (self._proc.stdout, self._proc.stderr):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass
        self._stdout_fd = self._stderr_fd = None


def spawn_confined_child_posix(
    command_line: list[str] | str,
    *,
    cwd: str,
    env: dict[str, str],
    memory_mb: int = 2048,
    low_integrity: bool = True,
) -> PosixConfinedChild:
    """Spawn child in a fresh session with POSIX rlimits applied."""
    if os.name == "nt":
        raise OSError("POSIX confinement cannot run on Windows host")

    cmd = command_line if isinstance(command_line, list) else [command_line]

    def preexec() -> None:
        os.setsid()
        if resource is not None:
            mem_bytes = int(memory_mb) << 20
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass
            try:
                resource.setrlimit(
                    resource.RLIMIT_NPROC, (_POSIX_NPROC, _POSIX_NPROC)
                )
            except (ValueError, OSError):
                pass
            try:
                resource.setrlimit(
                    resource.RLIMIT_FSIZE,
                    (_POSIX_FSIZE_BYTES, _POSIX_FSIZE_BYTES),
                )
            except (ValueError, OSError):
                pass

    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=preexec,
        close_fds=True,
    )
    return PosixConfinedChild(proc)


def confinement_support_reason_posix() -> str | None:
    """None if POSIX confinement is supported on this host; else reason."""
    if os.name == "nt":
        return "POSIX confinement unsupported on Windows"
    if resource is None:
        return "Python 'resource' module unavailable"
    return None
