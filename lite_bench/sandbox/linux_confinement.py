"""Dedicated Linux process confinement using namespaces, prctl, and rlimits."""

from __future__ import annotations

import ctypes
import errno
import os
import signal
import subprocess
import sys
from typing import Any

from .base import IConfinedChild

try:
    import resource
except ImportError:
    resource = None

# Linux clone/unshare namespace constants
CLONE_NEWNS = 0x00020000    # Mount namespace
CLONE_NEWCGROUP = 0x02000000  # Cgroup namespace
CLONE_NEWUTS = 0x04000000   # UTS (hostname) namespace
CLONE_NEWIPC = 0x08000000   # IPC namespace
CLONE_NEWUSER = 0x10000000  # User namespace
CLONE_NEWPID = 0x20000000   # PID namespace
CLONE_NEWNET = 0x40000000   # Network namespace

# Linux prctl constants
PR_SET_PDEATHSIG = 1
PR_SET_NO_NEW_PRIVS = 38
SIGKILL = getattr(signal, "SIGKILL", 9)

# Default resource limit constants
_DEFAULT_POSIX_NPROC = 256
_DEFAULT_POSIX_FSIZE_BYTES = 512 << 20
_DEFAULT_POSIX_NOFILE = 256

_libc = None
if sys.platform.startswith("linux"):
    try:
        _libc = ctypes.CDLL("libc.so.6", use_errno=True)
    except Exception:
        _libc = None


class LinuxConfinedChild(IConfinedChild):
    """A spawned child process under Linux namespace and rlimit confinement."""

    def __init__(
        self,
        pid: int,
        proc: subprocess.Popen,
        stdout_fd: int | None,
        stderr_fd: int | None,
    ):
        self.pid = pid
        self._proc = proc
        self.stdout_fd = stdout_fd
        self.stderr_fd = stderr_fd
        self._closed = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> LinuxConfinedChild:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def wait(self, timeout: float | None = None) -> int | None:
        """Block up to timeout seconds; return exit code or None if running."""
        try:
            return self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    def kill(self) -> None:
        """Kill the entire process group with SIGKILL."""
        try:
            os.killpg(self.pid, SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                self._proc.kill()
            except (ProcessLookupError, OSError):
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._proc.poll() is None:
            self.kill()
            try:
                self._proc.wait(timeout=2.0)
            except (subprocess.TimeoutExpired, OSError):
                pass

        self.stdout_fd = None
        self.stderr_fd = None

        if self._proc.stdout:
            try:
                self._proc.stdout.close()
            except OSError:
                pass
        if self._proc.stderr:
            try:
                self._proc.stderr.close()
            except OSError:
                pass


def _linux_preexec(memory_mb: int, unshare_net: bool = True) -> None:
    """Pre-execution hook configuring namespaces, prctl, and rlimits."""
    # 1. New session & process group
    os.setsid()

    # 2. Linux prctl isolation
    if _libc is not None:
        # PR_SET_PDEATHSIG: die immediately if parent terminates
        try:
            _libc.prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0)
        except Exception:
            pass
        # PR_SET_NO_NEW_PRIVS: prevent privilege escalation
        try:
            _libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
        except Exception:
            pass

        # 3. Linux namespace unsharing (best-effort unshare with fallback)
        if unshare_net:
            # Try unsharing network, IPC, and UTS namespaces
            flags = CLONE_NEWNET | CLONE_NEWIPC | CLONE_NEWUTS
            rc = _libc.unshare(flags)
            if rc != 0 and ctypes.get_errno() in (errno.EPERM, errno.EACCES):
                # Try unprivileged user namespace unshare if permitted
                user_flags = CLONE_NEWUSER | CLONE_NEWNET | CLONE_NEWIPC | CLONE_NEWUTS
                _libc.unshare(user_flags)

    # 4. Resource limits (rlimit)
    if resource is not None:
        mem_bytes = int(memory_mb) << 20
        # Virtual memory cap (RLIMIT_AS)
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except (ValueError, OSError):
            pass

        # Grandchild process limit (RLIMIT_NPROC)
        try:
            resource.setrlimit(
                resource.RLIMIT_NPROC, (_DEFAULT_POSIX_NPROC, _DEFAULT_POSIX_NPROC)
            )
        except (ValueError, OSError):
            pass

        # File size write cap (RLIMIT_FSIZE)
        try:
            resource.setrlimit(
                resource.RLIMIT_FSIZE,
                (_DEFAULT_POSIX_FSIZE_BYTES, _DEFAULT_POSIX_FSIZE_BYTES),
            )
        except (ValueError, OSError):
            pass

        # File descriptor cap (RLIMIT_NOFILE)
        try:
            resource.setrlimit(
                resource.RLIMIT_NOFILE, (_DEFAULT_POSIX_NOFILE, _DEFAULT_POSIX_NOFILE)
            )
        except (ValueError, OSError):
            pass

        # Core dump disable (RLIMIT_CORE)
        try:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except (ValueError, OSError):
            pass

    # 5. Restrict umask
    os.umask(0o077)


def spawn_confined_child_linux(
    command_line: list[str] | str,
    *,
    cwd: str,
    env: dict[str, str],
    memory_mb: int = 2048,
    low_integrity: bool = True,
) -> LinuxConfinedChild:
    """Spawn a confined child process on Linux."""
    if not sys.platform.startswith("linux") and os.name == "nt":
        raise OSError("Linux confinement cannot run on Windows host")

    cmd = command_line if isinstance(command_line, list) else [command_line]

    def preexec() -> None:
        _linux_preexec(memory_mb=memory_mb, unshare_net=True)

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

    stdout_fd = proc.stdout.fileno() if proc.stdout else None
    stderr_fd = proc.stderr.fileno() if proc.stderr else None

    return LinuxConfinedChild(
        pid=proc.pid,
        proc=proc,
        stdout_fd=stdout_fd,
        stderr_fd=stderr_fd,
    )


def confinement_support_reason_linux() -> str | None:
    """None if this Linux host can confine spawned children; else the reason."""
    if not sys.platform.startswith("linux"):
        return f"Host platform '{sys.platform}' is not Linux"
    if resource is None:
        return "Python 'resource' module unavailable"
    return None
