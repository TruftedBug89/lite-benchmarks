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

    # 3.5 Landlock filesystem restriction: writes confined to the sandbox cwd.
    # Best-effort: a no-op on kernels < 5.13.
    try:
        _landlock_restrict_write_to(os.getcwd())
    except Exception:
        pass

    # 3.6 seccomp denylist for the most dangerous syscalls. Best-effort.
    try:
        _seccomp_apply_denylist()
    except Exception:
        pass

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


# ── Landlock filesystem restriction (kernel 5.13+, unprivileged) ─────────
# Best-effort: silently skipped on older kernels. Restricts write access to
# the sandbox cwd only; reads stay broadly available (code benchmarks need
# their interpreter + stdlib). Landlock is stackable and revocable per-process,
# so applying it in preexec confines only this child.
LANDLOCK_CREATE_RULESET = 44441  # __NR_landlock_create_ruleset
LANDLOCK_ADD_RULE = 44442        # __NR_landlock_add_rule
LANDLOCK_RESTRICT_SELF = 44443   # __NR_landlock_restrict_self

LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
LANDLOCK_ACCESS_FS_REMOVE_FILE = 1 << 2
LANDLOCK_ACCESS_FS_REMOVE_DIR = 1 << 3
LANDLOCK_ACCESS_FS_MAKE_CHAR = 1 << 4
LANDLOCK_ACCESS_FS_MAKE_DIR = 1 << 5
LANDLOCK_ACCESS_FS_MAKE_REG = 1 << 6
LANDLOCK_ACCESS_FS_MAKE_SOCK = 1 << 7
LANDLOCK_ACCESS_FS_MAKE_FIFO = 1 << 8
LANDLOCK_ACCESS_FS_MAKE_BLOCK = 1 << 9
LANDLOCK_ACCESS_FS_MAKE_SYM = 1 << 10

_LANDLOCK_WRITE_MASK = (
    LANDLOCK_ACCESS_FS_WRITE_FILE
    | LANDLOCK_ACCESS_FS_REMOVE_FILE
    | LANDLOCK_ACCESS_FS_REMOVE_DIR
    | LANDLOCK_ACCESS_FS_MAKE_CHAR
    | LANDLOCK_ACCESS_FS_MAKE_DIR
    | LANDLOCK_ACCESS_FS_MAKE_REG
    | LANDLOCK_ACCESS_FS_MAKE_SOCK
    | LANDLOCK_ACCESS_FS_MAKE_FIFO
    | LANDLOCK_ACCESS_FS_MAKE_BLOCK
    | LANDLOCK_ACCESS_FS_MAKE_SYM
)


def _landlock_restrict_write_to(cwd: str) -> bool:
    """Apply a Landlock ruleset allowing writes only under ``cwd``.

    Returns True when the restriction took effect, False when the kernel
    does not support Landlock (pre-5.13) or the syscall failed — the caller
    treats False as "layer unavailable", not fatal.
    """
    if _libc is None:
        return False
    try:
        # struct landlock_ruleset_attr { __u64 handled_access_fs; }
        ruleset_attr = (ctypes.c_uint64 * 1)(_LANDLOCK_WRITE_MASK)
        rs_fd = _libc.syscall(
            LANDLOCK_CREATE_RULESET,
            ctypes.byref(ruleset_attr),
            ctypes.sizeof(ruleset_attr),
            0,  # LANDLOCK_CREATE_RULESET_VERSION would query support only
        )
        if rs_fd < 0:
            return False

        # One rule: allow the whole write mask under the sandbox cwd.
        # struct landlock_path_beneath_attr {
        #     __u64 allowed_access; __s32 parent_fd; __s32 reserved; }
        dir_fd = os.open(cwd, os.O_RDONLY | os.O_DIRECTORY)
        try:
            rule = (ctypes.c_uint64 * 2)(_LANDLOCK_WRITE_MASK, dir_fd)
            rc = _libc.syscall(
                LANDLOCK_ADD_RULE, rs_fd, 0, ctypes.byref(rule)  # LANDLOCK_RULE_PATH_BENEATH = 0
            )
        finally:
            os.close(dir_fd)
        if rc != 0:
            os.close(rs_fd)
            return False

        # PR_SET_NO_NEW_PRIVS is required before LANDLOCK_RESTRICT_SELF.
        _libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
        rc = _libc.syscall(LANDLOCK_RESTRICT_SELF, rs_fd, 0)
        os.close(rs_fd)
        return rc == 0
    except Exception:
        return False


# ── seccomp denylist (kernel 3.17+, unprivileged with NO_NEW_PRIVS) ──────
# Best-effort BPF filter blocking the most dangerous syscalls for a Python
# code-exec sandbox. Skipped silently when the kernel/prctl lacks seccomp.
SECCOMP_MODE_FILTER = 2
PR_SET_SECCOMP = 22

# Syscall numbers on x86_64 / aarch64 (identical for these entries).
_SECCOMP_DENY_SYSCALLS = (
    101,  # ptrace
    165,  # mount
    166,  # umount2
    169,  # reboot
    172,  # init_module
    174,  # create_module
    176,  # delete_module
    435,  # clone3 (obscures execve; plain clone remains for subprocesses)
    449,  # futex_waitv
    450,  # set_mempolicy_home_node
)


def _seccomp_apply_denylist() -> bool:
    """Install a seccomp-BPF filter that SIGKILLs denied syscalls.

    Returns True when the filter was installed. The BPF program is a flat
    "if syscall in denylist -> SECCOMP_RET_KILL; else ALLOW" chain.
    """
    if _libc is None:
        return False
    try:
        ALLOW = 0x7FFF0000  # SECCOMP_RET_ALLOW
        KILL = 0x00030000   # SECCOMP_RET_KILL_PROCESS (0x8000_0000 not needed)

        # BPF program: check arch, then each denied syscall number.
        # struct sock_filter { __u16 code; __u8 jt; __u8 jf; __u32 k; }
        # struct sock_fprog { unsigned short len; struct sock_filter *filter; }
        BPF_LD = 0x00
        BPF_W = 0x00
        BPF_ABS = 0x20
        BPF_JMP = 0x05
        BPF_JEQ = 0x10
        BPF_RET = 0x06
        BPF_K = 0x00

        AUDIT_ARCH_X86_64 = 0xC000003E
        AUDIT_ARCH_AARCH64 = 0xC00000B7

        prog: list[tuple] = []
        # Load arch (offset 4) and check it matches a known 64-bit arch.
        prog.append((BPF_LD | BPF_W | BPF_ABS, 0, 0, 4))
        for arch in (AUDIT_ARCH_X86_64, AUDIT_ARCH_AARCH64):
            prog.append((BPF_JMP | BPF_JEQ | BPF_K, 1, 0, arch))
        # Unknown arch -> kill.
        prog.append((BPF_RET | BPF_K, 0, 0, KILL))
        # Load syscall nr (offset 0).
        prog.append((BPF_LD | BPF_W | BPF_ABS, 0, 0, 0))
        for nr in _SECCOMP_DENY_SYSCALLS:
            prog.append((BPF_JMP | BPF_JEQ | BPF_K, 0, 1, nr))
        prog.append((BPF_RET | BPF_K, 0, 0, KILL))
        prog.append((BPF_RET | BPF_K, 0, 0, ALLOW))

        class SockFprog(ctypes.Structure):
            _fields_ = [
                ("len", ctypes.c_uint16),
                ("filter", ctypes.POINTER(ctypes.c_uint64)),
            ]

        # Pack each (code, jt, jf, k) tuple into a single u64 the way the
        # kernel expects: code in bits 0-15, jt 16-23, jf 24-31, k 32-63.
        packed = []
        for code, jt, jf, k in prog:
            packed.append((k << 32) | (jf << 24) | (jt << 16) | code)
        arr = (ctypes.c_uint64 * len(packed))(*packed)
        fprog = SockFprog(len(packed), arr)

        _libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
        rc = _libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(fprog))
        return rc == 0
    except Exception:
        return False
