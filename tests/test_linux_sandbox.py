"""Unit and isolation tests for the dedicated Linux sandbox module."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest

from lite_bench.sandbox import (
    spawn_confined_child,
)
from lite_bench.sandbox.linux_confinement import (
    CLONE_NEWIPC,
    CLONE_NEWNET,
    CLONE_NEWNS,
    CLONE_NEWPID,
    CLONE_NEWUSER,
    CLONE_NEWUTS,
    PR_SET_NO_NEW_PRIVS,
    PR_SET_PDEATHSIG,
    LinuxConfinedChild,
    _linux_preexec,
    confinement_support_reason_linux,
    spawn_confined_child_linux,
)
from lite_bench.sandbox.posix_fallback import (
    PosixConfinedChild,
    spawn_confined_child_posix,
)

SIGKILL = getattr(signal, "SIGKILL", 9)


def test_linux_namespace_constants() -> None:
    """Verify Linux clone/unshare namespace flag constants match kernel definitions."""
    assert CLONE_NEWNS == 0x00020000
    assert CLONE_NEWUTS == 0x04000000
    assert CLONE_NEWIPC == 0x08000000
    assert CLONE_NEWUSER == 0x10000000
    assert CLONE_NEWPID == 0x20000000
    assert CLONE_NEWNET == 0x40000000


def test_linux_prctl_constants() -> None:
    """Verify Linux prctl constants match kernel headers."""
    assert PR_SET_PDEATHSIG == 1
    assert PR_SET_NO_NEW_PRIVS == 38


def test_linux_confinement_reason_on_non_linux() -> None:
    """Non-Linux platforms must report that Linux confinement is unsupported."""
    if not sys.platform.startswith("linux"):
        reason = confinement_support_reason_linux()
        assert reason is not None
        assert "not Linux" in reason or "resource" in reason


def test_linux_preexec_mocked() -> None:
    """Test Linux preexec function sets sid, prctl, namespaces, and rlimits."""
    mock_libc = MagicMock()
    mock_libc.unshare.return_value = 0
    mock_libc.prctl.return_value = 0

    mock_resource = MagicMock()
    mock_resource.RLIMIT_AS = 9
    mock_resource.RLIMIT_NPROC = 6
    mock_resource.RLIMIT_FSIZE = 1
    mock_resource.RLIMIT_NOFILE = 7
    mock_resource.RLIMIT_CORE = 4

    with (
        patch("os.setsid", create=True) as mock_setsid,
        patch("os.umask") as mock_umask,
        patch("lite_bench.sandbox.linux_confinement._libc", mock_libc),
        patch("lite_bench.sandbox.linux_confinement.resource", mock_resource),
    ):
        _linux_preexec(memory_mb=1024, unshare_net=True)

        mock_setsid.assert_called_once()
        mock_umask.assert_called_once_with(0o077)
        mock_libc.prctl.assert_any_call(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0)
        mock_libc.prctl.assert_any_call(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
        mock_libc.unshare.assert_called()
        assert mock_resource.setrlimit.call_count >= 3


def test_linux_confined_child_lifecycle() -> None:
    """Verify LinuxConfinedChild wait, kill, and close lifecycle."""
    mock_proc = MagicMock(spec=subprocess.Popen)
    mock_proc.pid = 99999
    mock_proc.wait.return_value = 0
    mock_proc.poll.return_value = 0
    mock_proc.stdout = MagicMock()
    mock_proc.stdout.fileno.return_value = 10
    mock_proc.stderr = MagicMock()
    mock_proc.stderr.fileno.return_value = 11

    with patch("os.killpg", create=True) as mock_killpg:
        child = LinuxConfinedChild(
            pid=99999,
            proc=mock_proc,
            stdout_fd=10,
            stderr_fd=11,
        )

        assert child.pid == 99999
        assert child.stdout_fd == 10
        assert child.stderr_fd == 11

        # wait
        rc = child.wait(timeout=1.0)
        assert rc == 0
        mock_proc.wait.assert_called_with(timeout=1.0)

        # kill
        child.kill()
        mock_killpg.assert_called_with(99999, SIGKILL)

        # close
        child.close()
        assert child.stdout_fd is None
        assert child.stderr_fd is None
        mock_proc.stdout.close.assert_called()
        mock_proc.stderr.close.assert_called()

        # Idempotent close
        child.close()


def test_spawn_confined_child_linux_on_windows_raises() -> None:
    """Attempting to spawn a Linux-confined child on Windows must fail closed."""
    if os.name == "nt":
        with pytest.raises(OSError, match="Linux confinement cannot run on Windows host"):
            spawn_confined_child_linux(["python", "-c", "print(1)"], cwd=".", env={})


def test_spawn_confined_child_linux_mocked() -> None:
    """Verify spawn_confined_child_linux configures subprocess with preexec."""
    mock_proc = MagicMock(spec=subprocess.Popen)
    mock_proc.pid = 12345
    mock_proc.stdout = MagicMock()
    mock_proc.stdout.fileno.return_value = 3
    mock_proc.stderr = MagicMock()
    mock_proc.stderr.fileno.return_value = 4

    with (
        patch("sys.platform", "linux"),
        patch("os.name", "posix"),
        patch("subprocess.Popen", return_value=mock_proc) as mock_popen,
    ):
        child = spawn_confined_child_linux(
            ["python3", "run.py"],
            cwd="/tmp/test",
            env={"PATH": "/usr/bin"},
            memory_mb=1024,
        )

        assert child.pid == 12345
        assert child.stdout_fd == 3
        assert child.stderr_fd == 4
        mock_popen.assert_called_once()
        kwargs = mock_popen.call_args[1]
        assert kwargs["cwd"] == "/tmp/test"
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["close_fds"] is True
        assert callable(kwargs["preexec_fn"])


def test_posix_fallback_child_lifecycle() -> None:
    """Verify PosixConfinedChild wrapper operations."""
    mock_proc = MagicMock(spec=subprocess.Popen)
    mock_proc.pid = 54321
    mock_proc.wait.return_value = 0
    mock_proc.poll.return_value = 0
    mock_proc.stdout = MagicMock()
    mock_proc.stdout.fileno.return_value = 5
    mock_proc.stderr = MagicMock()
    mock_proc.stderr.fileno.return_value = 6

    with patch("os.killpg", create=True) as mock_killpg:
        child = PosixConfinedChild(mock_proc)
        assert child.pid == 54321
        assert child.stdout_fd == 5
        assert child.stderr_fd == 6

        assert child.wait(timeout=2.0) == 0
        child.kill()
        mock_killpg.assert_called_with(54321, SIGKILL)

        child.close()
        assert child.stdout_fd is None
        assert child.stderr_fd is None


def test_spawn_confined_child_posix_on_windows_raises() -> None:
    """POSIX fallback child on Windows must raise OSError."""
    if os.name == "nt":
        with pytest.raises(OSError, match="POSIX confinement cannot run on Windows"):
            spawn_confined_child_posix(["python", "-c", "pass"], cwd=".", env={})


def test_unified_spawn_confined_child_routing() -> None:
    """Unified spawn_confined_child dispatches to current platform implementation."""
    if os.name == "nt":
        from lite_bench.sandbox.windows_confinement import (
            confinement_support_reason_windows,
        )

        if confinement_support_reason_windows() is None:
            child = spawn_confined_child(
                [sys.executable, "-c", "import sys; sys.exit(0)"],
                cwd=os.getcwd(),
                env={"SystemRoot": os.environ.get("SystemRoot", "")},
            )
            try:
                assert child.pid > 0
                rc = child.wait(timeout=5.0)
                assert rc == 0
            finally:
                child.close()
        else:
            pytest.skip("Windows confinement not supported in this environment")
