"""Tests for the Windows in-process sandbox (windows_sandbox.py).

Skipped on non-Windows (the module raises RuntimeError at import on other
platforms). Kept offline and fast: no real network, no long sleeps.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

if os.name != "nt":
    pytest.skip("windows_sandbox requires a Windows host", allow_module_level=True)

# windows_sandbox.py lives at the repo root (not inside the lite_bench
# package), and plain `pytest` (unlike `python -m pytest`) does not put the
# rootdir on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from windows_sandbox import (  # noqa: E402 (import after the allow_module_level skip)
    SandboxPolicy,
    SandboxSecurityError,
    confinement_support_reason,
    create_child_job,
    run_in_sandbox,
    run_source_in_sandbox,
    spawn_confined_child,
)

_CHILD_ENV = {
    "SystemRoot": os.environ.get("SystemRoot", ""),
    "PYTHONIOENCODING": "utf-8",
}

_spawn_skip = pytest.mark.skipif(
    confinement_support_reason() is not None,
    reason="OS-level child confinement unavailable in this environment",
)


def _policy(root: str, scrub_env: bool = False) -> SandboxPolicy:
    os.makedirs(root, exist_ok=True)
    return SandboxPolicy(root_dir=root, scrub_env=scrub_env)


def test_run_source_passes(tmp_path):
    res = run_source_in_sandbox(
        "def f():\n    return 1\nassert f() == 1",
        timeout=15,
        policy=_policy(str(tmp_path)),
    )
    assert res.ok, res.notes
    assert res.exception is None


def test_run_source_systemexit_zero_is_ok(tmp_path):
    # BigCodeBench-style harnesses signal pass via sys.exit(0).
    res = run_source_in_sandbox("import sys\nsys.exit(0)", timeout=15, policy=_policy(str(tmp_path)))
    assert res.ok
    assert res.exception is None


def test_run_source_systemexit_nonzero_is_not_ok(tmp_path):
    res = run_source_in_sandbox("import sys\nsys.exit(2)", timeout=15, policy=_policy(str(tmp_path)))
    assert not res.ok
    assert res.exception is None  # controlled exit, not a sandbox fault


def test_run_source_assertion_failure_is_not_ok(tmp_path):
    res = run_source_in_sandbox("assert 1 == 2", timeout=15, policy=_policy(str(tmp_path)))
    assert not res.ok
    assert isinstance(res.exception, AssertionError)


def test_run_source_env_is_scrubbed(monkeypatch, tmp_path):
    """scrub_env=True (default for run_source_in_sandbox) hides secrets."""
    monkeypatch.setenv("LITEBENCH_TEST_SECRET", "supersecret")
    res = run_source_in_sandbox(
        "import os\nv = os.environ.get('LITEBENCH_TEST_SECRET')\nassert v is None, v",
        timeout=15,
        policy=_policy(str(tmp_path), scrub_env=True),
    )
    assert res.ok, res.notes


def test_run_in_sandbox_blocks_file_escape(tmp_path, tmp_path_factory):
    outside_dir = tmp_path_factory.mktemp("outside")
    target_file = os.path.join(str(outside_dir), "pwned.txt")

    def evil():
        with open(target_file, "w") as f:
            f.write("nope")

    res = run_in_sandbox(evil, timeout=10, policy=_policy(str(tmp_path)))
    assert not res.ok
    assert isinstance(res.exception, SandboxSecurityError)


def test_run_in_sandbox_trusted_compute_succeeds(tmp_path):
    root = str(tmp_path)

    def work():
        scratch = os.path.join(root, "out.txt")
        with open(scratch, "w") as f:
            f.write(str(sum(i * i for i in range(1000))))
        with open(scratch) as f:
            return int(f.read())

    res = run_in_sandbox(work, timeout=10, policy=_policy(root))
    assert res.ok, res.notes
    assert res.value == sum(i * i for i in range(1000))


def test_create_child_job_succeeds():
    cj = create_child_job()
    assert cj.handle, f"expected a job handle, got note: {cj.note!r}"
    cj.close()


def test_self_escape_import_is_blocked(tmp_path):
    """Importing the sandbox module inside the sandbox must be vetoed - it
    would hand untrusted code our own Win32 handles."""
    from windows_sandbox import _DEFAULT_BLOCKED_MODULES

    assert "windows_sandbox" in _DEFAULT_BLOCKED_MODULES

    def evil():
        import windows_sandbox  # noqa: F401
        return windows_sandbox.kernel32  # type: ignore[attr-defined]

    res = run_in_sandbox(evil, timeout=10, policy=_policy(str(tmp_path)))
    assert not res.ok
    assert isinstance(res.exception, SandboxSecurityError)


# ---------------------------------------------------------------------------
# spawn_confined_child: OS-level confinement of sandboxed subprocesses
# ---------------------------------------------------------------------------


def _run_child_until_exit(code: str, cwd: str):
    """Spawn a confined child running ``code``; return (exit_code, stdout)."""
    child = spawn_confined_child(
        [sys.executable, "-c", code], cwd=cwd, env=_CHILD_ENV
    )
    try:
        rc = None
        deadline = time.time() + 60
        while rc is None and time.time() < deadline:
            rc = child.wait(0.2)
        out = b""
        while True:
            try:
                chunk = os.read(child.stdout_fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            out += chunk
        return rc, out
    finally:
        child.close()


def test_confinement_supported_here():
    assert confinement_support_reason() is None


@_spawn_skip
def test_spawn_confined_child_runs_and_reports_stdout(tmp_path):
    rc, out = _run_child_until_exit("print('hello-confined')", str(tmp_path))
    assert rc == 0
    assert b"hello-confined" in out


@_spawn_skip
def test_spawn_confined_child_blocks_grandchildren(tmp_path):
    """The Job Object's ActiveProcessLimit denies any CreateProcess the child
    attempts, even without any Python-level hooks (raw python -c child)."""
    rc, _ = _run_child_until_exit(
        "import subprocess, sys\n"
        "try:\n"
        "    subprocess.run(['cmd', '/c', 'echo x'])\n"
        "    sys.exit(1)\n"  # spawn "succeeded": confinement failed
        "except OSError:\n"
        "    sys.exit(0)\n",  # spawn denied by the job: expected
        str(tmp_path),
    )
    assert rc == 0


@_spawn_skip
def test_spawn_confined_child_cannot_write_outside_root(tmp_path, tmp_path_factory):
    """Low integrity + No-Write-Up: the kernel denies writes anywhere outside
    the labeled sandbox root, independent of Python-level hooks."""
    outside = tmp_path_factory.mktemp("outside")
    target = outside / "pwned.txt"

    rc, _ = _run_child_until_exit(
        "import sys\n"
        f"try:\n"
        f"    open(r'{target}', 'w').write('pwned')\n"
        f"    sys.exit(1)\n"  # write "succeeded": confinement failed
        f"except OSError:\n"
        f"    sys.exit(0)\n",  # denied by Low IL: expected
        str(tmp_path),
    )
    assert rc == 0
    assert not target.exists()


@_spawn_skip
def test_spawn_confined_child_writes_inside_root(tmp_path):
    rc, _ = _run_child_until_exit(
        "import sys\n"
        "try:\n"
        "    open('inside.txt', 'w').write('ok')\n"
        "    sys.exit(0)\n"
        "except OSError:\n"
        "    sys.exit(1)\n",
        str(tmp_path),
    )
    assert rc == 0
    assert (tmp_path / "inside.txt").exists()