"""Tests for the Windows in-process sandbox (windows_sandbox.py).

Skipped on non-Windows (the module raises RuntimeError at import on other
platforms). Kept offline and fast: no real network, no long sleeps.
"""

from __future__ import annotations

import ctypes
import gc
import os
import socket
import ssl
import sys
import time
from ctypes import wintypes
from pathlib import Path

import pytest

if os.name != "nt":
    pytest.skip("windows_sandbox requires a Windows host", allow_module_level=True)

# windows_sandbox.py lives at the repo root (not inside the lite_bench
# package), and plain `pytest` (unlike `python -m pytest`) does not put the
# rootdir on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import windows_sandbox as ws  # noqa: E402 (after the allow_module_level skip)
from windows_sandbox import (  # noqa: E402 (import after the allow_module_level skip)
    SandboxPolicy,
    SandboxSecurityError,
    confinement_support_reason,
    create_child_job,
    run_in_sandbox,
    run_source_in_sandbox,
    spawn_confined_child,
)

# Captured at import time, before the _hermetic_home fixture below redirects
# HOME/USERPROFILE: the real user profile, which no test here may write to.
_REAL_HOME = os.path.realpath(os.path.expanduser("~"))

_CHILD_ENV = {
    "SystemRoot": os.environ.get("SystemRoot", ""),
    "PYTHONIOENCODING": "utf-8",
}

_spawn_skip = pytest.mark.skipif(
    confinement_support_reason() is not None,
    reason="OS-level child confinement unavailable in this environment",
)


@pytest.fixture(autouse=True)
def _hermetic_home(tmp_path_factory, monkeypatch):
    """7.3: no test in this module may reach the real user profile.

    Several tests deliberately ATTEMPT a write outside the sandbox to prove
    containment works. When that attempt targeted the real ``~``, a
    containment regression would create (or overwrite) a file in the host
    home directory instead of failing cleanly. HOME/USERPROFILE are
    redirected into a throwaway tree for every test here, so the worst case
    is a stray file inside pytest's temp dir.
    """
    fake_home = tmp_path_factory.mktemp("fakehome")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    return fake_home


def _policy(root: str, scrub_env: bool = False) -> SandboxPolicy:
    os.makedirs(root, exist_ok=True)
    return SandboxPolicy(root_dir=root, scrub_env=scrub_env)


def _handle_count() -> int:
    """Open kernel handles in this process (Win32), for leak regression."""
    kernel32 = ws.kernel32
    kernel32.GetProcessHandleCount.restype = wintypes.BOOL
    kernel32.GetProcessHandleCount.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    count = wintypes.DWORD()
    if not kernel32.GetProcessHandleCount(
            kernel32.GetCurrentProcess(), ctypes.byref(count)):
        pytest.skip("GetProcessHandleCount unavailable")
    return int(count.value)


class _FrozenModule:
    """Stand-in for a module that refuses attribute writes.

    Models the "hook cannot be installed" case (C-extension types, frozen
    module dictionaries) without depending on a particular CPython build.
    """

    def __init__(self, wrapped):
        object.__setattr__(self, "_wrapped", wrapped)

    def __getattr__(self, item):
        return getattr(object.__getattribute__(self, "_wrapped"), item)

    def __setattr__(self, key, value):
        raise TypeError(f"cannot set attributes of {key!r}")


def _hook_guard(tmp_path) -> ws._PythonHookGuard:
    policy = _policy(str(tmp_path))
    return ws._PythonHookGuard(policy, ws._PathGatekeeper(policy))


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
    # Context manager: the kernel handle is released on every exit path.
    with create_child_job() as cj:
        assert cj.handle, f"expected a job handle, got note: {cj.note!r}"
    assert cj.handle is None


def test_create_child_job_context_manager_closes_on_exception():
    """1.3: a raising body must still release the Job Object handle."""
    try:
        with create_child_job() as cj:
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert cj.handle is None


def test_child_job_finalizer_closes_a_forgotten_handle(monkeypatch):
    """1.3: a ChildJob the caller never closes must not leak its handle."""
    closed: list = []
    real_close = ws.kernel32.CloseHandle

    def counting_close(h):
        closed.append(h)
        return real_close(h)

    monkeypatch.setattr(ws.kernel32, "CloseHandle", counting_close)
    job = create_child_job()
    handle = job.handle
    assert handle
    del job
    gc.collect()
    assert handle in closed


def test_sandbox_lock_is_released_when_the_policy_cannot_be_applied(tmp_path):
    """1.3: a failing policy setup must not wedge every later sandbox run.

    _SANDBOX_LOCK is held for the whole run and released only in the
    runner's finally. Anything that can raise BEFORE that try (an
    unresolvable root_dir, for instance) used to leave the lock held for the
    lifetime of the process, after which every run failed with a misleading
    'run_in_sandbox is not re-entrant' RuntimeError.
    """
    bad = SandboxPolicy(root_dir="//?/C:/no-such-sandbox-root")
    with pytest.raises(SandboxSecurityError):
        run_in_sandbox(lambda: 1, timeout=10, policy=bad)
    assert not ws._SANDBOX_LOCK.locked(), "sandbox lock leaked on a failed setup"
    # The real proof: a subsequent, perfectly valid run is not wedged.
    res = run_in_sandbox(lambda: 7, timeout=15,
                         policy=_policy(str(tmp_path / "root")))
    assert res.ok, res.notes
    assert res.value == 7


def test_token_guard_context_manager_releases_handles():
    """1.3: `with _TokenGuard()` detaches the token and frees its handles."""
    guard = ws._TokenGuard(low_integrity=False)
    with guard as engaged:
        assert engaged is guard
        assert len(guard._handles) >= 3  # h_tok, h_imp, h_res
    assert guard._handles == []


def test_token_guard_releases_handles_on_non_oserror_failure(monkeypatch):
    """1.3: engage() must release handles on ANY failure, not just OSError.

    Only OSError was handled before, so a ctypes.ArgumentError (or anything
    else) raised between OpenProcessToken and SetThreadToken leaked three
    kernel handles per attempt.
    """
    opened: list = []
    closed: list = []
    real_close = ws.kernel32.CloseHandle

    def counting_close(h):
        closed.append(h)
        return real_close(h)

    def labelling_fails(h_tok):
        opened.extend(guard._handles)
        raise RuntimeError("low-integrity labelling failed")

    monkeypatch.setattr(ws.kernel32, "CloseHandle", counting_close)
    monkeypatch.setattr(ws._TokenGuard, "_set_low_integrity",
                        staticmethod(labelling_fails))

    guard = ws._TokenGuard(low_integrity=True)
    with pytest.raises(RuntimeError):
        guard.engage()
    assert len(opened) >= 3, "expected three token handles to have been opened"
    assert len(closed) >= len(opened), "token handles leaked on a failed engage()"


def test_repeated_sandbox_runs_do_not_leak_handles(tmp_path):
    """1.3 end-to-end: Job Object / token handles must not accumulate."""
    policy = _policy(str(tmp_path / "root"))
    run_in_sandbox(lambda: None, timeout=15, policy=policy)  # warm-up
    gc.collect()
    before = _handle_count()
    for _ in range(6):
        res = run_in_sandbox(lambda: None, timeout=15, policy=policy)
        assert res.ok, res.notes
    gc.collect()
    assert _handle_count() - before <= 10, "kernel handles leaked across runs"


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
# 1.2 - hook installation must be observable, never silently skipped
# ---------------------------------------------------------------------------


def test_swap_records_a_miss_instead_of_swallowing_it(tmp_path):
    """1.2: an uninstallable hook is recorded, not silently dropped.

    The old _swap() caught TypeError/AttributeError and returned as if the
    hook were installed, so a missing security control looked identical to a
    working one.
    """
    hooks = _hook_guard(tmp_path)
    assert hooks._swap(_FrozenModule(ssl), "SSLContext", object()) is False
    assert any("SSLContext" in m for m in hooks.failed_hooks)
    assert not hooks._originals  # a failed swap must not be queued for restore


def test_swap_on_a_c_extension_type_reports_the_truth(tmp_path):
    """1.2: ssl.SSLContext is a C extension type - whether or not this build
    allows patching it, the outcome must be reported truthfully."""
    hooks = _hook_guard(tmp_path)
    installed = hooks._swap(ssl.SSLContext, "wrap_socket", object())
    if installed:
        assert hooks.failed_hooks == []
        assert any(name == "wrap_socket" for _o, name, _x, _y, _z
                   in hooks._originals)
    else:
        assert any("SSLContext.wrap_socket" in m for m in hooks.failed_hooks)
    hooks._restore_all()


def test_swap_critical_fails_closed(tmp_path):
    """1.2: a critical hook that cannot be installed aborts the run."""
    hooks = _hook_guard(tmp_path)
    before = len(hooks.failed_hooks)
    with pytest.raises(SandboxSecurityError):
        hooks._swap(_FrozenModule(ssl), "SSLContext", object(), critical=True)
    assert len(hooks.failed_hooks) == before + 1


def test_swap_detects_a_silently_rejected_write(tmp_path):
    """1.2: an owner that accepts but discards the write counts as a miss."""

    class Discarding:
        real = "original"

        def __setattr__(self, key, value):
            pass  # swallows the write; getattr() still returns the original

    owner = Discarding()
    hooks = _hook_guard(tmp_path)
    assert hooks._swap(owner, "real", "guarded") is False
    assert hooks.failed_hooks
    assert "silently rejected" in hooks.failed_hooks[-1]


def test_install_fails_closed_when_socket_hooks_cannot_be_installed(
        tmp_path, monkeypatch):
    """1.2: no socket guard => network isolation does not exist => abort."""
    monkeypatch.setitem(sys.modules, "socket", _FrozenModule(socket))
    hooks = _hook_guard(tmp_path)
    try:
        with pytest.raises(SandboxSecurityError):
            hooks.install()
        assert hooks.failed_hooks
    finally:
        hooks.remove()  # never leave a half-installed guard behind


def test_ssl_hook_misses_are_degraded_and_compensated(tmp_path, monkeypatch):
    """1.2: an uninstallable TLS hook is reported AND covered, not ignored."""
    monkeypatch.setitem(sys.modules, "ssl", _FrozenModule(ssl))
    hooks = _hook_guard(tmp_path)
    try:
        hooks.install()
        assert hooks.failed_hooks, "the ssl miss must be recorded"
        assert any("ssl." in m for m in hooks.failed_hooks)
        # The socket guard is the compensating control and must be verified.
        assert hooks._socket_guard_ok
        assert hooks.degraded, "the compensating control must be acknowledged"
    finally:
        hooks.remove()


def test_sandbox_run_reports_a_clean_hook_layer(tmp_path):
    res = run_in_sandbox(lambda: 1, timeout=15, policy=_policy(str(tmp_path)))
    assert res.ok, res.notes
    assert res.layers["python_hooks"] is True
    assert not any("hooks FAILED" in n for n in res.notes)


def test_precaptured_sslcontext_cannot_wrap_a_socket(tmp_path):
    """1.2 end-to-end: a real SSLContext captured before the sandbox engaged
    must not become a TLS escape hatch through wrap_socket()."""
    real_context_cls = ssl.SSLContext
    real_protocol = ssl.PROTOCOL_TLS_CLIENT

    def evil():
        ctx = real_context_cls(real_protocol)
        ctx.wrap_socket(None)

    res = run_in_sandbox(evil, timeout=15, policy=_policy(str(tmp_path)))
    assert not res.ok
    assert isinstance(res.exception, SandboxSecurityError), res.exception
    assert "wrap_socket" in str(res.exception)


# ---------------------------------------------------------------------------
# 1.4 - UNC / device prefixes must be caught through forward slashes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "//?/C:/Windows",
        "//?/C:/Windows/System32/drivers/etc/hosts",
        "//./PhysicalDrive0",
        "//./pipe/whatever",
        "//127.0.0.1/share/file.txt",
        "//localhost/C$/file.txt",
        "/\\?\\C:\\Windows",  # mixed separators
        "\\\\?\\C:\\Windows",  # already canonical
    ],
)
def test_unc_and_device_prefixes_are_rejected_before_canonicalization(path):
    """1.4: Windows folds '/' into '\\', so the gate must normalize first."""
    with pytest.raises(SandboxSecurityError):
        ws._PathGatekeeper._normalize(path)


def test_forward_slash_unc_write_is_blocked_end_to_end(tmp_path, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")

    def evil():
        with open("//?/" + str(outside).replace("\\", "/") + "/pwned.txt", "w") as f:
            f.write("nope")

    res = run_in_sandbox(evil, timeout=10, policy=_policy(str(tmp_path)))
    assert not res.ok
    assert isinstance(res.exception, SandboxSecurityError)
    assert not (outside / "pwned.txt").exists()


# ---------------------------------------------------------------------------
# 1.5 - timeouts must be reported distinctly, without corrupting the real error
# ---------------------------------------------------------------------------


def test_timeout_without_a_real_exception_reports_timeouterror(tmp_path):
    def work():
        while True:
            time.sleep(0.01)

    res = run_in_sandbox(work, timeout=0.5, policy=_policy(str(tmp_path)))
    assert res.timed_out
    assert not res.ok
    assert isinstance(res.exception, TimeoutError)
    assert res.timeout_error is res.exception


def test_timeout_preserves_the_workers_real_exception(tmp_path):
    """1.5: a timeout must not overwrite the error the worker actually raised."""

    def work():
        try:
            while True:
                time.sleep(0.01)
        except BaseException:
            # Swallow the SystemExit the sandbox injects to stop us and
            # raise a real error: the sandbox must report BOTH.
            raise RuntimeError("swallowed the async SystemExit") from None

    res = run_in_sandbox(work, timeout=0.5, policy=_policy(str(tmp_path)))
    assert res.timed_out
    assert isinstance(res.exception, RuntimeError), res.exception
    assert isinstance(res.timeout_error, TimeoutError)


def test_successful_run_has_no_timeout_error(tmp_path):
    res = run_in_sandbox(lambda: 42, timeout=15, policy=_policy(str(tmp_path)))
    assert res.ok
    assert res.timeout_error is None
    assert res.value == 42


def test_run_source_keeps_the_real_error_behind_a_timeout(tmp_path):
    """1.5: run_source_in_sandbox must not mask a timeout as a clean exit."""
    res = run_source_in_sandbox(
        "import time\n"
        "try:\n"
        "    while True:\n"
        "        time.sleep(0.01)\n"
        "except BaseException:\n"
        "    raise RuntimeError('real error behind the timeout')\n",
        timeout=0.6,
        policy=_policy(str(tmp_path)),
    )
    assert res.timed_out
    assert not res.ok
    assert isinstance(res.timeout_error, TimeoutError)
    assert isinstance(res.exception, RuntimeError)


def test_run_source_timeout_is_not_graded_as_a_controlled_exit(tmp_path):
    """1.5: sys.exit(0) triggered by the timeout kill must not mean 'pass'."""
    res = run_source_in_sandbox(
        "import sys\n"
        "try:\n"
        "    while True:\n"
        "        pass\n"
        "except BaseException:\n"
        "    sys.exit(0)\n",
        timeout=1.0,
        policy=_policy(str(tmp_path)),
    )
    assert res.timed_out
    assert not res.ok
    assert isinstance(res.timeout_error, TimeoutError)


# ---------------------------------------------------------------------------
# 7.3 - the containment tests must never target the real user profile
# ---------------------------------------------------------------------------


def test_home_escape_attempt_targets_a_temp_dir_not_the_real_home(tmp_path):
    """The '~' targeted by a containment test must be a throwaway directory."""
    fake_home = Path(os.path.realpath(os.path.expanduser("~")))
    assert fake_home != Path(_REAL_HOME), "HOME/USERPROFILE redirect failed"
    assert fake_home.name.startswith("fakehome")
    target = fake_home / "pwned.txt"

    def evil():
        with open(str(target), "w") as f:
            f.write("nope")

    res = run_in_sandbox(evil, timeout=10, policy=_policy(str(tmp_path / "root")))
    assert not res.ok
    assert isinstance(res.exception, SandboxSecurityError)
    assert not target.exists()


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


def _get_path_integrity_sid(path: str) -> str | None:
    """Return the mandatory integrity SID string (e.g. 'S-1-16-4096') on path, if any."""

    class _ACL_SIZE_INFO(ctypes.Structure):
        _fields_ = [
            ("AceCount", wintypes.DWORD),
            ("AclBytesInUse", wintypes.DWORD),
            ("AclBytesFree", wintypes.DWORD),
        ]

    class _ACE_HEADER(ctypes.Structure):
        _fields_ = [
            ("AceType", ctypes.c_ubyte),
            ("AceFlags", ctypes.c_ubyte),
            ("AceSize", wintypes.WORD),
        ]

    class _MANDATORY_LABEL_ACE(ctypes.Structure):
        _fields_ = [
            ("Header", _ACE_HEADER),
            ("Mask", wintypes.DWORD),
            ("SidStart", wintypes.DWORD),
        ]

    advapi32 = ctypes.windll.advapi32
    kernel32 = ctypes.windll.kernel32
    advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.GetAclInformation.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.c_int,
    ]
    advapi32.GetAclInformation.restype = wintypes.BOOL
    advapi32.GetAce.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.GetAce.restype = wintypes.BOOL
    advapi32.ConvertSidToStringSidW.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR),
    ]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    sacl = ctypes.c_void_p()
    sd = ctypes.c_void_p()
    rc = advapi32.GetNamedSecurityInfoW(
        path, 1, ws.LABEL_SECURITY_INFORMATION,
        None, None, None, ctypes.byref(sacl), ctypes.byref(sd),
    )
    if rc != 0:
        return None
    try:
        if not sacl.value:
            return None
        info = _ACL_SIZE_INFO()
        if not advapi32.GetAclInformation(sacl, ctypes.byref(info), ctypes.sizeof(info), 2):
            return None
        for i in range(info.AceCount):
            p_ace = ctypes.c_void_p()
            if advapi32.GetAce(sacl, i, ctypes.byref(p_ace)):
                ace = ctypes.cast(p_ace, ctypes.POINTER(_MANDATORY_LABEL_ACE)).contents
                if ace.Header.AceType == 0x11:  # SYSTEM_MANDATORY_LABEL_ACE_TYPE
                    sid_ptr = ctypes.c_void_p(
                        p_ace.value + _MANDATORY_LABEL_ACE.SidStart.offset
                    )
                    str_sid = wintypes.LPWSTR()
                    if advapi32.ConvertSidToStringSidW(sid_ptr, ctypes.byref(str_sid)):
                        try:
                            return str_sid.value
                        finally:
                            kernel32.LocalFree(str_sid)
        return None
    finally:
        if sd.value:
            kernel32.LocalFree(sd)


@_spawn_skip
def test_spawn_confined_child_cannot_write_outside_root(tmp_path, tmp_path_factory):
    """Low integrity + No-Write-Up: the kernel denies writes anywhere outside
    the labeled sandbox root, independent of Python-level hooks."""
    outside = tmp_path_factory.mktemp("outside")
    if _get_path_integrity_sid(str(outside)) == ws.LOW_INTEGRITY_SID:
        pytest.skip(
            "Host temp directory already inherits Low-IL (S-1-16-4096) from parent; "
            "No-Write-Up cannot distinguish it from the Low-IL sandbox root."
        )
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
def test_spawn_confined_child_runs_at_low_integrity(tmp_path):
    """Spawned child's primary token must carry the Low-IL SID (S-1-16-4096)."""
    rc, out = _run_child_until_exit(
        "import ctypes\n"
        "from ctypes import wintypes\n"
        "advapi32 = ctypes.windll.advapi32\n"
        "kernel32 = ctypes.windll.kernel32\n"
        "kernel32.GetCurrentProcess.restype = wintypes.HANDLE\n"
        "advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]\n"
        "advapi32.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]\n"
        "advapi32.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]\n"
        "h_tok = wintypes.HANDLE()\n"
        "advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), 8, ctypes.byref(h_tok))\n"
        "needed = wintypes.DWORD()\n"
        "advapi32.GetTokenInformation(h_tok, 25, None, 0, ctypes.byref(needed))\n"
        "buf = ctypes.create_string_buffer(needed.value)\n"
        "advapi32.GetTokenInformation(h_tok, 25, buf, needed.value, ctypes.byref(needed))\n"
        "sid_ptr = ctypes.c_void_p.from_buffer(buf).value\n"
        "s = wintypes.LPWSTR()\n"
        "advapi32.ConvertSidToStringSidW(sid_ptr, ctypes.byref(s))\n"
        "print(s.value)\n",
        str(tmp_path),
    )
    assert rc == 0
    assert ws.LOW_INTEGRITY_SID.encode() in out


def test_resolve_venv_launcher_handles_list_str_and_pyvenv_cfg(tmp_path):
    """_resolve_venv_launcher resolves venv stubs without mutating caller env."""
    from lite_bench.sandbox.windows_confinement import _resolve_venv_launcher

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    base_py = base_dir / "python.exe"
    base_py.write_bytes(b"")

    venv_dir = tmp_path / "venv"
    scripts_dir = venv_dir / "Scripts"
    scripts_dir.mkdir(parents=True)
    venv_py = scripts_dir / "python.exe"
    venv_py.write_bytes(b"")
    (venv_dir / "pyvenv.cfg").write_text(f"home = {base_dir}\n", encoding="utf-8")

    orig_env = {"SystemRoot": r"C:\Windows"}
    cmd, env = _resolve_venv_launcher([str(venv_py), "-c", "print(1)"], orig_env)
    assert cmd == [str(base_py), "-c", "print(1)"]
    assert env["__PYVENV_LAUNCHER__"] == str(venv_py)
    assert "__PYVENV_LAUNCHER__" not in orig_env

    str_cmd, str_env = _resolve_venv_launcher(f'"{venv_py}" run.py', orig_env)
    assert str_cmd == f'"{base_py}" run.py' or str_cmd == f"{base_py} run.py"
    assert str_env["__PYVENV_LAUNCHER__"] == str(venv_py)

    # Non-venv executable passes through unchanged
    plain_cmd, plain_env = _resolve_venv_launcher(["cmd.exe", "/c", "echo"], orig_env)
    assert plain_cmd == ["cmd.exe", "/c", "echo"]
    assert plain_env is orig_env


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