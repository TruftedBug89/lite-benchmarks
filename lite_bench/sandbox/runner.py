"""High-level sandboxed execution runner and supervisor."""

from __future__ import annotations

import builtins
import ctypes
import os
import secrets
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from typing import Any

from ..logging_utils import get_logger
from .ast_scan import scan_code
from .base import SandboxPolicy, SandboxResult
from .child_shim import _build_script, _verdict_ok
from .linux_confinement import (
    spawn_confined_child_linux,
)
from .posix_fallback import (
    spawn_confined_child_posix,
)
from .windows_confinement import (
    spawn_confined_child_windows,
)
from .windows_hooks import _PathGatekeeper, _PythonHookGuard
from .windows_job import (
    _SANDBOX_LOCK,
    PROCESS_MEMORY_COUNTERS,
    _JobGuard,
    kernel32,
)
from .windows_token import _TokenGuard

log = get_logger("sandbox")

_MEMORY_LIMIT_MB = 2048
_DEFAULT_MAX_OUTPUT_BYTES = 1 << 20
_POLL_INTERVAL = 0.05

_ENV_ALLOWLIST = (
    "SystemRoot", "PATH", "PATHEXT", "COMSPEC", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER",
    "APPDATA", "LOCALAPPDATA",
    "LANG", "LC_ALL", "TZ",
)


def _sandbox_env(sandbox_dir: str) -> dict[str, str]:
    """Build a minimal, clean allow-listed environment for the child."""
    env = {k: os.environ[k] for k in _ENV_ALLOWLIST if k in os.environ}
    env["TEMP"] = sandbox_dir
    env["TMP"] = sandbox_dir
    env["TMPDIR"] = sandbox_dir
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["LITEBENCH_SANDBOX_ROOT"] = sandbox_dir
    return env


def _drain_capped(
    fd: int, cap: int, bufs: dict[str, bytes], key: str, exceeded: threading.Event
) -> None:
    """Buffer up to cap bytes from fd; flag and stop beyond it."""
    buf = bytearray()
    try:
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buf += chunk
            if len(buf) > cap:
                exceeded.set()
                break
    except OSError:
        pass
    bufs[key] = bytes(buf[:cap])


def _issues_from(rc: int | None, stderr: str) -> list[str]:
    issues: list[str] = []
    err_text = (stderr or "").strip()
    if err_text:
        lines = err_text.splitlines()
        tb_idx = next(
            (i for i, ln in enumerate(lines) if "Traceback (most recent call last):" in ln),
            None,
        )
        if tb_idx is not None:
            issues.append("\n".join(lines[tb_idx : tb_idx + 15]))
        else:
            issues.append(lines[-1][:300])
    else:
        issues.append(f"Process exited with non-zero code {rc}")
    return issues


def _supervise(
    child: Any,
    timeout: float,
    max_output_bytes: int,
    nonce: str,
    result_path: str,
) -> tuple[bool, list[str]]:
    """Supervise confined child under timeout and output bounds."""
    exceeded = threading.Event()
    bufs: dict[str, bytes] = {}
    readers = []
    if child.stdout_fd is not None:
        readers.append(
            threading.Thread(
                target=_drain_capped,
                args=(child.stdout_fd, max_output_bytes, bufs, "out", exceeded),
                daemon=True,
            )
        )
    if child.stderr_fd is not None:
        readers.append(
            threading.Thread(
                target=_drain_capped,
                args=(child.stderr_fd, max_output_bytes, bufs, "err", exceeded),
                daemon=True,
            )
        )
    for t in readers:
        t.start()

    fail_reason: str | None = None
    deadline = time.monotonic() + timeout
    rc: int | None = None
    try:
        while True:
            rc = child.wait(_POLL_INTERVAL)
            if rc is not None:
                break
            if exceeded.is_set():
                fail_reason = "output"
                child.kill()
                rc = child.wait(5)
                break
            if time.monotonic() >= deadline:
                fail_reason = "timeout"
                child.kill()
                rc = child.wait(5)
                break
    finally:
        for t in readers:
            t.join(5)

    stderr = bufs.get("err", b"").decode("utf-8", "replace")

    if fail_reason == "timeout":
        return False, ["execution timed out"]
    if fail_reason == "output":
        return False, [f"output limit exceeded ({max_output_bytes} bytes)"]

    passed = rc == 0 and _verdict_ok(result_path, nonce)
    if passed:
        return True, []
    if rc == 0:
        return False, ["sandboxed run finished without a valid harness verdict"]
    return False, _issues_from(rc, stderr)


def _run_child(
    script_path: str,
    sandbox_dir: str,
    env: dict[str, str],
    timeout: float,
    max_output_bytes: int,
    nonce: str,
    result_path: str,
) -> tuple[bool, list[str]]:
    """Dispatch child process execution to the appropriate platform confinement."""
    cmd = [sys.executable, script_path]
    child = None
    try:
        if os.name == "nt":
            child = spawn_confined_child_windows(
                cmd,
                cwd=sandbox_dir,
                env=env,
                memory_mb=_MEMORY_LIMIT_MB,
            )
        elif sys.platform.startswith("linux"):
            child = spawn_confined_child_linux(
                cmd,
                cwd=sandbox_dir,
                env=env,
                memory_mb=_MEMORY_LIMIT_MB,
            )
        else:
            child = spawn_confined_child_posix(
                cmd,
                cwd=sandbox_dir,
                env=env,
                memory_mb=_MEMORY_LIMIT_MB,
            )
        return _supervise(child, timeout, max_output_bytes, nonce, result_path)
    except OSError as e:
        log.error(f"sandbox: could not confine child process, failing closed: {e}")
        return False, [f"sandbox infrastructure error: {e}"]
    finally:
        if child is not None:
            child.close()


def execute_sandboxed(
    untrusted_code: str,
    trusted_code: str,
    timeout: float,
    *,
    allow_execution: bool = False,
    max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
) -> tuple[bool, list[str]]:
    """Run untrusted model code + trusted test harness in a sandbox."""
    if not allow_execution:
        return False, [
            "code execution is disabled (allow_unsafe_code_execution not enabled)"
        ]

    violations = scan_code(untrusted_code)
    if violations:
        log.debug(
            f"sandbox: rejected {len(violations)} violation(s): "
            f"{'; '.join(violations[:5])}"
        )
        return False, violations

    if not trusted_code.strip():
        return False, ["no trusted test harness provided"]

    sandbox_dir = tempfile.mkdtemp(prefix="litebench_sbx_")
    nonce = secrets.token_hex(32)
    result_path = os.path.join(sandbox_dir, ".litebench_result")
    env = _sandbox_env(sandbox_dir)
    env["LITEBENCH_NONCE"] = nonce
    env["LITEBENCH_RESULT"] = result_path
    script = _build_script(untrusted_code, trusted_code)
    started = time.perf_counter()
    try:
        script_path = os.path.join(sandbox_dir, "run.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script)
        passed, issues = _run_child(
            script_path,
            sandbox_dir,
            env,
            timeout,
            max_output_bytes,
            nonce,
            result_path,
        )
        log.debug(
            f"sandbox: verdict={'PASS' if passed else 'FAIL'} "
            f"in {(time.perf_counter() - started) * 1000:.0f}ms "
            f"code_chars={len(untrusted_code)} "
            f"issues={'; '.join(issues[:5]) if issues else 'none'}"
        )
        return passed, issues
    except Exception as e:
        log.debug(f"sandbox: error {type(e).__name__}: {e}")
        return False, [f"sandbox error: {e}"]
    finally:
        for attempt in range(5):
            try:
                shutil.rmtree(sandbox_dir)
                break
            except Exception:
                if attempt == 4:
                    log.warning(
                        f"sandbox: could not remove sandbox dir {sandbox_dir!r} "
                        "(files held by a lingering process?)"
                    )
                else:
                    time.sleep(0.1)


def _peak_working_set() -> int:
    if not kernel32:
        return 0
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    try:
        if kernel32.K32GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        ):
            return int(counters.PeakWorkingSetSize)
    except Exception:
        pass
    return 0


def run_in_sandbox(
    func_to_test: Callable,
    *args: Any,
    timeout: float | None = None,
    policy: Any = None,
    **kwargs: Any,
) -> SandboxResult:
    """Run func_to_test(*args, **kwargs) under all in-process Windows sandbox layers."""
    if policy is None:
        policy = SandboxPolicy(
            sandbox_root=os.path.join(os.getcwd(), "sandbox_workspace")
        )
    if not _SANDBOX_LOCK.acquire(blocking=False):
        raise RuntimeError(
            "run_in_sandbox is not re-entrant / thread-safe; "
            "run one sandbox at a time per process"
        )

    result = SandboxResult()
    job = None
    hooks = None
    worker_box: dict[str, Any] = {}

    def _worker() -> None:
        token = _TokenGuard(getattr(policy, "low_integrity", False)) if getattr(policy, "use_token", True) else None
        token_ok = False
        if token is not None:
            try:
                token.engage()
                token_ok = True
            except OSError as e:
                result.notes.append(f"token layer unavailable: {e}")
        result.layers["token"] = token_ok
        t0 = time.thread_time()
        try:
            worker_box["value"] = func_to_test(*args, **kwargs)
        except BaseException as e:
            worker_box["exception"] = e
        finally:
            worker_box["thread_time"] = time.thread_time() - t0
            if token is not None:
                token.revert()

    thread = threading.Thread(target=_worker, name="sandbox-worker", daemon=True)
    try:
        gate = _PathGatekeeper(policy)
        job = _JobGuard(policy) if getattr(policy, "use_job", True) else None
        hooks = _PythonHookGuard(policy, gate) if getattr(policy, "use_python_hooks", True) else None
        if job is not None:
            job.engage()
            result.layers["job"] = job.engaged
            if job.note:
                result.notes.append(job.note)
        if hooks is not None:
            hooks.install()
            result.layers["python_hooks"] = not hooks.failed_hooks
            for msg in hooks.failed_hooks:
                result.notes.append(f"python hooks FAILED: {msg}")
            for msg in hooks.degraded:
                result.notes.append(f"python hooks degraded: {msg}")

        wall0 = time.perf_counter()
        cpu0 = time.process_time()
        thread.start()
        thread.join(timeout)
        result.wall_clock_s = time.perf_counter() - wall0
        result.wall_time = result.wall_clock_s
        result.cpu_time = time.process_time() - cpu0

        if thread.is_alive():
            result.timed_out = True
            result.timeout_error = TimeoutError(
                f"sandboxed call exceeded timeout={timeout}"
            )
            tid = thread.ident
            if tid is not None:
                n = ctypes.pythonapi.PyThreadState_SetAsyncExc(
                    ctypes.c_ulong(tid), ctypes.py_object(SystemExit)
                )
                if n > 1:
                    ctypes.pythonapi.PyThreadState_SetAsyncExc(
                        ctypes.c_ulong(tid), None
                    )
                    result.notes.append("async exception injection aborted")
            thread.join(3.0)
            if thread.is_alive():
                result.thread_hung = True
                result.notes.append(
                    "worker thread unkillable (native call?); sandbox left "
                    "ENGAGED - terminate this process before reusing it"
                )
                result.timeout_error = TimeoutError(
                    f"sandboxed call hung beyond timeout={timeout}"
                )
                result.exception = result.timeout_error
                return result
            result.notes.append("worker terminated by async SystemExit")

        result.thread_time = worker_box.get("thread_time", 0.0)
        result.value = worker_box.get("value")
        result.return_value = worker_box.get("value")
        result.exception = worker_box.get("exception")
        if result.timed_out:
            exc = result.exception
            if exc is None or isinstance(exc, SystemExit):
                result.exception = result.timeout_error
        result.ok = not result.timed_out and result.exception is None
        return result
    finally:
        result.peak_working_set_bytes = _peak_working_set()
        if not getattr(result, "thread_hung", False):
            if hooks is not None:
                hooks.remove()
            if job is not None:
                job.relax()
            _SANDBOX_LOCK.release()


def run_source_in_sandbox(
    source: str,
    timeout: float | None = None,
    policy: Any = None,
) -> SandboxResult:
    """Exec a source string under in-process Windows sandbox."""
    if policy is None:
        policy = SandboxPolicy(
            sandbox_root=os.path.join(os.getcwd(), "sandbox_workspace")
        )
        policy.scrub_env = True

    def _exec_source() -> None:
        glo = {"__name__": "__main__", "__builtins__": builtins}
        exec(compile(source, "<sandbox>", "exec"), glo)

    res = run_in_sandbox(_exec_source, timeout=timeout, policy=policy)
    if res.timed_out:
        return res
    exc = res.exception
    if isinstance(exc, SystemExit):
        res.exception = None
        code = exc.code
        res.ok = code in (0, None)
    return res
