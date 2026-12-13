"""Windows OS-level process confinement using Low-IL tokens and Job Objects."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
from ctypes import wintypes
from typing import Any

from .base import IConfinedChild
from .windows_hooks import set_path_low_integrity
from .windows_job import (
    _JOB_OBJECT_UILIMIT_ALL,
    JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
    JOB_OBJECT_LIMIT_JOB_MEMORY,
    JOBOBJECT_BASIC_UI_RESTRICTIONS,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JobObjectBasicUIRestrictions,
    JobObjectExtendedLimitInformation,
    _winerr,
)
from .windows_token import (
    SECURITY_ATTRIBUTES,
    _create_primary_restricted_token,
)

if sys.platform == "win32":
    kernel32 = ctypes.windll.kernel32
    advapi32 = ctypes.windll.advapi32
    import msvcrt
else:
    kernel32 = None  # type: ignore[assignment]
    advapi32 = None  # type: ignore[assignment]
    msvcrt = None  # type: ignore[assignment]

HANDLE = wintypes.HANDLE
DWORD = wintypes.DWORD
BOOL = wintypes.BOOL
SIZE_T = ctypes.c_size_t

CREATE_SUSPENDED = 0x00000004
CREATE_UNICODE_ENVIRONMENT = 0x00000400
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
STARTF_USESTDHANDLES = 0x00000100
PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
CREATE_BREAKAWAY = 0x01000000
ERROR_NO_BREAKAWAY = 464
INFINITE_WAIT = 0xFFFFFFFF
WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT_ = 0x00000102
STILL_ACTIVE = 259
GENERIC_READ = 0x80000000
FILE_SHARE_ALL = 0x00000007
OPEN_EXISTING = 3
FILE_ATTRIBUTE_NORMAL = 0x00000080
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value or 0xFFFFFFFFFFFFFFFF


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        ("dwX", DWORD),
        ("dwY", DWORD),
        ("dwXSize", DWORD),
        ("dwYSize", DWORD),
        ("dwXCountChars", DWORD),
        ("dwYCountChars", DWORD),
        ("dwFillAttribute", DWORD),
        ("dwFlags", DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.c_char_p),
        ("hStdInput", HANDLE),
        ("hStdOutput", HANDLE),
        ("hStdError", HANDLE),
    ]


class STARTUPINFOEXW(ctypes.Structure):
    _fields_ = [
        ("StartupInfo", STARTUPINFOW),
        ("lpAttributeList", ctypes.c_void_p),
    ]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", HANDLE),
        ("hThread", HANDLE),
        ("dwProcessId", DWORD),
        ("dwThreadId", DWORD),
    ]


if kernel32 and advapi32:
    kernel32.CreatePipe.restype = BOOL
    kernel32.CreatePipe.argtypes = [
        ctypes.POINTER(HANDLE), ctypes.POINTER(HANDLE), ctypes.c_void_p, DWORD
    ]
    kernel32.CreateFileW.restype = HANDLE
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, DWORD, DWORD, ctypes.c_void_p, DWORD, DWORD, HANDLE
    ]
    kernel32.ResumeThread.restype = DWORD
    kernel32.ResumeThread.argtypes = [HANDLE]
    kernel32.WaitForSingleObject.restype = DWORD
    kernel32.WaitForSingleObject.argtypes = [HANDLE, DWORD]
    kernel32.GetExitCodeProcess.restype = BOOL
    kernel32.GetExitCodeProcess.argtypes = [HANDLE, ctypes.POINTER(DWORD)]
    kernel32.TerminateProcess.restype = BOOL
    kernel32.TerminateProcess.argtypes = [HANDLE, wintypes.UINT]
    kernel32.InitializeProcThreadAttributeList.restype = BOOL
    kernel32.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p, DWORD, DWORD, ctypes.POINTER(SIZE_T)
    ]
    kernel32.UpdateProcThreadAttribute.restype = BOOL
    kernel32.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p, DWORD, ctypes.c_void_p, ctypes.c_void_p, SIZE_T,
        ctypes.c_void_p, ctypes.c_void_p
    ]
    kernel32.DeleteProcThreadAttributeList.restype = BOOL
    kernel32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    advapi32.CreateProcessAsUserW.restype = BOOL
    advapi32.CreateProcessAsUserW.argtypes = [
        HANDLE, wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p,
        ctypes.c_void_p, BOOL, DWORD, ctypes.c_void_p, wintypes.LPCWSTR,
        ctypes.c_void_p, ctypes.c_void_p
    ]


class ConfinedChild(IConfinedChild):
    """A spawned child under restricted token + Low IL + Job Object."""

    def __init__(
        self,
        pid: int,
        h_process: HANDLE | int | None,
        h_job: HANDLE | int | None,
        stdout_fd: int | None,
        stderr_fd: int | None,
    ):
        self.pid = pid
        self._h_process = h_process
        self._h_job = h_job
        self.stdout_fd = stdout_fd
        self.stderr_fd = stderr_fd
        self._closed = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> ConfinedChild:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def wait(self, timeout: float | None = None) -> int | None:
        """Block up to timeout seconds; return exit code or None if running."""
        if not self._h_process or not kernel32:
            return None
        ms = INFINITE_WAIT if timeout is None else max(0, int(timeout * 1000))
        if kernel32.WaitForSingleObject(self._h_process, ms) != WAIT_OBJECT_0:
            return None
        code = DWORD()
        if not kernel32.GetExitCodeProcess(self._h_process, ctypes.byref(code)):
            raise _winerr("GetExitCodeProcess")
        return int(code.value)

    def kill(self) -> None:
        if not kernel32:
            return
        if self._h_job:
            kernel32.TerminateJobObject(self._h_job, 1)
        if self._h_process:
            kernel32.TerminateProcess(self._h_process, 1)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._h_process and self.wait(0) is None:
                self.kill()
                self.wait(2)
        except OSError:
            pass

        for fd in (self.stdout_fd, self.stderr_fd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.stdout_fd = self.stderr_fd = None

        if kernel32:
            for h in (self._h_process, self._h_job):
                if h:
                    kernel32.CloseHandle(h)
        self._h_process = self._h_job = None


def _resolve_venv_launcher(
    command_line: list[str] | str,
    env: dict[str, str],
) -> tuple[list[str] | str, dict[str, str]]:
    """Bypass Windows venvlauncher.exe stubs so Job ActiveProcessLimit=1 works.

    On Windows, a venv's ``Scripts/python.exe`` is a thin launcher stub that
    spawns the base ``python.exe`` as a child process. Inside a Job Object with
    ``ActiveProcessLimit = 1``, that second process is denied (exit code 101).
    Launching the base interpreter directly with ``__PYVENV_LAUNCHER__`` set
    to the venv executable preserves ``sys.prefix`` / ``sys.executable`` and
    site-packages in a single process without relaxing any Job or Low-IL limit.
    """
    if isinstance(command_line, str):
        stripped = command_line.lstrip()
        if not stripped:
            return command_line, env
        if stripped.startswith('"'):
            end_q = stripped.find('"', 1)
            if end_q == -1:
                return command_line, env
            exe = stripped[1:end_q]
            rest_str = stripped[end_q + 1 :]
        else:
            parts = stripped.split(None, 1)
            exe = parts[0]
            rest_str = f" {parts[1]}" if len(parts) > 1 else ""
        rest_list: list[str] | None = None
    elif isinstance(command_line, (list, tuple)) and command_line:
        exe = command_line[0]
        rest_list = list(command_line[1:])
        rest_str = ""
    else:
        return command_line, env

    if not exe:
        return command_line, env

    norm_exe = os.path.normcase(os.path.abspath(exe))
    base_exe: str | None = None

    cur_base = getattr(sys, "_base_executable", None)
    if (
        cur_base
        and norm_exe == os.path.normcase(os.path.abspath(sys.executable))
        and os.path.normcase(os.path.abspath(cur_base)) != norm_exe
        and os.path.isfile(cur_base)
    ):
        base_exe = cur_base
    else:
        venv_root = os.path.dirname(os.path.dirname(os.path.abspath(exe)))
        cfg_path = os.path.join(venv_root, "pyvenv.cfg")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, encoding="utf-8") as fh:
                    for line in fh:
                        key, sep, val = line.partition("=")
                        if sep and key.strip().lower() == "home":
                            candidate = os.path.join(val.strip(), os.path.basename(exe))
                            if (
                                os.path.isfile(candidate)
                                and os.path.normcase(os.path.abspath(candidate)) != norm_exe
                            ):
                                base_exe = candidate
                            break
            except OSError:
                pass

    if not base_exe:
        return command_line, env

    new_env = dict(env)
    new_env.setdefault("__PYVENV_LAUNCHER__", exe)
    if rest_list is not None:
        return [base_exe, *rest_list], new_env
    return f"{subprocess.list2cmdline([base_exe])}{rest_str}", new_env


def spawn_confined_child_windows(
    command_line: list[str] | str,
    *,
    cwd: str,
    env: dict[str, str],
    memory_mb: int = 2048,
    low_integrity: bool = True,
) -> ConfinedChild:
    """Spawn a child process under Windows OS-level confinement (fail closed)."""
    if not kernel32 or not advapi32 or not msvcrt:
        raise OSError("Windows confinement requires Win32 APIs (kernel32/advapi32/msvcrt)")

    command_line, env = _resolve_venv_launcher(command_line, env)
    set_path_low_integrity(cwd)
    h_token = _create_primary_restricted_token(low_integrity)

    sa = SECURITY_ATTRIBUTES(ctypes.sizeof(SECURITY_ATTRIBUTES), None, True)
    to_close: list[Any] = [h_token]
    opened_fds: list[int] = []
    h_proc_to_clean: HANDLE | None = None
    h_thread_to_clean: HANDLE | None = None

    try:
        out_r, out_w = HANDLE(), HANDLE()
        if not kernel32.CreatePipe(ctypes.byref(out_r), ctypes.byref(out_w), ctypes.byref(sa), 0):
            raise _winerr("CreatePipe(stdout)")
        to_close += [out_r, out_w]

        err_r, err_w = HANDLE(), HANDLE()
        if not kernel32.CreatePipe(ctypes.byref(err_r), ctypes.byref(err_w), ctypes.byref(sa), 0):
            raise _winerr("CreatePipe(stderr)")
        to_close += [err_r, err_w]

        h_stdin = kernel32.CreateFileW(
            "NUL", GENERIC_READ, FILE_SHARE_ALL, ctypes.byref(sa),
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None
        )
        if not h_stdin or h_stdin == INVALID_HANDLE_VALUE:
            raise _winerr("CreateFileW(NUL)")
        to_close.append(h_stdin)

        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            raise _winerr("CreateJobObjectW")
        to_close.append(h_job)

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_JOB_MEMORY
        )
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.JobMemoryLimit = int(memory_mb) << 20
        if not kernel32.SetInformationJobObject(
            h_job, JobObjectExtendedLimitInformation,
            ctypes.byref(info), ctypes.sizeof(info)
        ):
            raise _winerr("SetInformationJobObject(extended)")

        ui = JOBOBJECT_BASIC_UI_RESTRICTIONS(_JOB_OBJECT_UILIMIT_ALL)
        if not kernel32.SetInformationJobObject(
            h_job, JobObjectBasicUIRestrictions,
            ctypes.byref(ui), ctypes.sizeof(ui)
        ):
            raise _winerr("SetInformationJobObject(ui)")

        si = STARTUPINFOEXW()
        si.StartupInfo.cb = ctypes.sizeof(si)
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        si.StartupInfo.hStdInput = h_stdin
        si.StartupInfo.hStdOutput = out_w
        si.StartupInfo.hStdError = err_w

        size = SIZE_T()
        kernel32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
        attr_buf = ctypes.create_string_buffer(int(size.value))
        if not kernel32.InitializeProcThreadAttributeList(
            attr_buf, 1, 0, ctypes.byref(size)
        ):
            raise _winerr("InitializeProcThreadAttributeList")
        try:
            handles = (HANDLE * 3)(h_stdin, out_w, err_w)
            if not kernel32.UpdateProcThreadAttribute(
                attr_buf, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                ctypes.cast(handles, ctypes.c_void_p),
                ctypes.sizeof(handles), None, None
            ):
                raise _winerr("UpdateProcThreadAttribute")
        except BaseException:
            kernel32.DeleteProcThreadAttributeList(attr_buf)
            raise

        si.lpAttributeList = ctypes.cast(attr_buf, ctypes.c_void_p)
        cmd_str = command_line if isinstance(command_line, str) else subprocess.list2cmdline(command_line)
        cmdline = ctypes.create_unicode_buffer(cmd_str)
        env_block = ctypes.create_unicode_buffer(
            "".join(f"{k}={v}\x00" for k, v in env.items()) + "\x00"
        )
        pi = PROCESS_INFORMATION()
        base_flags = (
            CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT
        )

        ok = 0
        try:
            for extra in (CREATE_BREAKAWAY, 0):
                ok = advapi32.CreateProcessAsUserW(
                    h_token, None, cmdline, None, None, True, base_flags | extra,
                    env_block, cwd, ctypes.byref(si), ctypes.byref(pi)
                )
                if ok or ctypes.get_last_error() != ERROR_NO_BREAKAWAY:
                    break
        finally:
            kernel32.DeleteProcThreadAttributeList(attr_buf)

        if not ok:
            raise _winerr("CreateProcessAsUserW")

        h_proc_to_clean = pi.hProcess
        h_thread_to_clean = pi.hThread

        # Child-side handles are no longer needed in parent
        for h in (out_w, err_w, h_stdin):
            kernel32.CloseHandle(h)
            if h in to_close:
                to_close.remove(h)
        kernel32.CloseHandle(h_token)
        if h_token in to_close:
            to_close.remove(h_token)

        # Assign job while child is suspended
        if not kernel32.AssignProcessToJobObject(h_job, pi.hProcess):
            err = _winerr("AssignProcessToJobObject")
            kernel32.TerminateProcess(pi.hProcess, 1)
            kernel32.CloseHandle(pi.hProcess)
            kernel32.CloseHandle(pi.hThread)
            h_proc_to_clean = h_thread_to_clean = None
            raise err

        kernel32.ResumeThread(pi.hThread)
        kernel32.CloseHandle(pi.hThread)
        h_thread_to_clean = None

        stdout_fd = msvcrt.open_osfhandle(out_r.value, os.O_RDONLY | os.O_BINARY)
        opened_fds.append(stdout_fd)
        if out_r in to_close:
            to_close.remove(out_r)

        stderr_fd = msvcrt.open_osfhandle(err_r.value, os.O_RDONLY | os.O_BINARY)
        opened_fds.append(stderr_fd)
        if err_r in to_close:
            to_close.remove(err_r)

        child = ConfinedChild(
            pi.dwProcessId, pi.hProcess, h_job, stdout_fd, stderr_fd
        )
        if h_job in to_close:
            to_close.remove(h_job)
        h_proc_to_clean = None
        return child
    except BaseException:
        if h_proc_to_clean and kernel32:
            kernel32.TerminateProcess(h_proc_to_clean, 1)
            kernel32.CloseHandle(h_proc_to_clean)
        if h_thread_to_clean and kernel32:
            kernel32.CloseHandle(h_thread_to_clean)
        for fd in opened_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        if kernel32:
            for h in to_close:
                if h:
                    kernel32.CloseHandle(h)
        raise


def confinement_support_reason_windows() -> str | None:
    """None if this host can confine spawned children; else the reason."""
    if not kernel32 or not advapi32:
        return "Win32 APIs not available on this platform"
    tmp = tempfile.mkdtemp(prefix="lbprobe_")
    try:
        h = _create_primary_restricted_token(True)
        kernel32.CloseHandle(h)
        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            return str(_winerr("CreateJobObjectW"))
        kernel32.CloseHandle(h_job)
        set_path_low_integrity(tmp)
        return None
    except OSError as e:
        return str(e)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def is_confinement_supported() -> bool:
    """True iff OS confinement is operational on this host."""
    return confinement_support_reason_windows() is None


def diagnose_confinement_failure() -> str:
    """Diagnostic explanation for why OS confinement failed on this host."""
    reason = confinement_support_reason_windows()
    return reason if reason is not None else "OS confinement is fully operational."
