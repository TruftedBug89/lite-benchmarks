"""Windows Job Object management and confinement limits."""

from __future__ import annotations

import ctypes
import sys
import threading
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any

if sys.platform == "win32":
    kernel32 = ctypes.windll.kernel32
    advapi32 = ctypes.windll.advapi32
    try:
        psapi = ctypes.windll.psapi
    except Exception:
        psapi = None
else:
    kernel32 = None  # type: ignore[assignment]
    advapi32 = None  # type: ignore[assignment]
    psapi = None  # type: ignore[assignment]

HANDLE = wintypes.HANDLE
DWORD = wintypes.DWORD
BOOL = wintypes.BOOL
SIZE_T = ctypes.c_size_t


def _winerr(api: str) -> OSError:
    """Build an OSError from GetLastError after a failed Win32 call."""
    err = ctypes.get_last_error()
    return OSError(err, f"{api} failed: {ctypes.FormatError(err).strip()}")


# Job object constants
JobObjectBasicLimitInformation = 2
JobObjectBasicUIRestrictions = 4
JobObjectExtendedLimitInformation = 9

JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
JOB_OBJECT_LIMIT_JOB_TIME = 0x00000004
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800

JOB_OBJECT_UILIMIT_HANDLES = 0x00000001
JOB_OBJECT_UILIMIT_READCLIPBOARD = 0x00000002
JOB_OBJECT_UILIMIT_WRITECLIPBOARD = 0x00000004
JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS = 0x00000008
JOB_OBJECT_UILIMIT_DISPLAYSETTINGS = 0x00000010
JOB_OBJECT_UILIMIT_GLOBALATOMS = 0x00000020
JOB_OBJECT_UILIMIT_DESKTOP = 0x00000040
JOB_OBJECT_UILIMIT_EXITWINDOWS = 0x00000080
_JOB_OBJECT_UILIMIT_ALL = (
    JOB_OBJECT_UILIMIT_HANDLES
    | JOB_OBJECT_UILIMIT_READCLIPBOARD
    | JOB_OBJECT_UILIMIT_WRITECLIPBOARD
    | JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS
    | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS
    | JOB_OBJECT_UILIMIT_GLOBALATOMS
    | JOB_OBJECT_UILIMIT_DESKTOP
    | JOB_OBJECT_UILIMIT_EXITWINDOWS
)


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_ulonglong),
        ("PerJobUserTimeLimit", ctypes.c_ulonglong),
        ("LimitFlags", DWORD),
        ("MinimumWorkingSetSize", SIZE_T),
        ("MaximumWorkingSetSize", SIZE_T),
        ("ActiveProcessLimit", DWORD),
        ("Affinity", SIZE_T),
        ("PriorityClass", DWORD),
        ("SchedulingClass", DWORD),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", SIZE_T),
        ("JobMemoryLimit", SIZE_T),
        ("PeakProcessMemoryUsed", SIZE_T),
        ("PeakJobMemoryUsed", SIZE_T),
    ]


class JOBOBJECT_BASIC_UI_RESTRICTIONS(ctypes.Structure):
    _fields_ = [("UIRestrictionsClass", DWORD)]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", DWORD),
        ("PageFaultCount", DWORD),
        ("PeakWorkingSetSize", SIZE_T),
        ("WorkingSetSize", SIZE_T),
        ("QuotaPeakPagedPoolUsage", SIZE_T),
        ("QuotaPagedPoolUsage", SIZE_T),
        ("QuotaPeakNonPagedPoolUsage", SIZE_T),
        ("QuotaNonPagedPoolUsage", SIZE_T),
        ("PagefileUsage", SIZE_T),
        ("PeakPagefileUsage", SIZE_T),
    ]


_SANDBOX_LOCK = threading.Lock()
_JOB_STATE: dict[str, Any] = {"handle": None, "lock": threading.Lock()}


if kernel32:
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD
    ]
    kernel32.SetInformationJobObject.restype = BOOL
    kernel32.AssignProcessToJobObject.argtypes = [HANDLE, HANDLE]
    kernel32.AssignProcessToJobObject.restype = BOOL
    kernel32.TerminateJobObject.argtypes = [HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = BOOL


class _JobGuard:
    """Creates/reuses the process Job Object and applies/relaxes limits."""

    def __init__(self, policy: Any):
        self.policy = policy
        self.engaged = False
        self.note = ""

    def _ensure_membership(self) -> HANDLE:
        with _JOB_STATE["lock"]:
            if _JOB_STATE["handle"] is not None:
                return _JOB_STATE["handle"]
            h = kernel32.CreateJobObjectW(None, None)
            if not h:
                raise _winerr("CreateJobObjectW")
            if not kernel32.AssignProcessToJobObject(h, kernel32.GetCurrentProcess()):
                kernel32.CloseHandle(h)
                raise _winerr("AssignProcessToJobObject")
            breakaway_info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            breakaway_info.BasicLimitInformation.LimitFlags = (
                JOB_OBJECT_LIMIT_BREAKAWAY_OK
            )
            kernel32.SetInformationJobObject(
                h,
                JobObjectExtendedLimitInformation,
                ctypes.byref(breakaway_info),
                ctypes.sizeof(breakaway_info),
            )
            _JOB_STATE["handle"] = h
            return h

    def engage(self) -> None:
        try:
            h = self._ensure_membership()
        except OSError as e:
            self.note = f"job layer unavailable: {e}"
            return

        flags = 0
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        limit_proc = getattr(self.policy, "limit_child_processes", True)
        if limit_proc:
            flags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            info.BasicLimitInformation.ActiveProcessLimit = 1
        job_mem = getattr(self.policy, "job_memory_mb", None) or getattr(
            self.policy, "memory_mb", 2048
        )
        if job_mem:
            flags |= JOB_OBJECT_LIMIT_JOB_MEMORY
            info.JobMemoryLimit = int(job_mem) << 20
        job_time = getattr(self.policy, "job_time_seconds", None)
        if job_time:
            flags |= JOB_OBJECT_LIMIT_JOB_TIME
            info.BasicLimitInformation.PerJobUserTimeLimit = int(
                job_time * 10_000_000
            )
        info.BasicLimitInformation.LimitFlags = flags

        if not kernel32.SetInformationJobObject(
            h,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            self.note = str(_winerr("SetInformationJobObject(extended)"))
            return

        if getattr(self.policy, "restrict_ui", True):
            ui = JOBOBJECT_BASIC_UI_RESTRICTIONS(_JOB_OBJECT_UILIMIT_ALL)
            if not kernel32.SetInformationJobObject(
                h,
                JobObjectBasicUIRestrictions,
                ctypes.byref(ui),
                ctypes.sizeof(ui),
            ):
                self.note = str(_winerr("SetInformationJobObject(ui)"))
                return
        self.engaged = True

    def relax(self) -> None:
        if not self.engaged:
            return
        h = _JOB_STATE["handle"]
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_BREAKAWAY_OK
        kernel32.SetInformationJobObject(
            h,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        ui = JOBOBJECT_BASIC_UI_RESTRICTIONS(0)
        kernel32.SetInformationJobObject(
            h,
            JobObjectBasicUIRestrictions,
            ctypes.byref(ui),
            ctypes.sizeof(ui),
        )
        self.engaged = False


@dataclass
class ChildJob:
    """Handle to a Job Object created to confine a spawned sandbox child."""

    handle: int | None
    note: str = ""

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> ChildJob:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def assign(self, process_handle: int) -> bool:
        if not self.handle:
            return False
        if not kernel32.AssignProcessToJobObject(self.handle, process_handle):
            self.note = str(_winerr("AssignProcessToJobObject"))
            return False
        return True

    def close(self) -> None:
        h, self.handle = self.handle, None
        if h:
            kernel32.CloseHandle(h)

    def terminate(self, exit_code: int = 1) -> bool:
        if not self.handle:
            return False
        return bool(kernel32.TerminateJobObject(self.handle, exit_code))


def create_child_job(
    *, limit_child_processes: bool = True, restrict_ui: bool = True
) -> ChildJob:
    """Create a fresh Job Object suitable for confining one spawned child."""
    if not kernel32:
        return ChildJob(handle=None, note="Win32 kernel32 unavailable")
    h = kernel32.CreateJobObjectW(None, None)
    if not h:
        return ChildJob(handle=None, note=str(_winerr("CreateJobObjectW")))
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    flags = 0
    if limit_child_processes:
        flags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        info.BasicLimitInformation.ActiveProcessLimit = 1
    info.BasicLimitInformation.LimitFlags = flags
    if not kernel32.SetInformationJobObject(
        h,
        JobObjectExtendedLimitInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
    ):
        note = str(_winerr("SetInformationJobObject(extended)"))
        kernel32.CloseHandle(h)
        return ChildJob(handle=None, note=note)
    if restrict_ui:
        ui = JOBOBJECT_BASIC_UI_RESTRICTIONS(_JOB_OBJECT_UILIMIT_ALL)
        if not kernel32.SetInformationJobObject(
            h,
            JobObjectBasicUIRestrictions,
            ctypes.byref(ui),
            ctypes.sizeof(ui),
        ):
            return ChildJob(handle=h, note=str(_winerr("SetInformationJobObject(ui)")))
    return ChildJob(handle=h)
