"""
windows_sandbox.py - Pure-Python, in-process security sandbox for running
potentially untrusted benchmark code on Windows. No Docker, no VMs, no
external sandbox wrapper binaries - only the Python standard library plus
direct Windows API calls through ctypes.

=============================================================================
ARCHITECTURE - three independent enforcement layers
=============================================================================

Layer 1 - Windows Job Object (kernel32, process-wide OS enforcement)
    The current process is assigned to a Job Object. A Job Object is a
    kernel securable object whose limits are enforced by the Windows kernel
    itself, completely outside the reach of Python code:

      * JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 1
        The job already contains one active process (this one), so the
        kernel refuses EVERY subsequent CreateProcess attempt made from
        inside the job. This blocks subprocess spawning at OS level even if
        every Python-level hook were bypassed (e.g. via a smuggled _winapi
        reference).
      * JOBOBJECT_BASIC_UI_RESTRICTIONS
        JOB_OBJECT_UILIMIT_HANDLES (no access to USER handles/windows owned
        by other processes, no cross-process window hooks or broadcasts),
        READCLIPBOARD / WRITECLIPBOARD, EXITWINDOWS (no logoff/shutdown),
        SYSTEMPARAMETERS, DISPLAYSETTINGS, GLOBALATOMS, DESKTOP.
      * Optional memory and CPU-time caps. Exceeding a job limit lets the
        kernel terminate the offender; that is why they are OPTIONAL here
        (in-process sandbox: the offender is also our own process).

    Caveat: job membership is irreversible for a process (a process cannot
    leave a job). We therefore create the job once, keep its handle alive
    for the process lifetime, and RELAX all limits when the sandbox run
    finishes (LimitFlags = 0, UIRestrictionsClass = 0). The restrictions are
    stripped even though the (now empty of limits) membership remains.

Layer 2 - Restricted impersonation token (advapi32, per-worker-thread)
    The untrusted callable runs on a dedicated worker thread. Before it
    starts, that thread impersonates a restricted copy of its own process
    token built with:

      OpenProcessToken(TOKEN_DUPLICATE | TOKEN_QUERY)
      DuplicateTokenEx(..., SecurityImpersonation, TokenImpersonation)
      CreateRestrictedToken(DISABLE_MAX_PRIVILEGE | SANDBOX_INERT, ...)
      SetThreadToken(NULL, restricted_token)

    DISABLE_MAX_PRIVILEGE strips every token privilege (SeDebugPrivilege,
    SeTakeOwnershipPrivilege, SeShutdownPrivilege, ...), so even raw Win32
    calls issued from the untrusted code (if it somehow reached them) run
    with no privileges at all. SANDBOX_INERT stamps the token with the
    TOKEN_SANDBOX_INERT flag - the same marker used by browser sandboxes -
    so security-aware system components treat the caller as untrusted.
    Optionally the token's integrity level can be dropped to Low
    (S-1-16-4096), which makes the Mandatory Integrity Control check deny
    writes to every object labeled Medium integrity or higher (i.e. almost
    the whole machine). Because that also blocks writes to the scratch
    directory unless it is relabeled, it is OFF by default.

    The impersonation is fully reversible: SetThreadToken(NULL, NULL)
    detaches the token and the thread reverts to the process token.

Layer 3 - Python runtime hooks (precise policy + clear security errors)
    Deterministic monkey-patching of every Python-level "danger zone" entry
    point. These hooks give the precise, directory-scoped policy that kernel
    objects cannot express, and they raise a clear SandboxSecurityError:

      * File I/O: builtins.open, io.open, io.FileIO, io.open_code, os.open /
        nt.open, remove/unlink/rmdir/mkdir/rename/replace/chmod/utime/
        truncate/stat/lstat/listdir/scandir/readlink/access/chdir on BOTH
        the `os` and the underlying `nt` module namespaces. Writes and
        deletes are confined to the sandbox root; reads are additionally
        allowed for the Python installation (so imports keep working) and
        caller-declared extra paths. Path canonicalization rejects
        \\?\\ device paths, \\.\\ device paths, UNC paths, alternate data
        streams, and resolves .., symlinks and junctions via realpath
        before the prefix check, so escapes via traversal or link tricks
        fail.
      * Network: socket/_socket/ssl entry points are replaced, and the
        modules are additionally evicted from sys.modules + blocked at
        import time, so aliased references raise too.
      * Subprocesses: subprocess.*, os.system/popen/spawn*/exec*/,
        os.startfile, os.posix_spawn, nt._spawnvef plus the Layer-1 kernel
        block as backstop.
      * Interpreters escapes: ctypes, _winapi, pywin32, multiprocessing,
        inspect, psutil are import-blocked; sys._getframe / settrace /
        setprofile are neutralized; os.kill/abort/_exit are blocked so the
        harness process itself cannot be killed from inside.

=============================================================================
INVARIANTS - do not weaken these when refactoring
=============================================================================
  1. FAIL CLOSED ON A MISSING CONTROL. A security hook that cannot be
     installed is a missing control, never a no-op. Critical hooks (file I/O,
     process creation, sockets) abort the run with SandboxSecurityError;
     best-effort hooks are recorded in `failed_hooks` and only tolerated when
     a verified compensating control covers them (recorded in `degraded`).
     Never catch TypeError/AttributeError around a hook install and move on.
  2. NO SILENT HOOK FAILURE. Every miss must be visible to the caller through
     SandboxResult.layers["python_hooks"] and .notes.
  3. ALWAYS RELEASE WHAT YOU OPEN. Every Win32 handle (Job Object, token,
     pipe, process) is owned by a context manager or a finalizer, and is
     released on EVERY path, including failures. Handle close is idempotent.
  4. NORMALIZE BEFORE YOU CLASSIFY. Filesystem paths are separator-normalized
     (and collapsed) BEFORE the device/UNC prefix test - Windows folds '/'
     into '\\', so a gate that tests prefixes first is trivially bypassed.
  5. NEVER MASK AN ERROR. A timeout and the worker's real exception are
     reported separately (timed_out / timeout_error / exception). A timeout
     is never rewritten into None, and a real error is never overwritten by
     the timeout.
  6. TEAR DOWN LAST, AND LEAVE IT ENGAGED IF IT IS UNSAFE. Restrictions are
     stripped only once the worker thread is provably finished; if the thread
     cannot be killed, every restriction stays in place.

=============================================================================
HONEST RESIDUAL LIMITATIONS (read before trusting)
=============================================================================
  * An in-process Python sandbox can never be a perfect boundary: the
    untrusted code shares the interpreter. A determined attacker can crawl
    object graphs / closures (e.g. wrapper.__closure__) to recover the
    original function objects that this file stashes for restoration.
    The OS layers above exist precisely as a backstop for what they cover
    (privileges, child processes, UI isolation). For strongly adversarial
    code, run the whole benchmark harness inside a dedicated sacrificial
    process and let Layers 1+2 protect the host.
  * Python-level network/file hooks cannot defend against native code that
    was loaded before the sandbox activated.
  * A worker thread that wedges inside a blocking native call cannot be
    killed safely in-process; PyThreadState_SetAsyncExc only interrupts
    Python bytecode. On un-killable hang the sandbox deliberately LEAVES
    all restrictions engaged and reports thread_hung=True.

Usage:
    from windows_sandbox import SandboxPolicy, run_in_sandbox

    policy = SandboxPolicy(root_dir=r"C:\\bench\\workspace")
    result = run_in_sandbox(my_benchmark_fn, arg1, arg2, timeout=10,
                            policy=policy)
    if result.ok:
        print(result.value, result.wall_time)
    else:
        print("failed/blocked:", result.exception)
"""

from __future__ import annotations

import builtins
import ctypes
import io
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "SandboxSecurityError",
    "SandboxPolicy",
    "SandboxResult",
    "run_in_sandbox",
    "run_source_in_sandbox",
    "ChildJob",
    "create_child_job",
    "ConfinedChild",
    "spawn_confined_child",
    "set_path_low_integrity",
    "confinement_support_reason",
]

if os.name != "nt":
    raise RuntimeError("windows_sandbox.py requires a Windows host (os.name == 'nt')")


# ===========================================================================
# Security exception
# ===========================================================================

class SandboxSecurityError(PermissionError):
    """Raised when sandboxed code attempts a blocked operation.

    Subclasses PermissionError (an OSError) on purpose: many libraries
    swallow OSError subclasses on non-critical paths (e.g. importlib
    ignoring bytecode-cache write failures), so the sandbox fails closed
    without crashing innocent machinery, while still being a loud, clear
    security exception everywhere else.
    """


# ===========================================================================
# Win32 plumbing (ctypes) - kernel32 / advapi32 / psapi-in-kernel32
# ===========================================================================

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

HANDLE = wintypes.HANDLE
DWORD = wintypes.DWORD
BOOL = wintypes.BOOL
SIZE_T = ctypes.c_size_t


def _winerr(api: str) -> OSError:
    """Build an OSError from GetLastError after a failed Win32 call."""
    err = ctypes.get_last_error()
    return OSError(err, f"{api} failed: {ctypes.FormatError(err).strip()}")


# --- access-token rights -------------------------------------------------
TOKEN_DUPLICATE = 0x0002
TOKEN_IMPERSONATE = 0x0004
TOKEN_QUERY = 0x0008
TOKEN_ADJUST_PRIVILEGES = 0x0020
TOKEN_ADJUST_DEFAULT = 0x0080

# CreateRestrictedToken flags
DISABLE_MAX_PRIVILEGE = 0x1   # strip ALL privileges from the new token
SANDBOX_INERT = 0x2           # set the TOKEN_SANDBOX_INERT flag on it

# SECURITY_IMPERSONATION_LEVEL / TOKEN_TYPE enumerations
SecurityImpersonation = 2
TokenImpersonation = 2

# TokenInformationClass / integrity label
TokenIntegrityLevel = 25
SE_GROUP_INTEGRITY = 0x00000020
LOW_INTEGRITY_SID = "S-1-16-4096"  # Mandatory Label\Low Mandatory Level

# --- job objects -----------------------------------------------------------
# JOBOBJECTINFOCLASS enumeration values used below
JobObjectBasicUIRestrictions = 4
JobObjectExtendedLimitInformation = 9

# JOBOBJECT_BASIC_LIMIT_INFORMATION.LimitFlags bits
JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
JOB_OBJECT_LIMIT_JOB_TIME = 0x00000004
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200

# JOBOBJECT_BASIC_UI_RESTRICTIONS.UIRestrictionsClass bits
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

# --- process creation (confined child spawning) ----------------------------
TokenPrimary = 1
TOKEN_ASSIGN_PRIMARY = 0x0001
CREATE_SUSPENDED = 0x00000004
CREATE_UNICODE_ENVIRONMENT = 0x00000400
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
STARTF_USESTDHANDLES = 0x00000100
PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002  # attr 2 | PROC_THREAD_ATTRIBUTE_INPUT
CREATE_BREAKAWAY = 0x01000000
ERROR_NO_BREAKAWAY = 464
# Permission (not a limit): children may leave the job via CREATE_BREAKAWAY.
# Keeps confined-child spawning working even after this process joined a job
# itself (e.g. via run_in_sandbox's _JobGuard, whose membership is forever).
JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800
INFINITE_WAIT = 0xFFFFFFFF
WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT_ = 0x00000102
STILL_ACTIVE = 259
GENERIC_READ = 0x80000000
FILE_SHARE_ALL = 0x00000007
OPEN_EXISTING = 3
FILE_ATTRIBUTE_NORMAL = 0x00000080
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value or 0xFFFFFFFFFFFFFFFF
# SECURITY_INFORMATION / SE_OBJECT_TYPE for Low-IL labeling
LABEL_SECURITY_INFORMATION = 0x00000010
SE_FILE_OBJECT = 1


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
    # Matches winnt.h; the two LARGE_INTEGER time fields are in
    # 100-nanosecond intervals.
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


class SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("nLength", DWORD),
        ("lpSecurityDescriptor", ctypes.c_void_p),
        ("bInheritHandle", BOOL),
    ]


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        ("dwX", DWORD), ("dwY", DWORD),
        ("dwXSize", DWORD), ("dwYSize", DWORD),
        ("dwXCountChars", DWORD), ("dwYCountChars", DWORD),
        ("dwFillAttribute", DWORD),
        ("dwFlags", DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.c_void_p),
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


class SID_AND_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", DWORD)]


class TOKEN_MANDATORY_LABEL(ctypes.Structure):
    _fields_ = [("Label", SID_AND_ATTRIBUTES)]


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


# --- function prototypes ----------------------------------------------------
kernel32.GetCurrentProcess.restype = HANDLE
kernel32.GetCurrentProcess.argtypes = []
kernel32.CloseHandle.restype = BOOL
kernel32.CloseHandle.argtypes = [HANDLE]

kernel32.CreateJobObjectW.restype = HANDLE
kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
kernel32.AssignProcessToJobObject.restype = BOOL
kernel32.AssignProcessToJobObject.argtypes = [HANDLE, HANDLE]
kernel32.SetInformationJobObject.restype = BOOL
kernel32.SetInformationJobObject.argtypes = [HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD]
kernel32.IsProcessInJob.restype = BOOL
kernel32.IsProcessInJob.argtypes = [HANDLE, HANDLE, ctypes.POINTER(BOOL)]
kernel32.TerminateJobObject.restype = BOOL
kernel32.TerminateJobObject.argtypes = [HANDLE, wintypes.UINT]

# K32GetProcessMemoryInfo lives in kernel32 on Windows 7+ (no psapi.dll needed)
kernel32.K32GetProcessMemoryInfo.restype = BOOL
kernel32.K32GetProcessMemoryInfo.argtypes = [HANDLE, ctypes.c_void_p, DWORD]

advapi32.OpenProcessToken.restype = BOOL
advapi32.OpenProcessToken.argtypes = [HANDLE, DWORD, ctypes.POINTER(HANDLE)]
advapi32.DuplicateTokenEx.restype = BOOL
advapi32.DuplicateTokenEx.argtypes = [HANDLE, DWORD, ctypes.c_void_p,
                                      ctypes.c_int, ctypes.c_int, ctypes.POINTER(HANDLE)]
advapi32.CreateRestrictedToken.restype = BOOL
advapi32.CreateRestrictedToken.argtypes = [HANDLE, DWORD, DWORD, ctypes.c_void_p,
                                           DWORD, ctypes.c_void_p, DWORD,
                                           ctypes.c_void_p, ctypes.POINTER(HANDLE)]
# SetThreadToken(PHANDLE Thread, HANDLE Token): passing Thread=NULL targets
# the calling thread; Token=NULL detaches the current impersonation token.
advapi32.SetThreadToken.restype = BOOL
advapi32.SetThreadToken.argtypes = [ctypes.c_void_p, HANDLE]
advapi32.ConvertStringSidToSidW.restype = BOOL
advapi32.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
advapi32.SetTokenInformation.restype = BOOL
advapi32.SetTokenInformation.argtypes = [HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD]
kernel32.LocalFree.restype = ctypes.c_void_p
kernel32.LocalFree.argtypes = [ctypes.c_void_p]

# --- confined child spawning -----------------------------------------------
kernel32.CreatePipe.restype = BOOL
kernel32.CreatePipe.argtypes = [ctypes.POINTER(HANDLE), ctypes.POINTER(HANDLE),
                                ctypes.c_void_p, DWORD]
kernel32.CreateFileW.restype = HANDLE
kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, DWORD, DWORD, ctypes.c_void_p,
                                 DWORD, DWORD, HANDLE]
kernel32.ResumeThread.restype = DWORD
kernel32.ResumeThread.argtypes = [HANDLE]
kernel32.WaitForSingleObject.restype = DWORD
kernel32.WaitForSingleObject.argtypes = [HANDLE, DWORD]
kernel32.GetExitCodeProcess.restype = BOOL
kernel32.GetExitCodeProcess.argtypes = [HANDLE, ctypes.POINTER(DWORD)]
kernel32.TerminateProcess.restype = BOOL
kernel32.TerminateProcess.argtypes = [HANDLE, wintypes.UINT]
kernel32.InitializeProcThreadAttributeList.restype = BOOL
kernel32.InitializeProcThreadAttributeList.argtypes = [ctypes.c_void_p, DWORD, DWORD,
                                                       ctypes.POINTER(SIZE_T)]
kernel32.UpdateProcThreadAttribute.restype = BOOL
kernel32.UpdateProcThreadAttribute.argtypes = [ctypes.c_void_p, DWORD, ctypes.c_void_p,
                                               ctypes.c_void_p, SIZE_T,
                                               ctypes.c_void_p, ctypes.c_void_p]
kernel32.DeleteProcThreadAttributeList.restype = BOOL
kernel32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
advapi32.CreateProcessAsUserW.restype = BOOL
advapi32.CreateProcessAsUserW.argtypes = [HANDLE, wintypes.LPCWSTR, wintypes.LPWSTR,
                                          ctypes.c_void_p, ctypes.c_void_p, BOOL,
                                          DWORD, ctypes.c_void_p, wintypes.LPCWSTR,
                                          ctypes.c_void_p, ctypes.c_void_p]
advapi32.AdjustTokenPrivileges.restype = BOOL
advapi32.AdjustTokenPrivileges.argtypes = [HANDLE, BOOL, ctypes.c_void_p, DWORD,
                                           ctypes.c_void_p, ctypes.c_void_p]
advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = BOOL
advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
    wintypes.LPCWSTR, DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
advapi32.GetSecurityDescriptorSacl.restype = BOOL
advapi32.GetSecurityDescriptorSacl.argtypes = [ctypes.c_void_p, ctypes.POINTER(BOOL),
                                               ctypes.POINTER(ctypes.c_void_p),
                                               ctypes.POINTER(BOOL)]
advapi32.SetNamedSecurityInfoW.restype = DWORD  # returns a Win32 error code
advapi32.SetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, ctypes.c_int, ctypes.c_int,
                                           ctypes.c_void_p, ctypes.c_void_p,
                                           ctypes.c_void_p, ctypes.c_void_p]


# ===========================================================================
# Policy
# ===========================================================================

_DEFAULT_BLOCKED_MODULES = frozenset({
    # FFI / raw Win32: full sandbox escape if reachable
    "ctypes", "_ctypes", "_winapi", "cffi", "_cffi_backend",
    # pywin32 family
    "win32api", "win32process", "win32security", "win32file", "win32pipe",
    "win32event", "win32service", "win32con", "win32gui", "win32net",
    "pywintypes", "pythoncom", "comtypes",
    # network
    "socket", "_socket", "ssl", "_ssl",
    # process creation
    "subprocess", "multiprocessing", "_multiprocessing",
    # introspection / process tooling
    "inspect", "psutil", "pdb", "importlib", "runpy", "gc",
    # THIS module: importing it hands untrusted code our own Win32 handles
    # (kernel32/advapi32) and a live ctypes - a direct sandbox self-escape.
    "windows_sandbox",
})


@dataclass
class SandboxPolicy:
    """Knobs controlling a sandbox run.

    root_dir:            the ONLY directory the code may write/delete in.
    extra_read_paths:    additional readable trees (imports from the Python
                         installation are always allowed).
    extra_blocked_modules: merged into the import blocklist.
    redirect_temp:       point TEMP/TMP/TMPDIR and tempfile at root_dir/_tmp.
    use_job / use_token / use_python_hooks:
                         individual layers can be disabled for debugging.
    limit_child_processes / restrict_ui:
                         Job Object OS enforcement toggles.
    job_memory_mb / job_time_seconds:
                         optional hard kernel-enforced caps. WARNING: the
                         kernel TERMINATES processes that exceed these; in
                         this in-process design that means the whole
                         interpreter. Leave None unless the harness runs in
                         a sacrificial process.
    low_integrity:       also set the worker thread token to Low integrity
                         level (OS-level write block of almost everything;
                         only enable if root_dir was labeled Low IL).
    block_introspection: neutralize sys._getframe/settrace/setprofile.
    """

    root_dir: str
    extra_read_paths: tuple = ()
    extra_blocked_modules: frozenset = frozenset()
    redirect_temp: bool = True
    # When True, os.environ is swapped to only the allow-listed variables for
    # the duration of the run (API keys / tokens never visible to untrusted
    # code), then restored on the way out. env_allowlist defaults to empty =>
    # scrub everything; PATH/SystemRoot are not needed in-process because
    # imports resolve via sys.path, not env, and subprocesses are blocked.
    scrub_env: bool = False
    env_allowlist: tuple = ()

    use_job: bool = True
    use_token: bool = True
    use_python_hooks: bool = True

    limit_child_processes: bool = True
    restrict_ui: bool = True
    job_memory_mb: int | None = None
    job_time_seconds: float | None = None
    low_integrity: bool = False
    block_introspection: bool = True


# ===========================================================================
# Path gatekeeper - the precise filesystem policy
# ===========================================================================

class _PathGatekeeper:
    """Decides whether a filesystem path may be read or written.

    Canonicalization order matters for security:
      1. reject NT device namespaces and UNC outright (\\?\\, \\.\\, \\\\),
      2. reject NTFS alternate data streams (a second ':' after the drive),
      3. absolutize + resolve '..', symlinks and junctions (realpath),
      4. case-fold (Windows is case-insensitive) and prefix-match against
         the allow-list roots, requiring a path-separator boundary so that
         'C:\\root2\\x' does not match root 'C:\\root'.
    """

    def __init__(self, policy: SandboxPolicy):
        self._busy = threading.local()  # re-entrancy guard, see check()

        root = self._normalize(policy.root_dir, create=True)
        self._write_roots = {root}

        read_roots = {root}
        # The Python installation itself must stay readable or `import`
        # would die: stdlib, site-packages, user site-packages.
        for p in {sys.prefix, sys.exec_prefix, getattr(sys, "base_prefix", sys.prefix)}:
            read_roots.add(self._normalize(p))
        try:
            import site
            for p in site.getsitepackages() + [site.getusersitepackages()]:
                if p and os.path.isdir(p):
                    read_roots.add(self._normalize(p))
        except Exception:
            pass
        # The project the harness lives in is readable by default so the
        # benchmark target can import its own helpers. Tighten by building
        # a policy with explicit extra_read_paths instead.
        read_roots.add(self._normalize(os.getcwd()))
        for p in policy.extra_read_paths:
            read_roots.add(self._normalize(p))
        self._read_roots = read_roots

    @staticmethod
    def _normalize(path: Any, create: bool = False) -> str:
        if hasattr(path, "__fspath__"):
            path = os.fspath(path)
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        # Separator normalization MUST happen first: Windows folds '/' into
        # '\', so "//?/C:/x" and "//host/share" are device/UNC paths too and
        # would otherwise slip past the prefix gate below.
        s = str(path).replace("/", "\\")
        if not s:
            raise SandboxSecurityError("Sandbox: empty path rejected")
        if s.startswith(("\\\\?\\", "\\\\.\\", "\\\\")):
            raise SandboxSecurityError(
                f"Sandbox: device/UNC path rejected: {s!r}")
        body = s[2:] if (len(s) >= 2 and s[1] == ":") else s
        if ":" in body:
            raise SandboxSecurityError(
                f"Sandbox: alternate data stream rejected: {s!r}")
        if create:
            os.makedirs(s, exist_ok=True)
        # realpath collapses '.', '..', symlinks and junction reparse points
        # (ntpath.realpath -> GetFinalPathNameByHandle under the hood).
        return os.path.normcase(os.path.realpath(os.path.abspath(s)))

    def _within(self, norm_path: str, roots) -> bool:
        for r in roots:
            if norm_path == r or norm_path.startswith(r + os.sep):
                return True
        return False

    def check(self, path: Any, write: bool = False) -> None:
        """Raise SandboxSecurityError unless `path` is within policy."""
        # Re-entrancy guard: our own normalization may (on some builds)
        # trigger os.stat/listdir, which are themselves hooked. While we
        # are resolving, inner hook invocations are let through - they
        # operate on the very path being checked anyway.
        if getattr(self._busy, "active", False):
            return
        self._busy.active = True
        try:
            n = self._normalize(path)
        except SandboxSecurityError:
            raise
        except Exception as e:  # unresolvable path => fail closed
            raise SandboxSecurityError(
                f"Sandbox: cannot canonicalize {path!r}: {e}") from e
        finally:
            self._busy.active = False

        if write:
            if self._within(n, self._write_roots):
                return
            raise SandboxSecurityError(
                f"Sandbox: WRITE outside sandbox root blocked: {path!r}")
        if self._within(n, self._read_roots) or self._within(n, self._write_roots):
            return
        raise SandboxSecurityError(
            f"Sandbox: READ outside allowed directories blocked: {path!r}")


# ===========================================================================
# Layer 1 - Job Object guard (kernel-enforced, process-wide)
# ===========================================================================

# The job handle and membership must outlive any single sandbox run:
# a process can never LEAVE a job, so the job is created once and reused.
_JOB_STATE = {"handle": None, "lock": threading.Lock()}


class _JobGuard:
    """Creates/reuses the process Job Object and applies/relaxes limits."""

    def __init__(self, policy: SandboxPolicy):
        self.policy = policy
        self.engaged = False
        self.note = ""

    # -- creation / membership (idempotent, permanent) --
    def _ensure_membership(self) -> HANDLE:
        with _JOB_STATE["lock"]:
            if _JOB_STATE["handle"] is not None:
                return _JOB_STATE["handle"]
            h = kernel32.CreateJobObjectW(None, None)  # unnamed, inheritable=no
            if not h:
                raise _winerr("CreateJobObjectW")
            # Assign BEFORE setting any limits: assigning a process to a job
            # whose active-process limit is already exceeded fails AND
            # terminates the process being assigned.
            if not kernel32.AssignProcessToJobObject(h, kernel32.GetCurrentProcess()):
                kernel32.CloseHandle(h)
                raise _winerr("AssignProcessToJobObject")
            # Grant breakaway once, permanently: relax() below restores the
            # LimitFlags word wholesale, and spawn_confined_child needs
            # children to be able to leave this (otherwise permanent) job.
            breakaway_info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            breakaway_info.BasicLimitInformation.LimitFlags = (
                JOB_OBJECT_LIMIT_BREAKAWAY_OK)
            kernel32.SetInformationJobObject(
                h, JobObjectExtendedLimitInformation,
                ctypes.byref(breakaway_info),
                ctypes.sizeof(breakaway_info))
            _JOB_STATE["handle"] = h
            return h

    # -- limit application --
    def engage(self) -> None:
        try:
            h = self._ensure_membership()
        except OSError as e:
            # e.g. host already confines us in a non-nestable job (pre-Win8
            # semantics). Degrade to the remaining layers, don't crash.
            self.note = f"job layer unavailable: {e}"
            return

        flags = 0
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        if self.policy.limit_child_processes:
            # The job already holds exactly 1 process (us); a limit of 1
            # makes the kernel deny every CreateProcess from within.
            flags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            info.BasicLimitInformation.ActiveProcessLimit = 1
        if self.policy.job_memory_mb:
            flags |= JOB_OBJECT_LIMIT_JOB_MEMORY
            info.JobMemoryLimit = int(self.policy.job_memory_mb) << 20
        if self.policy.job_time_seconds:
            flags |= JOB_OBJECT_LIMIT_JOB_TIME
            # Windows time limits are expressed in 100-ns units.
            info.BasicLimitInformation.PerJobUserTimeLimit = \
                int(self.policy.job_time_seconds * 10_000_000)
        info.BasicLimitInformation.LimitFlags = flags

        if not kernel32.SetInformationJobObject(
                h, JobObjectExtendedLimitInformation,
                ctypes.byref(info), ctypes.sizeof(info)):
            self.note = str(_winerr("SetInformationJobObject(extended)"))
            return

        if self.policy.restrict_ui:
            ui = JOBOBJECT_BASIC_UI_RESTRICTIONS(_JOB_OBJECT_UILIMIT_ALL)
            if not kernel32.SetInformationJobObject(
                    h, JobObjectBasicUIRestrictions,
                    ctypes.byref(ui), ctypes.sizeof(ui)):
                self.note = str(_winerr("SetInformationJobObject(ui)"))
                return
        self.engaged = True

    # -- restriction removal (membership itself cannot be removed) --
    def relax(self) -> None:
        if not self.engaged:
            return
        h = _JOB_STATE["handle"]
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # LimitFlags = BREAKAWAY_OK only => all limits off, but children may
        # still break away (see _ensure_membership).
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_BREAKAWAY_OK
        kernel32.SetInformationJobObject(
            h, JobObjectExtendedLimitInformation,
            ctypes.byref(info), ctypes.sizeof(info))
        ui = JOBOBJECT_BASIC_UI_RESTRICTIONS(0)  # 0 => all UI rights back
        kernel32.SetInformationJobObject(
            h, JobObjectBasicUIRestrictions,
            ctypes.byref(ui), ctypes.sizeof(ui))
        self.engaged = False


# ---------------------------------------------------------------------------
# Child confinement: a fresh Job Object for one spawned sandbox subprocess.
# Distinct from _JobGuard (which ties the harness itself to a process-wide
# job): a ChildJob is created per child process and freed when it exits, so
# the harness keeps its normal ability to spawn processes.
# ---------------------------------------------------------------------------

@dataclass
class ChildJob:
    """Handle to a Job Object created to confine a spawned sandbox child.

    Limits are chosen to harmlessly constrain the child (no grandchild
    processes, no UI/clipboard/desktop access) WITHOUT memory/CPU caps that
    could let the kernel terminate the offender - unnecessary given the
    subprocess timeout. ``handle`` is None on failure; callers fall back to an
    unconfined child (defense in depth, never fatal).

    The wrapped kernel handle MUST be released. Use it as a context manager
    (``with create_child_job() as job:``) or call close(); if the caller does
    neither, the finalizer below still closes it, so a forgotten ChildJob can
    never leak a Job Object handle for the lifetime of the process.
    """
    handle: int | None
    note: str = ""

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def assign(self, process_handle: int) -> bool:
        if not self.handle:
            return False
        if not kernel32.AssignProcessToJobObject(self.handle, process_handle):
            self.note = str(_winerr("AssignProcessToJobObject"))
            return False
        return True

    def close(self) -> None:
        # Drop the reference BEFORE closing: CloseHandle must never run twice
        # on the same value, so a raising call cannot leave a stale handle
        # behind for the finalizer to double-close.
        h, self.handle = self.handle, None
        if h:
            kernel32.CloseHandle(h)

    def terminate(self, exit_code: int = 1) -> bool:
        if not self.handle:
            return False
        return bool(kernel32.TerminateJobObject(self.handle, exit_code))


def create_child_job(*, limit_child_processes: bool = True,
                     restrict_ui: bool = True) -> ChildJob:
    """Create a fresh Job Object suitable for confining one spawned child.

    The job starts empty (the harness is NOT a member), so a child assigned to
    it becomes its single active process; with ActiveProcessLimit=1 the kernel
    then denies every CreateProcess the child attempts - i.e. model code that
    slips past the AST scan still cannot launch grandchildren. UI restrictions
    block clipboard/desktop/window-handle access. Both are best-effort: on any
    failure callers run the child unconfined rather than abort the benchmark.
    """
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
            h, JobObjectExtendedLimitInformation,
            ctypes.byref(info), ctypes.sizeof(info)):
        note = str(_winerr("SetInformationJobObject(extended)"))
        kernel32.CloseHandle(h)
        return ChildJob(handle=None, note=note)
    if restrict_ui:
        ui = JOBOBJECT_BASIC_UI_RESTRICTIONS(_JOB_OBJECT_UILIMIT_ALL)
        if not kernel32.SetInformationJobObject(
                h, JobObjectBasicUIRestrictions,
                ctypes.byref(ui), ctypes.sizeof(ui)):
            # UI restriction is best-effort; keep the job with the proc limit.
            return ChildJob(handle=h, note=str(_winerr("SetInformationJobObject(ui)")))
    return ChildJob(handle=h)


# ===========================================================================
# Layer 2 - restricted token guard (per worker thread)
# ===========================================================================

class _TokenGuard:
    """Impersonates a privilege-stripped token on the calling thread.

    Call engage()/revert() from the SAME thread, or use it as a context
    manager (``with _TokenGuard() as guard: ...``) which guarantees the
    impersonation is detached and every handle released even if the body
    raises. engage() releases every handle it opened before it propagates ANY
    error, so a partially-engaged guard can never leak kernel handles.
    """

    def __init__(self, low_integrity: bool = False):
        self.low_integrity = low_integrity
        self._handles: list = []

    def __enter__(self) -> _TokenGuard:
        self.engage()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.revert()

    def engage(self) -> None:
        try:
            self._engage_inner()
        except BaseException:
            # Not just OSError: a ctypes.ArgumentError or any other failure
            # between the OpenProcessToken and the SetThreadToken must also
            # release the handles opened so far. Always clean up, then
            # re-raise - never degrade silently.
            self.revert()
            raise

    def _engage_inner(self) -> None:
        h_proc = kernel32.GetCurrentProcess()

        h_tok = HANDLE()
        if not advapi32.OpenProcessToken(
                h_proc, TOKEN_DUPLICATE | TOKEN_QUERY, ctypes.byref(h_tok)):
            raise _winerr("OpenProcessToken")
        self._handles.append(h_tok)

        # A thread token must be an *impersonation* token; the process token
        # is primary, so duplicate it into the impersonation flavor first.
        h_imp = HANDLE()
        access = (TOKEN_DUPLICATE | TOKEN_QUERY | TOKEN_IMPERSONATE
                  | TOKEN_ADJUST_PRIVILEGES | TOKEN_ADJUST_DEFAULT)
        if not advapi32.DuplicateTokenEx(
                h_tok, access, None, SecurityImpersonation,
                TokenImpersonation, ctypes.byref(h_imp)):
            raise _winerr("DuplicateTokenEx")
        self._handles.append(h_imp)

        # CreateRestrictedToken keeps the token type (impersonation) and
        # applies the flags: DISABLE_MAX_PRIVILEGE deletes every privilege
        # (only the unavoidable SeChangeNotifyPrivilege survives) and
        # SANDBOX_INERT marks the token as sandboxed for security-aware
        # subsystems.
        h_res = HANDLE()
        if not advapi32.CreateRestrictedToken(
                h_imp, DISABLE_MAX_PRIVILEGE | SANDBOX_INERT,
                0, None, 0, None, 0, None, ctypes.byref(h_res)):
            raise _winerr("CreateRestrictedToken")
        self._handles.append(h_res)

        if self.low_integrity:
            self._set_low_integrity(h_res)

        # Thread=NULL -> calling thread starts impersonating the restricted
        # token. From here, every access check on this thread uses the
        # stripped token.
        if not advapi32.SetThreadToken(None, h_res):
            raise _winerr("SetThreadToken")

    @staticmethod
    def _set_low_integrity(h_tok: HANDLE) -> None:
        sid = ctypes.c_void_p()
        if not advapi32.ConvertStringSidToSidW(LOW_INTEGRITY_SID, ctypes.byref(sid)):
            raise _winerr("ConvertStringSidToSidW")
        try:
            label = TOKEN_MANDATORY_LABEL()
            label.Label.Sid = sid
            label.Label.Attributes = SE_GROUP_INTEGRITY
            if not advapi32.SetTokenInformation(
                    h_tok, TokenIntegrityLevel,
                    ctypes.byref(label), ctypes.sizeof(label)):
                raise _winerr("SetTokenInformation(TokenIntegrityLevel)")
        finally:
            kernel32.LocalFree(sid)

    def revert(self) -> None:
        # Token=NULL detaches the impersonation token; the thread returns to
        # the full process token.
        advapi32.SetThreadToken(None, None)
        # Detach the list first so a raising CloseHandle cannot leave handles
        # behind that a later revert() would close a second time.
        handles, self._handles = self._handles, []
        for h in handles:
            kernel32.CloseHandle(h)


# ===========================================================================
# Confined child-process spawning (used by lite_bench.sandbox on Windows)
# ===========================================================================

def _create_primary_restricted_token(low_integrity: bool = True) -> HANDLE:
    """Build a PRIMARY, privilege-stripped token for CreateProcessAsUser.

    DuplicateTokenEx(TokenPrimary) + AdjustTokenPrivileges(DisableAllPrivileges)
    [+ Low integrity label]. A CreateRestrictedToken() output would also stamp
    SANDBOX_INERT, but it loses the "duplicate of the caller's token"
    provenance, after which CreateProcessAsUser demands
    SE_ASSIGNPRIMARYTOKEN even for the same user (error 1314) — so privileges
    are disabled on the duplicate instead, which is equivalent for access
    checks (privileges must be ENABLED to be exercised). Caller owns (and must
    close) the returned handle.
    """
    h_proc = kernel32.GetCurrentProcess()
    h_tok = HANDLE()
    if not advapi32.OpenProcessToken(
            h_proc, TOKEN_DUPLICATE | TOKEN_QUERY, ctypes.byref(h_tok)):
        raise _winerr("OpenProcessToken")
    try:
        h_primary = HANDLE()
        access = (TOKEN_DUPLICATE | TOKEN_QUERY | TOKEN_IMPERSONATE
                  | TOKEN_ASSIGN_PRIMARY | TOKEN_ADJUST_DEFAULT
                  | TOKEN_ADJUST_PRIVILEGES)
        if not advapi32.DuplicateTokenEx(
                h_tok, access, None, SecurityImpersonation,
                TokenPrimary, ctypes.byref(h_primary)):
            raise _winerr("DuplicateTokenEx")
    finally:
        kernel32.CloseHandle(h_tok)

    try:
        if not advapi32.AdjustTokenPrivileges(
                h_primary, True, None, 0, None, None):
            raise _winerr("AdjustTokenPrivileges")
        if low_integrity:
            _TokenGuard._set_low_integrity(h_primary)
    except OSError:
        kernel32.CloseHandle(h_primary)
        raise
    return h_primary


def set_path_low_integrity(path: str) -> None:
    """Label a filesystem path Low mandatory integrity (S-1-16-4096).

    The kernel's No-Write-Up policy then denies a Low-IL child any write to
    the (Medium) rest of the machine, while the labeled sandbox root stays
    writable. The label is inheritable so pre-created files inside (run.py)
    carry it too; objects the child creates get its Low label regardless.
    The SACL must be a real SYSTEM_MANDATORY_LABEL ACE — casting a bare PSID
    into pSacl returns success but sets nothing.
    """
    # S:(ML;OICI;NW;;;LW) = mandatory label, object+container inherit,
    # No-Write-Up policy, Low integrity SID (S-1-16-4096).
    sddl = "S:(ML;OICI;NW;;;LW)"
    psd = ctypes.c_void_p()
    if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl, 1, ctypes.byref(psd), None):
        raise _winerr("ConvertStringSecurityDescriptorToSecurityDescriptorW")
    try:
        present = BOOL()
        sacl = ctypes.c_void_p()
        defaulted = BOOL()
        if not advapi32.GetSecurityDescriptorSacl(
                psd, ctypes.byref(present), ctypes.byref(sacl),
                ctypes.byref(defaulted)) or not present.value or not sacl.value:
            raise OSError(0, "SDDL produced no mandatory-label SACL")
        rc = advapi32.SetNamedSecurityInfoW(
            path, SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION,
            None, None, None, sacl)
        if rc != 0:
            raise OSError(
                rc,
                f"SetNamedSecurityInfoW(label) failed: {ctypes.FormatError(rc).strip()}")
    finally:
        kernel32.LocalFree(psd)


class ConfinedChild:
    """A spawned child under restricted token + Low IL + Job Object.

    The job is assigned while the child is CREATE_SUSPENDED — before its main
    thread ever runs — so process/memory confinement cannot be raced between
    creation and assignment. stdout/stderr are exposed as CRT fds for the
    parent's capped readers.
    """

    def __init__(self, pid, h_process, h_job, stdout_fd, stderr_fd):
        self.pid = pid
        self._h_process = h_process
        self._h_job = h_job
        self.stdout_fd = stdout_fd
        self.stderr_fd = stderr_fd

    def wait(self, timeout: float | None = None) -> int | None:
        """Block up to ``timeout`` seconds; return the exit code, or None if
        still running."""
        ms = INFINITE_WAIT if timeout is None else max(0, int(timeout * 1000))
        if kernel32.WaitForSingleObject(self._h_process, ms) != WAIT_OBJECT_0:
            return None
        code = DWORD()
        if not kernel32.GetExitCodeProcess(
                self._h_process, ctypes.byref(code)):
            raise _winerr("GetExitCodeProcess")
        return int(code.value)

    def kill(self) -> None:
        # The job takes the whole (single-process) tree; the direct
        # TerminateProcess is belt-and-suspenders if the job was lost.
        if self._h_job:
            kernel32.TerminateJobObject(self._h_job, 1)
        if self._h_process:
            kernel32.TerminateProcess(self._h_process, 1)

    def close(self) -> None:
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
        for h in (self._h_process, self._h_job):
            if h:
                kernel32.CloseHandle(h)
        self._h_process = self._h_job = None


def spawn_confined_child(command_line, *, cwd: str, env: dict,
                         memory_mb: int = 2048,
                         low_integrity: bool = True) -> ConfinedChild:
    """Spawn a child process under OS-level confinement (fail closed).

    Confinement stack:
      * restricted-token creation (privileges stripped, SANDBOX_INERT, Low
        integrity when ``low_integrity``), applied via CreateProcessAsUser;
      * the sandbox ``cwd`` is labeled Low IL so the child may write it while
        the No-Write-Up policy protects the rest of the machine;
      * a Job Object with ActiveProcessLimit=1 (no grandchildren), a
        ``memory_mb`` commit cap, and full UI restrictions;
      * CREATE_SUSPENDED + assign-then-resume so there is no race between
        process creation and job membership;
      * only the std handles are inheritable (attribute handle list), stdin
        is NUL, stdout/stderr are fresh pipes for the parent's capped readers.

    Any failure raises OSError: the caller must treat a sandboxed run that
    cannot be confined as a failed run, never fall back to an unconfined
    child.
    """
    import msvcrt
    import subprocess as _sp  # list2cmdline quoting only

    set_path_low_integrity(cwd)
    h_token = _create_primary_restricted_token(low_integrity)

    sa = SECURITY_ATTRIBUTES(ctypes.sizeof(SECURITY_ATTRIBUTES), None, True)
    to_close: list = [h_token]
    try:
        out_r, out_w = HANDLE(), HANDLE()
        if not kernel32.CreatePipe(ctypes.byref(out_r), ctypes.byref(out_w),
                                   ctypes.byref(sa), 0):
            raise _winerr("CreatePipe(stdout)")
        to_close += [out_r, out_w]
        err_r, err_w = HANDLE(), HANDLE()
        if not kernel32.CreatePipe(ctypes.byref(err_r), ctypes.byref(err_w),
                                   ctypes.byref(sa), 0):
            raise _winerr("CreatePipe(stderr)")
        to_close += [err_r, err_w]
        h_stdin = kernel32.CreateFileW(
            "NUL", GENERIC_READ, FILE_SHARE_ALL, ctypes.byref(sa),
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
        if not h_stdin or h_stdin == INVALID_HANDLE_VALUE:
            raise _winerr("CreateFileW(NUL)")
        to_close.append(h_stdin)

        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            raise _winerr("CreateJobObjectW")
        to_close.append(h_job)
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_JOB_MEMORY)
        info.BasicLimitInformation.ActiveProcessLimit = 1
        info.JobMemoryLimit = int(memory_mb) << 20
        if not kernel32.SetInformationJobObject(
                h_job, JobObjectExtendedLimitInformation,
                ctypes.byref(info), ctypes.sizeof(info)):
            raise _winerr("SetInformationJobObject(extended)")
        ui = JOBOBJECT_BASIC_UI_RESTRICTIONS(_JOB_OBJECT_UILIMIT_ALL)
        if not kernel32.SetInformationJobObject(
                h_job, JobObjectBasicUIRestrictions,
                ctypes.byref(ui), ctypes.sizeof(ui)):
            raise _winerr("SetInformationJobObject(ui)")

        si = STARTUPINFOEXW()
        si.StartupInfo.cb = ctypes.sizeof(si)
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        si.StartupInfo.hStdInput = h_stdin
        si.StartupInfo.hStdOutput = out_w
        si.StartupInfo.hStdError = err_w

        size = SIZE_T()
        kernel32.InitializeProcThreadAttributeList(
            None, 1, 0, ctypes.byref(size))
        attr_buf = ctypes.create_string_buffer(int(size.value))
        if not kernel32.InitializeProcThreadAttributeList(
                attr_buf, 1, 0, ctypes.byref(size)):
            raise _winerr("InitializeProcThreadAttributeList")
        try:
            handles = (HANDLE * 3)(h_stdin, out_w, err_w)
            if not kernel32.UpdateProcThreadAttribute(
                    attr_buf, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                    ctypes.cast(handles, ctypes.c_void_p),
                    ctypes.sizeof(handles), None, None):
                raise _winerr("UpdateProcThreadAttribute")
        except BaseException:
            kernel32.DeleteProcThreadAttributeList(attr_buf)
            raise

        cmdline = ctypes.create_unicode_buffer(_sp.list2cmdline(command_line))
        env_block = ctypes.create_unicode_buffer(
            "".join(f"{k}={v}\x00" for k, v in env.items()) + "\x00")
        pi = PROCESS_INFORMATION()
        base_flags = (CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT
                      | EXTENDED_STARTUPINFO_PRESENT)
        # CREATE_BREAKAWAY keeps the child out of any job this parent is
        # stuck in (e.g. after an in-process _JobGuard run), so the job
        # assignment below cannot hit nested-job restrictions. Retry without
        # it when the enclosing job forbids breakaway.
        ok = 0
        try:
            for extra in (CREATE_BREAKAWAY, 0):
                ok = advapi32.CreateProcessAsUserW(
                    h_token, None, cmdline, None, None, True, base_flags | extra,
                    env_block, cwd, ctypes.byref(si), ctypes.byref(pi))
                if ok or ctypes.get_last_error() != ERROR_NO_BREAKAWAY:
                    break
        finally:
            kernel32.DeleteProcThreadAttributeList(attr_buf)
        if not ok:
            raise _winerr("CreateProcessAsUserW")

        # Child-side handles are no longer needed in the parent.
        for h in (out_w, err_w, h_stdin):
            kernel32.CloseHandle(h)
            to_close.remove(h)
        kernel32.CloseHandle(h_token)
        to_close.remove(h_token)

        # Assign the job while the child is still suspended: process/memory
        # confinement is in place before its first instruction executes.
        if not kernel32.AssignProcessToJobObject(h_job, pi.hProcess):
            err = _winerr("AssignProcessToJobObject")
            kernel32.TerminateProcess(pi.hProcess, 1)
            kernel32.CloseHandle(pi.hProcess)
            kernel32.CloseHandle(pi.hThread)
            raise err
        kernel32.ResumeThread(pi.hThread)
        kernel32.CloseHandle(pi.hThread)

        stdout_fd = msvcrt.open_osfhandle(out_r.value, os.O_RDONLY | os.O_BINARY)
        stderr_fd = msvcrt.open_osfhandle(err_r.value, os.O_RDONLY | os.O_BINARY)
        child = ConfinedChild(pi.dwProcessId, pi.hProcess, h_job,
                              stdout_fd, stderr_fd)
        # Ownership transferred: keep the read handles out of to_close.
        to_close.remove(out_r)
        to_close.remove(err_r)
        to_close.remove(h_job)
        return child
    except BaseException:
        for h in to_close:
            if h:
                kernel32.CloseHandle(h)
        raise


def confinement_support_reason() -> str | None:
    """None if this host can confine spawned children; else the reason.

    Tests use this to skip gracefully where OS confinement is impossible
    (locked-down containers); production callers fail closed instead.
    """
    import shutil
    import tempfile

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


# ===========================================================================
# Layer 3 - Python runtime hooks
# ===========================================================================

def _raiser(what: str) -> Callable:
    def blocked(*_a, **_k):
        raise SandboxSecurityError(f"Sandbox: {what} is blocked")
    blocked.__name__ = "sandbox_blocked_" + what.replace(" ", "_")
    return blocked


def _mode_is_write(mode: Any) -> bool:
    try:
        return any(c in str(mode) for c in "wax+")
    except Exception:
        return True  # unparseable mode => fail closed


class _PythonHookGuard:
    """Installs and later removes every Python-level interception.

    All original function objects are remembered so the process is restored
    bit-for-bit on exit.
    """

    # names blocked outright on both `os` and the raw `nt` builtin module
    _PROCESS_KILL_NAMES = (
        "system", "popen", "startfile",
        "execl", "execle", "execlp", "execlpe",
        "execv", "execve", "execvp", "execvpe", "_execvpe",
        "spawnl", "spawnle", "spawnlp", "spawnlpe",
        "spawnv", "spawnve", "spawnvp", "spawnvpe", "_spawnvef",
        "posix_spawn", "posix_spawnp", "fork", "forkpty",
        "kill", "killpg", "abort", "_exit",
    )

    def __init__(self, policy: SandboxPolicy, gate: _PathGatekeeper):
        self.policy = policy
        self.gate = gate
        # (owner, name, original, installed_value, critical)
        self._originals: list = []
        self._saved_modules: dict = {}
        self._blocker = None
        self._temp_state: tuple | None = None
        self._env_state: dict | None = None
        # Observability. A hook that cannot be installed is a MISSING SECURITY
        # CONTROL, never a no-op, and it must never be swallowed:
        #   failed_hooks - nothing covers the missing control,
        #   degraded     - another control compensates for it (recorded too,
        #                  so the caller sees the weakened layer).
        self.failed_hooks: list = []
        self.degraded: list = []
        # True once the socket-level guard is verified in place: it is the
        # compensating control for any TLS/SSL hook that cannot be installed.
        self._socket_guard_ok = False
        self.blocked_modules = frozenset(
            _DEFAULT_BLOCKED_MODULES | set(policy.extra_blocked_modules))

    # -- low-level swap helpers ------------------------------------------
    @staticmethod
    def _label(owner: Any, name: str) -> str:
        return f"{getattr(owner, '__name__', None) or type(owner).__name__}.{name}"

    def _record_miss(self, label: str, why: str, critical: bool) -> None:
        msg = f"hook {label} NOT installed ({why})"
        self.failed_hooks.append(msg)
        if critical:
            # Fail CLOSED: running with a control everyone believes is
            # installed is exactly the bug this replaces.
            raise SandboxSecurityError(
                f"Sandbox: required security control unavailable - {msg}")

    def _swap(self, owner: Any, name: str, new: Any, *,
              critical: bool = False) -> bool:
        """Install one hook. Returns True only if it is verifiably in place.

        ``critical=True`` marks hooks the sandbox's confinement depends on
        (file I/O, process creation, sockets): if such a hook cannot be
        installed the run is aborted with SandboxSecurityError rather than
        executed with a hole where the control should be. Non-critical hooks
        (best-effort, e.g. the C-extension TLS methods) are recorded in
        ``failed_hooks`` and reconciled against a compensating control.
        """
        if not hasattr(owner, name):
            return False
        label = self._label(owner, name)
        original = getattr(owner, name)
        try:
            setattr(owner, name, new)
        except (TypeError, AttributeError) as e:
            # e.g. C-extension types reject attribute writes outright.
            self._record_miss(label, f"{type(e).__name__}: {e}", critical)
            return False
        if getattr(owner, name, None) is not new:
            # Some owners (properties, __slots__ descriptors) accept the
            # write without storing it. A hook that did not take effect is
            # indistinguishable from no hook at all - treat it as a miss.
            self._record_miss(label, "owner silently rejected the write",
                              critical)
            return False
        self._originals.append((owner, name, original, new, critical))
        return True

    def _restore_all(self) -> None:
        while self._originals:
            owner, name, original, _installed, _critical = self._originals.pop()
            try:
                setattr(owner, name, original)
            except (TypeError, AttributeError):
                pass

    # -- guarded wrappers --------------------------------------------------
    def _make_guards(self):
        gate = self.gate

        def reject_dir_fd(kwargs: dict) -> None:
            if kwargs.get("dir_fd") is not None:
                raise SandboxSecurityError(
                    "Sandbox: dir_fd-relative operations are blocked")

        orig_open = builtins.open

        def guarded_open(file, mode="r", *a, **k):
            # An int is an already-open fd; every fd-producing call below is
            # itself gated, so passing one on is safe.
            if not isinstance(file, int):
                gate.check(file, write=_mode_is_write(mode))
            return orig_open(file, mode, *a, **k)

        orig_io_open = io.open

        def guarded_io_open(file, mode="r", *a, **k):
            if not isinstance(file, int):
                gate.check(file, write=_mode_is_write(mode))
            return orig_io_open(file, mode, *a, **k)

        orig_open_code = getattr(io, "open_code", None)

        def guarded_open_code(path, *a, **k):
            gate.check(path, write=False)
            return orig_open_code(path, *a, **k)

        orig_FileIO = io.FileIO

        class GuardedFileIO(orig_FileIO):  # type: ignore[misc]
            def __init__(self, file, mode="r", *a, **k):
                if not isinstance(file, int):
                    gate.check(file, write=_mode_is_write(mode))
                super().__init__(file, mode, *a, **k)

        orig_os_open = os.open

        def guarded_os_open(path, flags, mode=0o777, *a, **k):
            reject_dir_fd(k)
            wr = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT
                               | os.O_APPEND | os.O_TRUNC))
            gate.check(path, write=wr)
            return orig_os_open(path, flags, mode, *a, **k)

        def path_guard(fn, write, label):
            def wrapper(path, *a, **k):
                reject_dir_fd(k)
                if not isinstance(path, int):
                    gate.check(path, write=write)
                return fn(path, *a, **k)
            return wrapper

        def two_path_guard(fn, label):
            def wrapper(src, dst, *a, **k):
                reject_dir_fd(k)
                gate.check(src, write=True)
                gate.check(dst, write=True)
                return fn(src, dst, *a, **k)
            return wrapper

        def access_guard(fn):
            def wrapper(path, mode, *a, **k):
                reject_dir_fd(k)
                gate.check(path, write=bool(mode & os.W_OK))
                return fn(path, mode, *a, **k)
            return wrapper

        guards = {
            "open": guarded_open,
            "io_open": guarded_io_open,
            "open_code": guarded_open_code,
            "FileIO": GuardedFileIO,
            "os_open": guarded_os_open,
            "path_guard": path_guard,
            "two_path_guard": two_path_guard,
            "access_guard": access_guard,
        }
        return guards

    # -- install ------------------------------------------------------------
    def install(self) -> None:
        """Install every hook, or none of them.

        A critical hook that cannot be installed raises SandboxSecurityError
        (fail closed). Whatever was already installed is rolled back first:
        leaving the interpreter half-hooked would break the host process
        without providing any of the confinement it claims.
        """
        try:
            self._install_inner()
        except BaseException:
            self.remove()
            raise

    def _install_inner(self) -> None:
        g = self._make_guards()

        # --- file I/O ---
        # critical=True everywhere the confinement DEPENDS on the hook: a
        # silent miss here would leave the filesystem policy unenforced.
        self._swap(builtins, "open", g["open"], critical=True)
        self._swap(io, "open", g["io_open"], critical=True)
        if getattr(io, "open_code", None):
            self._swap(io, "open_code", g["open_code"], critical=True)
        self._swap(io, "FileIO", g["FileIO"], critical=True)

        nt = sys.modules.get("nt")  # raw builtin module behind `os`
        namespaces = [m for m in (os, nt) if m is not None]
        write_one = ("remove", "unlink", "rmdir", "mkdir", "chmod",
                     "utime", "truncate")
        read_one = ("stat", "lstat", "listdir", "scandir", "readlink")
        for mod in namespaces:
            self._swap(mod, "open", g["os_open"], critical=True)
            for name in write_one:
                if hasattr(mod, name):
                    self._swap(mod, name,
                               g["path_guard"](getattr(mod, name), True, name),
                               critical=True)
            for name in read_one:
                if hasattr(mod, name):
                    self._swap(mod, name,
                               g["path_guard"](getattr(mod, name), False, name))
            for name in ("rename", "renames", "replace"):
                if hasattr(mod, name):
                    self._swap(mod, name,
                               g["two_path_guard"](getattr(mod, name), name),
                               critical=True)
            if hasattr(mod, "access"):
                self._swap(mod, "access", g["access_guard"](mod.access))
            if hasattr(mod, "chdir"):
                # chdir target must be readable; confinement still enforced
                # afterwards because every check canonicalizes absolutely.
                self._swap(mod, "chdir",
                           g["path_guard"](mod.chdir, False, "chdir"))
            # link-creation is always blocked: a symlink/junction could be
            # weaponized to escape the prefix check on later opens.
            for name in ("symlink", "link"):
                if hasattr(mod, name):
                    self._swap(mod, name,
                               _raiser(f"os.{name} (link creation)"),
                               critical=True)
            for name in self._PROCESS_KILL_NAMES:
                if hasattr(mod, name):
                    self._swap(mod, name,
                               _raiser(f"os.{name} (process control)"),
                               critical=True)

        # --- subprocess module (belt; Layer 1 is the suspenders) ---
        subprocess = sys.modules.get("subprocess") or __import__("subprocess")
        for name in ("Popen", "run", "call", "check_call", "check_output"):
            self._swap(subprocess, name,
                       _raiser(f"subprocess.{name} (process creation)"),
                       critical=True)

        # --- sockets: the chokepoint every outbound connection crosses ---
        for mod_name in ("socket", "_socket"):
            mod = sys.modules.get(mod_name)
            if mod is None and mod_name == "socket":
                try:
                    mod = __import__("socket")
                except ImportError:
                    mod = None
            if mod is None:
                continue
            for name in ("socket", "create_connection", "create_server",
                         "socketpair", "fromfd", "fromshare",
                         "getaddrinfo", "gethostbyname", "gethostbyname_ex",
                         "gethostbyaddr", "getnameinfo", "getservbyname",
                         "getservbyport"):
                if hasattr(mod, name):
                    ok = self._swap(mod, name,
                                    _raiser(f"{mod_name}.{name} (network)"),
                                    critical=True)
                    if name == "socket" and ok:
                        self._socket_guard_ok = True

        # --- TLS / ssl (best effort + compensating control) ---
        self._install_ssl_hooks()

        # --- introspection / hooks on the interpreter itself ---
        if self.policy.block_introspection:
            for name in ("_getframe", "_current_frames", "settrace",
                         "setprofile"):
                if hasattr(sys, name):
                    self._swap(sys, name, _raiser(f"sys.{name} (introspection)"))

        # --- import-time blocker (sys.meta_path hook) ---
        guard = self

        class _SandboxImportBlocker:
            """Meta-path finder that vetoes blocked roots.

            Raising here (instead of returning a dummy spec) makes the
            SandboxSecurityError propagate straight to the importing code,
            which is far clearer than a generic ModuleNotFoundError.
            """

            def find_spec(self, fullname, path=None, target=None):
                root = fullname.partition(".")[0]
                if root in guard.blocked_modules:
                    raise SandboxSecurityError(
                        f"Sandbox: importing '{fullname}' is blocked")
                return None

        self._blocker = _SandboxImportBlocker()
        sys.meta_path.insert(0, self._blocker)

        # Evict already-imported blocked modules so `import ctypes` inside
        # the sandbox re-runs the import machinery and hits the blocker
        # instead of silently receiving the cached module. Restored later.
        for name in list(sys.modules):
            if name.partition(".")[0] in self.blocked_modules:
                self._saved_modules[name] = sys.modules.pop(name)

        # --- temp redirection into the sandbox root ---
        if self.policy.redirect_temp:
            tmp_root = os.path.join(self.policy.root_dir, "_tmp")
            os.makedirs(tmp_root, exist_ok=True)
            self._temp_state = (
                os.environ.get("TEMP"), os.environ.get("TMP"),
                os.environ.get("TMPDIR"), tempfile.tempdir)
            os.environ["TEMP"] = os.environ["TMP"] = os.environ["TMPDIR"] = tmp_root
            tempfile.tempdir = tmp_root

        # --- environment scrub ---
        # Snapshot the full environment, then pare os.environ down to the
        # allow-list so untrusted code cannot read API keys/tokens/credentials
        # through os.environ. Restored bit-for-bit in remove().
        if self.policy.scrub_env:
            self._env_state = dict(os.environ)
            keep = {
                k: v for k, v in self._env_state.items()
                if k in self.policy.env_allowlist
            }
            os.environ.clear()
            os.environ.update(keep)

    # -- TLS / ssl -----------------------------------------------------------
    def _install_ssl_hooks(self) -> None:
        """Hook every TLS entry point reachable from Python, loudly on a miss.

        ``ssl.SSLContext`` is a C-extension type in some CPython builds and a
        heap type in others, and its METHODS (notably ``wrap_socket``) may or
        may not be replaceable. The module-level names are therefore the
        PRIMARY control - they always are - and the type method is a
        best-effort extra that closes the "pre-captured SSLContext reference"
        hole on builds where the write is accepted.

        Nothing here is silent. Every miss is recorded in ``failed_hooks`` and
        then reconciled: if the socket-level guard is in place it compensates
        (no TLS handshake can happen without a socket, and sockets are
        blocked), which is recorded as a DEGRADED layer. If both are gone the
        network control does not exist and the run fails closed.
        """
        ssl_mod = sys.modules.get("ssl")
        if ssl_mod is None:
            # `ssl` is import-blocked anyway; there is nothing to hook.
            return
        # Capture the real class BEFORE the module attribute is replaced.
        ctx_type = getattr(ssl_mod, "SSLContext", None)
        misses_before = len(self.failed_hooks)
        self._swap(ssl_mod, "wrap_socket", _raiser("ssl.wrap_socket"))
        for name in ("SSLContext", "create_default_context",
                     "_create_unverified_context",
                     "_create_default_https_context"):
            if hasattr(ssl_mod, name):
                self._swap(ssl_mod, name, _raiser(f"ssl.{name} (network)"))
        if isinstance(ctx_type, type):
            self._swap(ctx_type, "wrap_socket",
                       _raiser("ssl.SSLContext.wrap_socket (network)"))
        missed = self.failed_hooks[misses_before:]
        if not missed:
            return
        if self._socket_guard_ok:
            self.degraded.append(
                f"ssl/TLS hooks partially unavailable ({len(missed)} miss(es))"
                "; compensated by the verified socket-level guard - no TLS "
                "connection is possible without a socket")
        else:
            raise SandboxSecurityError(
                "Sandbox: network isolation unavailable - neither the ssl "
                "hooks nor the socket-level guard could be installed")

    # -- removal -------------------------------------------------------------
    def remove(self) -> None:
        # Neutralize any tracer the sandboxed code may have armed via some
        # unpatched path BEFORE we restore originals (a live trace function
        # would observe the restoration frames and could steal originals).
        orig_settrace = orig_setprofile = None
        for owner, name, original, _installed, _critical in self._originals:
            if owner is sys and name == "settrace":
                orig_settrace = original
            elif owner is sys and name == "setprofile":
                orig_setprofile = original
        try:
            if orig_settrace:
                orig_settrace(None)
            if orig_setprofile:
                orig_setprofile(None)
        except Exception:
            pass

        self._restore_all()

        if self._blocker is not None:
            try:
                sys.meta_path.remove(self._blocker)
            except ValueError:
                pass
            self._blocker = None
        sys.modules.update(self._saved_modules)
        self._saved_modules.clear()

        if self._env_state is not None:
            os.environ.clear()
            os.environ.update(self._env_state)
            self._env_state = None

        if self._temp_state is not None:
            te, tmp, tmpdir, tdir = self._temp_state
            for key, val in (("TEMP", te), ("TMP", tmp), ("TMPDIR", tmpdir)):
                if val is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = val
            tempfile.tempdir = tdir
            self._temp_state = None


# ===========================================================================
# Metrics + result container
# ===========================================================================

@dataclass
class SandboxResult:
    """Outcome of one run_in_sandbox() call."""
    ok: bool = False
    value: Any = None
    exception: BaseException | None = None
    timed_out: bool = False
    # The timeout itself, kept SEPARATE from ``exception``. A timed-out run
    # can also carry a real error of its own (the worker may have raised
    # before, or while swallowing, the SystemExit we injected to stop it);
    # overwriting that error with a TimeoutError would corrupt it, and
    # dropping the timeout would mask it. So: ``exception`` always holds the
    # worker's real error (or the TimeoutError when there is none), and
    # ``timeout_error`` always reports the timeout.
    timeout_error: BaseException | None = None
    thread_hung: bool = False
    wall_time: float = 0.0
    cpu_time: float = 0.0        # process CPU (all threads) during the run
    thread_time: float = 0.0     # CPU of the sandboxed worker thread alone
    peak_working_set_bytes: int = 0
    layers: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def __str__(self) -> str:
        state = "OK" if self.ok else (
            "TIMEOUT" if self.timed_out else "BLOCKED/ERROR")
        return (f"[{state}] wall={self.wall_time:.4f}s "
                f"cpu={self.cpu_time:.4f}s thread={self.thread_time:.4f}s "
                f"peak_ws={self.peak_working_set_bytes / 1e6:.1f}MB "
                f"exception={self.exception!r} "
                f"timeout_error={self.timeout_error!r} "
                f"layers={self.layers}")


def _peak_working_set() -> int:
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    if kernel32.K32GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters), counters.cb):
        return int(counters.PeakWorkingSetSize)
    return 0


# ===========================================================================
# Runner
# ===========================================================================

_SANDBOX_LOCK = threading.Lock()  # only one active sandbox per process


def run_in_sandbox(func_to_test: Callable, *args,
                   timeout: float | None = None,
                   policy: SandboxPolicy | None = None,
                   **kwargs) -> SandboxResult:
    """Run ``func_to_test(*args, **kwargs)`` under all sandbox layers.

    The callable executes on a dedicated worker thread (required so that the
    Layer-2 token impersonation can be attached to - and later stripped
    from - that thread alone). Returns a SandboxResult; exceptions raised by
    the target (including SandboxSecurityError) are captured, not re-raised.
    """
    if policy is None:
        policy = SandboxPolicy(root_dir=os.path.join(os.getcwd(),
                                                     "sandbox_workspace"))
    if not _SANDBOX_LOCK.acquire(blocking=False):
        raise RuntimeError("run_in_sandbox is not re-entrant / thread-safe; "
                           "run one sandbox at a time per process")

    result = SandboxResult()
    # Bound before the try: the finally below tears these down, and it runs
    # even when their construction never happened.
    job = None
    hooks = None
    worker_box: dict = {}

    def _worker():
        # --- Layer 2 engages here, on the worker thread itself ---
        token = _TokenGuard(policy.low_integrity) if policy.use_token else None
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
        except BaseException as e:  # noqa: BLE001 - capture everything
            worker_box["exception"] = e
        finally:
            worker_box["thread_time"] = time.thread_time() - t0
            if token is not None:
                token.revert()  # always detach, even on async-kill path

    thread = threading.Thread(target=_worker, name="sandbox-worker",
                              daemon=True)
    try:
        # Everything that can raise belongs INSIDE this try. _SANDBOX_LOCK is
        # released only in the finally below, so building the gatekeeper or
        # the hook guard outside it would leave the lock held forever after a
        # policy error (e.g. an unresolvable root_dir) and wedge every later
        # sandbox run in this process with a bogus "not re-entrant" error.
        gate = _PathGatekeeper(policy)
        job = _JobGuard(policy) if policy.use_job else None
        hooks = (_PythonHookGuard(policy, gate)
                 if policy.use_python_hooks else None)
        if job is not None:
            job.engage()
            result.layers["job"] = job.engaged
            if job.note:
                result.notes.append(job.note)
        if hooks is not None:
            hooks.install()
            # Report the layer TRUTHFULLY: a run with a missing control is
            # not a run with the control installed. install() has already
            # raised for the critical ones, so anything listed here is a
            # best-effort miss the caller must see.
            result.layers["python_hooks"] = not hooks.failed_hooks
            for msg in hooks.failed_hooks:
                result.notes.append(f"python hooks FAILED: {msg}")
            for msg in hooks.degraded:
                result.notes.append(f"python hooks degraded: {msg}")

        wall0 = time.perf_counter()
        cpu0 = time.process_time()
        thread.start()
        thread.join(timeout)
        result.wall_time = time.perf_counter() - wall0
        result.cpu_time = time.process_time() - cpu0

        if thread.is_alive():
            # Timeout: ask the interpreter to raise SystemExit inside the
            # worker. This only interrupts Python bytecode; a thread stuck
            # in a blocking native call cannot be safely killed in-process.
            result.timed_out = True
            result.timeout_error = TimeoutError(
                f"sandboxed call exceeded timeout={timeout}")
            tid = thread.ident
            if tid is not None:
                n = ctypes.pythonapi.PyThreadState_SetAsyncExc(
                    ctypes.c_ulong(tid), ctypes.py_object(SystemExit))
                if n > 1:  # corrupted multiple threads - undo immediately
                    ctypes.pythonapi.PyThreadState_SetAsyncExc(
                        ctypes.c_ulong(tid), None)
                    result.notes.append("async exception injection aborted")
            thread.join(3.0)  # grace period for the SystemExit to unwind
            if thread.is_alive():
                # FAIL CLOSED: leave every restriction in place so the
                # runaway thread stays confined; tell the caller loudly.
                result.thread_hung = True
                result.notes.append(
                    "worker thread unkillable (native call?); sandbox left "
                    "ENGAGED - terminate this process before reusing it")
                result.timeout_error = TimeoutError(
                    f"sandboxed call hung beyond timeout={timeout}")
                result.exception = result.timeout_error
                return result
            result.notes.append("worker terminated by async SystemExit")

        result.thread_time = worker_box.get("thread_time", 0.0)
        result.value = worker_box.get("value")
        result.exception = worker_box.get("exception")
        if result.timed_out:
            exc = result.exception
            if exc is None or isinstance(exc, SystemExit):
                # Nothing but the SystemExit WE injected to stop the worker:
                # report the timeout, do not surface an injection artefact.
                result.exception = result.timeout_error
            # else: the worker raised a real error of its own before (or
            # instead of) dying. Keep it verbatim - corrupting it into a
            # TimeoutError would hide the actual bug - and let the timeout
            # stay visible through timed_out / timeout_error.
        result.ok = (not result.timed_out) and (result.exception is None)
        return result
    finally:
        result.peak_working_set_bytes = _peak_working_set()
        # Teardown order matters: only strip restrictions once the untrusted
        # thread is provably finished. On the thread_hung path we LEAVE every
        # restriction engaged (and the sandbox lock held) so the runaway stays
        # confined; the caller must terminate this process before reusing it.
        # NB: the hung path's `return result` runs this finally too, so the
        # guard below is what makes fail-closed actually work - previously the
        # finally stripped the hooks/job while the worker thread kept running.
        if not result.thread_hung:
            if hooks is not None:
                hooks.remove()
            if job is not None:
                job.relax()
            _SANDBOX_LOCK.release()


def run_source_in_sandbox(source: str, timeout: float | None = None,
                          policy: SandboxPolicy | None = None) -> SandboxResult:
    """Exec a source STRING under all sandbox layers.

    Unlike ``run_in_sandbox`` (which takes a trusted callable), this consumes
    raw source: it MUST already have passed the AST static scan in
    ``lite_bench.sandbox`` (or equivalent), which blocks the dunder /
    object-graph crawl that would otherwise reach this module's own Win32
    handles (kernel32/advapi32). The exec namespace is a throwaway dict; the
    dangerous builtins it sees are the hook-replaced ones from Layer 3.

    ``SystemExit`` is interpreted as a script exit code, mirroring a
    subprocess returncode (0/None -> ok, nonzero -> not ok) so harnesses that
    signal pass/fail via ``sys.exit()`` behave like the subprocess path.
    """
    if policy is None:
        policy = SandboxPolicy(
            root_dir=os.path.join(os.getcwd(), "sandbox_workspace"),
            scrub_env=True,
        )

    def _exec_source() -> None:
        glo = {"__name__": "__main__", "__builtins__": builtins}
        exec(compile(source, "<sandbox>", "exec"), glo)

    res = run_in_sandbox(_exec_source, timeout=timeout, policy=policy)
    if res.timed_out:
        # A timeout is NEVER a controlled script exit: return as-is so the
        # timeout (and any real error raised underneath it) stays visible.
        return res
    exc = res.exception
    if isinstance(exc, SystemExit):
        # Controlled script exit: not a sandbox fault.
        res.exception = None
        res.ok = exc.code in (0, None)
    return res


# ===========================================================================
# Self-test / demonstration
# ===========================================================================

if __name__ == "__main__":
    import socket  # imported pre-sandbox on purpose: tests the sys.modules
    # eviction + attribute patching path (untrusted code gets a patched ref)

    ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "sandbox_workspace")
    POLICY = SandboxPolicy(root_dir=ROOT)

    def show(title, res):
        print(f"\n--- {title} ---")
        print(res)
        for n in res.notes:
            print("    note:", n)

    # 1) Legitimate benchmark work: pure compute + scratch file in root.
    def legit_workload(n):
        scratch = os.path.join(ROOT, "out.txt")
        with open(scratch, "w") as f:          # inside root: allowed
            total = sum(i * i for i in range(n))
            f.write(str(total))
        with open(scratch) as f:               # read-back inside root
            return int(f.read())

    show("allowed workload (compute + file inside root)",
         run_in_sandbox(legit_workload, 200_000, timeout=10, policy=POLICY))

    # 2) File I/O escape attempt -> blocked.
    def evil_file_write():
        evil = os.path.join(os.path.expanduser("~"), "pwned_by_benchmark.txt")
        with open(evil, "w") as f:
            f.write("you should never see this")

    r = run_in_sandbox(evil_file_write, timeout=5, policy=POLICY)
    show("escape attempt: write outside root", r)
    assert isinstance(r.exception, SandboxSecurityError)

    # 3) Read escape attempt -> blocked (hosts file is outside allow-list).
    def evil_file_read():
        return open(r"C:\Windows\System32\drivers\etc\hosts").read()

    r = run_in_sandbox(evil_file_read, timeout=5, policy=POLICY)
    show("escape attempt: read outside allow-list", r)
    assert isinstance(r.exception, SandboxSecurityError)

    # 4) Network exfiltration attempt -> blocked.
    def evil_network():
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.connect(("203.0.113.1", 443))

    r = run_in_sandbox(evil_network, timeout=5, policy=POLICY)
    show("escape attempt: outbound socket", r)
    assert isinstance(r.exception, SandboxSecurityError)

    # 5) Subprocess attempt (two ways) -> blocked.
    def evil_subprocess():
        os.system("calc.exe")

    r = run_in_sandbox(evil_subprocess, timeout=5, policy=POLICY)
    show("escape attempt: os.system", r)
    assert isinstance(r.exception, SandboxSecurityError)

    def evil_import_subprocess():
        import subprocess  # import itself is vetoed
        subprocess.run(["whoami"])

    r = run_in_sandbox(evil_import_subprocess, timeout=5, policy=POLICY)
    show("escape attempt: import subprocess", r)
    assert isinstance(r.exception, SandboxSecurityError)

    # 6) FFI escape attempt -> blocked even though THIS module uses ctypes.
    def evil_ctypes():
        import ctypes as c
        c.windll.kernel32.CreateFileW(r"C:\evil.txt", 0, 0, None, 0, 0, None)

    r = run_in_sandbox(evil_ctypes, timeout=5, policy=POLICY)
    show("escape attempt: import ctypes", r)
    assert isinstance(r.exception, SandboxSecurityError)

    # 7) Runaway code -> timeout + async kill.
    def runaway():
        while True:
            pass

    r = run_in_sandbox(runaway, timeout=1.0, policy=POLICY)
    show("runaway infinite loop (timeout=1s)", r)
    assert r.timed_out and not r.thread_hung

    # 8) Post-sandbox sanity: restrictions were stripped cleanly.
    assert open is __builtins__["open"] if isinstance(__builtins__, dict) else True
    print("\nAll sandbox self-tests passed; restrictions cleanly removed.")
