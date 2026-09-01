"""Windows sandbox facade re-exporting confinement primitives and self-test harness."""

from __future__ import annotations

import os

if os.name != "nt":
    raise RuntimeError("windows_sandbox requires a Windows host")

from lite_bench.sandbox.base import (
    ExecutionResult,
    SandboxPolicy,
    SandboxResult,
    SandboxSecurityError,
    SandboxViolation,
)
from lite_bench.sandbox.runner import (
    _peak_working_set,
    run_in_sandbox,
    run_source_in_sandbox,
)
from lite_bench.sandbox.windows_confinement import (
    CREATE_BREAKAWAY,
    CREATE_SUSPENDED,
    CREATE_UNICODE_ENVIRONMENT,
    ERROR_NO_BREAKAWAY,
    EXTENDED_STARTUPINFO_PRESENT,
    FILE_ATTRIBUTE_NORMAL,
    FILE_SHARE_ALL,
    GENERIC_READ,
    INFINITE_WAIT,
    INVALID_HANDLE_VALUE,
    OPEN_EXISTING,
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
    PROCESS_INFORMATION,
    STARTF_USESTDHANDLES,
    STARTUPINFOEXW,
    STARTUPINFOW,
    STILL_ACTIVE,
    WAIT_OBJECT_0,
    WAIT_TIMEOUT_,
    ConfinedChild,
    diagnose_confinement_failure,
    is_confinement_supported,
)
from lite_bench.sandbox.windows_confinement import (
    confinement_support_reason_windows as confinement_support_reason,
)
from lite_bench.sandbox.windows_confinement import (
    spawn_confined_child_windows as spawn_confined_child,
)
from lite_bench.sandbox.windows_hooks import (
    _DEFAULT_BLOCKED_MODULES,
    LABEL_SECURITY_INFORMATION,
    SE_FILE_OBJECT,
    _mode_is_write,
    _PathGatekeeper,
    _PythonHookGuard,
    _raiser,
    _winerr,
    advapi32,
    kernel32,
    set_path_low_integrity,
)
from lite_bench.sandbox.windows_job import (
    _JOB_OBJECT_UILIMIT_ALL,
    _JOB_STATE,
    _SANDBOX_LOCK,
    BOOL,
    DWORD,
    HANDLE,
    IO_COUNTERS,
    JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
    JOB_OBJECT_LIMIT_BREAKAWAY_OK,
    JOB_OBJECT_LIMIT_JOB_MEMORY,
    JOB_OBJECT_LIMIT_JOB_TIME,
    JOB_OBJECT_LIMIT_PROCESS_MEMORY,
    JOB_OBJECT_LIMIT_PROCESS_TIME,
    JOB_OBJECT_UILIMIT_DESKTOP,
    JOB_OBJECT_UILIMIT_DISPLAYSETTINGS,
    JOB_OBJECT_UILIMIT_EXITWINDOWS,
    JOB_OBJECT_UILIMIT_GLOBALATOMS,
    JOB_OBJECT_UILIMIT_HANDLES,
    JOB_OBJECT_UILIMIT_READCLIPBOARD,
    JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS,
    JOB_OBJECT_UILIMIT_WRITECLIPBOARD,
    JOBOBJECT_BASIC_LIMIT_INFORMATION,
    JOBOBJECT_BASIC_UI_RESTRICTIONS,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
    SIZE_T,
    ChildJob,
    JobObjectBasicLimitInformation,
    JobObjectBasicUIRestrictions,
    JobObjectExtendedLimitInformation,
    _JobGuard,
    create_child_job,
)
from lite_bench.sandbox.windows_token import (
    DISABLE_MAX_PRIVILEGE,
    LOW_INTEGRITY_SID,
    SANDBOX_INERT,
    SE_GROUP_INTEGRITY,
    SECURITY_ATTRIBUTES,
    SID_AND_ATTRIBUTES,
    TOKEN_ADJUST_DEFAULT,
    TOKEN_ADJUST_PRIVILEGES,
    TOKEN_ASSIGN_PRIMARY,
    TOKEN_DUPLICATE,
    TOKEN_IMPERSONATE,
    TOKEN_MANDATORY_LABEL,
    TOKEN_QUERY,
    SecurityImpersonation,
    TokenImpersonation,
    TokenIntegrityLevel,
    TokenPrimary,
    _create_primary_restricted_token,
    _TokenGuard,
)

__all__ = [
    "BOOL",
    "CREATE_BREAKAWAY",
    "CREATE_SUSPENDED",
    "CREATE_UNICODE_ENVIRONMENT",
    "ChildJob",
    "ConfinedChild",
    "DISABLE_MAX_PRIVILEGE",
    "DWORD",
    "ERROR_NO_BREAKAWAY",
    "EXTENDED_STARTUPINFO_PRESENT",
    "ExecutionResult",
    "FILE_ATTRIBUTE_NORMAL",
    "FILE_SHARE_ALL",
    "GENERIC_READ",
    "HANDLE",
    "INFINITE_WAIT",
    "INVALID_HANDLE_VALUE",
    "IO_COUNTERS",
    "JOBOBJECT_BASIC_LIMIT_INFORMATION",
    "JOBOBJECT_BASIC_UI_RESTRICTIONS",
    "JOBOBJECT_EXTENDED_LIMIT_INFORMATION",
    "JOB_OBJECT_LIMIT_ACTIVE_PROCESS",
    "JOB_OBJECT_LIMIT_BREAKAWAY_OK",
    "JOB_OBJECT_LIMIT_JOB_MEMORY",
    "JOB_OBJECT_LIMIT_JOB_TIME",
    "JOB_OBJECT_LIMIT_PROCESS_MEMORY",
    "JOB_OBJECT_LIMIT_PROCESS_TIME",
    "JOB_OBJECT_UILIMIT_DESKTOP",
    "JOB_OBJECT_UILIMIT_DISPLAYSETTINGS",
    "JOB_OBJECT_UILIMIT_EXITWINDOWS",
    "JOB_OBJECT_UILIMIT_GLOBALATOMS",
    "JOB_OBJECT_UILIMIT_HANDLES",
    "JOB_OBJECT_UILIMIT_READCLIPBOARD",
    "JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS",
    "JOB_OBJECT_UILIMIT_WRITECLIPBOARD",
    "JobObjectBasicLimitInformation",
    "JobObjectBasicUIRestrictions",
    "JobObjectExtendedLimitInformation",
    "LABEL_SECURITY_INFORMATION",
    "LOW_INTEGRITY_SID",
    "OPEN_EXISTING",
    "PROCESS_INFORMATION",
    "PROCESS_MEMORY_COUNTERS",
    "PROC_THREAD_ATTRIBUTE_HANDLE_LIST",
    "SANDBOX_INERT",
    "SECURITY_ATTRIBUTES",
    "SE_FILE_OBJECT",
    "SE_GROUP_INTEGRITY",
    "SID_AND_ATTRIBUTES",
    "SIZE_T",
    "STARTF_USESTDHANDLES",
    "STARTUPINFOEXW",
    "STARTUPINFOW",
    "STILL_ACTIVE",
    "SandboxPolicy",
    "SandboxResult",
    "SandboxSecurityError",
    "SandboxViolation",
    "SecurityImpersonation",
    "TOKEN_ADJUST_DEFAULT",
    "TOKEN_ADJUST_PRIVILEGES",
    "TOKEN_ASSIGN_PRIMARY",
    "TOKEN_DUPLICATE",
    "TOKEN_IMPERSONATE",
    "TOKEN_MANDATORY_LABEL",
    "TOKEN_QUERY",
    "TokenImpersonation",
    "TokenIntegrityLevel",
    "TokenPrimary",
    "WAIT_OBJECT_0",
    "WAIT_TIMEOUT_",
    "_DEFAULT_BLOCKED_MODULES",
    "_JOB_OBJECT_UILIMIT_ALL",
    "_JOB_STATE",
    "_JobGuard",
    "_PathGatekeeper",
    "_PythonHookGuard",
    "_SANDBOX_LOCK",
    "_TokenGuard",
    "_create_primary_restricted_token",
    "_mode_is_write",
    "_peak_working_set",
    "_raiser",
    "_winerr",
    "advapi32",
    "confinement_support_reason",
    "create_child_job",
    "diagnose_confinement_failure",
    "is_confinement_supported",
    "kernel32",
    "run_in_sandbox",
    "run_source_in_sandbox",
    "set_path_low_integrity",
    "spawn_confined_child",
]

if __name__ == "__main__":
    import socket

    ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sandbox_workspace")
    POLICY = SandboxPolicy(sandbox_root=ROOT)
    POLICY.root_dir = ROOT

    def show(title: str, res: SandboxResult) -> None:
        print(f"\n--- {title} ---")
        print(res)
        for n in res.notes:
            print("    note:", n)

    def legit_workload(n: int) -> int:
        scratch = os.path.join(ROOT, "out.txt")
        with open(scratch, "w") as f:
            total = sum(i * i for i in range(n))
            f.write(str(total))
        with open(scratch) as f:
            return int(f.read())

    show("allowed workload (compute + file inside root)",
         run_in_sandbox(legit_workload, 200_000, timeout=10, policy=POLICY))

    def evil_file_write():
        evil = os.path.join(os.path.expanduser("~"), "pwned_by_benchmark.txt")
        with open(evil, "w") as f:
            f.write("you should never see this")

    r = run_in_sandbox(evil_file_write, timeout=5, policy=POLICY)
    show("escape attempt: write outside root", r)
    assert isinstance(r.exception, SandboxSecurityError)

    def evil_file_read():
        return open(r"C:\Windows\System32\drivers\etc\hosts").read()

    r = run_in_sandbox(evil_file_read, timeout=5, policy=POLICY)
    show("escape attempt: read outside allow-list", r)
    assert isinstance(r.exception, SandboxSecurityError)

    def evil_network():
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.connect(("203.0.113.1", 443))

    r = run_in_sandbox(evil_network, timeout=5, policy=POLICY)
    show("escape attempt: outbound socket", r)
    assert isinstance(r.exception, SandboxSecurityError)

    def evil_subprocess():
        os.system("calc.exe")

    r = run_in_sandbox(evil_subprocess, timeout=5, policy=POLICY)
    show("escape attempt: os.system", r)
    assert isinstance(r.exception, SandboxSecurityError)

    def evil_import_subprocess():
        import subprocess
        subprocess.run(["whoami"])

    r = run_in_sandbox(evil_import_subprocess, timeout=5, policy=POLICY)
    show("escape attempt: import subprocess", r)
    assert isinstance(r.exception, SandboxSecurityError)

    def evil_ctypes():
        import ctypes as c
        c.windll.kernel32.CreateFileW(r"C:\evil.txt", 0, 0, None, 0, 0, None)

    r = run_in_sandbox(evil_ctypes, timeout=5, policy=POLICY)
    show("escape attempt: import ctypes", r)
    assert isinstance(r.exception, SandboxSecurityError)

    def runaway():
        while True:
            pass

    r = run_in_sandbox(runaway, timeout=1.0, policy=POLICY)
    show("runaway infinite loop (timeout=1s)", r)
    assert r.timed_out and not getattr(r, "thread_hung", False)

    assert open is __builtins__["open"] if isinstance(__builtins__, dict) else True
    print("\nAll sandbox self-tests passed; restrictions cleanly removed.")
