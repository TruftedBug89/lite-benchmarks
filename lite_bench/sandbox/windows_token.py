"""Windows Token and Low-IL security management."""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from typing import Any

if sys.platform == "win32":
    kernel32 = ctypes.windll.kernel32
    advapi32 = ctypes.windll.advapi32
else:
    kernel32 = None  # type: ignore[assignment]
    advapi32 = None  # type: ignore[assignment]

HANDLE = wintypes.HANDLE
DWORD = wintypes.DWORD
BOOL = wintypes.BOOL

TOKEN_DUPLICATE = 0x0002
TOKEN_IMPERSONATE = 0x0004
TOKEN_QUERY = 0x0008
TOKEN_ADJUST_PRIVILEGES = 0x0020
TOKEN_ADJUST_DEFAULT = 0x0080
TOKEN_ASSIGN_PRIMARY = 0x0001

DISABLE_MAX_PRIVILEGE = 0x1
SANDBOX_INERT = 0x2

SecurityImpersonation = 2
TokenImpersonation = 2
TokenPrimary = 1

TokenIntegrityLevel = 25
SE_GROUP_INTEGRITY = 0x00000020
LOW_INTEGRITY_SID = "S-1-16-4096"


def _winerr(api: str) -> OSError:
    err = ctypes.get_last_error()
    return OSError(err, f"{api} failed: {ctypes.FormatError(err).strip()}")


class SID_AND_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", DWORD)]


class TOKEN_MANDATORY_LABEL(ctypes.Structure):
    _fields_ = [("Label", SID_AND_ATTRIBUTES)]


class SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("nLength", DWORD),
        ("lpSecurityDescriptor", ctypes.c_void_p),
        ("bInheritHandle", BOOL),
    ]


if advapi32 and kernel32:
    kernel32.GetCurrentProcess.restype = HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.CloseHandle.restype = BOOL
    kernel32.CloseHandle.argtypes = [HANDLE]
    kernel32.LocalFree.restype = ctypes.c_void_p
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]

    advapi32.OpenProcessToken.restype = BOOL
    advapi32.OpenProcessToken.argtypes = [HANDLE, DWORD, ctypes.POINTER(HANDLE)]
    advapi32.DuplicateTokenEx.restype = BOOL
    advapi32.DuplicateTokenEx.argtypes = [
        HANDLE, DWORD, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(HANDLE)
    ]
    advapi32.CreateRestrictedToken.restype = BOOL
    advapi32.CreateRestrictedToken.argtypes = [
        HANDLE, DWORD, DWORD, ctypes.c_void_p, DWORD, ctypes.c_void_p,
        DWORD, ctypes.c_void_p, ctypes.POINTER(HANDLE)
    ]
    advapi32.SetThreadToken.restype = BOOL
    advapi32.SetThreadToken.argtypes = [ctypes.c_void_p, HANDLE]
    advapi32.ConvertStringSidToSidW.restype = BOOL
    advapi32.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
    advapi32.SetTokenInformation.restype = BOOL
    advapi32.SetTokenInformation.argtypes = [HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD]
    advapi32.AdjustTokenPrivileges.restype = BOOL
    advapi32.AdjustTokenPrivileges.argtypes = [
        HANDLE, BOOL, ctypes.c_void_p, DWORD, ctypes.c_void_p, ctypes.c_void_p
    ]


class _TokenGuard:
    """Impersonates a privilege-stripped token on the calling thread."""

    def __init__(self, low_integrity: bool = False):
        self.low_integrity = low_integrity
        self._handles: list[HANDLE] = []

    def __enter__(self) -> _TokenGuard:
        self.engage()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.revert()

    def engage(self) -> None:
        try:
            self._engage_inner()
        except BaseException:
            self.revert()
            raise

    def _engage_inner(self) -> None:
        if not advapi32 or not kernel32:
            raise OSError("Win32 advapi32/kernel32 unavailable")
        h_proc = kernel32.GetCurrentProcess()

        h_tok = HANDLE()
        if not advapi32.OpenProcessToken(
            h_proc, TOKEN_DUPLICATE | TOKEN_QUERY, ctypes.byref(h_tok)
        ):
            raise _winerr("OpenProcessToken")
        self._handles.append(h_tok)

        h_imp = HANDLE()
        access = (
            TOKEN_DUPLICATE | TOKEN_QUERY | TOKEN_IMPERSONATE
            | TOKEN_ADJUST_PRIVILEGES | TOKEN_ADJUST_DEFAULT
        )
        if not advapi32.DuplicateTokenEx(
            h_tok, access, None, SecurityImpersonation,
            TokenImpersonation, ctypes.byref(h_imp)
        ):
            raise _winerr("DuplicateTokenEx")
        self._handles.append(h_imp)

        h_res = HANDLE()
        if not advapi32.CreateRestrictedToken(
            h_imp, DISABLE_MAX_PRIVILEGE | SANDBOX_INERT,
            0, None, 0, None, 0, None, ctypes.byref(h_res)
        ):
            raise _winerr("CreateRestrictedToken")
        self._handles.append(h_res)

        if self.low_integrity:
            self._set_low_integrity(h_res)

        if not advapi32.SetThreadToken(None, h_res):
            raise _winerr("SetThreadToken")

    @staticmethod
    def _set_low_integrity(h_tok: HANDLE) -> None:
        if not advapi32 or not kernel32:
            raise OSError("Win32 advapi32/kernel32 unavailable")
        sid = ctypes.c_void_p()
        if not advapi32.ConvertStringSidToSidW(LOW_INTEGRITY_SID, ctypes.byref(sid)):
            raise _winerr("ConvertStringSidToSidW")
        try:
            label = TOKEN_MANDATORY_LABEL()
            label.Label.Sid = sid
            label.Label.Attributes = SE_GROUP_INTEGRITY
            if not advapi32.SetTokenInformation(
                h_tok, TokenIntegrityLevel,
                ctypes.byref(label), ctypes.sizeof(label)
            ):
                raise _winerr("SetTokenInformation(TokenIntegrityLevel)")
        finally:
            kernel32.LocalFree(sid)

    def revert(self) -> None:
        if advapi32:
            advapi32.SetThreadToken(None, None)
        handles, self._handles = self._handles, []
        if kernel32:
            for h in handles:
                if h:
                    kernel32.CloseHandle(h)


def _create_primary_restricted_token(low_integrity: bool = True) -> HANDLE:
    """Build a PRIMARY, privilege-stripped token for CreateProcessAsUser."""
    if not advapi32 or not kernel32:
        raise OSError("Win32 advapi32/kernel32 unavailable")
    h_proc = kernel32.GetCurrentProcess()
    h_tok = HANDLE()
    if not advapi32.OpenProcessToken(
        h_proc, TOKEN_DUPLICATE | TOKEN_QUERY, ctypes.byref(h_tok)
    ):
        raise _winerr("OpenProcessToken")
    try:
        h_primary = HANDLE()
        access = (
            TOKEN_DUPLICATE | TOKEN_QUERY | TOKEN_IMPERSONATE
            | TOKEN_ASSIGN_PRIMARY | TOKEN_ADJUST_DEFAULT
            | TOKEN_ADJUST_PRIVILEGES
        )
        if not advapi32.DuplicateTokenEx(
            h_tok, access, None, SecurityImpersonation,
            TokenPrimary, ctypes.byref(h_primary)
        ):
            raise _winerr("DuplicateTokenEx")
    finally:
        kernel32.CloseHandle(h_tok)

    try:
        if not advapi32.AdjustTokenPrivileges(
            h_primary, True, None, 0, None, None
        ):
            raise _winerr("AdjustTokenPrivileges")
        if low_integrity:
            _TokenGuard._set_low_integrity(h_primary)
    except OSError:
        kernel32.CloseHandle(h_primary)
        raise
    return h_primary
