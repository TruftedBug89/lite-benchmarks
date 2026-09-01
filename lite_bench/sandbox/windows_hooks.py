"""Windows security hooks, integrity labeling, and in-process isolation."""

from __future__ import annotations

import builtins
import ctypes
import io
import os
import sys
import tempfile
import threading
from ctypes import wintypes
from typing import Any

from .base import SandboxSecurityError

if sys.platform == "win32":
    kernel32 = ctypes.windll.kernel32
    advapi32 = ctypes.windll.advapi32
else:
    kernel32 = None  # type: ignore[assignment]
    advapi32 = None  # type: ignore[assignment]

BOOL = wintypes.BOOL
LABEL_SECURITY_INFORMATION = 0x00000010
SE_FILE_OBJECT = 1

_DEFAULT_BLOCKED_MODULES = frozenset(
    {
        "ctypes", "_ctypes", "cffi", "_cffi_backend",
        "_winapi", "winreg", "win32api", "win32con", "win32gui", "win32process",
        "win32security", "pywintypes",
        "subprocess", "multiprocessing", "concurrent.futures",
        "psutil", "resource",
        "socket", "_socket", "ssl", "_ssl",
        "http", "urllib", "requests", "httpx", "aiohttp",
        "ftplib", "poplib", "imaplib", "smtplib", "telnetlib", "asyncio",
        "inspect", "pdb", "bdb", "traceback",
        "gc",
        "windows_sandbox", "lite_bench", "sandbox_child",
    }
)


def _winerr(api: str) -> OSError:
    err = ctypes.get_last_error()
    return OSError(err, f"{api} failed: {ctypes.FormatError(err).strip()}")


def set_path_low_integrity(path: str) -> None:
    """Label a filesystem path Low mandatory integrity (S-1-16-4096)."""
    if not advapi32 or not kernel32:
        raise OSError("Win32 advapi32/kernel32 unavailable")
    sddl = "S:(ML;OICI;NW;;;LW)"
    psd = ctypes.c_void_p()
    if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        sddl, 1, ctypes.byref(psd), None
    ):
        raise _winerr("ConvertStringSecurityDescriptorToSecurityDescriptorW")
    try:
        present = BOOL()
        sacl = ctypes.c_void_p()
        defaulted = BOOL()
        if not advapi32.GetSecurityDescriptorSacl(
            psd, ctypes.byref(present), ctypes.byref(sacl), ctypes.byref(defaulted)
        ) or not present.value or not sacl.value:
            raise OSError(0, "SDDL produced no mandatory-label SACL")
        rc = advapi32.SetNamedSecurityInfoW(
            path, SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION,
            None, None, None, sacl
        )
        if rc != 0:
            raise OSError(
                rc,
                f"SetNamedSecurityInfoW(label) failed: {ctypes.FormatError(rc).strip()}"
            )
    finally:
        kernel32.LocalFree(psd)


def _raiser(what: str):
    def blocked(*_a, **_k):
        raise SandboxSecurityError(f"Sandbox: {what} is blocked")
    blocked.__name__ = "sandbox_blocked_" + what.replace(" ", "_")
    return blocked


def _mode_is_write(mode: Any) -> bool:
    try:
        return any(c in str(mode) for c in "wax+")
    except Exception:
        return True


class _PathGatekeeper:
    """Decides whether a filesystem path may be read or written."""

    def __init__(self, policy: Any):
        self._busy = threading.local()

        root_dir = getattr(policy, "root_dir", None) or getattr(policy, "sandbox_root", "")
        root = self._normalize(root_dir, create=True)
        self._write_roots = {root}

        read_roots = {root}
        for p in {sys.prefix, sys.exec_prefix, getattr(sys, "base_prefix", sys.prefix)}:
            read_roots.add(self._normalize(p))
        try:
            import site
            for p in site.getsitepackages() + [site.getusersitepackages()]:
                if p and os.path.isdir(p):
                    read_roots.add(self._normalize(p))
        except Exception:
            pass
        read_roots.add(self._normalize(os.getcwd()))
        extra_reads = getattr(policy, "extra_read_paths", ())
        for p in extra_reads:
            read_roots.add(self._normalize(p))
        self._read_roots = read_roots

    @staticmethod
    def _normalize(path: Any, create: bool = False) -> str:
        if hasattr(path, "__fspath__"):
            path = os.fspath(path)
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        s = str(path)
        if not s:
            raise SandboxSecurityError("Sandbox: empty path rejected")
        s_slash = s.replace("/", "\\")
        if s_slash.startswith(("\\\\?\\", "\\\\.\\", "\\\\", "//?/", "//./", "//")):
            raise SandboxSecurityError(f"Sandbox: device/UNC path rejected: {s!r}")
        body = s[2:] if (len(s) >= 2 and s[1] == ":") else s
        if ":" in body:
            raise SandboxSecurityError(f"Sandbox: alternate data stream rejected: {s!r}")
        if create:
            os.makedirs(s, exist_ok=True)
        return os.path.normcase(os.path.realpath(os.path.abspath(s)))

    def _within(self, norm: str, roots: set[str]) -> bool:
        for r in roots:
            if norm == r or norm.startswith(r + os.sep):
                return True
        return False

    def check(self, path: Any, write: bool = False) -> None:
        if getattr(self._busy, "active", False):
            return
        self._busy.active = True
        try:
            n = self._normalize(path)
        finally:
            self._busy.active = False

        if write:
            if self._within(n, self._write_roots):
                return
            raise SandboxSecurityError(
                f"Sandbox: write outside sandbox root blocked: {path!r}"
            )
        if self._within(n, self._read_roots) or self._within(n, self._write_roots):
            return
        raise SandboxSecurityError(
            f"Sandbox: read outside allowed directories blocked: {path!r}"
        )


class _PythonHookGuard:
    """Installs and later removes every Python-level interception."""

    _PROCESS_KILL_NAMES = (
        "system", "popen", "startfile",
        "execl", "execle", "execlp", "execlpe",
        "execv", "execve", "execvp", "execvpe", "_execvpe",
        "spawnl", "spawnle", "spawnlp", "spawnlpe",
        "spawnv", "spawnve", "spawnvp", "spawnvpe", "_spawnvef",
        "posix_spawn", "posix_spawnp", "fork", "forkpty",
        "kill", "killpg", "abort", "_exit",
    )

    def __init__(self, policy: Any, gate: _PathGatekeeper):
        self.policy = policy
        self.gate = gate
        self._originals: list[Any] = []
        self._saved_modules: dict[str, Any] = {}
        self._blocker: Any = None
        self._temp_state: tuple[Any, ...] | None = None
        self._env_state: dict[str, str] | None = None
        self.failed_hooks: list[str] = []
        self.degraded: list[str] = []
        self._socket_guard_ok = False
        extra_mods = getattr(policy, "extra_blocked_modules", frozenset())
        self.blocked_modules = frozenset(_DEFAULT_BLOCKED_MODULES | set(extra_mods))

    @staticmethod
    def _label(owner: Any, name: str) -> str:
        return f"{getattr(owner, '__name__', None) or type(owner).__name__}.{name}"

    def _record_miss(self, label: str, why: str, critical: bool) -> None:
        msg = f"hook {label} NOT installed ({why})"
        self.failed_hooks.append(msg)
        if critical:
            raise SandboxSecurityError(
                f"Sandbox: required security control unavailable - {msg}"
            )

    def _swap(self, owner: Any, name: str, new: Any, *, critical: bool = False) -> bool:
        if not hasattr(owner, name):
            return False
        label = self._label(owner, name)
        original = getattr(owner, name)
        try:
            setattr(owner, name, new)
        except (TypeError, AttributeError) as e:
            self._record_miss(label, f"{type(e).__name__}: {e}", critical)
            return False
        if getattr(owner, name, None) is not new:
            self._record_miss(label, "owner silently rejected the write", critical)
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

    def _make_guards(self) -> dict[str, Any]:
        gate = self.gate

        def reject_dir_fd(kwargs: dict[str, Any]) -> None:
            if kwargs.get("dir_fd") is not None:
                raise SandboxSecurityError(
                    "Sandbox: dir_fd-relative operations are blocked"
                )

        orig_open = builtins.open

        def guarded_open(file: Any, mode: str = "r", *a: Any, **k: Any) -> Any:
            if not isinstance(file, int):
                gate.check(file, write=_mode_is_write(mode))
            return orig_open(file, mode, *a, **k)

        orig_io_open = io.open

        def guarded_io_open(file: Any, mode: str = "r", *a: Any, **k: Any) -> Any:
            if not isinstance(file, int):
                gate.check(file, write=_mode_is_write(mode))
            return orig_io_open(file, mode, *a, **k)

        orig_open_code = getattr(io, "open_code", None)

        def guarded_open_code(path: Any, *a: Any, **k: Any) -> Any:
            gate.check(path, write=False)
            return orig_open_code(path, *a, **k)

        orig_FileIO = io.FileIO

        class GuardedFileIO(orig_FileIO):  # type: ignore[misc]
            def __init__(self, file: Any, mode: str = "r", *a: Any, **k: Any):
                if not isinstance(file, int):
                    gate.check(file, write=_mode_is_write(mode))
                super().__init__(file, mode, *a, **k)

        orig_os_open = os.open

        def guarded_os_open(path: Any, flags: int, mode: int = 0o777, *a: Any, **k: Any) -> int:
            reject_dir_fd(k)
            wr = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
            gate.check(path, write=wr)
            return orig_os_open(path, flags, mode, *a, **k)

        def path_guard(fn: Any, write: bool, label: str) -> Any:
            def wrapper(path: Any, *a: Any, **k: Any) -> Any:
                reject_dir_fd(k)
                if not isinstance(path, int):
                    gate.check(path, write=write)
                return fn(path, *a, **k)
            return wrapper

        def two_path_guard(fn: Any, label: str) -> Any:
            def wrapper(src: Any, dst: Any, *a: Any, **k: Any) -> Any:
                reject_dir_fd(k)
                gate.check(src, write=True)
                gate.check(dst, write=True)
                return fn(src, dst, *a, **k)
            return wrapper

        def access_guard(fn: Any) -> Any:
            def wrapper(path: Any, mode: int, *a: Any, **k: Any) -> Any:
                reject_dir_fd(k)
                gate.check(path, write=bool(mode & os.W_OK))
                return fn(path, mode, *a, **k)
            return wrapper

        return {
            "open": guarded_open,
            "io_open": guarded_io_open,
            "open_code": guarded_open_code,
            "FileIO": GuardedFileIO,
            "os_open": guarded_os_open,
            "path_guard": path_guard,
            "two_path_guard": two_path_guard,
            "access_guard": access_guard,
        }

    def install(self) -> None:
        try:
            self._install_inner()
        except BaseException:
            self.remove()
            raise

    def _install_inner(self) -> None:
        g = self._make_guards()

        self._swap(builtins, "open", g["open"], critical=True)
        self._swap(io, "open", g["io_open"], critical=True)
        if getattr(io, "open_code", None):
            self._swap(io, "open_code", g["open_code"], critical=True)
        self._swap(io, "FileIO", g["FileIO"], critical=True)

        nt = sys.modules.get("nt")
        namespaces = [m for m in (os, nt) if m is not None]
        write_one = ("remove", "unlink", "rmdir", "mkdir", "chmod", "utime", "truncate")
        read_one = ("stat", "lstat", "listdir", "scandir", "readlink")
        for mod in namespaces:
            self._swap(mod, "open", g["os_open"], critical=True)
            for name in write_one:
                if hasattr(mod, name):
                    self._swap(mod, name, g["path_guard"](getattr(mod, name), True, name), critical=True)
            for name in read_one:
                if hasattr(mod, name):
                    self._swap(mod, name, g["path_guard"](getattr(mod, name), False, name))
            for name in ("rename", "renames", "replace"):
                if hasattr(mod, name):
                    self._swap(mod, name, g["two_path_guard"](getattr(mod, name), name), critical=True)
            if hasattr(mod, "access"):
                self._swap(mod, "access", g["access_guard"](mod.access))
            if hasattr(mod, "chdir"):
                self._swap(mod, "chdir", g["path_guard"](mod.chdir, False, "chdir"))
            for name in ("symlink", "link"):
                if hasattr(mod, name):
                    self._swap(mod, name, _raiser(f"os.{name} (link creation)"), critical=True)
            for name in self._PROCESS_KILL_NAMES:
                if hasattr(mod, name):
                    self._swap(mod, name, _raiser(f"os.{name} (process control)"), critical=True)

        subprocess = sys.modules.get("subprocess") or __import__("subprocess")
        for name in ("Popen", "run", "call", "check_call", "check_output"):
            self._swap(subprocess, name, _raiser(f"subprocess.{name} (process creation)"), critical=True)

        for mod_name in ("socket", "_socket"):
            mod = sys.modules.get(mod_name)
            if mod is None and mod_name == "socket":
                try:
                    mod = __import__("socket")
                except ImportError:
                    mod = None
            if mod is None:
                continue
            for name in (
                "socket", "create_connection", "create_server", "socketpair",
                "fromfd", "fromshare", "getaddrinfo", "gethostbyname",
                "gethostbyname_ex", "gethostbyaddr", "getnameinfo",
                "getservbyname", "getservbyport",
            ):
                if hasattr(mod, name):
                    ok = self._swap(mod, name, _raiser(f"{mod_name}.{name} (network)"), critical=True)
                    if name == "socket" and ok:
                        self._socket_guard_ok = True

        self._install_ssl_hooks()

        if getattr(self.policy, "block_introspection", True):
            for name in ("_getframe", "_current_frames", "settrace", "setprofile"):
                if hasattr(sys, name):
                    self._swap(sys, name, _raiser(f"sys.{name} (introspection)"))

        guard = self

        class _SandboxImportBlocker:
            def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
                root = fullname.partition(".")[0]
                if root in guard.blocked_modules:
                    raise SandboxSecurityError(f"Sandbox: importing '{fullname}' is blocked")
                return None

        self._blocker = _SandboxImportBlocker()
        sys.meta_path.insert(0, self._blocker)

        for name in list(sys.modules):
            if name.partition(".")[0] in self.blocked_modules:
                self._saved_modules[name] = sys.modules.pop(name)

        if getattr(self.policy, "redirect_temp", True):
            root_dir = getattr(self.policy, "root_dir", None) or getattr(self.policy, "sandbox_root", "")
            tmp_root = os.path.join(root_dir, "_tmp")
            os.makedirs(tmp_root, exist_ok=True)
            self._temp_state = (
                os.environ.get("TEMP"), os.environ.get("TMP"),
                os.environ.get("TMPDIR"), tempfile.tempdir
            )
            os.environ["TEMP"] = os.environ["TMP"] = os.environ["TMPDIR"] = tmp_root
            tempfile.tempdir = tmp_root

        if getattr(self.policy, "scrub_env", False):
            self._env_state = dict(os.environ)
            allow = getattr(self.policy, "env_allowlist", ())
            keep = {k: v for k, v in self._env_state.items() if k in allow}
            os.environ.clear()
            os.environ.update(keep)

    def _install_ssl_hooks(self) -> None:
        ssl_mod = sys.modules.get("ssl")
        if ssl_mod is None:
            return
        ctx_type = getattr(ssl_mod, "SSLContext", None)
        misses_before = len(self.failed_hooks)
        self._swap(ssl_mod, "wrap_socket", _raiser("ssl.wrap_socket"))
        for name in (
            "SSLContext", "create_default_context", "_create_unverified_context",
            "_create_default_https_context"
        ):
            if hasattr(ssl_mod, name):
                self._swap(ssl_mod, name, _raiser(f"ssl.{name} (network)"))
        if isinstance(ctx_type, type):
            self._swap(ctx_type, "wrap_socket", _raiser("ssl.SSLContext.wrap_socket (network)"))
        missed = self.failed_hooks[misses_before:]
        if not missed:
            return
        if self._socket_guard_ok:
            self.degraded.append(
                f"ssl/TLS hooks partially unavailable ({len(missed)} miss(es))"
                "; compensated by the verified socket-level guard"
            )
        else:
            raise SandboxSecurityError(
                "Sandbox: network isolation unavailable - neither ssl hooks nor socket guard installed"
            )

    def remove(self) -> None:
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
