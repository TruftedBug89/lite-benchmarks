"""Runtime confinement hooks executed inside the sandboxed child process."""

from __future__ import annotations

import builtins
import errno
import io
import os
import sys
import threading

_ROOT_ENV = "LITEBENCH_SANDBOX_ROOT"


class _SandboxViolation(PermissionError):
    """Raised when confined I/O tries to leave its allowed directories."""


class _PathGate:
    """Decides whether a filesystem path may be read or written."""

    def __init__(self, root: str):
        self._busy = threading.local()
        root_norm = self._normalize(root, create=True)
        self._write_roots = {root_norm}

        read_roots = {root_norm}
        for p in {
            sys.prefix,
            sys.exec_prefix,
            getattr(sys, "base_prefix", sys.prefix),
            os.path.dirname(sys.executable),
        }:
            if p:
                read_roots.add(self._normalize(p))
        try:
            import site

            site_roots: list[str] = []
            try:
                site_roots.extend(site.getsitepackages())
            except Exception:
                pass
            try:
                usp = site.getusersitepackages()
                if usp:
                    site_roots.append(usp)
            except Exception:
                pass
            try:
                user_site = getattr(site, "USER_SITE", None)
                if user_site and user_site not in site_roots:
                    site_roots.append(user_site)
            except Exception:
                pass
            for p in site_roots:
                if p and os.path.isdir(p):
                    try:
                        read_roots.add(self._normalize(p))
                    except _SandboxViolation:
                        pass
        except Exception:
            pass
        self._read_roots = read_roots

    @staticmethod
    def _normalize(path, create: bool = False) -> str:
        if hasattr(path, "__fspath__"):
            path = os.fspath(path)
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        s = str(path)
        if not s:
            raise _SandboxViolation("sandbox: empty path rejected")
        s_slash = s.replace("/", "\\")
        if s_slash.startswith(("\\\\?\\", "\\\\.\\", "\\\\", "//?/", "//./", "//")):
            raise _SandboxViolation(f"sandbox: device/UNC path rejected: {s!r}")
        body = s[2:] if (len(s) >= 2 and s[1] == ":") else s
        if ":" in body:
            raise _SandboxViolation(f"sandbox: alternate data stream rejected: {s!r}")
        if create:
            os.makedirs(s, exist_ok=True)
        return os.path.normcase(os.path.realpath(os.path.abspath(s)))

    def _within(self, norm: str, roots) -> bool:
        for r in roots:
            if norm == r or norm.startswith(r + os.sep):
                return True
        return False

    def check(self, path, write: bool = False) -> None:
        if getattr(self._busy, "active", False):
            return
        self._busy.active = True
        try:
            n = self._normalize(path)
        except _SandboxViolation:
            raise
        except Exception as e:
            raise _SandboxViolation(f"sandbox: cannot canonicalize {path!r}: {e}") from e
        finally:
            self._busy.active = False

        if write:
            if self._within(n, self._write_roots):
                return
            raise _SandboxViolation(f"sandbox: WRITE outside sandbox blocked: {path!r}")
        if self._within(n, self._read_roots) or self._within(n, self._write_roots):
            return
        raise _SandboxViolation(f"sandbox: READ outside allowed dirs blocked: {path!r}")


def _mode_is_write(mode) -> bool:
    try:
        m = str(mode).lower()
    except Exception:
        return True
    return any(c in m for c in "wax+")


_LOOPBACK_NAMES = {"localhost", "ip6-localhost", "ip6-loopback"}


def _is_loopback_host(host: str) -> bool:
    import ipaddress

    h = str(host).strip().lower()
    if not h or h in ("0.0.0.0", "::", "*"):
        return False
    if h in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(h.split("%", 1)[0]).is_loopback
    except ValueError:
        pass
    try:
        infos = _ORIG_GETADDRINFO(h, None)
    except Exception:
        return False
    if not infos:
        return False
    for _fam, _typ, _proto, _canon, sockaddr in infos:
        addr = sockaddr[0]
        try:
            if not ipaddress.ip_address(addr.split("%", 1)[0]).is_loopback:
                return False
        except ValueError:
            return False
    return True


def _host_of(address) -> str:
    if isinstance(address, tuple) and address:
        return str(address[0])
    return str(address)


def _loopback_or_any_literal(host) -> bool:
    import ipaddress

    h = str(host).strip().lower()
    if not h or h in ("*", "0.0.0.0", "::"):
        return True
    if h in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(h.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _check_send_address(args, api: str) -> None:
    address = None
    for candidate in reversed(args):
        if isinstance(candidate, (tuple, str, bytes)):
            address = candidate
            break
    if address is None:
        return
    host = _host_of(address)
    if not _is_loopback_host(host):
        raise OSError(
            errno.EACCES,
            f"sandbox: non-loopback {api} blocked: {host!r}",
        )


_ORIG_GETADDRINFO = None
_import_blocker = None

_RUNTIME_BLOCKED_MODULES = frozenset(
    {
        "lite_bench", "sandbox_child", "windows_sandbox",
    }
)


class _ImportBlocker:
    def __init__(self) -> None:
        self.enabled = True

    def find_spec(self, fullname, path=None, target=None):
        if self.enabled and fullname.partition(".")[0] in _RUNTIME_BLOCKED_MODULES:
            raise _SandboxViolation(
                f"sandbox: importing '{fullname}' is blocked"
            )
        return None


def install() -> None:
    """Install every confinement hook. Idempotent within one process."""
    global _ORIG_GETADDRINFO

    root = os.environ.get(_ROOT_ENV) or os.getcwd()
    gate = _PathGate(root)

    orig_open = builtins.open

    def guarded_open(file, mode="r", *a, **k):
        if not isinstance(file, int):
            gate.check(file, write=_mode_is_write(mode))
        return orig_open(file, mode, *a, **k)

    builtins.open = guarded_open
    io.open = guarded_open

    orig_open_code = getattr(io, "open_code", None)
    if orig_open_code is not None:
        def guarded_open_code(path, *a, **k):
            gate.check(path, write=False)
            return orig_open_code(path, *a, **k)

        io.open_code = guarded_open_code

    orig_FileIO = io.FileIO

    class GuardedFileIO(orig_FileIO):  # type: ignore[misc, valid-type]
        def __init__(self, file, mode="r", *a, **k):
            if not isinstance(file, int):
                gate.check(file, write=_mode_is_write(mode))
            super().__init__(file, mode, *a, **k)

    io.FileIO = GuardedFileIO

    orig_os_open = os.open

    def guarded_os_open(path, flags, mode=0o777, *a, **k):
        if k.get("dir_fd") is not None:
            raise _SandboxViolation("sandbox: dir_fd-relative open blocked")
        wr = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
        gate.check(path, write=wr)
        return orig_os_open(path, flags, mode, *a, **k)

    os.open = guarded_os_open

    try:
        import sqlite3

        orig_sqlite_connect = sqlite3.connect

        def guarded_sqlite_connect(database, *a, **k):
            if isinstance(database, bytes):
                try:
                    database = os.fsdecode(database)
                except Exception as _exc:
                    raise _SandboxViolation(f"sandbox: sqlite path rejected: {database!r}") from _exc
            elif hasattr(database, "__fspath__"):
                try:
                    database = os.fspath(database)
                except Exception as _exc:
                    raise _SandboxViolation(f"sandbox: sqlite path rejected: {database!r}") from _exc
            if isinstance(database, str) and database not in (":memory:", ""):
                if database.startswith("file:"):
                    raise _SandboxViolation(f"sandbox: sqlite URI blocked: {database!r}")
                gate.check(database, write=True)
            elif database not in (":memory:", ""):
                raise _SandboxViolation(f"sandbox: sqlite path type blocked: {type(database).__name__}")
            return orig_sqlite_connect(database, *a, **k)

        sqlite3.connect = guarded_sqlite_connect
    except Exception:
        pass

    try:
        import socket

        _ORIG_GETADDRINFO = socket.getaddrinfo
        orig_socket_cls = socket.socket
        orig_create_connection = socket.create_connection

        class GuardedSocket(orig_socket_cls):  # type: ignore[misc, valid-type]
            def connect(self, address):
                if not _is_loopback_host(_host_of(address)):
                    raise OSError(
                        errno.ECONNREFUSED,
                        f"sandbox: non-loopback connect blocked: {_host_of(address)!r}",
                    )
                return super().connect(address)

            def connect_ex(self, address):
                if not _is_loopback_host(_host_of(address)):
                    return errno.ECONNREFUSED
                return super().connect_ex(address)

            def bind(self, address):
                host = _host_of(address)
                if not (_is_loopback_host(host) or str(host).strip().lower() in ("0.0.0.0", "::", "*", "")):
                    raise OSError(
                        errno.EACCES,
                        f"sandbox: non-loopback bind blocked: {host!r}",
                    )
                return super().bind(address)

            def sendto(self, data, *args):
                _check_send_address(args, "sendto")
                return super().sendto(data, *args)

        if hasattr(orig_socket_cls, "sendmsg"):
            def _guarded_sendmsg(self, data, *args):
                _check_send_address(args, "sendmsg")
                return orig_socket_cls.sendmsg(self, data, *args)

            GuardedSocket.sendmsg = _guarded_sendmsg

        def guarded_create_connection(address, *a, **k):
            if not _is_loopback_host(_host_of(address)):
                raise OSError(
                    errno.ECONNREFUSED,
                    f"sandbox: non-loopback connect blocked: {_host_of(address)!r}",
                )
            return orig_create_connection(address, *a, **k)

        def guarded_getaddrinfo(host, port, *a, **k):
            if host is not None and not _loopback_or_any_literal(host):
                raise _SandboxViolation(
                    f"sandbox: resolving non-loopback host blocked: {host!r}"
                )
            return _ORIG_GETADDRINFO(host, port, *a, **k)

        def _guard_resolver(fn, api):
            def wrapper(host, *a, **k):
                if not _loopback_or_any_literal(host):
                    raise _SandboxViolation(
                        f"sandbox: resolving non-loopback host blocked: {host!r}"
                    )
                return fn(host, *a, **k)
            return wrapper

        socket.socket = GuardedSocket
        socket.create_connection = guarded_create_connection
        socket.getaddrinfo = guarded_getaddrinfo
        if hasattr(socket, "gethostbyname"):
            socket.gethostbyname = _guard_resolver(socket.gethostbyname, "gethostbyname")
        if hasattr(socket, "gethostbyname_ex"):
            socket.gethostbyname_ex = _guard_resolver(socket.gethostbyname_ex, "gethostbyname_ex")
        if hasattr(socket, "SocketType"):
            socket.SocketType = GuardedSocket
    except Exception:
        pass

    _KILL_NAMES = (
        "system", "popen", "popen2", "popen3", "popen4",
        "execl", "execle", "execlp", "execlpe",
        "execv", "execve", "execvp", "execvpe", "_execvpe",
        "spawnl", "spawnle", "spawnlp", "spawnlpe",
        "spawnv", "spawnve", "spawnvp", "spawnvpe", "_spawnvef",
        "posix_spawn", "posix_spawnp", "fork", "forkpty",
        "kill", "killpg", "abort", "_exit", "startfile",
    )
    _WRITE_ONE = ("remove", "unlink", "rmdir", "mkdir", "makedirs",
                  "chmod", "utime", "truncate", "removedirs")
    _READ_ONE = ("stat", "lstat", "listdir", "scandir", "readlink", "access")
    _TWO_PATH = ("rename", "renames", "replace")

    def _raiser(label):
        def blocked(*a, **k):
            raise _SandboxViolation(f"sandbox: {label} is blocked")
        return blocked

    def _path_guard(fn, write):
        def wrapper(path, *a, **k):
            if k.get("dir_fd") is not None:
                raise _SandboxViolation("sandbox: dir_fd-relative operations are blocked")
            if not isinstance(path, int):
                gate.check(path, write=write)
            return fn(path, *a, **k)
        return wrapper

    def _two_path_guard(fn):
        def wrapper(src, dst, *a, **k):
            if k.get("src_dir_fd") is not None or k.get("dst_dir_fd") is not None:
                raise _SandboxViolation("sandbox: dir_fd-relative operations are blocked")
            gate.check(src, write=True)
            gate.check(dst, write=True)
            return fn(src, dst, *a, **k)
        return wrapper

    def _access_guard(fn):
        def wrapper(path, mode, *a, **k):
            if k.get("dir_fd") is not None:
                raise _SandboxViolation("sandbox: dir_fd-relative operations are blocked")
            gate.check(path, write=bool(mode & os.W_OK))
            return fn(path, mode, *a, **k)
        return wrapper

    try:
        import nt
        _os_namespaces = [os, nt]
    except ImportError:
        try:
            import posix
            _os_namespaces = [os, posix]
        except ImportError:
            _os_namespaces = [os]

    for mod in _os_namespaces:
        for name in ("symlink", "link"):
            if hasattr(mod, name):
                setattr(mod, name, _raiser(f"os.{name} (link creation)"))

    for mod in _os_namespaces:
        for name in _KILL_NAMES:
            if hasattr(mod, name):
                setattr(mod, name, _raiser(f"os.{name} (process control)"))
        for name in _WRITE_ONE:
            if hasattr(mod, name):
                setattr(mod, name, _path_guard(getattr(mod, name), True))
        for name in _READ_ONE:
            if hasattr(mod, name):
                if name == "access":
                    setattr(mod, name, _access_guard(getattr(mod, name)))
                else:
                    setattr(mod, name, _path_guard(getattr(mod, name), False))
        for name in _TWO_PATH:
            if hasattr(mod, name):
                setattr(mod, name, _two_path_guard(getattr(mod, name)))

    try:
        import shutil

        for name in ("copy", "copy2", "copyfile", "copymode", "copystat"):
            if hasattr(shutil, name):
                setattr(shutil, name, _two_path_guard(getattr(shutil, name)))
        if hasattr(shutil, "move"):
            shutil.move = _two_path_guard(shutil.move)
        if hasattr(shutil, "rmtree"):
            shutil.rmtree = _path_guard(shutil.rmtree, True)
        for name in ("make_archive", "unpack_archive"):
            if hasattr(shutil, name):
                setattr(shutil, name, _raiser(f"shutil.{name} (archive)"))
    except Exception:
        pass

    try:
        import subprocess

        class _BlockedPopen:
            def __init__(self, *a, **k):
                raise _SandboxViolation(
                    "sandbox: subprocess.Popen (process creation) is blocked"
                )

        if hasattr(subprocess, "Popen"):
            subprocess.Popen = _BlockedPopen
        for name in ("run", "call", "check_call", "check_output"):
            if hasattr(subprocess, name):
                setattr(subprocess, name, _raiser(f"subprocess.{name} (process creation)"))
    except Exception:
        pass

    try:
        import _winapi

        def _blocked_create_process(*a, **k):
            raise _SandboxViolation(
                "sandbox: _winapi.CreateProcess (process creation) is blocked"
            )

        if hasattr(_winapi, "CreateProcess"):
            _winapi.CreateProcess = _blocked_create_process
    except ImportError:
        pass

    global _import_blocker
    if _import_blocker is None:
        _import_blocker = _ImportBlocker()
        sys.meta_path.insert(0, _import_blocker)
