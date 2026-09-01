"""Runtime confinement shim executed INSIDE the sandboxed child process.

This is Layer 2.5 of the sandbox: the AST scan (Layer 1) decides which names
untrusted model code may even *reference*; this shim decides what those names
may actually *do* at runtime. It is prepended to the child script as trusted
code (never AST-scanned) and installs precise, directory- and network-scoped
policy that the static scan cannot express:

  * File I/O confinement. ``builtins.open`` / ``io.open`` / ``io.FileIO`` /
    ``io.open_code`` / ``os.open`` are wrapped so that:
      - WRITES/DELETES are only permitted inside the sandbox root, and
      - READS are permitted inside the sandbox root OR the Python installation
        (stdlib + site-packages + user site + cwd) so ``import numpy`` and
        friends keep working.
    Anything else raises ``PermissionError``. The sandbox root comes from the
    ``LITEBENCH_SANDBOX_ROOT`` env var (set by ``sandbox.py``); ``TEMP``/``TMP``
    already point inside it, so ``tempfile``-based test harnesses work as-is.

  * Loopback-only networking. ``socket.socket.connect`` / ``bind`` /
    ``connect_ex`` / ``sendto`` / ``sendmsg`` and ``socket.create_connection``
    are wrapped so traffic may only target loopback addresses
    (``127.0.0.0/8``, ``::1``, ``localhost``; ``bind`` additionally allows
    ``INADDR_ANY``). Any non-loopback target raises ``OSError`` *immediately* —
    a port scanner therefore reports "closed" instead of hanging on a routed
    address, and no outbound internet connection can ever be established.
    ``sendto``/``sendmsg`` are checked per call because UDP needs no
    ``connect()``; ``getaddrinfo``/``gethostbyname`` refuse to resolve
    non-loopback hostnames at all, so no DNS side channel remains either.
    ``ssl`` simply wraps an already-confined socket.

  * ``sqlite3.connect`` path confinement (it opens its database file at the C
    level, bypassing the Python ``open`` hooks above).

  * Runtime import blocker (``sys.meta_path``) for the sandbox/harness modules
    themselves, plus neutered ``subprocess.*`` entry points. Deliberately
    NARROW: numpy/pandas/matplotlib/sympy all import ``ctypes`` transitively,
    so FFI modules cannot be vetoed here without breaking every scientific
    import — the AST scan plus the OS-level child confinement (restricted
    token / Job Object / rlimits) are the gates for those.

This is not a perfect boundary against a determined adversary (the untrusted
code shares the interpreter and could in principle crawl object graphs), but
the AST scan blocks the import/attribute routes that would reach the originals,
and the Windows Job Object (Layer 3) is the OS-level backstop. Together they
make every legitimately-answerable benchmark question runnable without giving
model code access to the host filesystem or the internet.
"""

from __future__ import annotations

import builtins
import errno
import io
import os
import sys
import threading

# ---------------------------------------------------------------------------
# Path confinement
# ---------------------------------------------------------------------------

# Env var carrying the sandbox root (set by sandbox._sandbox_env).
_ROOT_ENV = "LITEBENCH_SANDBOX_ROOT"


class _SandboxViolation(PermissionError):
    """Raised when confined I/O tries to leave its allowed directories."""


class _PathGate:
    """Decides whether a filesystem path may be read or written.

    Canonicalization mirrors the in-process sandbox (windows_sandbox.py):
    reject NT device/UNC namespaces and alternate data streams, then
    absolutize + ``realpath`` (collapses ``..``, symlinks, junctions), then
    case-fold and prefix-match against the allow-list with a path-separator
    boundary so ``C:\\root2`` never matches root ``C:\\root``.
    """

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

            # System site-packages holds the libraries code benchmarks import
            # (numpy / sympy / etc.), so it must stay readable. The user
            # site-packages must ALSO stay readable: on Windows `pip install`
            # defaults to --user (C:\Users\...\AppData\Roaming\Python\...\site-packages)
            # and is the only location for numpy/pandas/matplotlib/seaborn etc.
            # The harness working directory is NOT added: untrusted code should
            # only import from the trusted install, never from arbitrary adjacent files.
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
            # Also include USER_SITE if distinct (virtualenv edge case)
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
        # Reject NT device/UNC namespaces in both slash styles.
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
        # Re-entrancy guard: realpath may itself call the hooked os.stat while
        # we are resolving; let those inner calls through (same path anyway).
        if getattr(self._busy, "active", False):
            return
        self._busy.active = True
        try:
            n = self._normalize(path)
        except _SandboxViolation:
            raise
        except Exception as e:  # unresolvable path => fail closed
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
        return True  # unparseable mode => fail closed
    return any(c in m for c in "wax+")


# ---------------------------------------------------------------------------
# Loopback-only networking
# ---------------------------------------------------------------------------

_LOOPBACK_NAMES = {"localhost", "ip6-localhost", "ip6-loopback"}


def _is_loopback_host(host: str) -> bool:
    """True iff every address ``host`` resolves to is a loopback address."""
    import ipaddress

    h = str(host).strip().lower()
    if not h or h in ("0.0.0.0", "::", "*"):
        # INADDR_ANY: only meaningful for bind(); treat as non-loopback so the
        # connect path rejects it, while bind() whitelists it explicitly.
        return False
    if h in _LOOPBACK_NAMES:
        return True
    # Strip an IPv6 zone id ("fe80::1%eth0") before parsing.
    try:
        return ipaddress.ip_address(h.split("%", 1)[0]).is_loopback
    except ValueError:
        pass
    # A hostname: resolve it and require ALL results to be loopback.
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
    """Extract the host component from a socket address tuple/string."""
    if isinstance(address, tuple) and address:
        return str(address[0])
    return str(address)


def _loopback_or_any_literal(host) -> bool:
    """True iff ``host`` is a wildcard/loopback NAME or IP *literal*.

    Never resolves: the resolver guard must reject foreign hostnames without
    emitting a DNS query, otherwise the query itself is an exfiltration side
    channel.
    """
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
    """Validate the destination of sendto/sendmsg-style calls.

    The address is the last positional argument that looks like an address
    (sendto(data, addr) / sendto(data, flags, addr) / sendmsg(bufs, anc,
    flags, addr)); ancillary data (a list) and flags (an int) are skipped.
    Unconnected sends without any address fall through to the socket stack's
    own TypeError.
    """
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


# Filled in by install(); the pristine resolvers used by the loopback check.
_ORIG_GETADDRINFO = None

# Handle to the installed import blocker. The trusted execution bridge
# (appended to the child script by sandbox.py) toggles ``.enabled`` around the
# untrusted phase; untrusted code cannot reach this name (it never enters the
# untrusted namespace) but the harness phase needs it disabled so dataset
# harnesses may import freely.
_import_blocker = None

# Modules whose *import alone* is an escape primitive and that no legitimate
# library transitively imports at module scope. Keep this narrow: numpy,
# pandas, matplotlib and friends all pull in ``ctypes``, and matplotlib pulls
# in ``subprocess``, so vetoing those here would break real solutions.
_RUNTIME_BLOCKED_MODULES = frozenset(
    {
        "lite_bench", "sandbox_child", "windows_sandbox",
    }
)


class _ImportBlocker:
    """Meta-path finder vetoing imports of the sandbox/harness modules."""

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

    # ---- file I/O ---------------------------------------------------------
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

    # ---- sqlite3 (opens its DB file at C level, bypassing open hooks) -----
    try:
        import sqlite3

        orig_sqlite_connect = sqlite3.connect

        def guarded_sqlite_connect(database, *a, **k):
            # sqlite3 also accepts bytes/PathLike and URI filenames (file:...).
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
                # URI filenames bypass directory checks; block them outright.
                if database.startswith("file:"):
                    raise _SandboxViolation(f"sandbox: sqlite URI blocked: {database!r}")
                gate.check(database, write=True)
            elif database not in (":memory:", ""):
                # Non-string, non-empty: fail closed
                raise _SandboxViolation(f"sandbox: sqlite path type blocked: {type(database).__name__}")
            return orig_sqlite_connect(database, *a, **k)

        sqlite3.connect = guarded_sqlite_connect
    except Exception:
        pass

    # ---- loopback-only sockets -------------------------------------------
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
                # bind may target loopback or INADDR_ANY (0.0.0.0 / :: / "").
                if not (_is_loopback_host(host) or str(host).strip().lower() in ("0.0.0.0", "::", "*", "")):
                    raise OSError(
                        errno.EACCES,
                        f"sandbox: non-loopback bind blocked: {host!r}",
                    )
                return super().bind(address)

            def sendto(self, data, *args):
                # UDP needs no connect(): check the destination on every send.
                _check_send_address(args, "sendto")
                return super().sendto(data, *args)

        # sendmsg exists only on some platforms (notably NOT on Windows).
        # Defining the guard unconditionally would make
        # hasattr(socket.socket, "sendmsg") true everywhere, which tricks
        # stdlib asyncio into treating sendmsg as available and calling
        # os.sysconf("SC_IOV_MAX") at import time. os.sysconf does not exist
        # on Windows and the resulting AttributeError is NOT caught by
        # asyncio's "except OSError", so "import asyncio" — and everything
        # that pulls it in (joblib, sklearn, ...) — dies inside the sandbox.
        # Attach the guard only where the real socket supports sendmsg.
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
            # Resolve nothing for foreign hosts: a DNS query is itself an
            # egress side channel. Wildcards are allowed for bind()-style
            # callers; actual binds are gated separately above.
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
        # The SocketType alias some code imports; keep it consistent.
        if hasattr(socket, "SocketType"):
            socket.SocketType = GuardedSocket
    except Exception:
        pass

    # ---- os / shutil confinement -----------------------------------------
    # BigCodeBench forces `import os` / `import shutil` in ~56 task preambles,
    # so the model MUST emit them. Rather than block these modules (which would
    # make every such task guaranteed-fail), we allow the import but confine the
    # actions: process-spawning is blocked outright and every filesystem call is
    # restricted to the sandbox directory. This mirrors the proven policy in
    # windows_sandbox.py's in-process hook layer. Process creation that somehow
    # slips past the Python block is still stopped by the Windows Job Object.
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
        import nt  # type: ignore  # raw builtin module behind os on Windows
        _os_namespaces = [os, nt]
    except ImportError:
        try:
            import posix  # type: ignore  # raw builtin module behind os on POSIX
            _os_namespaces = [os, posix]
        except ImportError:
            _os_namespaces = [os]

    # hard-link creation can also escape the prefix check (link outside root -> later open)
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

    # ---- subprocess neutering --------------------------------------------
    # The AST scan blocks ``import subprocess`` in untrusted source, but
    # libraries (matplotlib et al.) import it transitively and must keep
    # working; only the process-creation entry points raise. _SandboxViolation
    # subclasses PermissionError precisely so library try/except OSError paths
    # (e.g. matplotlib's optional font probing) degrade gracefully.
    try:
        import subprocess

        class _BlockedPopen:
            # A class, not a function: asyncio.windows_utils subclasses
            # subprocess.Popen at import time on Windows, and a plain
            # function raiser makes that subclass statement fail with
            # TypeError ("function() argument 'code' must be code, not
            # str"), breaking "import asyncio" and everything that pulls
            # it in (joblib, sklearn, ...). Subclassing this stand-in is
            # harmless; INSTANTIATING it - the actual process creation -
            # still raises. The real Popen is not retained anywhere.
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

    # ---- Win32 process-creation chokepoint ------------------------------
    # On Windows every spawn path - real subprocess.Popen, multiprocessing
    # spawn, loky worker pools - funnels into _winapi.CreateProcess.
    # Neutering subprocess.Popen alone is NOT enough: loky and
    # multiprocessing create workers through _winapi directly, so the
    # chokepoint itself must raise. The original is not retained.
    try:
        import _winapi  # type: ignore  # Windows-only builtin

        def _blocked_create_process(*a, **k):
            raise _SandboxViolation(
                "sandbox: _winapi.CreateProcess (process creation) is blocked"
            )

        if hasattr(_winapi, "CreateProcess"):
            _winapi.CreateProcess = _blocked_create_process
    except ImportError:
        pass

    # ---- sandbox/harness import blocker -----------------------------------
    global _import_blocker
    if _import_blocker is None:
        _import_blocker = _ImportBlocker()
        sys.meta_path.insert(0, _import_blocker)

    # pathlib: Path.write_text/read_text/open etc. go through builtins.open
    # already, but Path.rename/replace/unlink/mkdir touch the filesystem
    # directly via os.* which is already guarded above, so no extra hook
    # needed. Keeping this comment as documentation.
