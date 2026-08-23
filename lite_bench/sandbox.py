"""Sandboxed execution of model-generated code.

Layers of defense, designed to not interfere with legitimate benchmark
solutions while still confining them:

1. Scope-aware AST static scan of the *untrusted* (model-generated) portion.
   Dangerous imports, builtin references, dunder-escape attribute access,
   string-name escape hatches (operator.attrgetter, ``from x import *``) and
   aliasing tricks are rejected before anything runs. Shadow analysis is
   scope-aware, so ``def f(eval): ...`` only suppresses blocking inside
   ``f``; the worst names (eval/exec/getattr/...) are blocked at module level
   unconditionally. The dataset-provided test harness is trusted and
   unscanned. THIS is the layer that stops the object-graph crawl
   (().__class__.__subclasses__()) which would otherwise reach the runtime
   shim's own closure-held originals.
2. Hardened subprocess. The child gets a minimal allow-listed environment
   (no API keys, tokens, or credentials), a fresh temporary working directory
   that is deleted afterwards, bytecode writes disabled, a wall-clock
   timeout, and hard resource caps. The opt-in gate (allow_execution) is
   enforced here so direct callers can never bypass it.
3. Runtime confinement shim (sandbox_child.py), prepended to the child script
   as trusted code. It wraps open/io/os.open/sqlite3.connect so file I/O may
   only touch the sandbox directory (reads also allow the Python install so
   imports work), wraps socket so connections may only target loopback (with
   per-call sendto/sendmsg checks and a resolver that refuses foreign
   hostnames), neuters subprocess/os process creation, and installs a
   meta-path blocker for the sandbox modules themselves.
4. OS-level child confinement, assigned before the child's first instruction:
   - Windows (windows_sandbox.spawn_confined_child): the child is created
     SUSPENDED as a privilege-stripped Low-integrity token user
     (CreateProcessAsUser), assigned to a Job Object (no grandchildren, ~2GB
     commit cap, UI restrictions), then resumed. Its sandbox root is labeled
     Low IL so the kernel's No-Write-Up policy denies writes anywhere else.
     Any confinement failure fails CLOSED: the run is graded wrong, never
     executed unconfined.
   - POSIX: the child is a fresh session/process group with RLIMIT_AS /
     RLIMIT_CPU / RLIMIT_NPROC / RLIMIT_FSIZE caps; timeouts kill the whole
     group.
5. MACed verdict channel. The trusted bridge in the child exec()s the
   untrusted source (catching SystemExit-style early exits as failures),
   then the test harness in a namespace whose builtin-name shadows were
   stripped. A pass requires BOTH exit code 0 AND a HMAC("PASS") result file
   keyed by a per-run nonce that is removed from the child environment before
   the untrusted source runs — so untrusted code can neither skip the harness
   nor forge its verdict.

Output is capped (max_output_bytes) to keep the parent's memory safe from
flooding children.

This is not a perfect security boundary against a determined adversary
writing handcrafted exploit code, but layers 3-4 now fail closed, and every
trivially-discoverable escape (closure-cell recovery, scope-shadowed eval,
attrgetter strings, SystemExit forgery) is closed by construction.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import warnings

from .logging_utils import get_logger

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None

log = get_logger("sandbox")

# Source of the in-child confinement shim, prepended to every sandboxed script.
# Loaded once at import time so the child never has to read it from disk. The
# shim defines install() at module scope; the preamble calls it immediately and
# deletes the installer. _lb_os_exit must be captured BEFORE install() (which
# replaces os._exit with a blocker): the trusted bridge uses it to terminate
# without running atexit handlers armed by untrusted code.
_SHIM_PATH = os.path.join(os.path.dirname(__file__), "sandbox_child.py")
with open(_SHIM_PATH, encoding="utf-8") as _f:
    _SHIM_SOURCE = _f.read()
_SHIM_PREAMBLE = (
    _SHIM_SOURCE
    + "\n_lb_os_exit = os._exit\n"
    + "install()\n"
    # Hygiene: remove the installer and gate constructor so untrusted code
    # cannot re-run or re-parameterize the confinement. The runtime-hooked
    # helpers (_SandboxViolation, _is_loopback_host, _import_blocker, ...)
    # must stay: the installed guards resolve them by name on every call.
    + "del install, _PathGate, _ROOT_ENV\n"
)

# ---------------------------------------------------------------------------
# Layer 1: AST static scan
# ---------------------------------------------------------------------------

# Modules granting access to the OS, filesystem, network, processes,
# dynamic imports, or object-graph/frame escape hatches. operator/types/copy
# are intentionally NOT blocked (common in scientific code) - the dunder crawl
# they'd enable is stopped at the attribute layer (_BLOCKED_ATTRS) below instead.
#
# NOTE on the "confined at runtime" modules: several file/network modules that
# practical benchmarks (BigCodeBench) legitimately require are NOT blocked here
# because the in-child confinement shim (sandbox_child.py) restricts what they
# can actually DO: open/io/tempfile/pathlib/glob/archives may only touch the
# sandbox directory, and socket/ssl/requests/urllib/http may only reach
# loopback. Blocking them outright made ~23% of BigCodeBench-Hard unpassable
# (every file-I/O and network task). The genuinely dangerous modules below stay
# blocked because no runtime confinement can make them safe.
_BLOCKED_MODULES = frozenset(
    {
        # Raw OS filesystem access modules that are NOT runtime-confined. NOTE:
        # `os` and `shutil` are deliberately NOT here — BigCodeBench forces them
        # in ~56 task preambles, so the confinement shim (sandbox_child.py)
        # allows the import but blocks process-spawning and confines every
        # filesystem call to the sandbox dir. The path helpers (ntpath,
        # posixpath, genericpath, stat) and codecs are pure string/encoding
        # utilities with no side channels, so they are allowed too.
        "sys", "fileinput", "mmap", "nt", "posix", "_io",
        # processes / shells (genuinely unconfineable: their whole purpose is
        # spawning processes; the Job Object is the only backstop, so they stay
        # blocked at the AST layer for cross-platform safety)
        "subprocess", "pty", "signal", "multiprocessing", "concurrent",
        "_winapi", "msvcrt", "fcntl", "termios", "tty",
        # raw memory / FFI (full interpreter escape)
        "ctypes", "_ctypes", "cffi", "_cffi_backend",
        # network clients that bypass the loopback shim or speak raw protocols.
        # socket/ssl/select/smtplib/requests/urllib/http are allowed (confined
        # to loopback at runtime); these lower-level/async ones stay blocked.
        "ftplib", "telnetlib", "imaplib", "poplib", "xmlrpc", "asyncio",
        "websocket", "aiohttp", "httpx", "paramiko",
        # dynamic import / code loading / introspection escapes
        "importlib", "runpy", "code", "codeop", "inspect", "traceback",
        "pdb", "bdb", "builtins", "linecache",
        "gc", "ast", "pkgutil", "zipimport", "site", "imp", "_thread",
        "_codecs", "_warnings", "_abc", "_imp", "_frozen_importlib",
        # (de)serialization that can execute code on load
        "pickle", "shelve", "marshal", "dill", "dbm",
        # environment / system info / side effects
        "platform", "psutil", "webbrowser", "dotenv",
        "winreg", "win32api", "win32com", "wmi", "pyautogui", "keyboard",
        "pynput", "pyperclip",
        # GUI
        "tkinter", "turtle",
        # the harness itself + the sandbox modules: importing either hands
        # untrusted code live Win32 handles / the confinement shim / the scan
        # rules -> self-escape.
        "lite_bench", "sandbox_child", "windows_sandbox",
    }
)

# Builtins that must never be called or referenced by untrusted code:
# dynamic execution and attribute/global-namespace tricks used to bypass the
# import blocklist. Note getattr/hasattr/setattr/delattr/vars are blocked
# OUTRIGHT - any call is rejected - which also closes the name-based dunder
# escape (getattr(o, "__subclasses__")) at the root, since the attribute is
# never resolved through them in the first place.
#
# `open` is deliberately NOT here: practical benchmarks need file I/O, and the
# in-child confinement shim (sandbox_child.py) restricts open() to the sandbox
# directory at runtime, so it is safe to reference while remaining confined.
_BLOCKED_BUILTINS = frozenset(
    {
        "eval", "exec", "compile", "__import__", "input",
        "getattr", "hasattr", "setattr", "delattr", "globals", "locals",
        "vars", "breakpoint", "exit", "quit", "__builtins__",
    }
)

# The worst of the above, rejected at MODULE level regardless of any shadowing
# (a scope-correct shadow like ``def f(eval): ...`` inside a function is still
# honored inside that function). Legitimate solutions do not need these names
# at module level; attribute-call forms (df.eval(...)) are unaffected.
_UNCONDITIONAL_BUILTINS = frozenset(
    {
        "eval", "exec", "compile", "__import__",
        "getattr", "hasattr", "setattr", "delattr",
        "globals", "locals", "vars", "breakpoint", "__builtins__",
    }
)

# Attribute names used in classic Python sandbox escapes
# (e.g. ().__class__.__base__.__subclasses__()) and frame/global access.
# __closure__/__defaults__/__kwdefaults__/cell_contents stop the crawl into
# the confinement shim's own wrapper functions, whose closure cells hold the
# pristine originals of every hooked call.
_BLOCKED_ATTRS = frozenset(
    {
        "__class__", "__base__", "__bases__", "__subclasses__", "__mro__",
        "__globals__", "__builtins__", "__builtin__", "__import__",
        "__loader__", "__spec__", "__code__", "__reduce__", "__reduce_ex__",
        "__getattribute__", "__dict__", "__func__", "__self__", "__wrapped__",
        "__orig__",
        "__closure__", "__defaults__", "__kwdefaults__", "cell_contents",
        "func_globals", "im_func", "im_self",
        "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "ag_code",
        "f_globals", "f_locals", "f_builtins", "f_code", "tb_frame", "mro",
    }
)

# Destructive/shell-ish attribute calls, blocked regardless of the object
# (defense in depth in case a module object is ever smuggled through).
# Any LOAD of these names is flagged too: aliasing
# (``ag = operator.attrgetter; ag("__globals__")``) would otherwise reach
# blocked attributes through string names the AST never sees as Attribute
# nodes.
_BLOCKED_ATTR_CALLS = frozenset(
    {
        "system", "popen", "popen2", "popen3", "popen4",
        "execl", "execle", "execlp", "execv", "execve", "execvp",
        "spawnl", "spawnv", "spawnlp", "spawnvp",
        "rmtree", "kill", "killpg", "terminate",
        "attrgetter", "methodcaller", "itemgetter",
    }
)

# Names that may never be bound via ``from X import NAME``: the string-based
# escape hatches plus every blocked builtin and attribute name.
_BLOCKED_FROM_NAMES = (
    _BLOCKED_BUILTINS
    | _BLOCKED_ATTRS
    | {"attrgetter", "methodcaller", "itemgetter"}
)


class _Scope:
    """One lexical scope (module / function / lambda / class / comprehension).

    ``binds`` approximates Python's LEGB resolution closely enough for
    shadow-suppression: a name is shadowed only if it is bound in the scope
    of the use or an enclosing function/module scope — class scopes never
    leak into nested scopes, matching real lookup rules. A wrong guess in
    the permissive direction would be a security hole; this errs on the
    blocking side wherever the approximation is unsure.
    """

    __slots__ = ("names", "parent", "is_class", "is_module")

    def __init__(self, parent: _Scope | None = None,
                 is_class: bool = False, is_module: bool = False):
        self.names: set[str] = set()
        self.parent = parent
        self.is_class = is_class
        self.is_module = is_module

    def binds(self, name: str) -> bool:
        scope = self
        first = True
        while scope is not None:
            if not (scope.is_class and not first) and name in scope.names:
                return True
            first = False
            scope = scope.parent
        return False


class _Scanner(ast.NodeVisitor):
    """Single pass that binds names per scope and reports violations.

    Bindings are recorded in traversal order (a use before its store in the
    same scope is NOT suppressed — such code would hit UnboundLocalError at
    runtime anyway, so blocking it is safe).
    """

    def __init__(self):
        self.scope = _Scope(is_module=True)
        self.violations: list[str] = []

    # -- scope construction --------------------------------------------------
    def _enter_function(self, node) -> None:
        args = node.args
        fn = _Scope(parent=self.scope)
        for a in getattr(args, "posonlyargs", []) + args.args + args.kwonlyargs:
            fn.names.add(a.arg)
        if args.vararg:
            fn.names.add(args.vararg.arg)
        if args.kwarg:
            fn.names.add(args.kwarg.arg)
        for a in getattr(args, "posonlyargs", []) + args.args + args.kwonlyargs:
            if a.annotation:
                self.visit(a.annotation)
        for d in args.defaults + [d for d in args.kw_defaults if d is not None]:
            self.visit(d)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns:
            self.visit(node.returns)
        # global/nonlocal declarations take effect for the whole function
        module = self.scope
        while module.parent is not None:
            module = module.parent
        for st in node.body:
            for sub in ast.walk(st):
                if isinstance(sub, ast.Global):
                    module.names.update(sub.names)
                elif isinstance(sub, ast.Nonlocal):
                    s = self.scope
                    while s is not None and not s.is_class:
                        s.names.update(sub.names)
                        s = s.parent
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                self.visit(dec)
        self.scope = fn
        for st in node.body:
            self.visit(st)
        self.scope = self.scope.parent

    visit_FunctionDef = _enter_function
    visit_AsyncFunctionDef = _enter_function

    def visit_Lambda(self, node) -> None:
        args = node.args
        fn = _Scope(parent=self.scope)
        for a in getattr(args, "posonlyargs", []) + args.args + args.kwonlyargs:
            fn.names.add(a.arg)
        if args.vararg:
            fn.names.add(args.vararg.arg)
        if args.kwarg:
            fn.names.add(args.kwarg.arg)
        for d in args.defaults + [d for d in args.kw_defaults if d is not None]:
            self.visit(d)
        self.scope = fn
        self.visit(node.body)
        self.scope = self.scope.parent

    def visit_ClassDef(self, node) -> None:
        self.scope.names.add(node.name)
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)
        self.scope = _Scope(parent=self.scope, is_class=True)
        for st in node.body:
            self.visit(st)
        self.scope = self.scope.parent

    def _visit_comprehension(self, node) -> None:
        comp = _Scope(parent=self.scope)
        for gen in node.generators:
            for n in ast.walk(gen.target):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    comp.names.add(n.id)
        self.scope = comp
        for gen in node.generators:
            self.visit(gen.iter)
            for cond in gen.ifs:
                self.visit(cond)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self.scope = self.scope.parent

    visit_ListComp = _visit_comprehension
    visit_SetComp = _visit_comprehension
    visit_DictComp = _visit_comprehension
    visit_GeneratorExp = _visit_comprehension

    # -- bindings --------------------------------------------------------------
    def visit_ExceptHandler(self, node) -> None:
        if node.name:
            self.scope.names.add(node.name)
        self.generic_visit(node)

    def visit_Name(self, node) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.scope.names.add(node.id)
        elif (
            isinstance(node.ctx, ast.Load)
            and node.id in _BLOCKED_BUILTINS
            and (
                node.id in _UNCONDITIONAL_BUILTINS
                and self.scope.is_module
                or not self.scope.binds(node.id)
            )
        ):
            self.violations.append(f"reference to blocked builtin '{node.id}'")

    def visit_Import(self, node) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in _BLOCKED_MODULES:
                self.violations.append(f"import of blocked module '{alias.name}'")
            self.scope.names.add(alias.asname or root)

    def visit_ImportFrom(self, node) -> None:
        if node.module:
            root = node.module.split(".")[0]
            if root in _BLOCKED_MODULES:
                self.violations.append(f"import of blocked module '{node.module}'")
        for alias in node.names:
            if alias.name == "*":
                self.violations.append("star imports are not allowed")
            elif alias.name in _BLOCKED_FROM_NAMES:
                self.violations.append(
                    f"import of blocked name '{alias.name}' from '{node.module}'")
            self.scope.names.add(alias.asname or alias.name)

    def visit_Attribute(self, node) -> None:
        if node.attr in _BLOCKED_ATTRS:
            self.violations.append(f"access to blocked attribute '{node.attr}'")
        elif node.attr in _BLOCKED_ATTR_CALLS and isinstance(node.ctx, ast.Load):
            # Structural presence: blocks aliasing (ag = operator.attrgetter)
            # even before a Call node materializes.
            self.violations.append(f"reference to blocked function '{node.attr}'")
        self.generic_visit(node)

    def visit_Call(self, node) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id in _BLOCKED_BUILTINS:
            if (
                func.id in _UNCONDITIONAL_BUILTINS
                and self.scope.is_module
                or not self.scope.binds(func.id)
            ):
                self.violations.append(f"call to blocked builtin '{func.id}()'")
        elif isinstance(func, ast.Attribute) and func.attr in _BLOCKED_ATTR_CALLS:
            # Attribute calls are only blocked for destructive shell-ish
            # names (os.system-style). eval/exec as attributes are left
            # alone: reaching the real builtins requires __builtins__
            # access (blocked above), and pandas legitimately uses
            # df.eval(...).
            self.violations.append(f"call to blocked function '{func.attr}()'")
        self.generic_visit(node)


def scan_code(code: str) -> list[str]:
    """Return a list of policy violations found in untrusted code.

    An empty list means the code passed the static scan. Shadow analysis is
    scope-aware: a locally shadowed builtin (``def f(input): ...``) is usable
    inside that scope, but a shadow declared in ANOTHER scope never
    suppresses blocking elsewhere (the old module-wide union allowed exactly
    that bypass).
    """
    try:
        # Dataset reference solutions often contain non-raw strings with
        # regex escapes ("\W", "\s", ...); ast.parse flags each one as a
        # SyntaxWarning (filename "<unknown>"). Pure noise here — the parse
        # result is unaffected — so keep the scan silent.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]

    scanner = _Scanner()
    scanner.visit(tree)
    return scanner.violations


# ---------------------------------------------------------------------------
# Layer 2: hardened subprocess
# ---------------------------------------------------------------------------

# Environment variables the sandboxed child is allowed to inherit.
# Everything else — API keys, tokens, credentials, PYTHONPATH, HF tokens —
# is dropped by construction.
# NOTE: APPDATA/LOCALAPPDATA must pass through: on Windows the user
# site-packages directory (where numpy, litellm, etc. live) is resolved
# from APPDATA, and dropping it would break third-party imports.
_ENV_ALLOWLIST = (
    "SystemRoot", "PATH", "PATHEXT", "COMSPEC", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER",
    "APPDATA", "LOCALAPPDATA",
    "LANG", "LC_ALL", "TZ",
)


def _sandbox_env(sandbox_dir: str) -> dict[str, str]:
    env = {k: os.environ[k] for k in _ENV_ALLOWLIST if k in os.environ}
    env.update(
        {
            # Redirect all scratch locations into the sandbox dir.
            "TEMP": sandbox_dir,
            "TMP": sandbox_dir,
            "TMPDIR": sandbox_dir,
            "HOME": sandbox_dir,
            "USERPROFILE": sandbox_dir,
            "HOMEDRIVE": os.path.splitdrive(sandbox_dir)[0] or sandbox_dir,
            "HOMEPATH": os.path.splitdrive(sandbox_dir)[1] or "\\",
            # No __pycache__ writes into site-packages or the repo.
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONIOENCODING": "utf-8",
            # Headless plotting, caches inside the sandbox.
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": os.path.join(sandbox_dir, "mpl"),
            "NUMBA_CACHE_DIR": os.path.join(sandbox_dir, "numba"),
            "XDG_CACHE_HOME": os.path.join(sandbox_dir, "cache"),
            # Belt-and-suspenders: no Hub network access from child.
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            # Confinement shim (sandbox_child.py) reads this to know the only
            # directory untrusted file I/O may write to.
            "LITEBENCH_SANDBOX_ROOT": sandbox_dir,
        }
    )
    return env


# ---------------------------------------------------------------------------
# Resource caps and the trusted in-child execution bridge
# ---------------------------------------------------------------------------

# Hard memory cap for the child (~2GB): memory bombs die instead of taking
# the host down. On Windows this is the Job Object commit limit; on POSIX it
# is RLIMIT_AS.
_MEMORY_LIMIT_MB = 2048
# Total child stdout+stderr the parent will buffer (flooding kills the run).
_DEFAULT_MAX_OUTPUT_BYTES = 1 << 20
# POSIX process/file caps for the child (grandchild count, max file size).
_POSIX_NPROC = 256
_POSIX_FSIZE_BYTES = 512 << 20
_POLL_INTERVAL = 0.05

# Trusted bridge appended to the child script. It exec()s the untrusted
# source (any SystemExit/KeyboardInterrupt before the harness = failure),
# then the harness in a namespace whose builtin-name shadows were stripped,
# and reports the verdict through a MACed result file the parent verifies.
# Never AST-scanned; generated below with the sources embedded as repr()
# literals so untrusted text can never escape its string literal.
_BRIDGE_HEAD = (
    "\n\n"
    "# --- trusted execution bridge (generated by lite_bench.sandbox) ---\n"
    "_import_blocker.enabled = False  # trusted bridge imports\n"
    "import builtins as _lb_builtins\n"
    "import hmac as _lb_hmac\n"
    "import sys as _lb_sys\n"
    "\n"
    "_lb_result_path = os.environ.pop('LITEBENCH_RESULT', None)\n"
    "_lb_nonce = os.environ.pop('LITEBENCH_NONCE', None)\n"
    "\n"
    "_LB_UNTRUSTED_SRC = "
)
_BRIDGE_MID = (
    "\n\n_LB_TRUSTED_SRC = "
)
_BRIDGE_TAIL = (
    "\n\n"
    "\n"
    "def _lb_report(passed):\n"
    "    if not _lb_result_path or not _lb_nonce:\n"
    "        return\n"
    "    tag = b'PASS' if passed else b'FAIL'\n"
    "    mac = _lb_hmac.new(_lb_nonce.encode('utf-8'), tag, 'sha256').digest()\n"
    "    with open(_lb_result_path, 'wb') as fh:\n"
    "        fh.write(tag + b':' + mac)\n"
    "\n"
    "\n"
    "def _lb_fail_before_harness():\n"
    "    _lb_report(False)\n"
    "    _lb_os_exit(1)\n"
    "\n"
    "\n"
    "_lb_ns = {\n"
    "    '__name__': '__main__',\n"
    "    '__file__': 'solution.py',\n"
    "    '__doc__': None,\n"
    "    '__package__': None,\n"
    "    '__spec__': None,\n"
    "    '__loader__': None,\n"
    "}\n"
    "_import_blocker.enabled = True  # untrusted phase: sandbox modules blocked\n"
    "try:\n"
    "    exec(compile(_LB_UNTRUSTED_SRC, 'solution.py', 'exec'), _lb_ns)\n"
    "except (SystemExit, KeyboardInterrupt):\n"
    "    print('sandbox: solution exited before the test harness ran',\n"
    "          file=_lb_sys.stderr)\n"
    "    _lb_fail_before_harness()\n"
    "except BaseException:\n"
    "    import traceback as _lb_tb\n"
    "\n"
    "    _lb_tb.print_exc()\n"
    "    _lb_fail_before_harness()\n"
    "\n"
    "# Strip any builtin-name shadows the solution left behind (``len = ...``)\n"
    "# so the harness resolves pristine builtins and cannot be misled by\n"
    "# rebinding; solution-defined modules/functions survive.\n"
    "_lb_clean = {\n"
    "    k: v\n"
    "    for k, v in _lb_ns.items()\n"
    "    if k not in dir(_lb_builtins) and k != '__builtins__'\n"
    "}\n"
    "_lb_harness_ns = {\n"
    "    '__name__': '__main__',\n"
    "    '__file__': 'harness.py',\n"
    "    '__doc__': None,\n"
    "    '__package__': None,\n"
    "}\n"
    "_lb_harness_ns.update(_lb_clean)\n"
    "_lb_harness_ns['__builtins__'] = _lb_builtins\n"
    "\n"
    "_lb_passed = True\n"
    "_import_blocker.enabled = False  # trusted harness may import anything\n"
    "try:\n"
    "    exec(compile(_LB_TRUSTED_SRC, 'harness.py', 'exec'), _lb_harness_ns)\n"
    "except SystemExit as _lb_exc:\n"
    "    _lb_passed = _lb_exc.code in (0, None)\n"
    "except BaseException:\n"
    "    import traceback as _lb_tb\n"
    "\n"
    "    _lb_tb.print_exc()\n"
    "    _lb_passed = False\n"
    "_lb_report(_lb_passed)\n"
    "_lb_os_exit(0 if _lb_passed else 1)\n"
)


def _build_script(untrusted_code: str, trusted_code: str) -> str:
    return (
        _SHIM_PREAMBLE
        + _BRIDGE_HEAD + repr(untrusted_code)
        + _BRIDGE_MID + repr(trusted_code)
        + _BRIDGE_TAIL
    )


def _windows_sandbox():
    """Import the repo-root windows_sandbox module (not part of the package)."""
    try:
        import windows_sandbox

        return windows_sandbox
    except ImportError:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if root not in sys.path:
            sys.path.insert(0, root)
        try:
            import windows_sandbox

            return windows_sandbox
        except ImportError:
            return None


def _verdict_ok(result_path: str, nonce: str) -> bool:
    """True iff the trusted in-child bridge wrote a MACed PASS for this run.

    Exit code 0 alone is never sufficient: untrusted code could otherwise
    exit cleanly before the harness runs. The nonce exists only in the parent
    and the bridge's frame — it is removed from the child environment before
    the untrusted source executes, so untrusted code can neither compute a
    valid MAC nor overwrite the verdict with one.
    """
    try:
        with open(result_path, "rb") as f:
            data = f.read()
    except OSError:
        return False
    mac = hmac.new(nonce.encode("utf-8"), b"PASS", hashlib.sha256).digest()
    return hmac.compare_digest(data, b"PASS:" + mac)


class _PosixChild:
    """Common child interface over subprocess.Popen (own session/process
    group so a timeout kill reaps any grandchildren too)."""

    def __init__(self, proc: subprocess.Popen):
        self._proc = proc

    @property
    def stdout_fd(self) -> int:
        return self._proc.stdout.fileno()

    @property
    def stderr_fd(self) -> int:
        return self._proc.stderr.fileno()

    def wait(self, timeout: float | None = None) -> int | None:
        try:
            return self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    def kill(self) -> None:
        try:
            os.killpg(self._proc.pid, signal.SIGKILL)
        except OSError:
            try:
                self._proc.kill()
            except OSError:
                pass

    def close(self) -> None:
        if self._proc.poll() is None:
            self.kill()
            try:
                self._proc.wait(timeout=5)
            except Exception:
                pass
        for stream in (self._proc.stdout, self._proc.stderr):
            try:
                stream.close()
            except OSError:
                pass


def _drain_capped(fd: int, cap: int, bufs: dict, key: str,
                  exceeded: threading.Event) -> None:
    """Reader thread: buffer up to ``cap`` bytes; flag and stop beyond it."""
    buf = bytearray()
    try:
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buf += chunk
            if len(buf) > cap:
                exceeded.set()
                break  # supervisor kills the child; pipe state no longer matters
    except OSError:
        pass
    bufs[key] = bytes(buf[:cap])


def _issues_from(rc: int | None, stderr: str) -> list[str]:
    issues: list[str] = []
    err_text = (stderr or "").strip()
    if err_text:
        # Extract full traceback lines for exact error reporting
        lines = err_text.splitlines()
        tb_idx = next(
            (i for i, ln in enumerate(lines)
             if "Traceback (most recent call last):" in ln),
            None,
        )
        if tb_idx is not None:
            issues.append("\n".join(lines[tb_idx:tb_idx + 15]))  # cap at 15 lines
        else:
            issues.append(lines[-1][:300])
    else:
        issues.append(f"Process exited with non-zero code {rc}")
    return issues


def _supervise(child, timeout: int, max_output_bytes: int,
               nonce: str, result_path: str) -> tuple[bool, list[str]]:
    """Wait for the child under wall-clock and output-size caps.

    Timeout and output-flood are graded as wrong answers (the run continues);
    a clean exit requires both exit code 0 and the MACed PASS verdict.
    """
    exceeded = threading.Event()
    bufs: dict[str, bytes] = {}
    readers = [
        threading.Thread(
            target=_drain_capped,
            args=(fd, max_output_bytes, bufs, key, exceeded),
            daemon=True,
        )
        for key, fd in (("out", child.stdout_fd), ("err", child.stderr_fd))
    ]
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

    # A process exit code of 0 AND the harness's MACed verdict = complete pass.
    passed = rc == 0 and _verdict_ok(result_path, nonce)
    if passed:
        return True, []
    if rc == 0:
        return False, ["sandboxed run finished without a valid harness verdict"]
    return False, _issues_from(rc, stderr)


def _run_child_posix(script_path: str, sandbox_dir: str, env: dict,
                     timeout: int, max_output_bytes: int,
                     nonce: str, result_path: str) -> tuple[bool, list[str]]:
    def preexec():
        # Hard caps: address space, CPU seconds, process count, file size.
        # Best-effort per-limit: some platforms reject specific limits.
        for limit, value in (
            (resource.RLIMIT_AS, _MEMORY_LIMIT_MB << 20),
            (resource.RLIMIT_CPU, timeout + 5),
            (resource.RLIMIT_NPROC, _POSIX_NPROC),
            (resource.RLIMIT_FSIZE, _POSIX_FSIZE_BYTES),
        ):
            try:
                resource.setrlimit(limit, (value, value))
            except (OSError, ValueError):
                pass

    proc = subprocess.Popen(
        [sys.executable, script_path],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        cwd=sandbox_dir,
        env=env,
        start_new_session=True,  # own process group: killpg reaps grandchildren
        preexec_fn=preexec,
    )
    return _supervise(_PosixChild(proc), timeout, max_output_bytes, nonce, result_path)


def _run_child_windows(script_path: str, sandbox_dir: str, env: dict,
                       timeout: int, max_output_bytes: int,
                       nonce: str, result_path: str) -> tuple[bool, list[str]]:
    ws = _windows_sandbox()
    if ws is None:
        log.error(
            "sandbox: windows_sandbox module not importable; refusing to run "
            "untrusted code without OS confinement"
        )
        return False, ["sandbox infrastructure error: windows_sandbox unavailable"]
    try:
        child = ws.spawn_confined_child(
            [sys.executable, script_path],
            cwd=sandbox_dir,
            env=env,
            memory_mb=_MEMORY_LIMIT_MB,
        )
    except OSError as e:
        # Fail closed: an unconfined child is never an acceptable fallback.
        log.error(f"sandbox: could not confine child process, failing closed: {e}")
        return False, [f"sandbox infrastructure error: {e}"]
    try:
        return _supervise(child, timeout, max_output_bytes, nonce, result_path)
    finally:
        child.close()


def execute_sandboxed(
    untrusted_code: str,
    trusted_code: str,
    timeout: int,
    *,
    allow_execution: bool = False,
    max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
) -> tuple[bool, list[str]]:
    """Run untrusted model code + trusted test harness in a sandbox.

    The opt-in gate lives HERE, at the sandbox layer: ``allow_execution`` must
    be True (threaded from ``settings.allow_unsafe_code_execution``) or nothing
    runs. This means a direct ``evaluate()`` call - e.g. from a test or a future
    caller that skips the engine's bench-level skip - can never execute model
    code by accident; it fails closed instead.

    Returns (passed, violations). ``passed`` is True only if execution was
    permitted, the static scan found no violations, the child exited 0, AND
    the trusted bridge produced a MACed PASS verdict for the harness.
    ``violations`` lists the scan rejections, the opt-out reason, or the
    failure description (empty when execution actually passed).
    """
    if not allow_execution:
        return False, ["code execution is disabled (allow_unsafe_code_execution not enabled)"]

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
    # Per-run verdict secret: known to the parent and (briefly) the trusted
    # bridge only; the bridge pops both variables before the untrusted source
    # executes, so the verdict cannot be forged from untrusted code.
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
        runner = _run_child_windows if os.name == "nt" else _run_child_posix
        passed, issues = runner(
            script_path, sandbox_dir, env, timeout,
            max_output_bytes, nonce, result_path,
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
