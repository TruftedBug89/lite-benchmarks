"""Scope-aware AST static scanner for untrusted code."""

from __future__ import annotations

import ast
import warnings

# Modules granting access to the OS, filesystem, network, processes,
# dynamic imports, or object-graph/frame escape hatches.
_BLOCKED_MODULES = frozenset(
    {
        "sys", "fileinput", "mmap", "nt", "posix", "_io",
        "subprocess", "pty", "signal", "multiprocessing", "concurrent",
        "_winapi", "msvcrt", "fcntl", "termios", "tty",
        "ctypes", "_ctypes", "cffi", "_cffi_backend",
        "ftplib", "telnetlib", "imaplib", "poplib", "xmlrpc", "asyncio",
        "websocket", "aiohttp", "httpx", "paramiko",
        "importlib", "runpy", "code", "codeop", "inspect", "traceback",
        "pdb", "bdb", "builtins", "linecache",
        "gc", "ast", "pkgutil", "zipimport", "site", "imp", "_thread",
        "_codecs", "_warnings", "_abc", "_imp", "_frozen_importlib",
        "pickle", "shelve", "marshal", "dill", "dbm",
        "platform", "psutil", "webbrowser", "dotenv",
        "winreg", "win32api", "win32com", "wmi", "pyautogui", "keyboard",
        "pynput", "pyperclip",
        "tkinter", "turtle",
        "lite_bench", "sandbox_child", "windows_sandbox",
    }
)

# Builtins that must never be called or referenced by untrusted code.
_BLOCKED_BUILTINS = frozenset(
    {
        "eval", "exec", "compile", "__import__", "input",
        "getattr", "hasattr", "setattr", "delattr", "globals", "locals",
        "vars", "breakpoint", "exit", "quit", "__builtins__",
    }
)

# Blocked unconditionally at module scope.
_UNCONDITIONAL_BUILTINS = frozenset(
    {
        "eval", "exec", "compile", "__import__",
        "getattr", "hasattr", "setattr", "delattr",
        "globals", "locals", "vars", "breakpoint", "__builtins__",
    }
)

# Attributes used in Python object-graph crawls and frame/global escapes.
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

# Destructive shell/process calls.
_BLOCKED_ATTR_CALLS = frozenset(
    {
        "system", "popen", "popen2", "popen3", "popen4",
        "execl", "execle", "execlp", "execv", "execve", "execvp",
        "spawnl", "spawnv", "spawnlp", "spawnvp",
        "rmtree", "kill", "killpg", "terminate",
        "attrgetter", "methodcaller", "itemgetter",
    }
)

# Names that may never be bound via `from X import NAME`.
_BLOCKED_FROM_NAMES = (
    _BLOCKED_BUILTINS
    | _BLOCKED_ATTRS
    | {"attrgetter", "methodcaller", "itemgetter"}
)


class _Scope:
    """One lexical scope approximating Python's LEGB resolution."""

    __slots__ = ("names", "parent", "is_class", "is_module")

    def __init__(
        self,
        parent: _Scope | None = None,
        is_class: bool = False,
        is_module: bool = False,
    ):
        self.names: set[str] = set()
        self.parent = parent
        self.is_class = is_class
        self.is_module = is_module

    def binds(self, name: str) -> bool:
        scope: _Scope | None = self
        first = True
        while scope is not None:
            if not (scope.is_class and not first) and name in scope.names:
                return True
            first = False
            scope = scope.parent
        return False


class _Scanner(ast.NodeVisitor):
    """Single pass that binds names per scope and reports violations."""

    def __init__(self) -> None:
        self.scope = _Scope(is_module=True)
        self.violations: list[str] = []

    def _enter_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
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
        if node.returns:
            self.visit(node.returns)

        module = self.scope
        while module.parent is not None:
            module = module.parent
        for st in node.body:
            for sub in ast.walk(st):
                if isinstance(sub, ast.Global):
                    module.names.update(sub.names)
                elif isinstance(sub, ast.Nonlocal):
                    s: _Scope | None = self.scope
                    while s is not None and not s.is_class:
                        s.names.update(sub.names)
                        s = s.parent
        for dec in node.decorator_list:
            self.visit(dec)
        self.scope = fn
        for st in node.body:
            self.visit(st)
        if self.scope.parent is not None:
            self.scope = self.scope.parent

    visit_FunctionDef = _enter_function
    visit_AsyncFunctionDef = _enter_function

    def visit_Lambda(self, node: ast.Lambda) -> None:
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
        if self.scope.parent is not None:
            self.scope = self.scope.parent

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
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
        if self.scope.parent is not None:
            self.scope = self.scope.parent

    def _visit_comprehension(
        self,
        node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
    ) -> None:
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
        if self.scope.parent is not None:
            self.scope = self.scope.parent

    visit_ListComp = _visit_comprehension
    visit_SetComp = _visit_comprehension
    visit_DictComp = _visit_comprehension
    visit_GeneratorExp = _visit_comprehension

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.scope.names.add(node.name)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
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

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in _BLOCKED_MODULES:
                self.violations.append(f"import of blocked module '{alias.name}'")
            self.scope.names.add(alias.asname or root)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            root = node.module.split(".")[0]
            if root in _BLOCKED_MODULES:
                self.violations.append(f"import of blocked module '{node.module}'")
        for alias in node.names:
            if alias.name == "*":
                self.violations.append("star imports are not allowed")
            elif alias.name in _BLOCKED_FROM_NAMES:
                self.violations.append(
                    f"import of blocked name '{alias.name}' from '{node.module}'"
                )
            self.scope.names.add(alias.asname or alias.name)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _BLOCKED_ATTRS:
            self.violations.append(f"access to blocked attribute '{node.attr}'")
        elif node.attr in _BLOCKED_ATTR_CALLS and isinstance(node.ctx, ast.Load):
            self.violations.append(f"reference to blocked function '{node.attr}'")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id in _BLOCKED_BUILTINS:
            if (
                func.id in _UNCONDITIONAL_BUILTINS
                and self.scope.is_module
                or not self.scope.binds(func.id)
            ):
                self.violations.append(f"call to blocked builtin '{func.id}()'")
        elif isinstance(func, ast.Attribute) and func.attr in _BLOCKED_ATTR_CALLS:
            self.violations.append(f"call to blocked function '{func.attr}()'")
        self.generic_visit(node)


def scan_code(code: str) -> list[str]:
    """Return a list of policy violations found in untrusted code."""
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]

    scanner = _Scanner()
    scanner.visit(tree)
    return scanner.violations
