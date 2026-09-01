"""Hardened SymPy evaluation, token validation, and namespace sandboxing.

Responsibility
--------------
Compare mathematical expressions symbolically using SymPy with strict security
guards (allowlisted namespace, token-level rejection of attributes, dunders, and
f-strings) to prevent arbitrary code execution from untrusted model outputs.
"""

from __future__ import annotations

import tokenize

from .parsing import _latex_to_sympy

__all__ = [
    "_SYMPY_ALLOWED_NAMES",
    "_SYMPY_BLOCKED_NAMES",
    "_SYMPY_NAMESPACE",
    "_SYMPY_TRANSFORMATIONS",
    "_reject_unsafe_sympy_tokens",
    "_symbolic_equivalent",
    "_sympy_parse_namespace",
    "_sympy_transformations",
]

# ``sympy.parsing.sympy_parser.parse_expr`` is built on ``eval``, so the answer
# strings handed to it are untrusted code. Building the namespace from
# ``sympy.__dict__`` was NOT safe: a module dict carries ``__builtins__``, so
# ``{"__builtins__": {}}`` was overwritten again and the parser could reach
# ``__import__`` through attribute traversal. Two independent layers prevent that:
#   1. the namespace is an explicit allowlist of pure-math SymPy names only,
#      with ``__builtins__`` pinned empty;
#   2. a token-level guard rejects dunder names, blocked builtins, attribute
#      access (``.``) and f-strings before anything is compiled.
_SYMPY_ALLOWED_NAMES = frozenset(
    {
        # Names sympy's own parser machinery emits for numbers / symbols.
        "Symbol",
        "Function",
        "Integer",
        "Float",
        "Rational",
        # Operators injected by EvaluateFalseTransformer (evaluate=False).
        "Add",
        "Mul",
        "Pow",
        "Or",
        "And",
        "Not",
        "Ne",
        "Lt",
        "Le",
        "Gt",
        "Ge",
        "Eq",
        # Functions wrapped by EvaluateFalseTransformer.
        "Abs",
        "im",
        "re",
        "sign",
        "arg",
        "conjugate",
        "acos",
        "acot",
        "acsc",
        "asec",
        "asin",
        "atan",
        "acosh",
        "acoth",
        "acsch",
        "asech",
        "asinh",
        "atanh",
        "cos",
        "cot",
        "csc",
        "sec",
        "sin",
        "tan",
        "cosh",
        "coth",
        "csch",
        "sech",
        "sinh",
        "tanh",
        "exp",
        "ln",
        "log",
        "sqrt",
        "cbrt",
        # Constants and arithmetic helpers answers commonly need.
        "pi",
        "E",
        "I",
        "oo",
        "zoo",
        "nan",
        "factorial",
        "binomial",
        "gcd",
        "lcm",
        "floor",
        "ceiling",
        "Min",
        "Max",
        "root",
    }
)

_SYMPY_BLOCKED_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "bytearray",
        "bytes",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "hasattr",
        "help",
        "id",
        "input",
        "iter",
        "lambda",
        "locals",
        "memoryview",
        "next",
        "object",
        "open",
        "print",
        "quit",
        "setattr",
        "super",
        "type",
        "vars",
    }
)

_SYMPY_NAMESPACE: dict[str, object] | None = None
_SYMPY_TRANSFORMATIONS: tuple[object, ...] | None = None


def _reject_unsafe_sympy_tokens(
    tokens: list[tuple[int, str]], local_dict: dict, global_dict: dict
) -> list[tuple[int, str]]:
    """SymPy token transformation that refuses anything but pure mathematics."""
    for token_type, token_value in tokens:
        if token_type == tokenize.NAME:
            if token_value.startswith("__") or token_value.endswith("__"):
                raise ValueError(f"dunder name rejected: {token_value}")
            if token_value in _SYMPY_BLOCKED_NAMES:
                raise ValueError(f"blocked name: {token_value}")
        elif token_type == tokenize.OP and token_value == ".":
            raise ValueError("attribute access rejected")
        elif token_type == tokenize.STRING and token_value[:1] in ("f", "F"):
            raise ValueError("f-string rejected")
    return tokens


def _sympy_parse_namespace() -> dict[str, object]:
    """Lazily build (and return a copy of) the allowlisted parse namespace."""
    global _SYMPY_NAMESPACE
    if _SYMPY_NAMESPACE is None:
        import sympy

        namespace: dict[str, object] = {"__builtins__": {}}
        for name in sorted(_SYMPY_ALLOWED_NAMES):
            obj = getattr(sympy, name, None)
            if obj is not None:
                namespace[name] = obj
        _SYMPY_NAMESPACE = namespace
    return dict(_SYMPY_NAMESPACE)


def _sympy_transformations() -> tuple[object, ...]:
    """Return the cached transformation chain, guard first."""
    global _SYMPY_TRANSFORMATIONS
    if _SYMPY_TRANSFORMATIONS is None:
        from sympy.parsing.sympy_parser import standard_transformations

        _SYMPY_TRANSFORMATIONS = (_reject_unsafe_sympy_tokens,) + tuple(standard_transformations)
    return _SYMPY_TRANSFORMATIONS


def _symbolic_equivalent(pred: str, gold: str) -> bool:
    """True when ``pred`` and ``gold`` denote the same mathematical value.

    Parses both sides with ``evaluate=False`` inside the allowlisted namespace,
    then proves the difference is zero — symbolically when either side has
    free symbols, numerically to 20 digits otherwise.
    """
    if not pred or not gold or len(pred) > 120 or len(gold) > 120:
        return False
    if "__" in pred or "__" in gold:
        return False
    try:
        import sympy
        from sympy.parsing.sympy_parser import parse_expr

        transformations = _sympy_transformations()
        gp = parse_expr(
            _latex_to_sympy(gold),
            evaluate=False,
            global_dict=_sympy_parse_namespace(),
            transformations=transformations,
        )
        pp = parse_expr(
            _latex_to_sympy(pred),
            evaluate=False,
            global_dict=_sympy_parse_namespace(),
            transformations=transformations,
        )
        free = gp.free_symbols | pp.free_symbols
        if free:
            return bool(sympy.simplify(gp - pp) == 0)
        if sympy.simplify(gp - pp) == 0:
            return True
        diff = complex(sympy.N(gp - pp, 20))
        scale = max(1.0, abs(complex(sympy.N(gp, 20))))
        return abs(diff) <= 1e-9 * scale
    except Exception:
        return False
