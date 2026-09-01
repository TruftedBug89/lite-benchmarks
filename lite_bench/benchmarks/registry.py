"""The benchmark registry: discovery, registration, lifecycle, and dynamic loading.

Responsibility
--------------
Map benchmark identifiers used in ``config.yaml`` or plugin entry points to their
implementation classes, provide thread-safe registration and creation factories,
and expose backward-compatible mapping views.

Invariants
----------
* **Thread-safe**: All state mutations and lookups on the registry are protected
  by a reentrant lock (RLock).
* **Strict validation**: Registered classes MUST subclass `BenchmarkBase` and must
  not be `BenchmarkBase` itself.
* **Backward compatibility**: `BENCHMARK_CLASSES` acts as a live mapping view of all
  registered benchmarks so existing code and tests continue to work without changes.
* **Determinism**: Shipped benchmarks keep `uses_judge = False` unless explicitly reviewed.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import re
import threading
from collections.abc import ItemsView, Iterator, KeysView, Mapping, Sequence, ValuesView
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..logging_utils import get_logger
from .base import BenchmarkBase

if TYPE_CHECKING:
    from ..config import BenchmarkConfig, Settings

_log = get_logger("registry")

_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_.:-]+$")


@dataclass(frozen=True)
class BenchmarkSpec:
    """Immutable metadata record for a registered benchmark."""

    name: str
    cls: type[BenchmarkBase]
    aliases: tuple[str, ...] = ()
    category: str | None = None
    description: str = ""
    display_name: str = ""
    is_builtin: bool = False
    class_path: str | None = None
    uses_judge: bool = False
    requires_code_execution: bool = False


class BenchmarkRegistry:
    """Thread-safe registry managing benchmark implementations and metadata."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._specs: dict[str, BenchmarkSpec] = {}
        self._aliases: dict[str, str] = {}

    def register(
        self,
        name: str | type[BenchmarkBase] | None = None,
        cls: type[BenchmarkBase] | None = None,
        *,
        aliases: Sequence[str] | None = None,
        category: str | None = None,
        description: str | None = None,
        is_builtin: bool = False,
        class_path: str | None = None,
        override: bool = False,
    ) -> Any:
        """Register a benchmark class in the registry (or act as decorator)."""
        # Case 1: Called as decorator `@register(...)`
        if cls is None and isinstance(name, (str, type(None))):
            target_name = name

            def decorator(target_cls: type[BenchmarkBase]) -> type[BenchmarkBase]:
                self.register(
                    name=target_name,
                    cls=target_cls,
                    aliases=aliases,
                    category=category,
                    description=description,
                    is_builtin=is_builtin,
                    class_path=class_path,
                    override=override,
                )
                return target_cls

            return decorator

        # Case 2: Called as `@register` directly or as method `register(name, cls)`
        if cls is None and isinstance(name, type):
            target_cls = name
            target_name = getattr(target_cls, "name", "") or target_cls.__name__.lower()
        elif cls is not None:
            target_cls = cls
            if isinstance(name, str):
                target_name = name
            else:
                target_name = getattr(target_cls, "name", "") or target_cls.__name__.lower()
        else:
            raise ValueError("Invalid registration arguments: target class could not be resolved.")

        if not (isinstance(target_cls, type) and issubclass(target_cls, BenchmarkBase) and target_cls is not BenchmarkBase):
            raise TypeError(f"Cannot register {target_cls!r}: Must be a subclass of BenchmarkBase.")

        if not target_name or not isinstance(target_name, str) or not _NAME_PATTERN.match(target_name):
            raise ValueError(f"Invalid benchmark name '{target_name}'.")

        norm_aliases = tuple(
            a for a in (aliases or getattr(target_cls, "aliases", ())) if isinstance(a, str) and a != target_name
        )
        cat = category or getattr(target_cls, "category", None)
        desc = description or getattr(target_cls, "description", "") or (target_cls.__doc__ or "").strip().split("\n\n")[0]
        disp_name = getattr(target_cls, "display_name", "") or target_name
        u_judge = bool(getattr(target_cls, "uses_judge", False))
        req_code = bool(getattr(target_cls, "requires_code_execution", False))

        spec = BenchmarkSpec(
            name=target_name,
            cls=target_cls,
            aliases=norm_aliases,
            category=cat,
            description=desc,
            display_name=disp_name,
            is_builtin=is_builtin,
            class_path=class_path,
            uses_judge=u_judge,
            requires_code_execution=req_code,
        )

        with self._lock:
            if not override:
                if target_name in self._specs and self._specs[target_name].cls is not target_cls:
                    raise ValueError(f"Benchmark '{target_name}' is already registered.")
                for alias in norm_aliases:
                    if alias in self._aliases and self._aliases[alias] != target_name:
                        raise ValueError(f"Alias '{alias}' is already registered.")

            if target_name in self._specs:
                old_spec = self._specs[target_name]
                for old_alias in old_spec.aliases:
                    if old_alias not in norm_aliases and self._aliases.get(old_alias) == target_name:
                        self._aliases.pop(old_alias, None)

            self._specs[target_name] = spec
            for alias in norm_aliases:
                self._aliases[alias] = target_name

        return target_cls

    def unregister(self, name: str) -> bool:
        """Unregister a benchmark by canonical name or alias."""
        with self._lock:
            canonical = self._aliases.get(name, name)
            if canonical not in self._specs:
                return False
            spec = self._specs.pop(canonical)
            for alias in spec.aliases:
                if self._aliases.get(alias) == canonical:
                    self._aliases.pop(alias, None)
            return True

    def get(self, name: str, default: Any = None) -> type[BenchmarkBase] | Any:
        """Retrieve a registered benchmark class by canonical name or alias."""
        with self._lock:
            canonical = self._aliases.get(name, name)
            if canonical in self._specs:
                return self._specs[canonical].cls

            if ":" in name or (name.count(".") > 1 and not name.endswith(".py")):
                try:
                    cls = self.load_class(name)
                    self.register(name, cls, override=True)
                    return cls
                except Exception:
                    pass

            return default

    def get_spec(self, name: str) -> BenchmarkSpec:
        """Get the BenchmarkSpec metadata for a registered benchmark."""
        with self._lock:
            canonical = self._aliases.get(name, name)
            if canonical in self._specs:
                return self._specs[canonical]
            raise KeyError(f"Benchmark '{name}' is not registered.")

    def has(self, name: str) -> bool:
        """Check if a benchmark is registered under canonical name or alias."""
        with self._lock:
            canonical = self._aliases.get(name, name)
            return canonical in self._specs

    def create(self, name: str, config: BenchmarkConfig, settings: Settings) -> BenchmarkBase:
        """Instantiate a benchmark registered under ``name`` or configured via ``config``."""
        with self._lock:
            cls = self.get(name)
            if cls is None and getattr(config, "class_path", None):
                cls = self.load_class(config.class_path)
                self.register(name, cls, class_path=config.class_path, override=True)

            if cls is None:
                available = self.list_benchmarks()
                raise ValueError(f"Unknown benchmark: {name}. Registered benchmarks: {available}")

            return cls(config, settings)

    def list_benchmarks(self, category: str | None = None) -> list[str]:
        """List sorted canonical names of registered benchmarks."""
        with self._lock:
            if category is None:
                return sorted(self._specs.keys())
            return sorted(name for name, spec in self._specs.items() if spec.category == category)

    def list_specs(self, category: str | None = None) -> list[BenchmarkSpec]:
        """List all BenchmarkSpec records, optionally filtered by category."""
        with self._lock:
            if category is None:
                return list(self._specs.values())
            return [spec for spec in self._specs.values() if spec.category == category]

    @staticmethod
    def load_class(class_path: str) -> type[BenchmarkBase]:
        """Dynamically load and validate a BenchmarkBase subclass from a class-path string."""
        if not isinstance(class_path, str) or not class_path.strip():
            raise ValueError("class_path must be a non-empty string.")

        path = class_path.strip()
        if ":" in path:
            mod_name, class_name = path.split(":", 1)
        elif "." in path:
            mod_name, class_name = path.rsplit(".", 1)
        else:
            raise ValueError(f"Invalid class_path format: '{class_path}'.")

        if not mod_name or not class_name:
            raise ValueError(f"Invalid class_path format: '{class_path}'.")

        import sys

        mod = sys.modules.get(mod_name)
        if mod is None:
            try:
                mod = importlib.import_module(mod_name)
            except Exception as e:
                short_name = mod_name.rsplit(".", 1)[-1]
                if short_name in sys.modules:
                    mod = sys.modules[short_name]
                else:
                    import os

                    cwd = os.getcwd()
                    if cwd not in sys.path:
                        sys.path.insert(0, cwd)
                        try:
                            mod = importlib.import_module(mod_name)
                        except Exception:
                            raise ValueError(
                                f"Failed to import module '{mod_name}' for benchmark '{class_path}': {e}"
                            ) from e
                    else:
                        raise ValueError(
                            f"Failed to import module '{mod_name}' for benchmark '{class_path}': {e}"
                        ) from e

        cls = getattr(mod, class_name, None)
        if cls is None:
            raise ValueError(f"Module '{mod_name}' does not define class '{class_name}'.")

        if not (isinstance(cls, type) and issubclass(cls, BenchmarkBase) and cls is not BenchmarkBase):
            raise TypeError(f"'{class_path}' resolved to {cls!r}, which is not a subclass of BenchmarkBase.")

        return cls

    resolve_class_path = staticmethod(load_class)

    def register_from_class_path(
        self,
        name: str,
        class_path: str,
        *,
        aliases: Sequence[str] | None = None,
        category: str | None = None,
        override: bool = True,
    ) -> type[BenchmarkBase]:
        """Load and register a benchmark from a dynamic class-path."""
        cls = self.load_class(class_path)
        self.register(name=name, cls=cls, aliases=aliases, category=category, class_path=class_path, override=override)
        return cls

    register_class_path = register_from_class_path

    def discover_entry_points(self, group: str = "lite_bench.benchmarks", override: bool = False) -> int:
        """Discover and register benchmark plugins declared via entry points."""
        count = 0
        try:
            eps = importlib.metadata.entry_points(group=group)
        except TypeError:
            all_eps = importlib.metadata.entry_points()
            eps = all_eps.get(group, []) if isinstance(all_eps, dict) else all_eps.select(group=group)

        for ep in eps:
            try:
                loaded = ep.load()
                if isinstance(loaded, type) and issubclass(loaded, BenchmarkBase) and loaded is not BenchmarkBase:
                    self.register(name=ep.name, cls=loaded, is_builtin=False, class_path=getattr(ep, "value", None), override=override)
                    count += 1
                else:
                    _log.warning("Entry point '%s' in group '%s' is not a BenchmarkBase subclass.", ep.name, group)
            except Exception as e:
                _log.warning("Failed to load benchmark entry point '%s': %s", ep.name, e)

        return count

    load_entry_points = discover_entry_points

    def clear(self) -> None:
        """Clear all registered benchmarks and aliases."""
        with self._lock:
            self._specs.clear()
            self._aliases.clear()

    def reset_to_defaults(self) -> None:
        """Reset registry to only default built-in benchmarks."""
        with self._lock:
            self.clear()
            _register_builtin_benchmarks(self)


class _BenchmarkClassesProxy(Mapping[str, type[BenchmarkBase]]):
    """Backward-compatible mapping proxy for BENCHMARK_CLASSES."""

    def __init__(self, registry: BenchmarkRegistry) -> None:
        self._registry = registry

    def __getitem__(self, key: str) -> type[BenchmarkBase]:
        cls = self._registry.get(key)
        if cls is None:
            raise KeyError(key)
        return cls

    def __setitem__(self, key: str, value: type[BenchmarkBase]) -> None:
        self._registry.register(key, value, override=True)

    def __delitem__(self, key: str) -> None:
        if not self._registry.unregister(key):
            raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._registry.list_benchmarks())

    def __len__(self) -> int:
        return len(self._registry.list_benchmarks())

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self._registry.has(key)

    def get(self, key: str, default: Any = None) -> Any:
        return self._registry.get(key, default)

    def keys(self) -> KeysView[str]:
        return {name: self._registry.get(name) for name in self._registry.list_benchmarks()}.keys()

    def values(self) -> ValuesView[type[BenchmarkBase]]:
        return {name: self._registry.get(name) for name in self._registry.list_benchmarks()}.values()

    def items(self) -> ItemsView[str, type[BenchmarkBase]]:
        return {name: self._registry.get(name) for name in self._registry.list_benchmarks()}.items()

    def copy(self) -> dict[str, type[BenchmarkBase]]:
        return {name: self._registry.get(name) for name in self._registry.list_benchmarks()}

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return dict(self) == dict(other)
        return False

    def __repr__(self) -> str:
        return repr(dict(self))


# Global default registry instance and mapping proxy
REGISTRY: BenchmarkRegistry = BenchmarkRegistry()
BENCHMARK_CLASSES: Mapping[str, type[BenchmarkBase]] = _BenchmarkClassesProxy(REGISTRY)


def register_benchmark(
    name: str | type[BenchmarkBase] | None = None,
    cls: type[BenchmarkBase] | None = None,
    *,
    aliases: Sequence[str] | None = None,
    category: str | None = None,
    description: str | None = None,
    override: bool = False,
) -> Any:
    """Decorator or function to register a benchmark class in the global registry."""
    return REGISTRY.register(
        name=name,
        cls=cls,
        aliases=aliases,
        category=category,
        description=description,
        override=override,
    )


def create_benchmark(name: str, config: BenchmarkConfig, settings: Settings) -> BenchmarkBase:
    """Instantiate the benchmark registered under ``name`` or configured via ``config``."""
    return REGISTRY.create(name, config, settings)


def get_benchmark_class(name: str) -> type[BenchmarkBase] | None:
    """Retrieve the benchmark class registered under ``name``."""
    return REGISTRY.get(name)


def list_benchmarks(category: str | None = None) -> list[str]:
    """List names of registered benchmarks."""
    return REGISTRY.list_benchmarks(category=category)


def get_benchmark_spec(name: str) -> BenchmarkSpec:
    """Retrieve metadata spec for benchmark ``name``."""
    return REGISTRY.get_spec(name)


def _register_builtin_benchmarks(reg: BenchmarkRegistry) -> None:
    """Populate default registry with the 17 shipped benchmark implementations."""
    from .choice_bench import ARCBenchmark, GPQABenchmark, MMLUProBenchmark, SuperGPQABenchmark
    from .code_bench import (
        BigCodeBenchBenchmark,
        BigCodeBenchHardBenchmark,
        HumanEvalBenchmark,
        HumanEvalPlusBenchmark,
        MBPPBenchmark,
        MBPPPlusBenchmark,
        SciCodeBenchmark,
    )
    from .math import AIMEBenchmark, GSM8KBenchmark, MATH500Benchmark, SciBenchBenchmark
    from .qa_bench import IFEvalBenchmark, TauBenchBenchmark

    builtins: list[tuple[str, type[BenchmarkBase], tuple[str, ...], str, str]] = [
        ("humaneval", HumanEvalBenchmark, ("human_eval",), "coding", "HumanEval"),
        ("humanevalplus", HumanEvalPlusBenchmark, ("human_eval_plus", "humaneval_plus"), "coding", "HumanEval+"),
        ("mbpp", MBPPBenchmark, (), "coding", "MBPP"),
        ("mbppplus", MBPPPlusBenchmark, ("mbpp_plus",), "coding", "MBPP+"),
        ("bigcodebench", BigCodeBenchBenchmark, ("bcb",), "coding", "BigCodeBench"),
        ("bigcodebench_hard", BigCodeBenchHardBenchmark, ("bcb_hard",), "coding", "BigCodeBench Hard"),
        ("scicode", SciCodeBenchmark, (), "coding", "SciCode"),
        ("gpqa", GPQABenchmark, ("gpqa_diamond",), "science", "GPQA Diamond"),
        ("scibench", SciBenchBenchmark, ("sci_bench",), "science", "SciBench"),
        ("arc", ARCBenchmark, ("arc_challenge",), "science", "ARC Challenge"),
        ("gsm8k", GSM8KBenchmark, (), "math", "GSM8K"),
        ("aime", AIMEBenchmark, ("aime_2024",), "math", "AIME"),
        ("math_500", MATH500Benchmark, ("math500", "math-500"), "math", "MATH-500"),
        ("mmlu_pro", MMLUProBenchmark, ("mmlu-pro", "mmlupro"), "knowledge", "MMLU-Pro"),
        ("supergpqa", SuperGPQABenchmark, ("super_gpqa",), "knowledge", "SuperGPQA"),
        ("ifeval", IFEvalBenchmark, ("if_eval",), "instruction", "IFEval"),
        ("tau_bench", TauBenchBenchmark, ("taubench", "tau-bench"), "instruction", "Tau-Bench"),
    ]

    for name, b_cls, aliases, cat, _disp in builtins:
        reg.register(name=name, cls=b_cls, aliases=aliases, category=cat, is_builtin=True, override=True)


# Initialize built-in benchmarks on import
_register_builtin_benchmarks(REGISTRY)

__all__ = [
    "BENCHMARK_CLASSES",
    "REGISTRY",
    "BenchmarkRegistry",
    "BenchmarkSpec",
    "create_benchmark",
    "get_benchmark_class",
    "get_benchmark_spec",
    "list_benchmarks",
    "register_benchmark",
]
