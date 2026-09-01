"""Adversarial stress test suite for BenchmarkRegistry, dynamic swapping, and config loading.

Milestone 1 Challenger 1 Empirical Verification:
- Multi-threaded concurrent registrations, lookups, unregistrations, and creations.
- Dynamic class_path resolution with valid, malformed, non-existent, and non-subclass classes.
- Decorator usage variants, alias collisions, orphan alias handling, and category filtering.
- config.yaml loading with custom benchmarks, invalid class paths, and malformed structures.
"""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

import yaml

from lite_bench.benchmarks import (
    BENCHMARK_CLASSES,
    REGISTRY,
    BenchmarkBase,
    BenchmarkRegistry,
    create_benchmark,
    get_benchmark_class,
    get_benchmark_spec,
    list_benchmarks,
    register_benchmark,
)
from lite_bench.config import BenchmarkConfig, Settings, load_config


class DummyBench(BenchmarkBase):
    name = "dummy_bench"

    def format_prompt(self, question: dict) -> str:
        return "dummy prompt"

    def evaluate(self, question: dict, response: str) -> float:
        return 1.0


class SecondDummyBench(BenchmarkBase):
    name = "second_dummy"

    def format_prompt(self, question: dict) -> str:
        return "second dummy prompt"

    def evaluate(self, question: dict, response: str) -> float:
        return 0.5


class AdversarialConcurrencyTests(unittest.TestCase):
    """Stress test BenchmarkRegistry under heavy multi-threaded concurrent load."""

    def setUp(self) -> None:
        self.registry = BenchmarkRegistry()
        self.registry.reset_to_defaults()
        self.settings = Settings(code_exec_timeout=5, allow_unsafe_code_execution=True)
        self.config = BenchmarkConfig(name="dummy", enabled=True, dataset="test")

    def test_high_concurrency_mixed_operations(self) -> None:
        """50 threads concurrently registering, unregistering, reading, creating, and listing."""
        num_threads, iters, errors, barrier = 50, 40, [], threading.Barrier(50)

        def worker(tid: int) -> None:
            barrier.wait()
            bname, aname = f"thread_bench_{tid}", f"alias_{tid}"
            for i in range(iters):
                try:
                    self.registry.register(bname, DummyBench, aliases=[aname], category="c_test", override=True)
                    if self.registry.get(bname) is not DummyBench or self.registry.get(aname) is not DummyBench:
                        errors.append(f"T{tid}: get mismatch")
                    if not self.registry.has(bname) or not self.registry.has(aname):
                        errors.append(f"T{tid}: has mismatch")
                    spec = self.registry.get_spec(bname)
                    if spec.name != bname or spec.category != "c_test":
                        errors.append(f"T{tid}: spec mismatch")
                    if not isinstance(self.registry.create(bname, self.config, self.settings), DummyBench):
                        errors.append(f"T{tid}: create mismatch")
                    if len(self.registry.list_benchmarks()) < 17:
                        errors.append(f"T{tid}: list too small")
                    if i % 2 == 0:
                        self.registry.unregister(bname)
                except Exception as exc:
                    errors.append(f"T{tid} exc: {exc}")

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        for t in threads:
            self.assertFalse(t.is_alive(), "Thread hung during concurrency test")
        self.assertEqual(errors, [], f"Concurrency errors: {errors[:5]}")

    def test_proxy_mapping_concurrent_iteration_safety(self) -> None:
        """Iterating over BENCHMARK_CLASSES mapping view while other threads mutate it."""
        from lite_bench.benchmarks.registry import _BenchmarkClassesProxy

        proxy, stop_event, errors = _BenchmarkClassesProxy(self.registry), threading.Event(), []

        def mutator() -> None:
            idx = 0
            while not stop_event.is_set():
                name = f"mut_{idx % 20}"
                self.registry.register(name, DummyBench, override=True)
                if idx % 3 == 0:
                    self.registry.unregister(name)
                idx += 1

        def reader() -> None:
            while not stop_event.is_set():
                try:
                    _ = list(proxy.keys()), list(proxy.values()), list(proxy.items()), list(proxy), proxy.copy(), len(proxy)
                except Exception as e:
                    errors.append(f"Reader exc: {e}")
                    break

        threads = [threading.Thread(target=mutator) for _ in range(4)] + [threading.Thread(target=reader) for _ in range(4)]
        for t in threads:
            t.start()
        threading.Event().wait(1.0)
        stop_event.set()
        for t in threads:
            t.join(timeout=5.0)
        self.assertEqual(errors, [])


class AdversarialClassPathResolutionTests(unittest.TestCase):
    """Stress test dynamic class_path resolution with invalid, malformed, and hostile strings."""

    def test_valid_class_path_formats(self) -> None:
        from lite_bench.benchmarks.choice_bench import ARCBenchmark, GPQABenchmark
        from lite_bench.benchmarks.math.evaluators import GSM8KBenchmark

        self.assertIs(BenchmarkRegistry.load_class("lite_bench.benchmarks.choice_bench:GPQABenchmark"), GPQABenchmark)
        self.assertIs(BenchmarkRegistry.resolve_class_path("lite_bench.benchmarks.math.evaluators:GSM8KBenchmark"), GSM8KBenchmark)
        self.assertIs(BenchmarkRegistry.resolve_class_path("lite_bench.benchmarks.choice_bench.ARCBenchmark"), ARCBenchmark)

    def test_malformed_and_empty_class_path_strings(self) -> None:
        for invalid in ["", "   ", "\t\n", ":Class", "Mod:", ".Class", "Mod.", "nosep", 123, None, [], {}, "a:b:c"]:
            with self.subTest(invalid=invalid):
                with self.assertRaises((ValueError, TypeError)):
                    BenchmarkRegistry.load_class(invalid)  # type: ignore[arg-type]

    def test_nonexistent_module_and_class_attributes(self) -> None:
        with self.assertRaises(ValueError) as ctx1:
            BenchmarkRegistry.load_class("nonexistent_pkg_123:SomeBench")
        self.assertIn("Failed to import module", str(ctx1.exception))

        with self.assertRaises(ValueError) as ctx2:
            BenchmarkRegistry.load_class("lite_bench.benchmarks.base:NoSuchClass")
        self.assertIn("does not define class", str(ctx2.exception))

    def test_non_subclass_and_base_class_rejections(self) -> None:
        for item in ["pathlib:Path", "builtins:dict", "unittest:TestCase", "math:sin", "lite_bench.benchmarks.base:BenchmarkBase"]:
            with self.subTest(item=item):
                with self.assertRaises(TypeError) as ctx:
                    BenchmarkRegistry.load_class(item)
                self.assertIn("is not a subclass of BenchmarkBase", str(ctx.exception))

    def test_get_auto_loads_valid_class_path_dot_notation(self) -> None:
        from lite_bench.benchmarks.choice_bench import GPQABenchmark
        reg = BenchmarkRegistry()
        reg.reset_to_defaults()
        self.assertIs(reg.get("lite_bench.benchmarks.choice_bench.GPQABenchmark"), GPQABenchmark)
        self.assertTrue(reg.has("lite_bench.benchmarks.choice_bench.GPQABenchmark"))

    def test_get_with_colon_class_path_loading(self) -> None:
        from lite_bench.benchmarks.choice_bench import GPQABenchmark
        reg = BenchmarkRegistry()
        reg.reset_to_defaults()
        cls = reg.get("lite_bench.benchmarks.choice_bench:GPQABenchmark")
        self.assertIs(cls, GPQABenchmark, "REGISTRY.get('module:Class') failed to resolve and register class with colon")


class AdversarialDecoratorAndAliasesTests(unittest.TestCase):
    """Stress test decorator registration, alias collisions, and unregistration edge cases."""

    def setUp(self) -> None:
        self.reg = BenchmarkRegistry()
        self.reg.reset_to_defaults()

    def test_decorator_forms_on_custom_registry(self) -> None:
        @self.reg.register("form1_bench", aliases=["f1"], category="test_cat")
        class Form1(BenchmarkBase):
            def format_prompt(self, q: dict) -> str: return ""
            def evaluate(self, q: dict, r: str) -> float: return 1.0

        self.assertIs(self.reg.get("form1_bench"), Form1)
        self.assertIs(self.reg.get("f1"), Form1)

        @self.reg.register()
        class InferredBench(BenchmarkBase):
            name = "inferred_name"
            def format_prompt(self, q: dict) -> str: return ""
            def evaluate(self, q: dict, r: str) -> float: return 1.0

        self.assertIs(self.reg.get("inferred_name"), InferredBench)

        @self.reg.register
        class BareBench(BenchmarkBase):
            name = "bare_bench"
            def format_prompt(self, q: dict) -> str: return ""
            def evaluate(self, q: dict, r: str) -> float: return 1.0

        self.assertIs(self.reg.get("bare_bench"), BareBench)

    def test_global_helper_functions_and_decorator(self) -> None:
        try:
            @register_benchmark("global_dec_bench", aliases=["g_alias"], category="global_cat")
            class GlobalDecBench(BenchmarkBase):
                def format_prompt(self, q: dict) -> str: return ""
                def evaluate(self, q: dict, r: str) -> float: return 1.0

            self.assertIn("global_dec_bench", list_benchmarks())
            self.assertEqual(get_benchmark_class("global_dec_bench"), GlobalDecBench)
            self.assertEqual(get_benchmark_class("g_alias"), GlobalDecBench)
            self.assertEqual(get_benchmark_spec("global_dec_bench").category, "global_cat")
            inst = create_benchmark("global_dec_bench", BenchmarkConfig(name="global_dec_bench", enabled=True, dataset="d"), Settings())
            self.assertIsInstance(inst, GlobalDecBench)
        finally:
            REGISTRY.unregister("global_dec_bench")

    def test_alias_collision_and_override_behavior(self) -> None:
        self.reg.register("bench_a", DummyBench, aliases=["shared_alias"])
        with self.assertRaises(ValueError) as ctx:
            self.reg.register("bench_b", SecondDummyBench, aliases=["shared_alias"], override=False)
        self.assertIn("already registered", str(ctx.exception))
        self.reg.register("bench_b", SecondDummyBench, aliases=["shared_alias"], override=True)
        self.assertIs(self.reg.get("shared_alias"), SecondDummyBench)

    def test_alias_unregistration_side_effect_on_overridden_alias(self) -> None:
        self.reg.register("bench_a", DummyBench, aliases=["shared_alias"])
        self.reg.register("bench_b", SecondDummyBench, aliases=["shared_alias"], override=True)
        self.assertIs(self.reg.get("shared_alias"), SecondDummyBench)
        self.reg.unregister("bench_a")
        self.assertIs(self.reg.get("shared_alias"), SecondDummyBench, "Unregistering bench_a corrupted bench_b's shared_alias!")

    def test_reregister_with_different_aliases_dangling_alias_bug(self) -> None:
        self.reg.register("bench_a", DummyBench, aliases=["a1", "a2"])
        self.reg.register("bench_a", DummyBench, aliases=["a3"], override=True)
        self.reg.unregister("bench_a")
        try:
            self.reg.register("bench_c", SecondDummyBench, aliases=["a1"], override=False)
        except ValueError as e:
            self.fail(f"Dangling alias 'a1' prevented bench_c registration: {e}")

    def test_unregistration_and_reset_to_defaults(self) -> None:
        self.reg.register("temp_bench", DummyBench, aliases=["temp_alias"])
        self.assertTrue(self.reg.has("temp_bench") and self.reg.has("temp_alias"))
        self.assertTrue(self.reg.unregister("temp_bench"))
        self.assertFalse(self.reg.has("temp_bench") or self.reg.has("temp_alias"))
        self.reg.clear()
        self.assertEqual(len(self.reg.list_benchmarks()), 0)
        self.reg.reset_to_defaults()
        self.assertEqual(len(self.reg.list_benchmarks()), 17)
        for expected in ["humaneval", "gpqa", "gsm8k", "math_500", "scibench", "scicode"]:
            self.assertTrue(self.reg.has(expected), f"Missing built-in {expected} after reset")

    def test_category_filtering(self) -> None:
        math_benches = self.reg.list_benchmarks(category="math")
        self.assertTrue(all(b in math_benches for b in ["gsm8k", "aime", "math_500"]))
        self.assertNotIn("humaneval", math_benches)
        coding_names = [s.name for s in self.reg.list_specs(category="coding")]
        self.assertTrue("humaneval" in coding_names and "bigcodebench" in coding_names and "gpqa" not in coding_names)


class AdversarialConfigLoadingTests(unittest.TestCase):
    """Stress test config.yaml loading with dynamic benchmarks, invalid configs, and path traversal."""

    def setUp(self) -> None:
        REGISTRY.reset_to_defaults()

    def tearDown(self) -> None:
        REGISTRY.reset_to_defaults()

    def _write_config(self, data: dict) -> Path:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".yaml", mode="w", encoding="utf-8")
        yaml.dump(data, tmp)
        tmp.close()
        return Path(tmp.name)

    def test_config_loads_custom_benchmark_with_class_path(self) -> None:
        cfg_data = {
            "models": [{"id": "test-model", "name": "Test Model"}],
            "benchmarks": {
                "custom_choice": {
                    "enabled": True,
                    "class_path": "lite_bench.benchmarks.choice_bench:GPQABenchmark",
                    "num_samples": 5,
                }
            },
            "categories": {"custom_cat": {"benchmarks": ["custom_choice"]}},
            "settings": {"temperature": 0.0},
        }
        cfg_path = self._write_config(cfg_data)
        try:
            config = load_config(cfg_path)
            self.assertIn("custom_choice", config.benchmarks)
            self.assertEqual(config.benchmarks["custom_choice"].class_path, "lite_bench.benchmarks.choice_bench:GPQABenchmark")
            self.assertIn("custom_choice", BENCHMARK_CLASSES)
            self.assertEqual(REGISTRY.get("custom_choice").__name__, "GPQABenchmark")
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_config_override_builtin_benchmark(self) -> None:
        cfg_data = {
            "models": [{"id": "test-model", "name": "Test Model"}],
            "benchmarks": {
                "gsm8k": {
                    "enabled": True,
                    "dataset": "test",
                    "class_path": "lite_bench.benchmarks.choice_bench:GPQABenchmark",
                    "num_samples": 5,
                }
            },
            "categories": {"math": {"benchmarks": ["gsm8k"]}},
        }
        cfg_path = self._write_config(cfg_data)
        try:
            _ = load_config(cfg_path)
            self.assertIs(REGISTRY.get("gsm8k").__name__, "GPQABenchmark")
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_config_fails_fast_on_unknown_benchmark_without_class_path(self) -> None:
        cfg_data = {
            "models": [{"id": "test-model", "name": "Test Model"}],
            "benchmarks": {"unknown_bench_typo": {"enabled": True, "dataset": "test"}},
            "categories": {"cat": {"benchmarks": ["unknown_bench_typo"]}},
        }
        cfg_path = self._write_config(cfg_data)
        try:
            with self.assertRaises(ValueError) as ctx:
                load_config(cfg_path)
            self.assertIn("Unknown benchmark name(s)", str(ctx.exception))
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_config_fails_on_invalid_class_path(self) -> None:
        cfg_data = {
            "models": [{"id": "test-model", "name": "Test Model"}],
            "benchmarks": {"bad_custom": {"enabled": True, "class_path": "nonexistent_pkg:NonexistentClass"}},
            "categories": {"cat": {"benchmarks": ["bad_custom"]}},
        }
        cfg_path = self._write_config(cfg_data)
        try:
            with self.assertRaises(ValueError) as ctx:
                load_config(cfg_path)
            self.assertIn("Failed to load custom benchmark 'bad_custom'", str(ctx.exception))
        finally:
            cfg_path.unlink(missing_ok=True)

    def test_config_strict_yaml_and_traversal_guards(self) -> None:
        # 1. Traversal in results_dir
        cfg_traversal = {
            "models": [{"id": "m", "name": "M"}],
            "benchmarks": {"gsm8k": {"enabled": True, "dataset": "test"}},
            "categories": {"math": {"benchmarks": ["gsm8k"]}},
            "settings": {"results_dir": "../sensitive_dir"},
        }
        p1 = self._write_config(cfg_traversal)
        try:
            with self.assertRaises(ValueError) as ctx:
                load_config(p1)
            self.assertIn("relative path without traversal", str(ctx.exception))
        finally:
            p1.unlink(missing_ok=True)

        # 2. Unknown benchmark key
        cfg_bad_key = {
            "models": [{"id": "m", "name": "M"}],
            "benchmarks": {"gsm8k": {"enabled": True, "dataset": "test", "unexpected_key_xyz": 123}},
            "categories": {"math": {"benchmarks": ["gsm8k"]}},
        }
        p2 = self._write_config(cfg_bad_key)
        try:
            with self.assertRaises(ValueError) as ctx:
                load_config(p2)
            self.assertIn("has unknown keys", str(ctx.exception))
        finally:
            p2.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
