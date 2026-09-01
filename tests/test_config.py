"""Configuration and aggregation regression tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from lite_bench.benchmarks.base import BenchmarkBase
from lite_bench.config import Config, load_config


class ConfigTests(unittest.TestCase):
    def test_partial_scores_do_not_receive_synthetic_zeroes(self) -> None:
        config = Config(categories={"one": ["a", "b"], "two": ["c"]})
        self.assertEqual(config.category_score({"a": 0.8}, "one"), 0.8)
        self.assertEqual(config.overall_score({"a": 0.8}), 0.8)

    def test_none_scores_excluded_from_aggregation(self) -> None:
        """A benchmark that failed to score (None) must be dropped, not treated
        as 0.0. The realistic failure mode: a provider error or scorer exception
        yields a None bench score, and a 0.0 must NOT be silently averaged in
        its place — that would tank an otherwise-good model's category score."""
        config = Config(categories={"math": ["aime", "math_500"], "code": ["humaneval"]})
        # aime present but None (failed); math_500 = 0.9 -> category "math" = 0.9.
        self.assertEqual(config.category_score({"aime": None, "math_500": 0.9}, "math"), 0.9)
        # A *real* 0.0 must still count (no synthetic-zero masking of failures).
        self.assertEqual(config.category_score({"aime": 0.0, "math_500": 0.8}, "math"), 0.4)
        # Every benchmark None -> whole category None (excluded from overall).
        self.assertIsNone(config.category_score({"aime": None, "math_500": None}, "math"))

    def test_overall_score_excludes_none_category_scores(self) -> None:
        """When an entire category has no numeric scores (all None), it must be
        excluded from the overall average rather than dragging it toward 0."""
        config = Config(categories={"math": ["aime", "math_500"], "code": ["humaneval", "mbpp"], "mcq": ["gpqa"]})
        scores = {"aime": None, "math_500": None, "humaneval": 0.6, "mbpp": 0.8, "gpqa": None}
        # Only "code" has a numeric category score (0.7); math and mcq are None.
        self.assertEqual(config.overall_score(scores), 0.7)
        # If everything is None, overall is None (no leaderboard entry).
        self.assertIsNone(config.overall_score({"aime": None, "humaneval": None, "gpqa": None}))

    def test_duplicate_model_names_are_rejected(self) -> None:
        content = """
models:
  - id: provider/one
    name: Same
  - id: provider/two
    name: Same
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "display names must be unique"):
                load_config(path)

    def test_dataset_revision_is_loaded(self) -> None:
        content = """
benchmarks:
  gpqa:
    dataset: example/dataset
    revision: abcdef
categories:
  category:
    benchmarks: [gpqa]
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(content, encoding="utf-8")
            self.assertEqual(load_config(path).benchmarks["gpqa"].revision, "abcdef")

    def test_unknown_benchmark_name_is_rejected(self) -> None:
        """A typo'd benchmark key must fail at config load — not surface as a
        one-line 'Skipping benchmark' hours into a production run."""
        content = """
benchmarks:
  humanevla:  # typo for humaneval
    dataset: example/dataset
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown benchmark"):
                load_config(path)

    def test_uncategorized_enabled_benchmark_warns(self) -> None:
        """An enabled benchmark in no category silently drops out of
        overall_score — the loader must warn about it."""
        import logging

        content = """
benchmarks:
  gpqa:
    dataset: example/dataset
    enabled: true
  aime:
    dataset: example/aime
    enabled: true
categories:
  science:
    benchmarks: [gpqa]
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(content, encoding="utf-8")
            with self.assertLogs("litebench.config", level=logging.WARNING) as logs:
                load_config(path)
            self.assertTrue(
                any("aime" in message and "categor" in message for message in logs.output),
                logs.output,
            )

    def test_max_retries_default_is_bounded(self) -> None:
        """The default retry budget is bounded (10) so unattended runs cannot
        hang forever on a persistent transient error."""
        content = """
benchmarks:
  gpqa:
    dataset: example/dataset
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(content, encoding="utf-8")
            self.assertEqual(load_config(path).settings.max_retries, 10)

    def test_thinking_effort_and_extra_params_are_loaded(self) -> None:
        content = """
models:
  - id: provider/model-one
    name: Model One (Max Thinking)
    thinking_effort: max
    extra_params:
      custom_param: 123
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(content, encoding="utf-8")
            cfg = load_config(path)
            self.assertEqual(cfg.models[0].thinking_effort, "max")
            self.assertEqual(cfg.models[0].extra_params, {"custom_param": 123})

    def test_empty_config_file_is_rejected(self) -> None:
        """An empty (or comment-only) file must not load as a valid, empty
        config: a truncated or wiped config would otherwise benchmark nothing
        and report success. The error must name the offending file."""
        for content in ("", "   \n\n", "# no config yet\n# models: []\n"):
            with self.subTest(content=content):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "config.yaml"
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError) as ctx:
                        load_config(path)
                message = str(ctx.exception)
                self.assertIn("contains no configuration", message)
                self.assertIn(str(path), message)

    def test_top_level_list_config_is_rejected_not_coerced(self) -> None:
        """`yaml.safe_load(...) or {}` turned a top-level list (including the
        empty list) into `{}`, silently bypassing schema validation."""
        for content in ("[]\n", "- one\n- two\n"):
            with self.subTest(content=content):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "config.yaml"
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError) as ctx:
                        load_config(path)
                self.assertIn("must be a mapping", str(ctx.exception))
                self.assertIn(str(path), str(ctx.exception))

    def test_malformed_yaml_raises_actionable_value_error(self) -> None:
        """A syntax error must surface as a ValueError naming the file, not as
        a raw yaml ScannerError/ParserError escaping to the caller."""
        content = "models:\n  - id: provider/one\n   name: Broken\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(content, encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_config(path)
        message = str(ctx.exception)
        self.assertNotIsInstance(ctx.exception, yaml.YAMLError)
        self.assertIn(str(path), message)
        self.assertIn("Invalid YAML syntax", message)

    def test_dynamic_benchmark_swapping_via_config_yaml(self) -> None:
        from lite_bench.benchmarks import REGISTRY, create_benchmark

        content = """
models:
  - id: provider/model-a
    name: Model A
benchmarks:
  custom_bench:
    class_path: tests.test_config:CustomConfigTestBenchmark
    enabled: true
    dataset: custom/dataset
    num_samples: 25
    extra_params:
      custom_flag: true
categories:
  custom_category:
    benchmarks: [custom_bench]
settings:
  request_timeout: 60
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(content, encoding="utf-8")

            try:
                cfg = load_config(path)
                self.assertIn("custom_bench", cfg.benchmarks)
                bench_cfg = cfg.benchmarks["custom_bench"]
                self.assertEqual(
                    bench_cfg.class_path, "tests.test_config:CustomConfigTestBenchmark"
                )
                self.assertEqual(bench_cfg.extra_params, {"custom_flag": True})

                # Verify instantiation via factory
                instance = create_benchmark("custom_bench", bench_cfg, cfg.settings)
                self.assertIsInstance(instance, CustomConfigTestBenchmark)
                self.assertEqual(instance.format_prompt({"text": "hello"}), "Custom: hello")
            finally:
                REGISTRY.unregister("custom_bench")

    def test_unknown_benchmark_without_class_path_is_rejected(self) -> None:
        content = """
benchmarks:
  nonexistent_benchmark:
    dataset: example/dataset
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown benchmark name"):
                load_config(path)

    def test_invalid_class_path_in_config_fails_loudly(self) -> None:
        content = """
benchmarks:
  broken_bench:
    class_path: invalid_pkg.module:MissingClass
    dataset: example/dataset
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(content, encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_config(path)
            self.assertIn("broken_bench", str(ctx.exception))
            self.assertIn(str(path), str(ctx.exception))

    def test_custom_benchmark_with_procedural_questions_omits_dataset(self) -> None:
        from lite_bench.benchmarks import REGISTRY

        content = """
benchmarks:
  procedural_bench:
    class_path: tests.test_config:CustomConfigTestBenchmark
categories:
  procedural:
    benchmarks: [procedural_bench]
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(content, encoding="utf-8")
            try:
                cfg = load_config(path)
                self.assertIn("procedural_bench", cfg.benchmarks)
                self.assertEqual(cfg.benchmarks["procedural_bench"].dataset, "")
            finally:
                REGISTRY.unregister("procedural_bench")


class CustomConfigTestBenchmark(BenchmarkBase):
    """Fixture class for dynamic swapping config tests inheriting from BenchmarkBase."""

    name = "custom_config_bench"
    display_name = "Custom Config Benchmark"

    def format_prompt(self, question: dict) -> str:
        return f"Custom: {question.get('text', '')}"

    def evaluate(self, question: dict, response: str) -> float:
        return 1.0 if "custom_correct" in response else 0.0


if __name__ == "__main__":
    unittest.main()
