"""Configuration loading, validation, and score aggregation.

Invariants (do not "simplify" these away):

* **The YAML parse is strict and its errors are actionable.** ``yaml.YAMLError``
  never escapes as a raw ``ScannerError``/``ParserError``; it is re-raised as a
  ``ValueError`` naming the file.
* **No falsy-coalescing fallback.** ``yaml.safe_load(...) or {}`` would turn a
  top-level ``[]`` (and other falsey documents) into ``{}``, silently skipping
  schema validation. ``None`` (empty document) and ``[]`` (wrong shape) raise
  distinct, greppable errors instead.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .logging_utils import get_logger

_config_log = get_logger("config")

# Documented thinking_effort values (see config.yaml). Validated so a typo like
# "hig" fails fast at load time instead of being retried per-question per-benchmark.
_VALID_THINKING_EFFORTS = frozenset(
    {"max", "xhigh", "ultracode", "high", "medium", "mid", "low", "min"}
)
_MODEL_KEYS = frozenset(
    {
        "id",
        "name",
        "thinking_effort",
        "max_tokens",
        "api_base",
        "api_key_env",
        "extra_params",
        "quantization",
        "quant",
        "kv_quant",
        "flash_attention",
        "flash_attn",
    }
)
_BENCHMARK_KEYS = frozenset(
    {
        "enabled",
        "dataset",
        "num_samples",
        "split",
        "subset",
        "revision",
        "class_path",
        "extra_params",
    }
)
_SETTINGS_KEYS = frozenset(
    {
        "seed",
        "max_tokens",
        "temperature",
        "request_timeout",
        "code_exec_timeout",
        "max_retries",
        "max_concurrency",
        "max_concurrent_models",
        "results_dir",
        "charts_dir",
        "hf_token_env",
        "allow_unsafe_code_execution",
    }
)


@dataclass(frozen=True)
class ModelConfig:
    """A LiteLLM model identifier and its stable leaderboard label."""

    id: str
    name: str
    thinking_effort: str | None = None
    max_tokens: int | None = None
    api_base: str | None = None
    api_key_env: str | None = None
    quantization: str | None = None
    kv_quant: str | None = None
    flash_attention: bool | None = None
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkConfig:
    """Dataset source and sampling configuration for one benchmark."""

    name: str
    enabled: bool
    dataset: str = ""
    num_samples: int = 50
    split: str = "test"
    subset: str = ""
    revision: str | None = None
    class_path: str | None = None
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    max_tokens: int = 4096
    temperature: float = 0.0
    request_timeout: int = 120
    code_exec_timeout: int = 15
    # Attempts per question for transient provider errors. The default (10)
    # caps attempts with exponential backoff; 0 = wait indefinitely (until
    # Force Stop) — not recommended for unattended runs. A circuit breaker
    # additionally gives up after the same error repeats 3x in a row.
    # Permanent errors (context length, content filter) never retry.
    max_retries: int = 10
    max_concurrency: int = 5
    max_concurrent_models: int = 4
    results_dir: str = "results"
    charts_dir: str = "charts"
    hf_token_env: str = "HF_TOKEN"
    allow_unsafe_code_execution: bool = False

    @property
    def hf_token(self) -> str | None:
        """Return the optional Hugging Face token without persisting it."""
        return os.environ.get(self.hf_token_env) or None


@dataclass(frozen=True)
class Config:
    models: list[ModelConfig] = field(default_factory=list)
    benchmarks: dict[str, BenchmarkConfig] = field(default_factory=dict)
    categories: dict[str, list[str]] = field(default_factory=dict)
    settings: Settings = field(default_factory=Settings)

    def enabled_benchmarks(self) -> dict[str, BenchmarkConfig]:
        return {name: benchmark for name, benchmark in self.benchmarks.items() if benchmark.enabled}

    def benchmark_category(self, bench_name: str) -> str:
        for category, benchmarks in self.categories.items():
            if bench_name in benchmarks:
                return category
        return "other"

    def category_score(self, bench_scores: Mapping[str, float], category: str) -> float | None:
        scores = [
            bench_scores[name]
            for name in self.categories.get(category, [])
            if name in bench_scores and isinstance(bench_scores[name], (int, float))
        ]
        return sum(scores) / len(scores) if scores else None

    def overall_score(self, bench_scores: Mapping[str, float]) -> float | None:
        category_scores = [
            score
            for category in self.categories
            if (score := self.category_score(bench_scores, category)) is not None
        ]
        return sum(category_scores) / len(category_scores) if category_scores else None


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping.")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string.")
    return value.strip()


def _sample_count(value: Any, label: str) -> int:
    """Parse a sample count.

    Accepts a positive integer, or the string "all" / 0 (both meaning the
    full dataset). Sampling caps the graded questions; "all" evaluates every
    gradeable row in the dataset.
    """
    if isinstance(value, str) and value.strip().lower() == "all":
        return 0
    return _positive_int(value, label)


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer.")
    return value


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer.")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number.")
    v = float(value)
    import math as _math

    if not _math.isfinite(v):
        raise ValueError(f"{label} must be a finite number.")
    return v


def load_config(path: str | Path = "config.yaml") -> Config:
    """Load a YAML configuration and reject invalid or ambiguous inputs early."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        with config_path.open(encoding="utf-8") as config_file:
            try:
                raw = yaml.safe_load(config_file)
            except yaml.YAMLError as e:
                # Re-raised as ValueError (with the offending path) so callers get
                # one actionable message instead of a raw ScannerError/ParserError.
                raise ValueError(f"Invalid YAML syntax in config file {config_path}: {e}") from e
    except UnicodeDecodeError as e:
        raise ValueError(f"Config file {config_path} is not valid UTF-8 text: {e}") from e

    if raw is None or raw == {}:
        # An empty / comment-only file used to fall back to `{}` and load a
        # config with no models and no benchmarks, so a truncated or wiped
        # config looked like a successful load that silently benchmarked
        # nothing. Fail loudly instead.
        raise ValueError(
            f"Config file {config_path} contains no configuration: the document is "
            "empty or holds only comments/whitespace. A runnable config needs at "
            'least a "models:" list and a "benchmarks:" mapping.'
        )
    raw = _mapping(raw, f"Configuration in {config_path}")

    raw_models = raw.get("models", [])
    if not isinstance(raw_models, list):
        raise ValueError("models must be a list.")
    models: list[ModelConfig] = []
    for index, value in enumerate(raw_models):
        item = _mapping(value, f"models[{index}]")
        unknown_model_keys = set(item.keys()) - _MODEL_KEYS
        if unknown_model_keys:
            raise ValueError(f"models[{index}] has unknown keys: {sorted(unknown_model_keys)}")
        model_id = _string(item.get("id"), f"models[{index}].id")
        name = _string(item.get("name", model_id), f"models[{index}].name")
        thinking_effort = item.get("thinking_effort")
        if thinking_effort is not None:
            thinking_effort = _string(thinking_effort, f"models[{index}].thinking_effort")
            if thinking_effort.lower() not in _VALID_THINKING_EFFORTS:
                raise ValueError(
                    f"models[{index}].thinking_effort must be one of "
                    f"{sorted(_VALID_THINKING_EFFORTS)} (got {thinking_effort!r})."
                )
        max_tokens_val = item.get("max_tokens")
        if max_tokens_val is not None:
            max_tokens_val = _positive_int(max_tokens_val, f"models[{index}].max_tokens")
        api_base_val = item.get("api_base")
        if api_base_val is not None:
            api_base_val = _string(api_base_val, f"models[{index}].api_base")
            if not (api_base_val.startswith("http://") or api_base_val.startswith("https://")):
                raise ValueError(
                    f"models[{index}].api_base must be an http(s) URL (got {api_base_val!r})."
                )
        api_key_env_val = item.get("api_key_env")
        if api_key_env_val is not None:
            api_key_env_val = _string(api_key_env_val, f"models[{index}].api_key_env")
            import re as _re

            if not _re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api_key_env_val):
                raise ValueError(
                    f"models[{index}].api_key_env must be a valid environment variable name "
                    f"(got {api_key_env_val!r})."
                )
        quantization_val = item.get("quantization") or item.get("quant")
        if quantization_val is not None:
            quantization_val = _string(quantization_val, f"models[{index}].quantization")
        kv_quant_val = item.get("kv_quant")
        if kv_quant_val is not None:
            kv_quant_val = _string(kv_quant_val, f"models[{index}].kv_quant")
        flash_attn_val = item.get("flash_attention")
        if flash_attn_val is None:
            flash_attn_val = item.get("flash_attn")
        if flash_attn_val is not None:
            if isinstance(flash_attn_val, str):
                low = flash_attn_val.strip().lower()
                if low in ("1", "true", "yes"):
                    flash_attn_val = True
                elif low in ("0", "false", "no", ""):
                    flash_attn_val = False
                else:
                    raise ValueError(
                        f"models[{index}].flash_attention must be a boolean "
                        f"(got {flash_attn_val!r})."
                    )
            else:
                flash_attn_val = bool(flash_attn_val)
        extra_params = item.get("extra_params", {})
        if not isinstance(extra_params, Mapping):
            raise ValueError(f"models[{index}].extra_params must be a mapping.")
        models.append(
            ModelConfig(
                id=model_id,
                name=name,
                thinking_effort=thinking_effort,
                max_tokens=max_tokens_val,
                api_base=api_base_val,
                api_key_env=api_key_env_val,
                quantization=quantization_val,
                kv_quant=kv_quant_val,
                flash_attention=flash_attn_val,
                extra_params=dict(extra_params),
            )
        )

    if len({model.id for model in models}) != len(models):
        raise ValueError("Model IDs must be unique.")
    if len({model.name for model in models}) != len(models):
        raise ValueError("Model display names must be unique.")

    raw_benchmarks = _mapping(raw.get("benchmarks", {}), "benchmarks")
    benchmarks: dict[str, BenchmarkConfig] = {}
    for name, value in raw_benchmarks.items():
        benchmark_name = _string(name, "benchmark name")
        item = _mapping(value, f"benchmarks.{benchmark_name}")
        unknown_bench_keys = set(item.keys()) - _BENCHMARK_KEYS
        if unknown_bench_keys:
            raise ValueError(
                f"benchmarks.{benchmark_name} has unknown keys: {sorted(unknown_bench_keys)}"
            )
        enabled = item.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"benchmarks.{benchmark_name}.enabled must be a boolean.")
        revision = item.get("revision")
        if revision is not None:
            revision = _string(revision, f"benchmarks.{benchmark_name}.revision")
        class_path = item.get("class_path")
        if class_path is not None:
            class_path = _string(class_path, f"benchmarks.{benchmark_name}.class_path")
        raw_dataset = item.get("dataset")
        if raw_dataset is not None or class_path is None:
            dataset = _string(raw_dataset, f"benchmarks.{benchmark_name}.dataset")
        else:
            dataset = ""
        extra_params = _mapping(
            item.get("extra_params", {}), f"benchmarks.{benchmark_name}.extra_params"
        )
        benchmarks[benchmark_name] = BenchmarkConfig(
            name=benchmark_name,
            enabled=enabled,
            dataset=dataset,
            num_samples=_sample_count(
                item.get("num_samples", 50), f"benchmarks.{benchmark_name}.num_samples"
            ),
            split=_string(item.get("split", "test"), f"benchmarks.{benchmark_name}.split"),
            subset=str(item.get("subset", "") or "").strip(),
            revision=revision,
            class_path=class_path,
            extra_params=extra_params,
        )

    raw_categories = _mapping(raw.get("categories", {}), "categories")
    categories: dict[str, list[str]] = {}
    assigned: set[str] = set()
    for name, value in raw_categories.items():
        category_name = _string(name, "category name")
        item = _mapping(value, f"categories.{category_name}")
        members = item.get("benchmarks", [])
        if not isinstance(members, list) or not all(isinstance(member, str) for member in members):
            raise ValueError(f"categories.{category_name}.benchmarks must be a list of names.")
        if not members:
            raise ValueError(f"categories.{category_name}.benchmarks must not be empty.")
        if len(set(members)) != len(members):
            raise ValueError(f"categories.{category_name}.benchmarks contains duplicates.")
        unknown = set(members).difference(benchmarks)
        if unknown:
            raise ValueError(
                f"categories.{category_name} references unknown benchmarks: {sorted(unknown)}"
            )
        overlap = assigned.intersection(members)
        if overlap:
            raise ValueError(f"Benchmarks may only belong to one category: {sorted(overlap)}")
        assigned.update(members)
        categories[category_name] = members

    raw_settings = _mapping(raw.get("settings", {}), "settings")
    unknown_settings_keys = set(raw_settings.keys()) - _SETTINGS_KEYS
    if unknown_settings_keys:
        raise ValueError(f"settings has unknown keys: {sorted(unknown_settings_keys)}")
    temperature = _number(raw_settings.get("temperature", 0.0), "settings.temperature")
    if temperature < 0:
        raise ValueError("settings.temperature must be non-negative.")
    allow_unsafe = raw_settings.get("allow_unsafe_code_execution", False)
    if not isinstance(allow_unsafe, bool):
        raise ValueError("settings.allow_unsafe_code_execution must be a boolean.")
    # Guard results_dir / charts_dir against absolute path / directory traversal
    _defaults = {"results_dir": "results", "charts_dir": "charts"}
    for _k in ("results_dir", "charts_dir"):
        _v = str(raw_settings.get(_k, _defaults[_k]))
        if ".." in _v.split("/") or ".." in _v.split(chr(92)) or _v.startswith("/") or (len(_v) > 1 and _v[1] == ":"):
            raise ValueError(f"settings.{_k} must be a relative path without traversal (got {_v!r}).")

    settings = Settings(
        seed=_nonnegative_int(raw_settings.get("seed", 42), "settings.seed"),
        max_tokens=_positive_int(raw_settings.get("max_tokens", 4096), "settings.max_tokens"),
        temperature=temperature,
        request_timeout=_positive_int(
            raw_settings.get("request_timeout", 120), "settings.request_timeout"
        ),
        code_exec_timeout=_positive_int(
            raw_settings.get("code_exec_timeout", 15), "settings.code_exec_timeout"
        ),
        max_retries=_nonnegative_int(raw_settings.get("max_retries", Settings.max_retries), "settings.max_retries"),
        max_concurrency=_positive_int(raw_settings.get("max_concurrency", 5), "settings.max_concurrency"),
        max_concurrent_models=_positive_int(
            raw_settings.get("max_concurrent_models", 4),
            "settings.max_concurrent_models",
        ),
        results_dir=_string(raw_settings.get("results_dir", "results"), "settings.results_dir"),
        charts_dir=_string(raw_settings.get("charts_dir", "charts"), "settings.charts_dir"),
        hf_token_env=_string(raw_settings.get("hf_token_env", "HF_TOKEN"), "settings.hf_token_env"),
        allow_unsafe_code_execution=allow_unsafe,
    )
    import re as _re2

    for _env_label, _env_val in (
        ("settings.hf_token_env", settings.hf_token_env),
    ):
        if not _re2.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", _env_val):
            raise ValueError(f"{_env_label} must be a valid environment variable name (got {_env_val!r}).")

    # Validate benchmark names against the registry at load time so a typo
    # fails here, not as a one-line "Skipping benchmark" hours into a run.
    # Lazy import: benchmarks.py imports config.py at module level.
    from .benchmarks import BENCHMARK_CLASSES, REGISTRY

    for b_name, b_cfg in benchmarks.items():
        if b_cfg.class_path:
            try:
                REGISTRY.register_from_class_path(b_name, b_cfg.class_path)
            except Exception as e:
                raise ValueError(
                    f"Failed to load custom benchmark '{b_name}' with class_path '{b_cfg.class_path}' in {path}: {e}"
                ) from e

    unknown_benchmarks = sorted(set(benchmarks) - set(BENCHMARK_CLASSES))
    if unknown_benchmarks:
        raise ValueError(
            f"Unknown benchmark name(s): {unknown_benchmarks}. "
            f"Valid benchmark names: {sorted(BENCHMARK_CLASSES)}"
        )

    # An enabled benchmark that belongs to no category silently drops out of
    # overall_score — warn loudly instead.
    uncategorized = sorted(
        name for name, bench in benchmarks.items() if bench.enabled and name not in assigned
    )
    if uncategorized:
        _config_log.warning(
            "Enabled benchmark(s) %s belong to no category and will NOT count "
            "toward overall_score; add them to 'categories' in the config.",
            uncategorized,
        )

    return Config(models=models, benchmarks=benchmarks, categories=categories, settings=settings)
