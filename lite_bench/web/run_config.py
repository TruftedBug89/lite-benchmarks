"""Run-configuration validation and server-side model resolution."""

from __future__ import annotations

from ..config import Config, ModelConfig, Settings
from ..metadata import detect_local_model_metadata
from .utils import abs_path, env_truthy, load_custom_models

_ALLOWED_SETTINGS = frozenset(
    {
        "num_samples",
        "max_tokens",
        "temperature",
        "request_timeout",
        "code_exec_timeout",
        "max_retries",
        "max_concurrency",
        "max_concurrent_models",
        "allow_unsafe_code_execution",
    }
)

_SETTINGS_RANGES: dict[str, tuple[int, int]] = {
    "max_tokens": (1, 32768),
    "num_samples": (1, 2000),
    "request_timeout": (1, 100_000),
    "code_exec_timeout": (1, 100_000),
    "max_retries": (0, 100_000),
    "max_concurrency": (1, 1000),
    "max_concurrent_models": (1, 100),
}


def _model_registry(base_config: Config) -> dict[str, dict]:
    """Build the server-side model registry from config.yaml and custom_models.json."""
    registry: dict[str, dict] = {}
    for cm in base_config.models:
        registry[cm.id] = {
            "api_base": cm.api_base,
            "api_key_env": cm.api_key_env,
            "quantization": cm.quantization,
            "kv_quant": cm.kv_quant,
            "flash_attention": cm.flash_attention,
        }
    for cm in load_custom_models():
        registry[str(cm.get("id", ""))] = {
            "api_base": cm.get("api_base"),
            "api_key_env": cm.get("api_key_env"),
            "quantization": cm.get("quantization") or cm.get("quant"),
            "kv_quant": cm.get("kv_quant"),
            "flash_attention": cm.get("flash_attention"),
        }
    return registry


def _validate_models_payload(models_data: object, registry: dict[str, dict]) -> list[ModelConfig]:
    if not isinstance(models_data, list):
        raise ValueError("models must be a list.")
    if len(models_data) == 0:
        raise ValueError("At least one model is required.")
    if len(models_data) > 20:
        raise ValueError("Too many models selected (max 20).")

    models: list[ModelConfig] = []
    seen_ids: set[str] = set()
    for m in models_data:
        if not isinstance(m, dict):
            raise ValueError("Each model entry must be an object.")
        mid = str(m.get("id", "")).strip()
        name = str(m.get("name", mid)).strip() or mid
        thinking_effort = m.get("thinking_effort")
        if thinking_effort is not None:
            thinking_effort = str(thinking_effort).strip()
            if thinking_effort not in ("", "max", "high", "medium", "low"):
                raise ValueError(
                    f"Invalid thinking_effort for model {mid or m.get('id')!r}: "
                    "must be one of max/high/medium/low (or empty)."
                )
            thinking_effort = thinking_effort or None

        max_tokens = m.get("max_tokens")
        try:
            max_tokens_val = int(max_tokens) if max_tokens else None
        except (TypeError, ValueError):
            max_tokens_val = None
        if max_tokens_val is not None and not (1 <= max_tokens_val <= 32768):
            raise ValueError(f"max_tokens for model {mid!r} out of range (1-32768).")

        if not mid:
            raise ValueError("Model ID is required for each model.")
        if len(mid) > 300:
            raise ValueError(f"Model ID too long: {mid[:50]!r}")
        if mid in seen_ids:
            raise ValueError(f"Duplicate model id: {mid!r}")
        seen_ids.add(mid)
        if len(name) > 300:
            raise ValueError("Model name too long.")

        # Endpoint (api_base / api_key_env) is taken ONLY from the server-side
        # registry record — never from the request payload.
        source = registry.get(mid)
        known = source is not None
        api_base = source.get("api_base") if known else None
        api_key_env = source.get("api_key_env") if known else None
        quantization = m.get("quantization") or (source.get("quantization") if known else None)
        kv_quant = m.get("kv_quant") or (source.get("kv_quant") if known else None)
        flash_attn = (
            m.get("flash_attention")
            if m.get("flash_attention") is not None
            else (source.get("flash_attention") if known else None)
        )

        meta = detect_local_model_metadata(
            model_id=mid,
            model_name=name,
            api_base=api_base,
            explicit_quant=quantization,
            explicit_kv_quant=kv_quant,
            explicit_flash_attn=flash_attn,
        )

        models.append(
            ModelConfig(
                id=mid,
                name=name,
                thinking_effort=thinking_effort if thinking_effort else None,
                max_tokens=max_tokens_val,
                api_base=api_base if api_base else None,
                api_key_env=api_key_env if api_key_env else None,
                quantization=meta.get("quantization"),
                kv_quant=meta.get("kv_quant"),
                flash_attention=meta.get("flash_attention"),
                extra_params={},
            )
        )
    return models


def _validate_settings_payload(user_settings: object) -> dict:
    if not isinstance(user_settings, dict):
        raise ValueError("settings must be an object.")
    unknown_settings = set(user_settings.keys()) - _ALLOWED_SETTINGS
    if unknown_settings:
        raise ValueError(f"Unknown settings keys: {sorted(unknown_settings)}")
    for key, (lo, hi) in _SETTINGS_RANGES.items():
        val = user_settings.get(key)
        if val is None:
            continue
        if not isinstance(val, int) or isinstance(val, bool):
            raise ValueError(f"settings.{key} must be an integer.")
        if val < lo or val > hi:
            raise ValueError(f"settings.{key} out of range ({lo}-{hi}).")
    if "temperature" in user_settings:
        temp = user_settings["temperature"]
        if not isinstance(temp, (int, float)) or isinstance(temp, bool):
            raise ValueError("settings.temperature must be a number.")
        if float(temp) < 0 or float(temp) > 5:
            raise ValueError("settings.temperature out of range (0-5).")
    return user_settings


def build_run_config(
    run_payload: dict, base_config: Config
) -> tuple[list[ModelConfig], dict, Config, bool, str]:
    """Validate a run payload and build the run configuration.

    Returns ``(models, benchmarks, cfg_for_run, allow_unsafe, mode)``.
    Raises ``ValueError`` on any invalid input without mutating state.
    """
    mode = str(run_payload.get("mode", "fresh")).strip().lower()
    if mode not in ("fresh", "continue"):
        raise ValueError("mode must be 'fresh' or 'continue'.")

    registry = _model_registry(base_config)
    models = _validate_models_payload(run_payload.get("models", []), registry)

    selected_bnames = run_payload.get("benchmarks", [])
    benchmarks = base_config.enabled_benchmarks()
    if selected_bnames:
        if not isinstance(selected_bnames, list) or not all(
            isinstance(x, str) for x in selected_bnames
        ):
            raise ValueError("benchmarks must be a list of benchmark IDs.")
        if len(selected_bnames) > 100:
            raise ValueError("Too many benchmarks selected.")
        benchmarks = {k: v for k, v in benchmarks.items() if k in selected_bnames}
        if not benchmarks:
            raise ValueError("No known benchmarks selected.")

    user_settings = _validate_settings_payload(run_payload.get("settings", {}))
    num_samples_override = user_settings.get("num_samples")
    if num_samples_override and isinstance(num_samples_override, int):
        benchmarks = {
            bk: type(bv)(
                name=bv.name,
                enabled=bv.enabled,
                dataset=bv.dataset,
                num_samples=num_samples_override,
                split=bv.split,
                subset=bv.subset,
                revision=bv.revision,
            )
            for bk, bv in benchmarks.items()
        }

    allow_unsafe_requested = bool(user_settings.get("allow_unsafe_code_execution", False))
    allow_unsafe = (
        allow_unsafe_requested
        or env_truthy("LITE_BENCH_ALLOW_UNSAFE")
        or bool(base_config.settings.allow_unsafe_code_execution)
    )

    settings = Settings(
        seed=base_config.settings.seed,
        max_tokens=user_settings.get("max_tokens", base_config.settings.max_tokens),
        temperature=user_settings.get("temperature", base_config.settings.temperature),
        request_timeout=user_settings.get(
            "request_timeout", base_config.settings.request_timeout
        ),
        code_exec_timeout=user_settings.get(
            "code_exec_timeout", base_config.settings.code_exec_timeout
        ),
        max_retries=user_settings.get("max_retries", base_config.settings.max_retries),
        max_concurrency=user_settings.get(
            "max_concurrency", base_config.settings.max_concurrency
        ),
        max_concurrent_models=user_settings.get(
            "max_concurrent_models", base_config.settings.max_concurrent_models
        ),
        results_dir=str(abs_path(base_config.settings.results_dir)),
        charts_dir=str(abs_path(base_config.settings.charts_dir)),
        hf_token_env=base_config.settings.hf_token_env,
        allow_unsafe_code_execution=allow_unsafe,
    )

    cfg_for_run = Config(
        models=models,
        benchmarks=benchmarks,
        categories=base_config.categories,
        settings=settings,
    )
    return models, benchmarks, cfg_for_run, allow_unsafe, mode


def recorder_recordings_dir(config: Config) -> str:
    """Return the recordings directory for *config*."""
    return str(abs_path(config.settings.results_dir) / "recordings")


def resolve_recorder_model(base_config: Config, model_id: str) -> ModelConfig:
    """Resolve a client-supplied model id to a server-side ModelConfig."""
    mid = (model_id or "").strip()
    if not mid:
        raise ValueError("model_id is required.")
    if len(mid) > 300:
        raise ValueError("model_id too long.")
    for m in base_config.models:
        if m.id == mid or m.name == mid:
            return ModelConfig(
                id=m.id,
                name=m.name,
                thinking_effort=m.thinking_effort or "max",
                max_tokens=m.max_tokens,
                api_base=m.api_base,
                api_key_env=m.api_key_env,
                quantization=m.quantization,
                kv_quant=m.kv_quant,
                flash_attention=m.flash_attention,
                extra_params=dict(m.extra_params),
            )
    for cm in load_custom_models():
        if str(cm.get("id", "")) == mid or str(cm.get("name", "")) == mid:
            return ModelConfig(
                id=str(cm.get("id", mid)),
                name=str(cm.get("name", mid)),
                thinking_effort=str(cm.get("thinking_effort") or "max"),
                max_tokens=cm.get("max_tokens"),
                api_base=cm.get("api_base"),
                api_key_env=cm.get("api_key_env"),
                quantization=cm.get("quantization") or cm.get("quant"),
                kv_quant=cm.get("kv_quant"),
                flash_attention=cm.get("flash_attention"),
                extra_params={},
            )
    raise ValueError(
        f"Unknown model: {mid!r}. Add it in config.yaml or custom models first."
    )
