"""Tests for LM Studio concrete-config parsing and non-fabricated defaults."""

from __future__ import annotations

import json
from pathlib import Path

from lite_bench.metadata import detect_local_model_metadata, get_lm_studio_concrete_configs


def _write_concrete_config(home: Path, stem: str, payload: dict) -> None:
    cfg_dir = home / ".cache" / "lm-studio" / ".internal" / "user-concrete-model-default-config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_concrete_configs_parse_flat_and_nested(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    _write_concrete_config(tmp_path, "qwen2.5-7b-q4_k_m", {
        "kvQuantization": {"value": "Q8_0"},
        "flashAttention": {"enabled": True},
        "contextLength": {"value": 8192},
    })
    _write_concrete_config(tmp_path, "llama-3-8b", {
        "kv_quant": "q4_0",
        "flash_attention": False,
    })
    _write_concrete_config(tmp_path, "broken", "{not json")

    cfgs = get_lm_studio_concrete_configs()
    assert cfgs["qwen2.5-7b-q4_k_m"] == {"kv_quant": "q8_0", "flash_attention": True, "context_length": 8192}
    assert cfgs["llama-3-8b"] == {"kv_quant": "q4_0", "flash_attention": False}
    assert "broken" not in cfgs  # corrupt files are skipped, not fatal


def test_concrete_configs_missing_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert get_lm_studio_concrete_configs() == {}


def test_no_fabricated_defaults(monkeypatch, tmp_path):
    """Unknown kv_quant / flash_attention must stay None — the old code
    invented q8_0/True for every LM Studio model."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)  # no cache at all
    monkeypatch.setattr("lite_bench.metadata.get_lm_studio_catalog", lambda: [])

    meta = detect_local_model_metadata(
        model_id="lm_studio/mystery-model",
        model_name="Mystery",
        api_base="http://127.0.0.1:1234/v1",
    )
    assert meta["kv_quant"] is None
    assert meta["flash_attention"] is None
    assert meta["context_length"] is None


def test_lm_studio_detection_uses_url_not_substring(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("lite_bench.metadata.get_lm_studio_catalog", lambda: [])
    monkeypatch.setattr("lite_bench.metadata.get_lm_studio_concrete_configs", lambda: {})

    # A remote URL that merely contains "1234" is NOT an LM Studio rig.
    meta = detect_local_model_metadata(
        model_id="provider/model", model_name="", api_base="https://router-1234.example.com/v1"
    )
    assert meta["kv_quant"] is None and meta["flash_attention"] is None

    # Loopback / port 1234 IS one.
    meta_local = detect_local_model_metadata(
        model_id="provider/model", model_name="", api_base="http://127.0.0.1:1234/v1"
    )
    assert meta_local["kv_quant"] is None  # detected as LM Studio, but no fabricated value


def test_explicit_metadata_is_preserved(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("lite_bench.metadata.get_lm_studio_catalog", lambda: [])
    meta = detect_local_model_metadata(
        model_id="lm_studio/x",
        api_base="http://localhost:1234/v1",
        explicit_kv_quant="q8_0",
        explicit_flash_attn=True,
        explicit_quant="Q6_K",
    )
    assert meta == {"quantization": "Q6_K", "kv_quant": "q8_0", "flash_attention": True, "context_length": None}
