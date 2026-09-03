"""Auto-discovery for local LM Studio models."""

from __future__ import annotations

import json
import urllib.request

from ..config import ModelConfig
from ..logging_utils import get_logger
from ..metadata import extract_quantization, get_lm_studio_catalog

log = get_logger("fast_recorder.discovery")


def discover_lm_studio_models(api_base: str = "http://localhost:1234/v1") -> list[ModelConfig]:
    """Discover all installed and loaded models in local LM Studio."""
    discovered: list[ModelConfig] = []
    seen_ids: set[str] = set()

    # 1. First inspect the LM Studio catalog via lms CLI or cache
    try:
        catalog = get_lm_studio_catalog()
        for item in catalog:
            if item.get("type") == "embedding":
                continue

            model_key = item.get("modelKey") or item.get("path")
            if not model_key:
                continue

            # Normalized model ID for LiteLLM / LM Studio
            mid = f"lm_studio/{model_key}"
            if mid in seen_ids:
                continue
            seen_ids.add(mid)

            disp = item.get("displayName") or model_key
            q_name = None
            q_info = item.get("quantization")
            if isinstance(q_info, dict) and q_info.get("name"):
                q_name = str(q_info["name"]).upper()
            elif item.get("path"):
                q_name = extract_quantization(item["path"])

            discovered.append(
                ModelConfig(
                    id=mid,
                    name=f"{disp} (LM Studio)",
                    thinking_effort="max",
                    max_tokens=16384,
                    api_base=api_base,
                    quantization=q_name,
                    flash_attention=True,
                )
            )
    except Exception as e:
        log.debug(f"Catalog discovery error: {e}")

    # 2. Query running /v1/models HTTP endpoint for active models
    try:
        endpoint = f"{api_base.rstrip('/')}/models"
        req = urllib.request.Request(endpoint, headers={"User-Agent": "lite-benchmarks"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for m in data.get("data", []):
                m_id = m.get("id")
                if not m_id:
                    continue
                full_id = f"lm_studio/{m_id}" if not m_id.startswith("lm_studio/") else m_id
                if full_id not in seen_ids and m_id not in seen_ids:
                    seen_ids.add(full_id)
                    discovered.append(
                        ModelConfig(
                            id=full_id,
                            name=f"{m_id} (Active LM Studio)",
                            thinking_effort="max",
                            max_tokens=16384,
                            api_base=api_base,
                            flash_attention=True,
                        )
                    )
    except Exception as e:
        log.debug(f"HTTP models endpoint check error: {e}")

    return discovered
