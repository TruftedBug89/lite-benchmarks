#!/usr/bin/env python
"""Refresh the public site data snapshot from benchmark results.

Reads ``results/latest.json`` and ``config.yaml``, then writes a compact
``site/src/data/summary.json`` that the Astro site bakes in at build time.

Usage:
    py refresh_site.py
"""

from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from lite_bench.config import Config, load_config
from lite_bench.metadata import BENCHMARK_INFO, CATEGORY_ICONS, CATEGORY_LABELS
from lite_bench.readme_gen import wilson_half_width

ROOT_DIR = Path(__file__).parent.resolve()
SITE_DATA_PATH = ROOT_DIR / "site" / "src" / "data" / "summary.json"

_PROVIDER_LABELS = {
    "deepseek": "DeepSeek",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "gemini": "Google",
    "google": "Google",
    "groq": "Groq",
    "mistral": "Mistral",
    "xai": "xAI",
    "moonshot": "Moonshot",
    "lm_studio": "LM Studio",
    "lmstudio": "LM Studio",
    "ollama": "Ollama",
    "huggingface": "HuggingFace",
    "cerebras": "Cerebras",
    "perplexity": "Perplexity",
    "cohere": "Cohere",
}


_IP_TAG_RE = re.compile(r"\s*\((?:[^()]*\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}[^()]*)\)")


def _public_name(model_name: str) -> str:
    """Strip private-network tags (e.g. " (192.168.x.x)") so endpoint IPs
    never reach the published site. Render-only; ids and api_base untouched."""
    return _IP_TAG_RE.sub("", str(model_name)).strip()


def provider_for(model_id: str, model_name: str = "") -> str:
    combined = f"{model_id} {model_name}".lower()
    if "deepseek" in combined:
        return "DeepSeek"
    if "qwen" in combined:
        return "Qwen"
    if "gemini" in combined or "google" in combined or "gemma" in combined:
        return "Google"
    if "minimax" in combined:
        return "MiniMax"
    if "hy3" in combined or "hunyuan" in combined:
        return "Hunyuan"
    if "mimo" in combined:
        return "Mimo"
    if "laguna" in combined:
        return "Laguna"
    if "openai" in combined or "gpt-" in combined or "o1" in combined or "o3" in combined:
        return "OpenAI"
    if "anthropic" in combined or "claude" in combined:
        return "Anthropic"
    if "mistral" in combined:
        return "Mistral"
    if "nvidia" in combined:
        return "NVIDIA"
    if "moonshot" in combined or "kimi" in combined:
        return "Moonshot"
    if "meta" in combined or "llama" in combined:
        return "Meta"
    if "lm_studio" in combined or "lmstudio" in combined:
        return "LM Studio"
    if "ollama" in combined:
        return "Ollama"
    prefix = model_id.split("/", 1)[0].strip().lower() if "/" in model_id else ""
    return _PROVIDER_LABELS.get(prefix, prefix.title() or "Community")


def build_summary(config: Config, results: dict, run_timestamp: str | None = None) -> dict:
    """Build the compact site data snapshot from a models-results mapping."""
    if isinstance(results.get("models"), dict):
        results = results["models"]

    bench_names = list(config.enabled_benchmarks().keys())

    categories = [
        {
            "key": cat,
            "label": CATEGORY_LABELS.get(cat, cat),
            "icon": CATEGORY_ICONS.get(cat, ""),
            "benchmarks": [b for b in config.categories.get(cat, []) if b in bench_names],
        }
        for cat in config.categories
    ]

    benchmarks = []
    for bname in bench_names:
        info = BENCHMARK_INFO.get(bname, {})
        benchmarks.append(
            {
                "key": bname,
                "display": info.get("display", bname),
                "category": info.get("category", "Other").lower(),
                "full_dataset": info.get("total", "N/A"),
                "sampled": config.benchmarks[bname].num_samples,
                "verification": info.get("verification", "Programmatic"),
                "source": info.get("source", ""),
                "paper": info.get("paper", ""),
                "description": info.get("description", ""),
            }
        )

    models = []
    for mname, mdata in results.items():
        if not isinstance(mdata, dict):
            continue

        bench_entries: dict[str, dict] = {}
        bench_scores: dict[str, float] = {}
        for bname in bench_names:
            entry = mdata.get(bname)
            if not isinstance(entry, dict) or "score" not in entry:
                continue
            score = entry.get("score")
            correct = entry.get("correct", 0)
            total = entry.get("total", 0)
            if isinstance(score, (int, float)):
                bench_scores[bname] = score
                entry_total_q = entry.get("total_questions") or total
                bench_entries[bname] = {
                    "score": round(score, 4),
                    "correct": correct,
                    "total": total,
                    "wilson": wilson_half_width(int(correct), int(total)) if total else 0.0,
                    # Partial = the run answered fewer questions than the
                    # benchmark's configured sample size (interrupted run).
                    "partial": bool(entry.get("partial")) or (total < entry_total_q),
                    "answered": total,
                    "expected": entry_total_q,
                    # Saturation flag: a perfect score means the benchmark can
                    # no longer discriminate this model from the ceiling.
                    "saturated": isinstance(score, (int, float)) and score >= 1.0,
                }
            else:
                bench_entries[bname] = {"score": None, "correct": correct, "total": total, "wilson": 0.0}

        cat_scores = {
            cat: config.category_score(bench_scores, cat) for cat in config.categories
        }
        overall = config.overall_score(bench_scores)

        attempted = [
            mdata[b] for b in bench_names if isinstance(mdata.get(b), dict) and "score" in mdata[b]
        ]
        tps_vals = [
            r.get("avg_tokens_per_second") for r in attempted if r.get("avg_tokens_per_second") is not None
        ]
        time_vals = [r.get("avg_time_ms") for r in attempted if r.get("avg_time_ms") is not None]
        costs = [r.get("total_cost_usd") for r in attempted if r.get("total_cost_usd") is not None]

        models.append(
            {
                "name": _public_name(mname),
                "model_id": mdata.get("model_id", ""),
                "provider": provider_for(str(mdata.get("model_id", "")), mname),
                "thinking_effort": mdata.get("thinking_effort"),
                "overall": round(overall, 4) if overall is not None else None,
                "categories": {
                    cat: round(s, 4) if s is not None else None for cat, s in cat_scores.items()
                },
                "benchmarks": bench_entries,
                "completed_benchmarks": len(bench_scores),
                "tokens": {
                    "input": sum(r.get("input_tokens", 0) for r in attempted),
                    "output": sum(r.get("output_tokens", 0) for r in attempted),
                    "thinking": sum(r.get("thinking_tokens", 0) for r in attempted),
                    "total": sum(r.get("total_tokens", 0) for r in attempted),
                },
                "cost_usd": round(sum(costs), 4) if costs else None,
                "avg_tps": round(sum(tps_vals) / len(tps_vals), 1) if tps_vals else None,
                "avg_time_ms": round(sum(time_vals) / len(time_vals)) if time_vals else None,
            }
        )

    models.sort(key=lambda m: m["overall"] if m["overall"] is not None else float("-inf"), reverse=True)

    return {
        "generated_at": _now_iso(),
        "run_timestamp": run_timestamp,
        "seed": config.settings.seed,
        "temperature": config.settings.temperature,
        "max_tokens": config.settings.max_tokens,
        "categories": categories,
        "benchmarks": benchmarks,
        "models": models,
    }


def _now_iso() -> str:
    sde = os.environ.get("SOURCE_DATE_EPOCH")
    if sde:
        try:
            return datetime.fromtimestamp(int(float(sde.strip())), tz=timezone.utc).isoformat()
        except (TypeError, ValueError):
            pass
    return datetime.now(timezone.utc).isoformat()


def _sanitize_json(obj: object) -> object:
    """Recursively replace NaN/±Inf with None so the output is valid RFC 8259.

    Mirrors ``lite_bench.results_store._sanitize_json``. ``json`` emits bare
    ``NaN`` / ``Infinity`` literals, which strict parsers (including the
    browser's ``JSON.parse``) reject with a SyntaxError — a single non-finite
    telemetry value would otherwise make ``site/src/data/summary.json``
    unparseable and blank out the whole leaderboard.

    Tuples are walked too: ``json`` renders them as arrays, so a NaN nested in
    a tuple would still escape as a bare literal. Dict *keys* are cleaned for
    the same reason — ``json`` stringifies a float key with ``repr()``, so
    ``{nan: 1}`` would otherwise be written as ``{"NaN": 1}``, and with
    ``allow_nan=False`` it would raise instead of being fixed.
    """
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {_sanitize_json(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def refresh_site(
    config: Config, results: dict, run_timestamp: str | None = None, path: Path = SITE_DATA_PATH
) -> Path:
    """Build the summary snapshot and write it atomically. Returns the path."""
    summary = build_summary(config, results, run_timestamp)
    summary = _sanitize_json(summary)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    # allow_nan=False is the backstop for _sanitize_json: if a non-finite value
    # ever slips past the sanitizer we want a loud failure at refresh time
    # rather than silently writing JSON the browser cannot parse.
    text = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


def main() -> None:
    config = load_config(ROOT_DIR / "config.yaml")
    latest_path = ROOT_DIR / config.settings.results_dir / "latest.json"
    if not latest_path.is_file():
        raise SystemExit(f"No results found at {latest_path} — run benchmarks first.")

    raw = json.loads(latest_path.read_text(encoding="utf-8"))
    models = raw.get("models", {}) if isinstance(raw, dict) else {}
    if not isinstance(models, dict) or not models:
        raise SystemExit(f"No model results in {latest_path} — run benchmarks first.")

    out = refresh_site(config, models, run_timestamp=raw.get("timestamp"))
    n = len(json.loads(out.read_text(encoding="utf-8"))["models"])
    print(f"Wrote {out.relative_to(ROOT_DIR)} ({n} models)")


if __name__ == "__main__":
    main()
