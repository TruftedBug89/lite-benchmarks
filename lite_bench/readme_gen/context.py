"""Shared helpers and report context for README generation."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..config import Config
from ..metadata import BENCHMARK_INFO


def _judge_usage(results: dict, bench_names: list[str]) -> dict[str, set[str]]:
    """Map benchmark name -> set of judge providers actually used in the
    results' question details. Detection works for both the new explicit
    ``judge_used`` flag and the legacy ``[Primary (model)] ...`` judge_response
    marker, so the README's scoring claims are always data-driven."""
    usage: dict[str, set[str]] = {}
    if isinstance(results.get("models"), dict):
        results = results["models"]
    for _mname, mdata in results.items():
        if not isinstance(mdata, dict):
            continue
        for bname in bench_names:
            bench = mdata.get(bname)
            if not isinstance(bench, dict):
                continue
            for d in bench.get("details", []) or []:
                if not isinstance(d, dict):
                    continue
                provider = None
                if d.get("judge_used"):
                    m = re.match(r"\[([^\]]+)\]", str(d.get("judge_response", "")))
                    provider = m.group(1) if m else "LLM judge"
                else:
                    jr = str(d.get("judge_response", ""))
                    if jr.startswith("[Primary") or jr.startswith("[Fallback"):
                        m = re.match(r"\[([^\]]+)\]", jr)
                        provider = m.group(1) if m else "LLM judge"
                if provider:
                    usage.setdefault(bname, set()).add(provider)
    return usage


def wilson_half_width(correct: int, total: int, z: float = 1.96) -> float:
    """Calculate 95% Wilson score interval half-width in percentage points."""
    if total <= 0:
        return 0.0
    p = correct / total
    denom = 1 + z**2 / total
    margin = (z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total)) / denom
    return round(margin * 100, 1)


def escape_md_cell(s: str) -> str:
    """Escape pipe and newlines inside a GitHub-Flavored Markdown table cell."""
    return str(s).replace("|", r"\|").replace("\n", " ").replace("\r", "")


_IP_TAG_RE = re.compile(r"\s*\((?:[^()]*\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}[^()]*)\)")


def display_name(model_name: str) -> str:
    """Public display name for a model: strips private-network tags such as
    ``" (192.168.x.x)"`` that must never appear on the published leaderboard.
    Functional endpoint URLs (api_base) are unaffected — this is render-only."""
    return _IP_TAG_RE.sub("", str(model_name)).strip()


def now_utc_str() -> str:
    """Footer timestamp. Honors ``SOURCE_DATE_EPOCH`` (seconds since UTC epoch)
    when set so report generation is reproducible/hermetic; otherwise the
    wall-clock UTC time."""
    sde = os.environ.get("SOURCE_DATE_EPOCH")
    if sde:
        try:
            ts = datetime.fromtimestamp(int(float(sde)), tz=timezone.utc)
            return ts.strftime("%Y-%m-%d %H:%M UTC")
        except (TypeError, ValueError):
            pass
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


@dataclass
class ReportContext:
    """Everything the section renderers need, computed once."""

    results: dict
    config: Config
    chart_paths: list[str]
    bench_names: list[str]
    cat_names: list[str]
    model_names: list[str]
    ranked: list[str]
    bench_scores: dict[str, dict[str, float]]
    cat_scores: dict[str, dict[str, float | None]]
    overall: dict[str, float | None]
    total_in_tokens: dict[str, int]
    total_out_tokens: dict[str, int]
    total_think_tokens: dict[str, int]
    total_all_tokens: dict[str, int]
    total_cost_usd: dict[str, float | None]
    avg_tps: dict[str, float | None]
    avg_time: dict[str, float | None]
    judge_summary: str | None = None
    scoring_tagline: str = ""
    extras: dict = field(default_factory=dict)


def build_context(results: dict, config: Config, chart_paths: list[str]) -> ReportContext:
    """Compute all aggregated values once, shared by every section renderer."""
    if isinstance(results.get("models"), dict):
        results = results["models"]
    bench_names = list(config.enabled_benchmarks().keys())
    cat_names = list(config.categories.keys())
    model_names = [m for m in results if isinstance(results[m], dict)]

    bench_scores: dict[str, dict[str, float]] = {}
    cat_scores: dict[str, dict[str, float | None]] = {}
    overall: dict[str, float | None] = {}
    total_in_tokens: dict[str, int] = {}
    total_out_tokens: dict[str, int] = {}
    total_think_tokens: dict[str, int] = {}
    total_all_tokens: dict[str, int] = {}
    total_cost_usd: dict[str, float | None] = {}
    avg_tps: dict[str, float | None] = {}
    avg_time: dict[str, float | None] = {}

    for mname in model_names:
        mdata = results[mname]
        bench_scores[mname] = {
            b: mdata[b]["score"]
            for b in bench_names
            if isinstance(mdata.get(b), dict) and "score" in mdata[b]
        }
        cat_scores[mname] = {}
        for cat in cat_names:
            s = config.category_score(bench_scores[mname], cat)
            cat_scores[mname][cat] = s
        overall[mname] = config.overall_score(bench_scores[mname])
        completed = [mdata[b] for b in bench_names if isinstance(mdata.get(b), dict)]
        total_in_tokens[mname] = sum(r.get("input_tokens", 0) for r in completed)
        total_out_tokens[mname] = sum(r.get("output_tokens", 0) for r in completed)
        total_think_tokens[mname] = sum(r.get("thinking_tokens", 0) for r in completed)
        total_all_tokens[mname] = sum(r.get("total_tokens", 0) for r in completed)

        costs = [
            r.get("total_cost_usd") for r in completed if r.get("total_cost_usd") is not None
        ]
        total_cost_usd[mname] = sum(costs) if costs else None

        tps_vals = [
            r.get("avg_tokens_per_second")
            for r in completed
            if r.get("avg_tokens_per_second") is not None
        ]
        avg_tps[mname] = sum(tps_vals) / len(tps_vals) if tps_vals else None
        time_vals = [
            r.get("avg_time_ms") for r in completed if r.get("avg_time_ms") is not None
        ]
        avg_time[mname] = sum(time_vals) / len(time_vals) if time_vals else None

    ranked = sorted(
        model_names,
        key=lambda m: overall[m] if overall[m] is not None else float("-inf"),
        reverse=True,
    )

    # Data-driven scoring disclosure: the "100% programmatic" claim holds only
    # when no question in these results was judged by an LLM.
    judge_by_bench = _judge_usage(results, bench_names)
    judge_summary: str | None = None
    if judge_by_bench:
        judge_summary = "; ".join(
            f"{BENCHMARK_INFO.get(b, {}).get('display', b)} (judged by {', '.join(sorted(p))})"
            for b, p in sorted(judge_by_bench.items())
        )
        scoring_tagline = (
            "*Small, repeatable samples of established benchmarks with programmatic scoring "
            "wherever a deterministic verifier exists. **LLM-as-judge was used for: "
            f"{judge_summary}.***"
        )
    else:
        scoring_tagline = (
            "*Small, repeatable samples of established benchmarks with **100% programmatic "
            "scoring**. No LLM-as-judge. Deterministic sampling. Sandboxed code execution.*"
        )

    return ReportContext(
        results=results,
        config=config,
        chart_paths=chart_paths,
        bench_names=bench_names,
        cat_names=cat_names,
        model_names=model_names,
        ranked=ranked,
        bench_scores=bench_scores,
        cat_scores=cat_scores,
        overall=overall,
        total_in_tokens=total_in_tokens,
        total_out_tokens=total_out_tokens,
        total_think_tokens=total_think_tokens,
        total_all_tokens=total_all_tokens,
        total_cost_usd=total_cost_usd,
        avg_tps=avg_tps,
        avg_time=avg_time,
        judge_summary=judge_summary,
        scoring_tagline=scoring_tagline,
    )
