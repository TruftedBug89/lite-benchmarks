"""Per-model summary rollups (scores, tokens, throughput, cost)."""

from __future__ import annotations

from ..config import Config


def aggregate(mdata: dict, config: Config) -> None:
    """Recompute summary rollups (scores, token totals) for a model entry in-place."""
    enabled_names = set(config.enabled_benchmarks().keys())
    # Benchmarks that were attempted (have a score field, even if null) — used
    # for token/cost/throughput rollups.
    attempted = [
        v for k, v in mdata.items()
        if k in enabled_names and isinstance(v, dict) and "score" in v
    ]
    # Only benchmarks with a real numeric score count toward averages. A
    # fully-failed benchmark has score=None and is EXCLUDED (not a hard 0), so a
    # provider outage for one benchmark no longer drags down the overall score.
    bench_scores = {
        k: mdata[k]["score"]
        for k in mdata
        if k in enabled_names
        and isinstance(mdata[k], dict)
        and isinstance(mdata[k].get("score"), (int, float))
    }
    overall = config.overall_score(bench_scores)

    total_expected = len(enabled_names)
    completed_count = len(bench_scores)
    is_complete = (completed_count == total_expected and total_expected > 0)

    summary: dict = {
        "overall_score": round(overall, 4) if overall is not None else None,
        "completed_benchmarks": completed_count,
        "total_benchmarks": total_expected,
        "is_complete": is_complete,
        "completion_status": "complete" if is_complete else f"partial ({completed_count}/{total_expected})",
        "total_input_tokens": sum((r.get("input_tokens") or 0) for r in attempted),
        "total_output_tokens": sum((r.get("output_tokens") or 0) for r in attempted),
        "total_thinking_tokens": sum((r.get("thinking_tokens") or 0) for r in attempted),
        "total_all_tokens": sum((r.get("total_tokens") or 0) for r in attempted),
    }

    total_cost = sum(r.get("total_cost_usd") for r in attempted if r.get("total_cost_usd") is not None)
    # 0.0 (not None) when nothing cost anything: "free" must be distinguishable
    # from "unknown".
    summary["total_cost_usd"] = round(total_cost, 6)

    for cat in config.categories:
        cat_s = config.category_score(bench_scores, cat)
        summary[f"{cat}_score"] = round(cat_s, 4) if cat_s is not None else None

    # Token-weighted throughput rollup: sum(completion tokens) / sum(seconds).
    # A plain mean of per-benchmark averages would let a benchmark with three
    # fast questions outweigh one with fifty slow ones.
    tot_tokens = 0.0
    tot_seconds = 0.0
    for r in attempted:
        tms = r.get("total_time_ms")
        if tms is None:
            avg_ms = r.get("avg_time_ms")
            n = r.get("attempted") or r.get("total") or 0
            tms = (avg_ms * n) if (avg_ms is not None and n) else None
        if tms:
            tot_tokens += (r.get("output_tokens") or 0) + (r.get("thinking_tokens") or 0)
            tot_seconds += tms / 1000.0
    summary["avg_tokens_per_second"] = round(tot_tokens / tot_seconds, 2) if tot_seconds > 0 else None

    time_vals = [r.get("avg_time_ms") for r in attempted if r.get("avg_time_ms") is not None]
    summary["avg_time_ms"] = round(sum(time_vals) / len(time_vals), 1) if time_vals else None

    mdata["summary"] = summary
