"""Charts and token-usage/performance sections."""

from __future__ import annotations

from .context import ReportContext, display_name, escape_md_cell

CHART_TITLES: dict[str, tuple[str, str]] = {
    "leaderboard.png": (
        "Overall Scores",
        "Horizontal bar chart ranked by overall score (average of all category scores).",
    ),
    "categories.png": (
        "Category Breakdown",
        "Grouped bar chart comparing each model across the 5 categories.",
    ),
    "radar.png": (
        "Category Radar",
        "Spider chart showing each model's profile across categories. Larger area = stronger overall.",
    ),
    "heatmap.png": (
        "Benchmark Heatmap",
        "Per-benchmark scores for every model. Green = high, red = low.",
    ),
    "tokens.png": (
        "Token Breakdown",
        "Stacked bar chart of input, thinking, and output tokens per model.",
    ),
    "thinking_scatter.png": (
        "Thinking Effort vs Performance",
        "Scatter plot showing if models that use more thinking tokens achieve higher overall scores.",
    ),
}


def render_charts(ctx: ReportContext, lines: list[str]) -> None:
    """Embed generated chart PNGs with titles and descriptions."""
    _a = lines.append
    _a("## 📊 Charts")
    _a("")
    for cp in ctx.chart_paths:
        fname = cp.split("/")[-1]
        title, desc = CHART_TITLES.get(fname, (fname, ""))
        _a(f"### {title}")
        _a("")
        if desc:
            _a(f"*{desc}*")
            _a("")
        _a(f"![{title}]({cp})")
        _a("")


def render_tokens(ctx: ReportContext, lines: list[str]) -> None:
    """Token usage, throughput, latency, and cost table."""
    _a = lines.append
    _a("## 🪙 Token Usage & Performance")
    _a("")
    if not ctx.ranked:
        return
    _a("| Model | Input | Output | Thinking | Total | Out % | Think % | Avg TPS | Avg Time | Est. Cost |")
    _a("|-------|------:|-------:|---------:|------:|------:|--------:|--------:|---------:|----------:|")
    for mname in ctx.ranked:
        tin = ctx.total_in_tokens.get(mname, 0)
        tout = ctx.total_out_tokens.get(mname, 0)
        tthink = ctx.total_think_tokens.get(mname, 0)
        ttot = ctx.total_all_tokens.get(mname, 0)
        cost_val = ctx.total_cost_usd.get(mname)
        cost_str = f"${cost_val:.4f}" if cost_val is not None else "—"
        out_pct = f"{tout / ttot:.0%}" if ttot else "—"
        think_pct = f"{tthink / ttot:.0%}" if ttot and tthink else "—"
        think_cell = f"{tthink:,}" if tthink or not ttot else "0 ⚡"
        tps = ctx.avg_tps.get(mname)
        tps_str = f"{tps:.1f}" if tps is not None else "—"
        time_ms = ctx.avg_time.get(mname)
        time_str = f"{time_ms / 1000:.1f}s" if time_ms is not None else "—"
        _a(
            f"| {escape_md_cell(display_name(mname))} | {tin:,} | {tout:,} | {think_cell} | {ttot:,} "
            f"| {out_pct} | {think_pct} | {tps_str} | {time_str} | {cost_str} |"
        )
    _a("")
    _a(
        "*TPS = output tokens/second (cloud APIs only, skipped for local models). "
        "Est. Cost calculated via LiteLLM cost tables. "
        "0 ⚡ = no thinking tokens recorded for that run (score reflects answers alone).*"
    )
    _a("")
