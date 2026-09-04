"""Header, hero, benchmark table, and leaderboard sections."""

from __future__ import annotations

from ..metadata import BENCHMARK_INFO, CATEGORY_ICONS, CATEGORY_LABELS
from .context import ReportContext, display_name, escape_md_cell, wilson_half_width


def render_header(ctx: ReportContext, lines: list[str]) -> None:
    """Hero, warning banner, live-site link, and feature table."""
    _a = lines.append

    num_benches = len(ctx.bench_names)
    num_cats = len(ctx.cat_names)
    num_models = len(ctx.model_names)

    _a('<div align="center">')
    _a("")
    _a("# 🏆 Lite Benchmarks")
    _a("")
    _a("### Personal LLM Leaderboard & Benchmark Studio")
    _a("")
    _a(
        "[![CI](https://img.shields.io/github/actions/workflow/status/TruftedBug89/lite-benchmarks/ci.yml"
        "?branch=main&style=flat-square&logo=github&label=CI)]"
        "(https://github.com/TruftedBug89/lite-benchmarks/actions)"
    )
    _a(
        "[![Live Site](https://img.shields.io/badge/Live_Site-lite--benchmarks.netlify.app"
        "-f0b429?style=flat-square&logo=netlify&logoColor=white)]"
        "(https://lite-benchmarks.netlify.app/)"
    )
    _a(
        "[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)]"
        "(https://opensource.org/licenses/MIT)"
    )
    _a(
        "[![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-blue?style=flat-square&logo=python&logoColor=white)]"
        "(https://www.python.org)"
    )
    _a(f"![Benchmarks](https://img.shields.io/badge/Benchmarks-{num_benches}-green?style=flat-square)")
    _a(f"![Categories](https://img.shields.io/badge/Categories-{num_cats}-purple?style=flat-square)")
    _a(f"![Models](https://img.shields.io/badge/Models_tested-{num_models}-orange?style=flat-square)")
    _a("![Version](https://img.shields.io/badge/version-0.2.0-red?style=flat-square)")
    _a("")
    _a(ctx.scoring_tagline)
    _a("</div>")
    _a("")
    _a("> [!WARNING]")
    _a("> **Project Status:** 🟡 **In Development / Work in Progress**  ")
    _a("> *This repository is currently under active development and may contain experimental, partial, or non-working features.*")
    _a("")

    _a("## 🌐 Live Leaderboard")
    _a("")
    _a(
        "**[lite-benchmarks.netlify.app](https://lite-benchmarks.netlify.app/)** — "
        "interactive leaderboard, charts, and per-benchmark breakdowns, "
        "auto-rebuilt from this repo on every push."
    )
    _a("")

    _a("## ✨ Why Lite Benchmarks?")
    _a("")
    _a("<table>")
    _a("<tr>")
    _a('<td width="50%">')
    _a("")
    _a("🎯 **Programmatic Scoring**")
    _a("")
    _a("Every answer is verified by code — regex extraction, unit test execution, exact match. Zero LLM-as-judge bias.")
    _a("")
    _a("</td>")
    _a('<td width="50%">')
    _a("")
    _a("🔒 **3-Layer Sandboxed Execution**")
    _a("")
    _a("AST scan → hardened subprocess → Windows Job Object. Model code runs isolated with no API keys, no network, no escape.")
    _a("")
    _a("</td>")
    _a("</tr>")
    _a("<tr>")
    _a('<td width="50%">')
    _a("")
    _a("🌐 **Web Dashboard**")
    _a("")
    _a("Select models, pick benchmarks, run, and generate reports — all from a local browser UI. No CLI wrangling.")
    _a("")
    _a("</td>")
    _a('<td width="50%">')
    _a("")
    _a("🎲 **Deterministic Sampling**")
    _a("")
    _a("Fixed seed (42) random sampling means the exact same questions every run. Reproducible by design.")
    _a("")
    _a("</td>")
    _a("</tr>")
    _a("<tr>")
    _a('<td width="50%">')
    _a("")
    _a("📊 **Statistical Rigor**")
    _a("")
    _a("Wilson score confidence intervals on every benchmark score. Know exactly how much noise is in the numbers.")
    _a("")
    _a("</td>")
    _a('<td width="50%">')
    _a("")
    _a("💰 **Cost & Token Tracking**")
    _a("")
    _a("Per-model token breakdown (input/output/thinking), throughput (TPS), latency, and estimated API cost.")
    _a("")
    _a("</td>")
    _a("</tr>")
    _a("</table>")
    _a("")

    _a("## ⚡ Quick Start")
    _a("")
    _a("```bash")
    _a("pip install -e .[dev]    # install dependencies")
    _a("py web_app.py            # launch dashboard → http://127.0.0.1:8000")
    _a("```")
    _a("")
    _a("Then select models, pick benchmarks, hit **Run Benchmarks**, and **Generate Reports**.")
    _a("")

    _a("## 📑 Table of Contents")
    _a("")
    _a("- [Live Leaderboard](#-live-leaderboard)")
    _a("- [Benchmarks](#-benchmarks)")
    _a("- [Leaderboard](#-leaderboard)")
    _a("- [Charts](#-charts)")
    _a("- [Token Usage & Performance](#-token-usage--performance)")
    _a("- [Architecture](#-architecture)")
    _a("- [Methodology](#-methodology)")
    _a("- [How to Run](#-how-to-run)")
    _a("- [Adding Models](#-adding-models)")
    _a("- [Project Structure](#-project-structure)")
    _a("")


def render_benchmarks(ctx: ReportContext, lines: list[str]) -> None:
    """Benchmark overview table."""
    _a = lines.append
    _a("## 📝 Benchmarks")
    _a("")
    _a(
        f"{len(ctx.bench_names)} established benchmarks, ~50 questions each, "
        f"grouped into {len(ctx.cat_names)} categories:"
    )
    _a("")
    _a("| Benchmark | Category | Full Dataset | Sampled | Verification | Source |")
    _a("|-----------|----------|:-----------:|:-------:|-------------|--------|")
    for bname in ctx.bench_names:
        info = BENCHMARK_INFO.get(
            bname,
            {"display": bname, "category": "Other", "total": "N/A", "verification": "Auto", "source": "HF"},
        )
        sampled = ctx.config.benchmarks[bname].num_samples
        _a(
            f"| **{info['display']}** | {info['category']} "
            f"| {info['total']} | {sampled} "
            f"| {info['verification']} | `{info['source']}` |"
        )
    _a("")


def render_leaderboard(ctx: ReportContext, lines: list[str]) -> None:
    """Ranked leaderboard and per-benchmark score table."""
    _a = lines.append
    _a("## 🏅 Leaderboard")
    _a("")
    if not ctx.ranked:
        _a("*No results yet. Run `py web_app.py` to launch the dashboard and run benchmarks.*")
        _a("")
        return

    header = "| Rank | Model | Overall |"
    sep = "|:----:|-------|:-------:|"
    for cat in ctx.cat_names:
        icon = CATEGORY_ICONS.get(cat, "")
        label = CATEGORY_LABELS.get(cat, cat)
        header += f" {icon} {label} |"
        sep += ":-------:|"
    _a(header)
    _a(sep)
    medals = {1: "🥇", 2: "🥈", 3: "🥉"}
    for i, mname in enumerate(ctx.ranked, 1):
        medal = medals.get(i, str(i))
        score = ctx.overall[mname]
        overall_cell = f"**{score * 100:.1f}%**" if score is not None else "N/A"

        # 🧠 = thinking tokens were actually recorded for this run.
        # ⚡ = attempted but zero thinking tokens observed (thinking was
        # requested at max, but the endpoint returned no reasoning output),
        # so the score reflects answers alone.
        think = ctx.total_think_tokens.get(mname, 0)
        attempted = bool(ctx.bench_scores.get(mname))
        pub = escape_md_cell(display_name(mname))
        if think > 0:
            display_name_cell = f"**{pub}** 🧠"
        elif attempted:
            display_name_cell = f"**{pub}** ⚡"
        else:
            display_name_cell = f"**{pub}**"

        row = f"| {medal} | {display_name_cell} | {overall_cell} |"
        for cat in ctx.cat_names:
            category_score = ctx.cat_scores[mname].get(cat)
            row += f" {category_score * 100:.1f}% |" if category_score is not None else " N/A |"
        _a(row)
    _a("")
    _a("*🧠 thinking observed (reasoning tokens recorded). ⚡ no-thinking: the run recorded zero thinking tokens — the score reflects answers alone (thinking was requested at max, but the endpoint returned no reasoning output).*")
    _a("")

    _a("### Per-Benchmark Scores")
    _a("")
    header = "| Model |"
    sep = "|-------|"
    for bname in ctx.bench_names:
        disp = BENCHMARK_INFO.get(bname, {}).get("display", bname)
        header += f" {disp} |"
        sep += ":-------:|"
    _a(header)
    _a(sep)
    for mname in ctx.ranked:
        row = f"| {escape_md_cell(display_name(mname))} |"
        for bname in ctx.bench_names:
            s = ctx.bench_scores[mname].get(bname)
            correct = ctx.results[mname].get(bname, {}).get("correct", 0)
            total = ctx.results[mname].get(bname, {}).get("total", 0)
            if s is not None and total > 0:
                w_margin = wilson_half_width(correct, total)
                row += f" {s * 100:.0f}% ({correct}/{total}) ±{w_margin}pp |"
            else:
                row += " N/A |"
        _a(row)
    _a("")
    _a("*±pp indicates 95% Wilson score confidence interval half-width.*")
    _a("")
