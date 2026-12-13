"""Methodology, architecture, and how-to-run sections."""

from __future__ import annotations

from ..metadata import BENCHMARK_INFO, CATEGORY_ICONS, CATEGORY_LABELS
from .context import ReportContext


def render_methodology(ctx: ReportContext, lines: list[str]) -> None:
    """Architecture mermaid diagram and methodology details blocks."""
    _a = lines.append
    _a("## 🏗️ Architecture")
    _a("")
    _a("```mermaid")
    _a("flowchart LR")
    _a("    A[config.yaml] --> B[datasets.py<br/>HF sampling]")
    _a("    B --> C[lite_bench/engine/<br/>concurrent execution]")
    _a("    C --> D[lite_bench/providers/<br/>litellm calls]")
    _a("    D --> E[lite_bench/benchmarks/<br/>scoring & verification]")
    _a("    E --> F[lite_bench/results_store/<br/>schema v2 JSON]")
    _a("    F --> G[charts.py<br/>matplotlib PNGs]")
    _a("    F --> H[lite_bench/readme_gen/<br/>this README]")
    _a("")
    _a("    C --> I[lite_bench/sandbox/<br/>3-layer isolation]")
    _a("    I --> E")
    _a("```")
    _a("")

    _a("## 🔬 Methodology")
    _a("")
    sample_sizes = {ctx.config.benchmarks[b].num_samples for b in ctx.bench_names}
    sample_str = str(sample_sizes.pop()) if len(sample_sizes) == 1 else "varies"

    _a("<details>")
    _a("<summary><strong>📐 Sampling & Statistical Significance</strong></summary>")
    _a("")
    _a(f"- **~{sample_str} questions** are sampled from each benchmark's full dataset")
    _a(
        f"- Sampling uses a **fixed seed ({ctx.config.settings.seed})** via random sampling "
        "so exact questions are stable across runs"
    )
    _a(
        "- Samples of n=50 have 95% confidence intervals of roughly ±7–14pp; "
        "treat small ranking gaps as noise"
    )
    _a(
        "- **Scoring v2 Notice**: Sampling and scoring strictness updated in v0.2.0; "
        "results are not directly comparable with pre-v0.2.0 runs"
    )
    _a("")
    _a("</details>")
    _a("")

    _a("<details>")
    _a("<summary><strong>✅ Scoring & Verification</strong></summary>")
    _a("")
    if ctx.judge_summary:
        _a(
            "- **Scoring is programmatic except where disclosed**: the following "
            f"benchmarks were scored by an LLM judge in these results — {ctx.judge_summary}"
        )
    else:
        _a("- **All scoring in these results is programmatic** — no LLM-as-judge was used")
    _a(
        "- Code benchmarks require explicit opt-in (``allow_unsafe_code_execution``) "
        "and run in a layered sandbox: an AST scan of generated code rejects "
        "destructive / escape constructs, the child runs with a scrubbed environment "
        "(no API keys, temp working dir), a runtime confinement shim restricts file "
        "I/O to the sandbox dir and sockets to loopback, and on Windows it is "
        "additionally confined by a Job Object that blocks grandchild processes and "
        "UI access. The opt-in gate is enforced at the sandbox layer, so it fails "
        "closed even for direct callers. Tasks whose reference solution the sandbox "
        "cannot run are filtered before sampling, so every graded task is passable."
    )
    _a("- Multiple-choice benchmarks extract the answer letter and compare to ground truth")
    _a(
        "- Math benchmarks extract boxed/numerical answers (scientific notation "
        "included) and evaluate via normalized string, deterministic symbolic "
        "(sympy) equivalence, or numerical comparison"
    )
    _a("- IFEval uses its 25 strict programmatic verifiers (word count, format, keywords, etc.)")
    _a("- Tau-Bench verifies tool function name AND argument dictionary match")
    _a("")
    _a("</details>")
    _a("")

    _a("<details>")
    _a("<summary><strong>📊 Category & Overall Scores</strong></summary>")
    _a("")
    _a("- **Category score** = average of its benchmark scores")
    for cat in ctx.cat_names:
        benches = ctx.config.categories.get(cat, [])
        bench_labels = [
            BENCHMARK_INFO.get(b, {}).get("display", b) for b in benches if b in ctx.bench_names
        ]
        if bench_labels:
            icon = CATEGORY_ICONS.get(cat, "")
            _a(f"  - {icon} **{CATEGORY_LABELS.get(cat, cat)}** = avg({', '.join(bench_labels)})")
    _a("- **Overall score** = average of completed category scores (equal weight per category)")
    _a(
        "- Provider failures are excluded and recorded separately; "
        "scorer exceptions score 0.0 without retrying provider"
    )
    _a("")
    _a("</details>")
    _a("")

    _a("<details>")
    _a("<summary><strong>⚙️ Inference Settings</strong></summary>")
    _a("")
    _a(f"- `temperature`: {ctx.config.settings.temperature}")
    _a(f"- `max_tokens`: {ctx.config.settings.max_tokens}")
    _a(f"- `timeout`: {ctx.config.settings.request_timeout}s per request")
    if ctx.config.settings.max_retries > 0:
        _a(
            f"- `retries`: up to {ctx.config.settings.max_retries} attempts "
            "with exponential backoff and jitter"
        )
    else:
        _a(
            "- `retries`: transient errors retry with exponential backoff until a good "
            "response arrives (no cap); permanent errors (context length, content filter) "
            "are never retried"
        )
    _a("")
    _a("</details>")
    _a("")


def render_how_to_run(ctx: ReportContext, lines: list[str]) -> None:
    """Prerequisites, API-key env var table, and dashboard instructions."""
    _a = lines.append
    _a("## 🚀 How to Run")
    _a("")
    _a("### Prerequisites")
    _a("")
    _a("```bash")
    _a("pip install -e .[dev]")
    _a("```")
    _a("")
    _a("### API Keys")
    _a("")
    _a("Set environment variables for the providers you want to test.")
    _a("[litellm](https://docs.litellm.ai/docs/providers) picks them up automatically.")
    _a("")
    _a("| Provider | Environment Variable | Get a key |")
    _a("|----------|---------------------|-----------|")
    _a("| DeepSeek | `DEEPSEEK_API_KEY` | [platform.deepseek.com](https://platform.deepseek.com) |")
    _a("| Groq | `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) |")
    _a("| Google Gemini | `GEMINI_API_KEY` | [aistudio.google.com](https://aistudio.google.com) |")
    _a("| LM Studio (local) | *(none needed)* | [lmstudio.ai](https://lmstudio.ai) |")
    _a(
        "| HuggingFace | `HF_TOKEN` | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |"
    )
    _a("")
    _a("### Running Benchmarks via Web Dashboard")
    _a("")
    _a("```bash")
    _a("# Launch the local web dashboard (serves on http://127.0.0.1:8000)")
    _a("py web_app.py")
    _a("")
    _a("# Launch without automatically opening browser")
    _a("py web_app.py --no-browser")
    _a("```")
    _a("")
    _a("1. Open the dashboard in your browser (`/` main dashboard, `/visualizer` live stream, `/recorder` fast recorder, `/inspector` question inspector).")
    _a("2. Select models, benchmarks, and settings.")
    _a("3. Click **Run Benchmarks**.")
    _a("4. Click **Generate Reports** to update `README.md`, `charts/`, and `site/src/data/summary.json`.")
    _a("")

    _a("## ➕ Adding Models")
    _a("")
    _a("Edit `config.yaml` or add models directly in the Web UI:")
    _a("")
    _a("```yaml")
    _a("models:")
    _a("  - id: anthropic/claude-sonnet-4-20250514")
    _a("    name: Claude Sonnet 4")
    _a("    max_tokens: 16384")
    _a("  - id: openai/gpt-4o")
    _a("    name: GPT-4o")
    _a("  - id: lm_studio/qwen2.5-coder-7b-instruct")
    _a("    name: Qwen 2.5 Coder 7B (local)")
    _a("```")
    _a("")

    _a("## 📁 Project Structure")
    _a("")
    _a("```")
    _a("├── config.yaml              # Models, benchmarks, categories, settings")
    _a("├── custom_models.json       # User-added models via Web UI")
    _a("├── web_app.py               # Web dashboard facade -> lite_bench/web/")
    _a("├── refresh_site.py          # Astro site data sync -> site/src/data/summary.json")
    _a("├── windows_sandbox.py       # Windows Job-object/restricted-token sandbox facade")
    _a("├── README.md                # ← this file (auto-generated)")
    _a("├── web/                     # Single-file HTML/CSS/JS studio (index, visualizer, recorder, inspector)")
    _a("├── site/                    # Public Astro leaderboard site")
    _a("├── lite_bench/")
    _a("│   ├── benchmarks/          # Benchmark classes, registry, and math/ subpackage")
    _a("│   ├── engine/              # Execution engine, worker pool, scoring, journal replay")
    _a("│   ├── providers/           # litellm wrapper, retry/backoff, streaming, effort")
    _a("│   ├── verifier/            # Optional LLM-as-judge verifier & speed probe")
    _a("│   ├── results_store/       # Results persistence, schema v2, atomic writes")
    _a("│   ├── continue_run/        # Resume planning & condition fingerprinting")
    _a("│   ├── sandbox/             # Code-exec sandbox (AST scan + Win Low-IL/Job + Linux)")
    _a("│   ├── web/                 # HTTP server, SSE, routes, Fast Recorder web service")
    _a("│   ├── fast_recorder/       # High-speed questioning engine & session store")
    _a("│   ├── readme_gen/          # Modular README generator")
    _a("│   ├── config.py            # Config loading & validation")
    _a("│   ├── datasets.py          # Deterministic HuggingFace sampling")
    _a("│   ├── metadata.py          # Benchmark display metadata & category mapping")
    _a("│   └── charts.py            # matplotlib chart generation")
    _a("├── results/                 # JSON results per run")
    _a("│   └── latest.json          # Leaderboard results (schema v2)")
    _a("└── charts/                  # Generated PNG charts")
    _a("```")
    _a("")
