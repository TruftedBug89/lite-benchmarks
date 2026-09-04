#!/usr/bin/env python
"""Fast access for 192.168.50.57:8787/v1 — deduplicated benchmarks.

Server reports 36 aliases for 9 unique models; this helper hides the noise.

Usage:
  py bench_192.py --list
  py bench_192.py --bench all --dry-run
  py bench_192.py --bench deepseek-v4-flash,hy3
  py bench_192.py --bench laguna-s-2.1 --samples 2
  py bench_192.py --bench all --continue            # resume a partial run
  py bench_192.py --bench all --continue --plan-only  # preview, don't run
  py web_app.py   -> dashboard already deduplicated

Continue mode resumes an interrupted run under the SAME conditions (same
provider, endpoint, thinking effort, token caps, temperature, seed). Completed
benchmarks are skipped; partial ones replay their per-question checkpoint
journal and finish only the remaining questions. If conditions changed since
the prior run, that benchmark is re-run cleanly instead of mixed.

Exit codes: 0 = run succeeded, 1 = run failed, 2 = validation/config error.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
SERVER = "http://192.168.50.57:8787/v1"


def _configure_stdio() -> None:
    """Force UTF-8 stdout/stderr so emoji/arrow log output never crashes on a
    non-UTF-8 console (Windows cp1252) or when output is redirected. Mirrors
    web_app.py; without this the engine's '→' progress lines raise
    UnicodeEncodeError mid-run."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


_configure_stdio()

# Load .env from the repo root if present (does NOT override real env vars),
# same as web_app.py — this is where LITE_BENCH_ALLOW_UNSAFE lives.
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def fetch_deduped():
    try:
        req = urllib.request.Request(
            f"{SERVER}/models",
            headers={"Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
        ids = [m["id"] for m in data.get("data", [])]
    except Exception as exc:
        print(f"[error] {SERVER}/models unreachable: {exc}", file=sys.stderr)
        sys.exit(2)

    def canon(value: str) -> str:
        if value.startswith("opencode/"):
            value = value[9:]
        if value.endswith("-free"):
            value = value[:-5]
        return value

    from collections import defaultdict

    mapping: dict[str, list[str]] = defaultdict(list)
    for model_id in ids:
        mapping[canon(model_id)].append(model_id)
    return mapping, ids


def _local_rig_ids() -> list[str]:
    """Canonical model ids for the 192 rig from custom_models.json.

    Used as an offline fallback so ``--continue --plan-only`` can compute a
    resume plan from local state even when the rig is temporarily unreachable
    (which is precisely when you most want to plan a resume)."""
    path = ROOT / "custom_models.json"
    if not path.is_file():
        return []
    try:
        custom = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    ids = []
    for m in custom:
        if not isinstance(m, dict):
            continue
        base = str(m.get("api_base") or "")
        if "192.168.50.57:8787" in base:
            mid = str(m.get("id", "")).strip()
            if mid:
                ids.append(mid)
    return sorted(set(ids))


def _build_model(raw: dict):
    """Convert a custom_models.json entry into a ModelConfig (or raise ValueError)."""
    from lite_bench.config import ModelConfig

    model_id = str(raw.get("id", "")).strip()
    if not model_id:
        raise ValueError(f"custom_models.json entry without an id: {raw!r}")
    max_tokens = raw.get("max_tokens")
    if max_tokens is not None and (not isinstance(max_tokens, int) or max_tokens <= 0):
        max_tokens = None
    thinking = raw.get("thinking_effort") or None
    flash = raw.get("flash_attention")
    return ModelConfig(
        id=model_id,
        name=str(raw.get("name") or model_id),
        thinking_effort=str(thinking) if thinking else None,
        max_tokens=max_tokens,
        api_base=raw.get("api_base") or None,
        api_key_env=raw.get("api_key_env") or None,
        quantization=raw.get("quantization") or raw.get("quant") or None,
        kv_quant=raw.get("kv_quant") or None,
        flash_attention=bool(flash) if flash is not None else None,
        extra_params=raw.get("extra_params") or {},
    )


def run_benchmarks(wanted: list[str], args) -> int:
    """Build the config and actually run the engine. Returns the exit code."""
    from lite_bench.config import load_config
    from lite_bench.engine import run_engine
    from lite_bench.logging_utils import open_run_log
    from lite_bench.results_store import append_run_history, load_latest_results, save_results

    try:
        cfg = load_config(ROOT / "config.yaml")
    except Exception as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 2

    custom_path = ROOT / "custom_models.json"
    if not custom_path.is_file():
        print(f"[error] {custom_path} not found; it defines the model endpoints", file=sys.stderr)
        return 2
    try:
        custom = json.loads(custom_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[error] cannot parse custom_models.json: {exc}", file=sys.stderr)
        return 2

    by_id = {str(m.get("id", "")): m for m in custom if isinstance(m, dict)}
    missing = [w for w in wanted if w not in by_id]
    if missing:
        print(
            f"[error] model id(s) {missing} not defined in custom_models.json; "
            f"available: {sorted(k for k in by_id if k)}",
            file=sys.stderr,
        )
        return 2
    try:
        selected = [_build_model(by_id[w]) for w in wanted]
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    print(f"Selected {len(selected)}/{len(wanted)} models from custom_models.json:")
    for model in selected:
        print(f"  - {model.id:30s} {model.name}")

    # Frozen dataclasses: overrides go through dataclasses.replace (never
    # __dict__ mutation).
    benchmarks = cfg.enabled_benchmarks()
    if args.samples is not None:
        benchmarks = {
            k: dataclasses.replace(v, num_samples=args.samples) for k, v in benchmarks.items()
        }
        print(f"[override] num_samples={args.samples} for all benchmarks")
    settings = cfg.settings
    if args.concurrency is not None:
        settings = dataclasses.replace(settings, max_concurrency=args.concurrency)
        print(f"[override] max_concurrency={args.concurrency}")
    if getattr(args, "parallel_models", None) is not None:
        settings = dataclasses.replace(settings, max_concurrent_models=args.parallel_models)
        print(f"[override] max_concurrent_models={args.parallel_models}")
    if args.timeout is not None:
        settings = dataclasses.replace(settings, request_timeout=args.timeout)
        print(f"[override] request_timeout={args.timeout}")
    cfg = dataclasses.replace(cfg, settings=settings)

    # Dry-run: validate without calling chat completions
    if args.dry_run:
        print("Dry run OK: config valid, server deduplicated. Ready for full-scale.")
        print("No benchmarks were run.")
        return 0

    # Resume support: benchmarks already completed in latest.json (matching
    # question hash AND conditions fingerprint) are skipped instead of
    # re-billed; in-flight benchmarks additionally replay their per-question
    # checkpoint journals. Loaded once here and reused by the continue plan
    # and the engine.
    existing: dict | None = None
    try:
        existing = load_latest_results(
            cfg, str(Path(settings.results_dir) / "latest.json")
        )
    except Exception as exc:
        print(f"[warn] could not load existing results for resume: {exc}", file=sys.stderr)

    # Continue plan (computed BEFORE any network probe so --plan-only works
    # fully offline from local state). getattr() with defaults keeps
    # run_benchmarks callable by pre-flag callers (e.g. minimal test args).
    continue_run = bool(getattr(args, "continue_run", False))
    plan_only = bool(getattr(args, "plan_only", False))
    if continue_run:
        from lite_bench.continue_run import (
            format_plan,
            load_run_manifest,
            plan_continue,
            recorded_benchmark_totals,
        )

        manifest = load_run_manifest(settings.results_dir)
        prior_totals = recorded_benchmark_totals(manifest, existing or {})
        # A continue must reproduce the questions-per-benchmark the earlier
        # systems were measured with (sample size flips between runs, e.g. 5
        # vs 10), so show what prior runs used and align to it unless
        # --samples was given explicitly this time.
        if prior_totals:
            print("\n=== Questions per benchmark in prior runs ===")
            for name in sorted(prior_totals):
                cur = benchmarks[name].num_samples if name in benchmarks else None
                note = (
                    f"  [this run requests {cur} — differs]"
                    if cur is not None and cur != prior_totals[name]
                    else ""
                )
                print(f"  {name}: {prior_totals[name]}{note}")
        if prior_totals and args.samples is None:
            realign = {
                k: dataclasses.replace(v, num_samples=prior_totals[k])
                for k, v in benchmarks.items()
                if k in prior_totals and v.num_samples != prior_totals[k]
            }
            if realign:
                benchmarks.update(realign)
                print(
                    "[continue] aligned num_samples to the prior run: "
                    + ", ".join(f"{k}={v.num_samples}" for k, v in sorted(realign.items()))
                )
        elif prior_totals and args.samples is not None:
            drifted = sorted(
                k for k in benchmarks
                if k in prior_totals and benchmarks[k].num_samples != prior_totals[k]
            )
            if drifted:
                print(
                    "[warn] --samples overrides the prior run's question counts ("
                    + ", ".join(
                        f"{k}: prior {prior_totals[k]} -> now {benchmarks[k].num_samples}"
                        for k in drifted
                    )
                    + "); scores will NOT be directly comparable",
                    file=sys.stderr,
                )
        plan = plan_continue(
            cfg, selected, benchmarks, existing or {}, manifest=manifest
        )
        print("\n=== Continue plan ===")
        print(format_plan(plan))
        if not plan.has_work():
            print("\nNothing to do — all selected benchmarks are already complete.")
            return 0
        if plan_only:
            print("\n(--plan-only: no benchmarks were run.)")
            return 0

    # Live probe (advisory only) so a dead endpoint is visible before the run.
    probes_ok = True
    for model in selected:
        base = model.api_base or SERVER
        try:
            body = json.dumps(
                {
                    "model": model.id,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                }
            ).encode()
            req = urllib.request.Request(
                base.rstrip("/") + "/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                json.loads(resp.read().decode())
            print(f"  [probe OK] {model.id} @ {base}")
        except Exception as exc:
            print(f"  [probe FAIL] {model.id} @ {base}: {exc}", file=sys.stderr)
            probes_ok = False

    if not probes_ok:
        print(
            "[warn] Some probes failed — check server; continuing anyway.",
            file=sys.stderr,
        )

    allow_unsafe = bool(settings.allow_unsafe_code_execution) or bool(
        os.environ.get("LITE_BENCH_ALLOW_UNSAFE", "").strip().lower()
        in ("1", "true", "yes", "on")
    )
    if allow_unsafe and not settings.allow_unsafe_code_execution:
        # Thread the env opt-in into Settings as well: the sandbox's pre-sampling
        # row filters gate on settings.allow_unsafe_code_execution, not just the
        # run-level flag passed to run_engine.
        settings = dataclasses.replace(settings, allow_unsafe_code_execution=True)
        cfg = dataclasses.replace(cfg, settings=settings)

    open_run_log("bench192")
    print(
        f"\nBenchmarking {len(selected)} model(s) × {len(benchmarks)} benchmarks "
        f"(allow_unsafe={allow_unsafe})..."
    )
    try:
        results = run_engine(
            config=cfg,
            models=selected,
            benchmarks=benchmarks,
            allow_unsafe=allow_unsafe,
            existing_results=existing,
            run_id="bench192",
        )
        save_results(results, cfg, settings.results_dir, "latest.json")
        append_run_history(results, cfg, settings.results_dir)
    except Exception as exc:
        print(f"[run failed] {exc}", file=sys.stderr)
        return 1

    print("\n=== Summary ===")
    for model in selected:
        mdata = results.get(model.name, {})
        overall = mdata.get("summary", {}).get("overall_score")
        print(f"{model.name}: overall={overall}")
        for bname in benchmarks:
            b = mdata.get(bname, {})
            if isinstance(b, dict) and "score" in b:
                print(
                    f"  {bname:22s} score={b.get('score')} "
                    f"answered={b.get('answered_score')} "
                    f"(correct={b.get('correct')}/{b.get('total')}, "
                    f"provider_err={b.get('provider_error_count', 0)}, "
                    f"eval_err={b.get('eval_error_count', 0)})"
                )
    print(f"\nResults: {settings.results_dir}/latest.json")
    return 0


def _status_summary() -> int:
    """Print a rich summary of the latest benchmark results."""
    from lite_bench.config import load_config
    from lite_bench.results_store import load_latest_results

    try:
        cfg = load_config(ROOT / "config.yaml")
    except Exception as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 2
    rd = str(Path(cfg.settings.results_dir) / "latest.json")
    latest = load_latest_results(cfg, rd)
    if not latest:
        print("No results yet — run some benchmarks first.")
        return 0
    enabled = cfg.enabled_benchmarks()
    print(f"\n{'=' * 72}")
    print(f"Latest Results — {rd}")
    print(f"{'=' * 72}")
    for mname in sorted(latest):
        mdata = latest[mname]
        if not isinstance(mdata, dict):
            continue
        summary = mdata.get("summary", {})
        overall = summary.get("overall_score")
        status = summary.get("completion_status", "?")
        print(f"\n  {mname}  overall={overall}  ({status})")
        for bname in sorted(enabled):
            b = mdata.get(bname, {})
            if isinstance(b, dict) and "score" in b:
                score = b.get("score")
                partial = " [PARTIAL]" if b.get("partial") else ""
                harness = " [HARNESS ERROR]" if b.get("harness_error") else ""
                print(f"    {bname:26s} score={score!s:>6s}  "
                      f"correct={b.get('correct', '?')}/{b.get('total', '?')}"
                      f"  err={b.get('provider_error_count', 0)}  "
                      f"eval_err={b.get('eval_error_count', 0)}"
                      f"{partial}{harness}")
    return 0


def _list_failed(model_filter: str = "", bench_filter: str = "") -> int:
    """List all failed questions with their error details."""
    from lite_bench.config import load_config
    from lite_bench.results_store import load_latest_results

    try:
        cfg = load_config(ROOT / "config.yaml")
    except Exception as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 2
    rd = str(Path(cfg.settings.results_dir) / "latest.json")
    latest = load_latest_results(cfg, rd)
    if not latest:
        print("No results yet.")
        return 0
    mf = model_filter.lower().strip()
    bf = bench_filter.lower().strip()
    found = 0
    for mname in sorted(latest):
        if mf and mf not in mname.lower():
            continue
        mdata = latest[mname]
        if not isinstance(mdata, dict):
            continue
        for bname, b in sorted(mdata.items()):
            if not isinstance(b, dict) or "details" not in b:
                continue
            if bf and bf not in bname.lower():
                continue
            for d in b.get("details", []):
                if not isinstance(d, dict):
                    continue
                st = d.get("status", "")
                if st in ("error", "eval_error"):
                    found += 1
                    qi = d.get("question_id", "?")
                    err = d.get("error_msg", "")[:120]
                    print(f"{mname:30s} {bname:22s} Q#{qi} [{st}] {err}")
    if found == 0:
        print("No failed questions found.")
    else:
        print(f"\n{found} failed question(s) total.")
    return 0


def _collect_failed_questions(
    cfg, results, model_filter: str = "", bench_filter: str = ""
) -> tuple[dict[str, set[int]], dict[str, dict]]:
    """Scan results for failed questions. Returns (ids_by_model_bench, models).
    ids_by_model_bench is keyed like {"ModelName:bench_name": {qi, qi, ...}}."""
    mf = model_filter.lower().strip()
    bf = bench_filter.lower().strip()
    ids: dict[str, set[int]] = {}
    models_map: dict[str, dict] = {}
    for mname, mdata in results.items():
        if mf and mf not in mname.lower():
            continue
        if not isinstance(mdata, dict):
            continue
        for bname, b in sorted(mdata.items()):
            if not isinstance(b, dict) or "details" not in b:
                continue
            if bf and bf not in bname.lower():
                continue
            qis: set[int] = set()
            for d in b.get("details", []):
                if isinstance(d, dict) and d.get("status") in ("error", "eval_error"):
                    qi = d.get("question_id")
                    if isinstance(qi, int):
                        qis.add(qi)
            if qis:
                key = f"{mname}__{bname}"
                ids[key] = qis
                models_map[mname] = mdata
    return ids, models_map


def _run_retry(
    wanted: list[str],
    retry_ids: dict[str, set[int]],
    args,
    label: str = "retry",
) -> int:
    """Execute a retry run: only re-generate the specified question IDs."""
    from lite_bench.config import load_config
    from lite_bench.engine import run_engine
    from lite_bench.logging_utils import open_run_log
    from lite_bench.results_store import append_run_history, load_latest_results, save_results

    try:
        cfg = load_config(ROOT / "config.yaml")
    except Exception as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 2

    custom_path = ROOT / "custom_models.json"
    if not custom_path.is_file():
        print(f"[error] {custom_path} not found", file=sys.stderr)
        return 2
    custom = json.loads(custom_path.read_text(encoding="utf-8"))
    by_id = {str(m.get("id", "")): m for m in custom if isinstance(m, dict)}
    missing = [w for w in wanted if w not in by_id]
    if missing:
        print(f"[error] model id(s) {missing} not in custom_models.json", file=sys.stderr)
        return 2
    selected = [_build_model(by_id[w]) for w in wanted]
    settings = cfg.settings
    if args.concurrency is not None:
        settings = dataclasses.replace(settings, max_concurrency=args.concurrency)
    if args.timeout is not None:
        settings = dataclasses.replace(settings, request_timeout=args.timeout)
    cfg = dataclasses.replace(cfg, settings=settings)
    benchmarks = cfg.enabled_benchmarks()
    if args.samples is not None:
        benchmarks = {k: dataclasses.replace(v, num_samples=args.samples) for k, v in benchmarks.items()}

    rd = str(Path(settings.results_dir))
    existing = load_latest_results(cfg, rd + "/latest.json")

    allow_unsafe = bool(settings.allow_unsafe_code_execution) or bool(
        os.environ.get("LITE_BENCH_ALLOW_UNSAFE", "").strip().lower()
        in ("1", "true", "yes", "on")
    )
    if allow_unsafe and not settings.allow_unsafe_code_execution:
        settings = dataclasses.replace(settings, allow_unsafe_code_execution=True)
        cfg = dataclasses.replace(cfg, settings=settings)

    open_run_log(f"retry_{label}")
    # Run each (model, benchmark) in sequence since each gets its own
    # retry_question_ids set
    all_results = dict(existing) if existing else {}
    try:
        for key, qids in retry_ids.items():
            model_name, bench_name = key.split("__", 1)
            # Find the model config
            model = None
            for m in selected:
                if m.name == model_name:
                    model = m
                    break
            if model is None:
                print(f"[warn] model {model_name!r} not in selected set; skipping", file=sys.stderr)
                continue
            if bench_name not in benchmarks:
                print(f"[warn] benchmark {bench_name!r} not enabled; skipping", file=sys.stderr)
                continue
            one_bench = {bench_name: benchmarks[bench_name]}
            print(f"\nRetrying {len(qids)} question(s): {model_name} / {bench_name}  ids={sorted(qids)}")
            run_results = run_engine(
                config=cfg,
                models=[model],
                benchmarks=one_bench,
                allow_unsafe=allow_unsafe,
                existing_results=all_results,
                run_id=f"retry_{label}",
                retry_question_ids=qids,
            )
            # Merge retry results back
            for mn, md in run_results.items():
                if mn not in all_results:
                    all_results[mn] = md
                else:
                    for bk, bv in md.items():
                        all_results[mn][bk] = bv
        save_results(all_results, cfg, rd, "latest.json")
        append_run_history(all_results, cfg, rd)
    except Exception as exc:
        print(f"[run failed] {exc}", file=sys.stderr)
        return 1
    print("\nRetry complete — results saved to latest.json")
    return 0


def _interactive_menu() -> int:
    """Interactive REPL menu for exploring results and retrying questions."""
    from lite_bench.config import load_config
    from lite_bench.results_store import load_latest_results

    try:
        cfg = load_config(ROOT / "config.yaml")
    except Exception as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 2

    while True:
        print("\n" + "=" * 50)
        print("  Bench 192 — Interactive Menu")
        print("=" * 50)
        print("  [1] Status       — latest results summary")
        print("  [2] List failed  — all failed questions + error details")
        print("  [3] Continue     — resume interrupted run")
        print("  [4] Retry failed — re-run ALL failed questions")
        print("  [5] Retry by ID  — re-run specific question(s)")
        print("  [6] Benchmark    — full fresh run")
        print("  [q] Quit")
        choice = input("\n> ").strip().lower()

        if choice in ("q", "quit", "exit"):
            print("Goodbye.")
            return 0
        elif choice == "1":
            _status_summary()
        elif choice == "2":
            model_in = input("Model name filter (enter for all): ").strip()
            bench_in = input("Benchmark filter (enter for all): ").strip()
            _list_failed(model_in, bench_in)
        elif choice == "3":
            print("Use: py bench_192.py --bench all --continue")
            print("   or: py bench_192.py --bench all --continue --plan-only  (dry-run preview)")
        elif choice == "4":
            # Retry all failed questions
            rd = str(Path(cfg.settings.results_dir))
            latest = load_latest_results(cfg, rd + "/latest.json")
            if not latest:
                print("No results yet.")
                continue
            model_in = input("Model name filter (enter for all): ").strip()
            bench_in = input("Benchmark filter (enter for all): ").strip()
            failed_ids, _models = _collect_failed_questions(cfg, latest, model_in, bench_in)
            if not failed_ids:
                print("No failed questions found.")
                continue
            total = sum(len(v) for v in failed_ids.values())
            print(f"Found {total} failed question(s) across {len(failed_ids)} (model, benchmark) pair(s)")
            ok = input("Retry them all? [y/N] ").strip().lower()
            if ok != "y":
                print("Cancelled.")
                continue
            # Determine which models these belong to
            models_needed = set()
            for key in failed_ids:
                models_needed.add(key.split("__", 1)[0])
            # Resolve model IDs
            try:
                mapping, _ = fetch_deduped()
            except SystemExit:
                local = _local_rig_ids()
                if local:
                    mapping = {mid: [mid] for mid in local}
                else:
                    print("[error] rig unreachable and no local model cache", file=sys.stderr)
                    return 2
            wanted = [m for m in sorted(models_needed) if m in mapping]
            if not wanted:
                print(f"No matching models found on server for: {sorted(models_needed)}")
                continue
            # Build a fake args for _run_retry
            class Args:
                concurrency = None
                timeout = None
                samples = None
            sys.exit(_run_retry(wanted, failed_ids, Args(), label="interactive"))
        elif choice == "5":
            qids_raw = input("Question ID(s) to retry (comma-separated): ").strip()
            if not qids_raw:
                continue
            try:
                qids = {int(x.strip()) for x in qids_raw.split(",") if x.strip()}
            except ValueError:
                print("Invalid IDs — must be integers.")
                continue
            model_in = input("Model name: ").strip()
            bench_in = input("Benchmark name: ").strip()
            print(f"Retrying QIDs {sorted(qids)} for {model_in} / {bench_in}")
            # Resolve model
            try:
                mapping, _ = fetch_deduped()
            except SystemExit:
                local = _local_rig_ids()
                if local:
                    mapping = {mid: [mid] for mid in local}
                else:
                    print("[error] rig unreachable", file=sys.stderr)
                    return 2
            if model_in not in mapping:
                print(f"Model {model_in!r} not on server.")
                continue
            class Args:
                concurrency = None
                timeout = None
                samples = None
            sys.exit(_run_retry([model_in], {f"{model_in}__{bench_in}": qids}, Args(), label="interactive"))
        elif choice == "6":
            model_in = input("Model(s) (comma-separated, or 'all'): ").strip()
            samples_raw = input("Questions per benchmark (enter for default): ").strip()
            class Args:
                bench = model_in
                samples = int(samples_raw) if samples_raw.isdigit() else None
                concurrency = None
                timeout = None
                dry_run = False
                continue_run = False
                plan_only = False
            sys.exit(run_benchmarks(
                [model_in] if model_in != "all" else sorted(fetch_deduped()[0].keys()),
                Args(),
            ))
        else:
            print("Unknown choice.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast access for 192.168.50.57:8787/v1 deduped benchmarks",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List deduped models on 192.168.50.57:8787/v1",
    )
    parser.add_argument(
        "--bench",
        type=str,
        default=None,
        help="Comma-separated ids or 'all'",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Override num_samples per benchmark",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config without running benchmarks",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Override max_concurrency (concurrent questions per model)",
    )
    parser.add_argument(
        "--parallel-models",
        type=int,
        default=None,
        help="Override max_concurrent_models (concurrent models running in parallel)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Override request_timeout",
    )
    parser.add_argument(
        "--continue",
        dest="continue_run",
        action="store_true",
        help="Continue a partial run: skip completed benchmarks and resume "
        "the rest under the same conditions (provider/settings must match)",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="With --continue: print what would be skipped/resumed/re-run, "
        "then exit without running anything",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print a rich summary of the latest benchmark results",
    )
    parser.add_argument(
        "--list-failed",
        action="store_true",
        help="List all failed questions (error/eval_error) with error details",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Re-run ALL failed questions (error/eval_error) for the selected models",
    )
    parser.add_argument(
        "--retry-question",
        type=str,
        default=None,
        metavar="QID[,QID...]",
        help="Re-run specific question ID(s) — use with --model and --bench-filter",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Filter by model name (for --list-failed, --retry-failed, --retry-question)",
    )
    parser.add_argument(
        "--bench-filter",
        type=str,
        default=None,
        help="Filter by benchmark name (for --list-failed, --retry-failed)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive menu for exploring results and retrying questions",
    )
    args = parser.parse_args()

    if args.plan_only and not args.continue_run:
        parser.error("--plan-only requires --continue")

    # ------------------------------------------------------------------
    # Non-benchmark commands (read-only, no API calls needed)
    # ------------------------------------------------------------------
    if args.interactive:
        sys.exit(_interactive_menu())

    if args.status:
        sys.exit(_status_summary())

    if args.list_failed:
        sys.exit(_list_failed(args.model or "", args.bench_filter or ""))

    if args.retry_failed:
        from lite_bench.config import load_config
        from lite_bench.results_store import load_latest_results

        try:
            cfg = load_config(ROOT / "config.yaml")
        except Exception as exc:
            print(f"[config error] {exc}", file=sys.stderr)
            sys.exit(2)
        rd = str(Path(cfg.settings.results_dir))
        latest = load_latest_results(cfg, rd + "/latest.json")
        if not latest:
            print("No results yet.")
            sys.exit(0)
        failed_ids, _models = _collect_failed_questions(
            cfg, latest, args.model or "", args.bench_filter or ""
        )
        if not failed_ids:
            print("No failed questions found.")
            sys.exit(0)
        total = sum(len(v) for v in failed_ids.values())
        print(f"Found {total} failed question(s) across {len(failed_ids)} (model,bench) pair(s)")
        # Resolve models
        try:
            mapping, _ = fetch_deduped()
        except SystemExit:
            local = _local_rig_ids()
            if local:
                mapping = {mid: [mid] for mid in local}
            else:
                print("[error] rig unreachable and no local model cache", file=sys.stderr)
                sys.exit(2)
        models_needed = set()
        for key in failed_ids:
            models_needed.add(key.split("__", 1)[0])
        wanted = [m for m in sorted(models_needed) if m in mapping]
        if not wanted:
            print(f"No matching models found on server for: {sorted(models_needed)}")
            sys.exit(1)
        sys.exit(_run_retry(wanted, failed_ids, args, label="cli"))

    if args.retry_question:
        if not args.model:
            parser.error("--retry-question requires --model")
        if not args.bench_filter:
            parser.error("--retry-question requires --bench-filter")
        try:
            qids = {int(x.strip()) for x in args.retry_question.split(",") if x.strip()}
        except ValueError:
            parser.error("--retry-question IDs must be integers, e.g. --retry-question 3,7,12")
        print(f"Retrying QIDs {sorted(qids)} for {args.model} / {args.bench_filter}")
        try:
            mapping, _ = fetch_deduped()
        except SystemExit:
            local = _local_rig_ids()
            if local:
                mapping = {mid: [mid] for mid in local}
            else:
                print("[error] rig unreachable", file=sys.stderr)
                sys.exit(2)
        if args.model not in mapping:
            print(f"[error] model {args.model!r} not on server", file=sys.stderr)
            sys.exit(2)
        from lite_bench.config import load_config
        from lite_bench.results_store import load_latest_results

        cfg2 = load_config(ROOT / "config.yaml")
        rd2 = str(Path(cfg2.settings.results_dir) / "latest.json")
        latest2 = load_latest_results(cfg2, rd2)
        mdata = latest2.get(args.model, {})
        if not isinstance(mdata, dict):
            print(f"[error] no results for model {args.model!r}", file=sys.stderr)
            sys.exit(2)
        bdata = mdata.get(args.bench_filter)
        if not isinstance(bdata, dict) or "details" not in bdata:
            print(f"[error] no results for {args.model!r} / {args.bench_filter!r}", file=sys.stderr)
            sys.exit(2)
        sys.exit(_run_retry(
            [args.model],
            {f"{args.model}__{args.bench_filter}": qids},
            args,
            label="cli",
        ))

    if args.list or (not args.bench and not args.dry_run):
        mapping, raw = fetch_deduped()
        print(f"Server {SERVER}  raw={len(raw)} unique={len(mapping)}")
        for canon_id, aliases in sorted(mapping.items()):
            print(f"  {canon_id:30s} <- {', '.join(sorted(set(aliases)))}")
        if not args.bench:
            if not args.list:
                print("\nRun: py bench_192.py --bench all  (or --bench id1,id2)")
            else:
                print("\nNo benchmarks were run.")
            return

    if args.bench:
        # For a continue/plan we resolve the model set from local state so the
        # plan works even if the rig is momentarily offline.
        mapping = None
        _raw_ids: list[str] = []
        if args.continue_run:
            try:
                mapping, _raw_ids = fetch_deduped()
            except SystemExit:
                local = _local_rig_ids()
                if local:
                    print(
                        f"[warn] rig unreachable; using {len(local)} model id(s) from "
                        f"custom_models.json for the continue plan",
                        file=sys.stderr,
                    )
                    mapping = {mid: [mid] for mid in local}
                    _raw_ids = list(local)
                else:
                    raise
        else:
            mapping, _raw_ids = fetch_deduped()

        if args.bench.strip().lower() == "all":
            wanted = sorted(mapping.keys())
        else:
            wanted = [s.strip() for s in args.bench.split(",") if s.strip()]
        # Accept canonical dedup keys AND raw server ids (canon() strips the
        # "-free" suffix, so routes like "qwen/qwen3.8-max-free" would
        # otherwise fail validation even though the gateway serves them).
        known = set(mapping.keys()) | set(_raw_ids or [])
        missing = [w for w in wanted if w not in known]
        if missing:
            print(
                f"[error] not on server: {missing} ; available: {sorted(known)}",
                file=sys.stderr,
            )
            sys.exit(2)
        sys.exit(run_benchmarks(wanted, args))


if __name__ == "__main__":
    main()
