#!/usr/bin/env python
"""Lite-Benchmarks Fast Recorder & Live Visualizer.

A high-speed questioning and recording tool that runs benchmark questions
rapidly without waiting for judges or polluting the main leaderboard.
Features a standalone dark-themed GUI (with live stream of thinking & response)
and 1-click Judge & Confirm into the main benchmark results.

Usage:
    py fast_recorder.py                      # Launch the Tkinter Visualizer GUI
    py fast_recorder.py --cli --bench math_500 --limit 5  # Headless CLI mode
    py fast_recorder.py --judge <session_id> # Judge & confirm an existing session
"""

from __future__ import annotations

import argparse

from lite_bench.config import ModelConfig, load_config
from lite_bench.fast_recorder import (
    BenchmarkFeeder,
    FastRecorderCallbacks,
    FastRecorderEngine,
    launch_gui,
    list_sessions,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lite-Benchmarks Fast Recorder & Visualizer")
    parser.add_argument("--gui", action="store_true", default=True, help="Launch Tkinter GUI (default)")
    parser.add_argument("--cli", action="store_true", help="Run in headless CLI mode instead of GUI")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--model", type=str, default=None, help="Model ID or name for CLI mode")
    parser.add_argument("--api-base", type=str, default=None, help="Custom API Base URL for local AI")
    parser.add_argument("--bench", type=str, default="math_500", help="Benchmark name(s), comma-separated")
    parser.add_argument("--limit", type=int, default=None, help="Sample count limit per benchmark")
    parser.add_argument("--judge", type=str, default=None, help="Session ID to judge and commit to latest.json")
    parser.add_argument("--workers", type=int, default=2, help="Number of concurrent workers (default: 2)")
    parser.add_argument("--resume", type=str, nargs="?", const="latest", default=None, help="Resume session (pass session ID or omit for latest)")
    parser.add_argument("--no-skip", action="store_true", help="Do not skip already recorded questions")
    parser.add_argument("--list-sessions", action="store_true", help="List all saved recording sessions")
    return parser.parse_args()


def _run_cli(args: argparse.Namespace) -> None:
    config = load_config(args.config)

    # 1. Handle --list-sessions
    if args.list_sessions:
        sessions = list_sessions(config.settings.results_dir + "/recordings")
        if not sessions:
            print("No saved recording sessions found.")
            return
        print(f"\nSaved Recording Sessions ({len(sessions)}):")
        print(f"{'Session ID':<35} {'Model':<25} {'Benchmarks':<18} {'Records':<8} {'Status':<10}")
        print("-" * 100)
        for s in sessions:
            benches = ",".join(s.get("benchmarks", []))[:16]
            print(f"{s['session_id']:<35} {s.get('model_name', ''):<25} {benches:<18} {s.get('total_records', 0):<8} {s.get('status', ''):<10}")
        return

    # 2. Handle --judge
    if args.judge:
        print(f"Loading session '{args.judge}' to judge and confirm into main benchmark...")
        feeder = BenchmarkFeeder(config)
        res = feeder.judge_and_confirm(args.judge, on_log=lambda m: print(f"  {m}"))
        print("\n" + "=" * 60)
        print(f"Judged and Confirmed: {res.get('model_name')}")
        print(f"Overall Score: {res.get('overall_score')}")
        print(f"Saved to: {res.get('saved_path')}")
        print("=" * 60)
        return

    # 3. Handle Recording
    # Resolve model
    model: ModelConfig | None = None
    if args.model:
        for m in config.models:
            if m.id == args.model or m.name == args.model:
                model = m
                break
        if not model:
            model = ModelConfig(
                id=args.model,
                name=args.model,
                api_base=args.api_base,
                thinking_effort="max",
            )
    else:
        # Default to first model in config
        if config.models:
            model = config.models[0]
        else:
            model = ModelConfig(
                id="lm_studio/local",
                name="Local LM Studio",
                api_base=args.api_base or "http://localhost:1234/v1",
                thinking_effort="max",
            )

    benchmarks = [b.strip() for b in args.bench.split(",") if b.strip()]

    print("\nStarting Fast Benchmark Recording:")
    print(f"  Model: {model.name} ({model.id})")
    print(f"  API Base: {model.api_base or 'default'}")
    print(f"  Benchmarks: {benchmarks}")
    print(f"  Limit: {args.limit or 'Full'}")
    print(f"  Workers: {args.workers}")
    print("-" * 60)

    class CLICallbacks(FastRecorderCallbacks):
        def on_session_start(self, session, resumed: bool = False, total_existing: int = 0) -> None:
            if resumed:
                print(f"[Resuming Session] ID: {session.session_id} ({total_existing} existing records found)")
            else:
                print(f"[Session Started] ID: {session.session_id}")

        def on_benchmark_start(self, bench_name: str, total_questions: int, already_recorded: int = 0) -> None:
            if already_recorded > 0:
                print(f"\n[{bench_name}] Continuing from question #{already_recorded + 1} ({already_recorded}/{total_questions} already done)")

        def on_benchmark_skipped(self, bench_name: str, recorded_count: int, total_questions: int) -> None:
            print(f"\n[{bench_name}] Skipped: all {recorded_count}/{total_questions} questions already recorded.")

        def on_question_start(self, q_idx: int, total_questions: int, bench_name: str, prompt: str, worker_id: int = 1) -> None:
            print(f"\n[{bench_name}] Q#{q_idx + 1}/{total_questions} [W{worker_id}] ... ", end="", flush=True)

        def on_token(self, token: str, is_thinking: bool, worker_id: int = 1) -> None:
            pass

        def on_question_done(self, record, worker_id: int = 1) -> None:
            tps_str = f"{record.tokens_per_second:.1f} tok/s" if record.tokens_per_second else "N/A"
            print(f"Done in {record.total_time_ms / 1000.0:.1f}s ({record.thinking_tokens} think, {record.output_tokens} out, {tps_str})")

        def on_session_done(self, session) -> None:
            print(f"\n[Session Complete] Saved {len(session.records)} records to {session.file_path}")
            print(f"Run 'py fast_recorder.py --judge {session.session_id}' to score and confirm into latest.json.")

        def on_error(self, message: str) -> None:
            print(f"\n[ERROR] {message}")

    session_id_to_resume = None
    if args.resume and args.resume != "latest":
        session_id_to_resume = args.resume

    engine = FastRecorderEngine(
        config=config,
        model=model,
        benchmarks=benchmarks,
        sample_limit=args.limit,
        callbacks=CLICallbacks(),
        session_id=session_id_to_resume,
        resume=(not args.no_skip),
        workers=args.workers,
    )
    engine.run()


def main() -> None:
    args = _parse_args()
    if args.cli or args.judge or args.list_sessions:
        _run_cli(args)
    else:
        launch_gui(config_path=args.config)


if __name__ == "__main__":
    main()
