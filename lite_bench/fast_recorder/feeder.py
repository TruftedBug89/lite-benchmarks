"""Feeds recorded benchmark answers into the main benchmark scoring system.

Runs the official programmatic verifiers/judges on raw recorded responses,
constructs standard detail and summary rollups, and atomically commits
them into results/latest.json, results/history.json, and run manifests.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..benchmarks import create_benchmark
from ..config import BenchmarkConfig, Config, ModelConfig
from ..continue_run import compute_conditions_fingerprint, update_manifest_progress
from ..continue_run.manifest import build_run_manifest, load_run_manifest, save_run_manifest
from ..logging_utils import get_logger
from ..metadata import detect_local_model_metadata
from ..providers import is_local_api_base, redact_secrets
from ..results_store import (
    aggregate,
    append_run_history,
    compute_question_hash,
    load_latest_results,
    save_results,
)
from .session_store import RecordedQuestion, RecordingSession, load_session

log = get_logger("fast_recorder.feeder")


class BenchmarkFeeder:
    """Evaluates recorded sessions and integrates them into the main leaderboard."""

    def __init__(self, config: Config):
        self.config = config

    def judge_and_confirm(
        self,
        session_or_path: RecordingSession | str | Path,
        on_progress: Callable[[str, int, int, float], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Judge all questions in a session and commit to latest.json."""
        def _emit_log(msg: str) -> None:
            log.info(msg)
            if on_log:
                try:
                    on_log(msg)
                except Exception:
                    pass

        if isinstance(session_or_path, (str, Path)):
            session = load_session(session_or_path, recordings_dir=self.config.settings.results_dir + "/recordings")
        else:
            session = session_or_path

        m_dict = session.model
        model_name = m_dict.get("name") or m_dict.get("id", "Unknown Model")
        model_id = m_dict.get("id", "unknown")
        api_base = m_dict.get("api_base")

        model_cfg = ModelConfig(
            id=model_id,
            name=model_name,
            thinking_effort=m_dict.get("thinking_effort") or "max",
            max_tokens=m_dict.get("max_tokens") or self.config.settings.max_tokens,
            api_base=api_base,
            api_key_env=m_dict.get("api_key_env"),
            quantization=m_dict.get("quantization"),
            kv_quant=m_dict.get("kv_quant"),
            flash_attention=m_dict.get("flash_attention"),
            extra_params=m_dict.get("extra_params", {}),
        )

        _emit_log(f"Starting evaluation of session '{session.session_id}' for model: {model_name}")

        # Group records by benchmark
        bench_groups: dict[str, list[RecordedQuestion]] = {}
        for r in session.records:
            bench_groups.setdefault(r.benchmark, []).append(r)

        # Load existing results
        results_dir = self.config.settings.results_dir
        latest_path = Path(results_dir) / "latest.json"
        existing_payload = load_latest_results(self.config, latest_path) or {}
        models_data = existing_payload.get("models", {})
        if not isinstance(models_data, dict):
            models_data = {}

        model_entry = models_data.setdefault(
            model_name,
            {
                "model_id": model_id,
                "thinking_effort": model_cfg.thinking_effort,
            },
        )

        # Hardware scoping invariant:
        # Remote endpoints (cloud, Endpoint 57, non-local IP) do NOT show quantization/flash_attn
        is_local = model_id.startswith(("lm_studio/", "ollama/")) or (
            isinstance(api_base, str) and is_local_api_base(api_base)
        )
        if is_local:
            meta = detect_local_model_metadata(
                model_id=model_id,
                model_name=model_name,
                api_base=api_base,
                explicit_quant=model_cfg.quantization,
                explicit_kv_quant=model_cfg.kv_quant,
                explicit_flash_attn=model_cfg.flash_attention,
            )
            if meta.get("quantization"):
                model_entry["quantization"] = meta["quantization"]
            if meta.get("kv_quant"):
                model_entry["kv_quant"] = meta["kv_quant"]
            if meta.get("flash_attention") is not None:
                model_entry["flash_attention"] = meta["flash_attention"]

        bench_summaries: dict[str, Any] = {}
        total_qs_evaluated = 0
        total_correct = 0.0

        for bench_name, records in bench_groups.items():
            _emit_log(f"Evaluating {len(records)} questions for benchmark: {bench_name}")
            bench_cfg = self.config.benchmarks.get(bench_name)
            if not bench_cfg:
                bench_cfg = BenchmarkConfig(name=bench_name, enabled=True, num_samples=len(records))

            try:
                bench_obj = create_benchmark(bench_name, bench_cfg, self.config.settings)
                dataset_questions = bench_obj.load()
            except Exception as e:
                _emit_log(f"Warning: could not load full benchmark {bench_name}: {e}")
                bench_obj = None
                dataset_questions = [r.q for r in records]

            details: list[dict[str, Any]] = []

            for idx, r in enumerate(records):
                # Evaluate question
                score = 0.0
                status = "success"
                expected_answer = "N/A"
                extracted_answer = "N/A"
                judge_response = ""

                # If this was an HTTP error, honor invariant: score is None, do not score as 0.0
                if r.finish_reason == "error" and (
                    "http error" in r.response.lower() or (r.judgment and r.judgment.get("status") == "http_error")
                ):
                    status = "http_error"
                    try:
                        _ground_truth = bench_obj.format_target(r.q) if bench_obj else None
                    except Exception:
                        _ground_truth = None
                    detail = {
                        "question_id": r.question_id,
                        "status": "http_error",
                        "is_http_error": True,
                        "score": None,
                        "error_type": "HTTPError",
                        "error_msg": r.response[:1000],
                        "prompt": r.prompt[:8000],
                        "response": r.response[:8000],
                        "expected_answer": str(r.q.get("answer") or r.q.get("target") or "N/A"),
                        "input_tokens": r.input_tokens,
                        "output_tokens": r.output_tokens,
                        "thinking_tokens": r.thinking_tokens,
                        "total_tokens": r.total_tokens,
                        "total_time_ms": r.total_time_ms,
                        "tokens_per_second": r.tokens_per_second,
                        "cost_usd": None,
                        "finish_reason": r.finish_reason,
                        "is_truncated": r.is_truncated,
                        "ground_truth": _ground_truth,
                    }
                    r.judged = True
                    r.judgment = detail
                    details.append(detail)
                    continue

                if bench_obj:
                    try:
                        eval_info = None
                        if hasattr(bench_obj, "evaluate_detailed"):
                            candidate = bench_obj.evaluate_detailed(r.q, r.response)
                            if isinstance(candidate, dict):
                                eval_info = candidate
                            elif isinstance(candidate, (int, float)):
                                eval_info = {"score": float(candidate)}

                        if eval_info is not None:
                            score = float(eval_info.get("score", 0.0))
                            expected_answer = str(
                                eval_info.get("expected_answer")
                                or r.q.get("gold_letter")
                                or r.q.get("answer")
                                or r.q.get("target")
                                or "N/A"
                            )
                            extracted_answer = str(eval_info.get("extracted_answer", "N/A"))
                            judge_response = str(eval_info.get("judge_response", f"Evaluated score: {score}"))
                        else:
                            score = float(bench_obj.evaluate(r.q, r.response))
                            expected_answer = str(
                                r.q.get("gold_letter") or r.q.get("answer") or r.q.get("target") or "N/A"
                            )
                            judge_response = f"Evaluated score: {score}"
                    except Exception as eval_err:
                        status = "eval_error"
                        score = 0.0
                        judge_response = f"Evaluation error: {redact_secrets(str(eval_err))}"
                else:
                    score = 0.0
                    judge_response = "Benchmark verifier unavailable"

                detail = {
                    "question_id": r.question_id,
                    "status": status,
                    "score": score,
                    "expected_answer": expected_answer,
                    "extracted_answer": extracted_answer,
                    "judge_response": judge_response,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "thinking_tokens": r.thinking_tokens,
                    "total_tokens": r.total_tokens,
                    "total_time_ms": r.total_time_ms,
                    "tokens_per_second": r.tokens_per_second,
                    "cost_usd": None,
                    "finish_reason": r.finish_reason or "stop",
                    "is_truncated": r.is_truncated,
                    "prompt": r.prompt[:8000],
                    "response": r.response[:8000],
                }
                r.judged = True
                r.judgment = detail
                details.append(detail)
                total_qs_evaluated += 1
                total_correct += score

                if on_progress:
                    try:
                        on_progress(bench_name, idx + 1, len(records), score, r.question_id)
                    except TypeError:
                        try:
                            on_progress(bench_name, idx + 1, len(records), score)
                        except Exception:
                            pass
                    except Exception:
                        pass

            # Build benchmark summary
            valid_scores = [d["score"] for d in details if d.get("score") is not None]
            correct_count = sum(valid_scores)
            scored_total = len(valid_scores)
            bench_score = round(correct_count / scored_total, 4) if scored_total > 0 else 0.0

            q_hash = compute_question_hash(dataset_questions, bench_cfg, self.config.settings)
            cond_hash = compute_conditions_fingerprint(model_cfg, bench_cfg, self.config.settings)

            b_summary: dict[str, Any] = {
                "score": bench_score,
                "answered_score": bench_score,
                "correct": correct_count,
                "total": len(dataset_questions),
                "attempted": len(details),
                "total_questions": len(dataset_questions),
                "excluded_count": getattr(bench_obj, "excluded_count", 0) if bench_obj else 0,
                "eval_error_count": sum(1 for d in details if d.get("status") == "eval_error"),
                "provider_error_count": sum(1 for d in details if d.get("status") == "error"),
                "http_error_count": sum(1 for d in details if d.get("status") == "http_error"),
                "truncated_count": sum(1 for d in details if d.get("is_truncated")),
                "question_hash": q_hash,
                "conditions_hash": cond_hash,
                "input_tokens": sum(d.get("input_tokens", 0) for d in details),
                "output_tokens": sum(d.get("output_tokens", 0) for d in details),
                "thinking_tokens": sum(d.get("thinking_tokens", 0) for d in details),
                "total_tokens": sum(d.get("total_tokens", 0) for d in details),
                "details": details,
            }

            tps_vals = [d["tokens_per_second"] for d in details if d.get("tokens_per_second")]
            if tps_vals:
                b_summary["avg_tokens_per_second"] = round(sum(tps_vals) / len(tps_vals), 2)
            time_vals = [d["total_time_ms"] for d in details if d.get("total_time_ms")]
            if time_vals:
                b_summary["avg_time_ms"] = round(sum(time_vals) / len(time_vals), 1)
                b_summary["total_time_ms"] = round(sum(time_vals), 1)

            model_entry[bench_name] = b_summary
            bench_summaries[bench_name] = {
                "score": bench_score,
                "correct": correct_count,
                "attempted": len(details),
                "total": len(dataset_questions),
            }

            if load_run_manifest(results_dir) is None:
                try:
                    init_mf = build_run_manifest(self.config, [model_cfg], self.config.benchmarks)
                    save_run_manifest(init_mf, results_dir)
                except Exception:
                    pass

            update_manifest_progress(
                results_dir,
                model_name,
                bench_name,
                status="complete",
                done=len(details),
                total=len(dataset_questions),
                question_hash=q_hash,
                conditions_hash=cond_hash,
            )

        # Aggregate overall model scores
        aggregate(model_entry, self.config)

        # Atomically save updated results to latest.json
        saved_path = save_results(models_data, self.config, results_dir, "latest.json")
        _emit_log(f"Committed results to {saved_path}")

        # Append run history
        append_run_history(models_data, self.config, results_dir)
        _emit_log("Appended run snapshot to history.json")

        # Mark session as judged and save
        session.mark_status("judged")
        session.save()

        summary = model_entry.get("summary", {})
        overall_score = summary.get("overall_score")
        if overall_score is not None:
            model_entry["overall_score"] = overall_score

        summary_result = {
            "session_id": session.session_id,
            "model_name": model_name,
            "overall_score": overall_score,
            "completed_benchmarks": summary.get("completed_benchmarks", len(bench_summaries)),
            "benchmarks": bench_summaries,
            "total_evaluated": total_qs_evaluated,
            "total_correct": total_correct,
            "saved_path": saved_path,
        }

        _emit_log(
            f"Successfully confirmed {model_name}: overall score={overall_score}, "
            f"benchmarks={list(bench_summaries.keys())}"
        )
        return summary_result
