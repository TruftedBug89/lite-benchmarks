"""Continue-plan decision logic and rendering for benchmark runs."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import BenchmarkConfig, Config, ModelConfig
from .conditions import (
    RERUN_DRIFT,
    RESUME_PARTIAL,
    RUN_NEW,
    SKIP_COMPLETE,
    compute_conditions_fingerprint,
)


@dataclass
class BenchPlan:
    model: str
    benchmark: str
    action: str
    done: int = 0
    total: int = 0
    reason: str = ""
    # How many questions per benchmark the PRIOR run started with (from the
    # run manifest or saved summaries). Users alternate sample sizes (e.g. 5
    # vs 10); a continue must be able to see what the other systems were run
    # with so scores stay comparable.
    prior_num_samples: int | None = None
    # What the current request asks for (None when unknown).
    requested_num_samples: int | None = None


@dataclass
class ContinuePlan:
    plans: list[BenchPlan] = field(default_factory=list)

    @property
    def by_action(self) -> dict[str, list[BenchPlan]]:
        out: dict[str, list[BenchPlan]] = {}
        for p in self.plans:
            out.setdefault(p.action, []).append(p)
        return out

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in self.plans:
            out[p.action] = out.get(p.action, 0) + 1
        return out

    def has_work(self) -> bool:
        return any(p.action != SKIP_COMPLETE for p in self.plans)


def _bench_state_from_results(
    existing_results: dict, model_name: str, bench_name: str
) -> dict | None:
    mdata = existing_results.get(model_name)
    if not isinstance(mdata, dict):
        return None
    b = mdata.get(bench_name)
    return b if isinstance(b, dict) else None


def recorded_benchmark_totals(
    manifest: dict | None,
    existing_results: dict | None,
) -> dict[str, int]:
    """Questions-per-benchmark the most recent prior run STARTED with.

    Prefers the run manifest's benchmark section — it is recorded at run start,
    so it reflects the requested sample size even when the run died early.
    Falls back to ``total_questions`` in completed summaries for benchmarks the
    manifest never saw. This is how a continue finds out that other systems
    were benchmarked with, say, 5 questions when the current request says 10.
    """
    out: dict[str, int] = {}
    if isinstance(manifest, dict):
        benches = manifest.get("benchmarks")
        if isinstance(benches, dict):
            for name, info in benches.items():
                try:
                    n = int((info or {}).get("num_samples"))
                except (TypeError, ValueError):
                    continue
                if n > 0:
                    out[str(name)] = n
    if isinstance(existing_results, dict):
        for mdata in existing_results.values():
            if not isinstance(mdata, dict):
                continue
            for name, b in mdata.items():
                if name in out or not isinstance(b, dict):
                    continue
                try:
                    n = int(b.get("total_questions"))
                except (TypeError, ValueError):
                    continue
                if n > 0:
                    out[str(name)] = n
    return out


def plan_continue(
    config: Config,
    models: list[ModelConfig],
    benchmarks: dict[str, BenchmarkConfig],
    existing_results: dict,
    manifest: dict | None = None,
) -> ContinuePlan:
    """Decide, for every (model, benchmark) pair, what a continue should do.

    The decision uses, in order of preference:

    1. The completed benchmark summaries in ``existing_results`` (authoritative
       — they carry ``question_hash`` and ``conditions_hash``).
    2. The run manifest's progress table (lets us detect a *partial* benchmark
       whose journal can be replayed even before the dataset is reloaded).

    A benchmark is reused only when both its ``question_hash`` and its
    ``conditions_hash`` match the current request; otherwise it is re-run so a
    continue never silently mixes conditions.
    """
    settings = config.settings
    plan = ContinuePlan()
    manifest_progress = (manifest or {}).get("progress", {}) if manifest else {}

    for model in models:
        mprog = manifest_progress.get(model.name, {}) if isinstance(manifest_progress, dict) else {}
        for bench_name, bench_cfg in benchmarks.items():
            cond_hash = compute_conditions_fingerprint(model, bench_cfg, settings)
            existing_b = _bench_state_from_results(existing_results, model.name, bench_name)

            if existing_b is not None and "score" in existing_b:
                details = existing_b.get("details") or []
                total = existing_b.get("total_questions") or len(details)
                done = len([d for d in details if isinstance(d, dict)])
                q_match = existing_b.get("question_hash") is not None
                c_match = existing_b.get("conditions_hash") in (None, cond_hash)
                # Question-drift probe: the planner cannot recompute the
                # *current* question hash without downloading the dataset, but
                # when both the saved result AND the manifest recorded a hash
                # for this benchmark, disagreement proves the sample changed.
                mp = mprog.get(bench_name) if isinstance(mprog, dict) else None
                mp_qhash = mp.get("question_hash") if isinstance(mp, dict) else None
                res_qhash = existing_b.get("question_hash")
                q_drift = (
                    isinstance(res_qhash, str)
                    and isinstance(mp_qhash, str) and mp_qhash
                    and res_qhash != mp_qhash
                )
                harness = existing_b.get("harness_error")
                complete = (
                    done >= total
                    and total > 0
                    and not any(
                        isinstance(d, dict) and d.get("status") == "cancelled"
                        for d in details
                    )
                    and not existing_b.get("partial")
                )
                if complete and q_match:
                    if not c_match:
                        # Same questions, but the run conditions (model params,
                        # settings, sample size) changed — scores are not
                        # comparable, so re-run instead of silently reusing.
                        # Legacy results without any conditions_hash are still
                        # trusted (best effort).
                        plan.plans.append(BenchPlan(
                            model.name, bench_name, RERUN_DRIFT,
                            done=done, total=total,
                            reason="run conditions changed since the prior run; re-running",
                        ))
                        continue
                    plan.plans.append(BenchPlan(
                        model.name, bench_name, SKIP_COMPLETE,
                        done=done, total=total,
                        reason="already completed under identical conditions",
                    ))
                    continue
                if q_drift:
                    plan.plans.append(BenchPlan(
                        model.name, bench_name, RERUN_DRIFT,
                        done=done, total=total,
                        reason="the question sample changed since the prior run; re-running",
                    ))
                    continue
                # Present but incomplete. Treat done==0 (or harness error that
                # left 0 gradable answers) as effectively new — there is
                # nothing to resume from.
                if done == 0:
                    plan.plans.append(BenchPlan(
                        model.name, bench_name, RUN_NEW,
                        done=0, total=total,
                        reason="prior result has no answered questions; running fresh",
                    ))
                    continue
                reason = "partial result found; resuming remaining questions"
                if harness:
                    reason += " (prior run was aborted by a harness error)"
                plan.plans.append(BenchPlan(
                    model.name, bench_name, RESUME_PARTIAL,
                    done=done, total=total,
                    reason=reason,
                ))
                continue

            # No completed summary in results — consult the manifest for progress.
            mp = mprog.get(bench_name) if isinstance(mprog, dict) else None
            if isinstance(mp, dict) and mp.get("done", 0) > 0:
                done_count = int(mp.get("done", 0))
                total_count = int(mp.get("total", 0))
                mp_cond = mp.get("conditions_hash")
                if isinstance(mp_cond, str) and mp_cond and mp_cond != cond_hash:
                    # Checkpoint was recorded under different run conditions;
                    # the engine would refuse to replay its journal, so the
                    # only honest plan is a fresh re-run, not a resume.
                    plan.plans.append(BenchPlan(
                        model.name, bench_name, RERUN_DRIFT,
                        done=done_count, total=total_count,
                        reason="checkpoint conditions changed since the prior run; re-running",
                    ))
                    continue
                is_mp_complete = mp.get("status") == "complete" or (total_count > 0 and done_count >= total_count)
                if is_mp_complete:
                    plan.plans.append(BenchPlan(
                        model.name, bench_name, SKIP_COMPLETE,
                        done=done_count, total=total_count,
                        reason="already completed in prior manifest run",
                    ))
                else:
                    plan.plans.append(BenchPlan(
                        model.name, bench_name, RESUME_PARTIAL,
                        done=done_count, total=total_count,
                        reason="checkpoint journal found; resuming remaining questions",
                    ))
                continue

            plan.plans.append(BenchPlan(
                model.name, bench_name, RUN_NEW,
                done=0, total=0,
                reason="no prior result; running fresh",
            ))

    # Stamp sample-size provenance onto every plan entry so callers (CLI,
    # dashboard) can see how many questions per benchmark the other systems
    # were started with and whether the current request drifts from that.
    prior_totals = recorded_benchmark_totals(manifest, existing_results)
    for p in plan.plans:
        p.prior_num_samples = prior_totals.get(p.benchmark)
        p.requested_num_samples = benchmarks[p.benchmark].num_samples

    return plan


def format_plan(plan: ContinuePlan) -> str:
    """Human-readable rendering of a continue plan for CLI output."""
    if not plan.plans:
        return "Nothing to continue (no models/benchmarks selected)."
    lines: list[str] = []
    order = [SKIP_COMPLETE, RESUME_PARTIAL, RERUN_DRIFT, RUN_NEW]
    labels = {
        SKIP_COMPLETE: "SKIP (already complete)",
        RESUME_PARTIAL: "RESUME (continue remaining)",
        RERUN_DRIFT: "RE-RUN (conditions changed)",
        RUN_NEW: "RUN (new)",
    }
    by = plan.by_action
    for action in order:
        group = by.get(action, [])
        if not group:
            continue
        lines.append(f"\n{labels[action]} — {len(group)}")
        for p in group:
            prog = f"{p.done}/{p.total}" if p.total else "-"
            prior_note = (
                f" (prior run: {p.prior_num_samples} questions)"
                if p.prior_num_samples
                else ""
            )
            lines.append(
                f"  {p.model} :: {p.benchmark:22s} [{prog}]{prior_note}  {p.reason}"
            )
    # Sample-size drift: the continue requests a different questions-per-
    # benchmark count than the one the other systems were measured with.
    seen: set[tuple[str, int, int]] = set()
    for p in plan.plans:
        if (
            p.prior_num_samples
            and p.requested_num_samples
            and p.prior_num_samples != p.requested_num_samples
            and (p.benchmark, p.prior_num_samples, p.requested_num_samples) not in seen
        ):
            seen.add((p.benchmark, p.prior_num_samples, p.requested_num_samples))
            if not any("Question-count drift" in ln for ln in lines):
                lines.append("\nQuestion-count drift vs prior runs:")
            lines.append(
                f"  {p.benchmark}: other systems ran with {p.prior_num_samples} "
                f"questions; this run requests {p.requested_num_samples} "
                "(scores will not be directly comparable)"
            )
    s = plan.summary()
    lines.append(
        "\nTotals: "
        + ", ".join(f"{labels.get(k, k).split(' ')[0].lower()}={v}" for k, v in sorted(s.items()))
    )
    if not plan.has_work():
        lines.append("\nEverything is already complete — nothing to run.")
    return "\n".join(lines)
