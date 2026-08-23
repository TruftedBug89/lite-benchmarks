"""Continue / resume support for benchmark runs.

A benchmark run is expensive (tokens + wall-clock). When a run is interrupted
(crash, stop, provider outage) the work already done should never be repeated.
This module makes "continue the run under the *same conditions*" a first-class,
safe operation.

Two identity layers decide whether prior work can be reused:

* ``question_hash`` (see :mod:`lite_bench.results_store`) identifies the exact
  sampled questions — dataset, split/subset/revision, ``num_samples`` and the
  sampling ``seed``. If this changes, the questions themselves differ and no
  prior answer applies.

* ``conditions fingerprint`` (here) identifies the *generation conditions* for
  those questions — the model, its provider endpoint and auth source, thinking
  effort, token caps, temperature and quantization. If this changes, the same
  question was answered under different conditions and mixing the results would
  be misleading, so the benchmark is re-run instead of resumed.

A run manifest (``results/run_manifest.json``) records the conditions and
progress of the most recent run so a continue plan can be produced instantly,
without re-downloading any dataset.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .config import BenchmarkConfig, Config, ModelConfig, Settings
from .logging_utils import get_logger

log = get_logger("continue_run")

# Guards read-modify-write cycles on run_manifest.json. Multiple model threads
# update progress concurrently (max_concurrent_models > 1); without this lock a
# later writer could clobber an earlier writer's changes.
_manifest_lock = threading.Lock()

MANIFEST_FILENAME = "run_manifest.json"
MANIFEST_SCHEMA_VERSION = 1

# Actions a continue plan can assign to a (model, benchmark) pair.
SKIP_COMPLETE = "skip_complete"          # already finished under same conditions
RESUME_PARTIAL = "resume_partial"        # some questions done; replay + finish
RERUN_DRIFT = "rerun_condition_drift"    # done/partial but conditions changed
RUN_NEW = "run_new"                      # never started


def compute_conditions_fingerprint(
    model: ModelConfig,
    bench: BenchmarkConfig | None = None,
    settings: Settings | None = None,
) -> str:
    """Hash the generation conditions for a (model, benchmark) pair.

    This deliberately captures everything that changes *how* a question is
    answered, complementing ``question_hash`` (which captures *which* questions
    are asked). A continue only reuses prior results when both match.
    """
    parts: list[str] = [f"model={model.id}"]
    parts.append(f"api_base={(model.api_base or '').rstrip('/')}")
    parts.append(f"api_key_env={model.api_key_env or ''}")
    parts.append(f"thinking={model.thinking_effort or ''}")
    parts.append(f"model_max_tokens={model.max_tokens if model.max_tokens is not None else ''}")
    parts.append(f"quant={model.quantization or ''}")
    parts.append(f"kv_quant={model.kv_quant or ''}")
    parts.append(f"flash_attn={model.flash_attention!r}")
    if model.extra_params:
        try:
            extra = json.dumps(model.extra_params, sort_keys=True, default=str)
        except (TypeError, ValueError):
            extra = str(sorted(model.extra_params))
        parts.append(f"extra={extra}")
    if settings is not None:
        parts.append(f"temperature={settings.temperature}")
        parts.append(f"settings_max_tokens={settings.max_tokens}")
        parts.append(f"seed={settings.seed}")
        # code_exec_timeout changes whether sandboxed code solutions pass or
        # time out, so it is part of the generation conditions for code benches.
        parts.append(f"code_exec_timeout={settings.code_exec_timeout}")
    if bench is not None:
        # num_samples/split/etc. are already in question_hash, but keeping the
        # dataset identity here makes the fingerprint self-describing.
        parts.append(f"dataset={bench.dataset}|{bench.subset or ''}|{bench.split}|{bench.revision or ''}")
    # The LLM judge (model + endpoint) determines how judge-scored questions are
    # graded; changing it must invalidate prior results so a continue never
    # mixes scores produced under a different judge.
    try:
        from .llm_verifier import GLOBAL_JUDGE

        for ident in GLOBAL_JUDGE.identity():
            parts.append(f"judge={ident.get('model')}|{ident.get('api_base')}")
    except Exception:
        pass
    raw = "|".join(parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _model_manifest_entry(model: ModelConfig, settings: Settings) -> dict:
    return {
        "id": model.id,
        "name": model.name,
        "api_base": model.api_base,
        "api_key_env": model.api_key_env,
        "thinking_effort": model.thinking_effort,
        "max_tokens": model.max_tokens,
        "quantization": model.quantization,
        "kv_quant": model.kv_quant,
        "flash_attention": model.flash_attention,
    }


def build_run_manifest(
    config: Config,
    models: list[ModelConfig],
    benchmarks: dict[str, BenchmarkConfig],
    run_id: str | int | None = None,
    status: str = "running",
) -> dict:
    """Build a serializable snapshot of a run's conditions.

    The manifest is the durable record of "the conditions last time" that a
    continue must reproduce. It intentionally stores no secrets — only the
    *name* of the env var holding a key, never a key value.
    """
    settings = config.settings
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": str(run_id) if run_id is not None else None,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "status": status,
        "git_sha": _git_sha(),
        "settings": {
            "seed": settings.seed,
            "max_tokens": settings.max_tokens,
            "temperature": settings.temperature,
            "request_timeout": settings.request_timeout,
            "code_exec_timeout": settings.code_exec_timeout,
            "max_retries": settings.max_retries,
            "max_concurrency": settings.max_concurrency,
            "max_concurrent_models": settings.max_concurrent_models,
        },
        "models": [_model_manifest_entry(m, settings) for m in models],
        "benchmarks": {
            name: {
                "dataset": bc.dataset,
                "split": bc.split,
                "subset": bc.subset,
                "revision": bc.revision,
                "num_samples": bc.num_samples,
            }
            for name, bc in benchmarks.items()
        },
        "progress": {},
    }


def _git_sha() -> str | None:
    try:
        import subprocess

        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=2,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return None


def manifest_path(results_dir: str) -> Path:
    return Path(results_dir) / MANIFEST_FILENAME


def save_run_manifest(manifest: dict, results_dir: str) -> str | None:
    """Atomically write the manifest via a uniquely-named tempfile + rename.

    A fixed ``.tmp`` name would collide if two processes wrote the same results
    directory concurrently; the unique name makes this process-isolated.
    Never fatal — a manifest failure must not abort a run; it only degrades
    the continue plan to re-deriving state from ``latest.json``."""
    try:
        os.makedirs(results_dir, exist_ok=True)
        target = manifest_path(results_dir)
        fd, tmp_name = tempfile.mkstemp(
            suffix=".json", prefix=".manifest-", dir=results_dir,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, target)
            return str(target)
        except Exception:
            # Best-effort cleanup of the tempfile when the write itself fails.
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except OSError as e:
        log.warning(f"Could not save run manifest: {e}")
        return None


def load_run_manifest(results_dir: str) -> dict | None:
    p = manifest_path(results_dir)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        sv = data.get("schema_version")
        if isinstance(sv, int) and sv != MANIFEST_SCHEMA_VERSION:
            log.warning(
                f"Run manifest schema version is {sv} (current: "
                f"{MANIFEST_SCHEMA_VERSION}); best-effort load — planner may "
                f"misread progress fields"
            )
        return data
    except (OSError, json.JSONDecodeError):
        return None


def update_manifest_progress(
    results_dir: str,
    model_name: str,
    bench_name: str,
    *,
    status: str,
    done: int,
    total: int,
    question_hash: str | None = None,
    conditions_hash: str | None = None,
) -> None:
    """Record per-(model, benchmark) progress into the manifest (best-effort).

    The load→modify→save cycle is serialized by ``_manifest_lock`` so parallel
    model threads cannot clobber each other's progress entries."""
    with _manifest_lock:
        manifest = load_run_manifest(results_dir)
        if manifest is None:
            return
        progress = manifest.setdefault("progress", {})
        mprog = progress.setdefault(model_name, {})
        mprog[bench_name] = {
            "status": status,
            "done": done,
            "total": total,
            "question_hash": question_hash,
            "conditions_hash": conditions_hash,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        save_run_manifest(manifest, results_dir)


def finalize_manifest(results_dir: str, status: str) -> None:
    with _manifest_lock:
        manifest = load_run_manifest(results_dir)
        if manifest is None:
            return
        manifest["status"] = status
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_run_manifest(manifest, results_dir)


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
                if complete and q_match and c_match:
                    plan.plans.append(BenchPlan(
                        model.name, bench_name, SKIP_COMPLETE,
                        done=done, total=total,
                        reason="already completed under identical conditions",
                    ))
                    continue
                if not c_match or q_drift:
                    reason = (
                        "the question sample changed since the prior run; re-running"
                        if q_drift
                        else "conditions changed since the prior run; re-running for a clean result"
                    )
                    plan.plans.append(BenchPlan(
                        model.name, bench_name, RERUN_DRIFT,
                        done=done, total=total,
                        reason=reason,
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

            # No completed summary — consult the manifest for partial progress.
            mp = mprog.get(bench_name) if isinstance(mprog, dict) else None
            if isinstance(mp, dict) and mp.get("done", 0) > 0:
                c_match = mp.get("conditions_hash") in (None, cond_hash)
                if c_match:
                    plan.plans.append(BenchPlan(
                        model.name, bench_name, RESUME_PARTIAL,
                        done=int(mp.get("done", 0)), total=int(mp.get("total", 0)),
                        reason="checkpoint journal found; resuming remaining questions",
                    ))
                else:
                    plan.plans.append(BenchPlan(
                        model.name, bench_name, RERUN_DRIFT,
                        done=int(mp.get("done", 0)), total=int(mp.get("total", 0)),
                        reason="conditions changed since the prior run; re-running for a clean result",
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
