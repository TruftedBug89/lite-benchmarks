"""Continue/resume support for benchmark runs.

The implementation is split into conditions, manifest, and plan modules while
preserving all imports exposed by the former ``continue_run.py`` module.
"""

from .conditions import (
    RERUN_DRIFT,
    RESUME_PARTIAL,
    RUN_NEW,
    SKIP_COMPLETE,
    compute_conditions_fingerprint,
)
from .manifest import (
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA_VERSION,
    _git_sha,
    _manifest_lock,
    build_run_manifest,
    finalize_manifest,
    load_run_manifest,
    manifest_path,
    save_run_manifest,
    update_manifest_progress,
)
from .plan import (
    BenchPlan,
    ContinuePlan,
    format_plan,
    plan_continue,
    recorded_benchmark_totals,
)

__all__ = [
    "BenchPlan",
    "ContinuePlan",
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA_VERSION",
    "RERUN_DRIFT",
    "RESUME_PARTIAL",
    "RUN_NEW",
    "SKIP_COMPLETE",
    "build_run_manifest",
    "compute_conditions_fingerprint",
    "finalize_manifest",
    "format_plan",
    "load_run_manifest",
    "manifest_path",
    "plan_continue",
    "recorded_benchmark_totals",
    "save_run_manifest",
    "update_manifest_progress",
    "_git_sha",
    "_manifest_lock",
]
