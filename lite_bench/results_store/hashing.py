"""Question-identity hashing for resume-safe benchmark runs."""

from __future__ import annotations

import hashlib
import json

from ..config import BenchmarkConfig, Settings


def compute_question_hash(
    questions: list[dict],
    bench: BenchmarkConfig | None = None,
    settings: Settings | None = None,
) -> str:
    """Hash the FULL sampled question content plus the sampling configuration.

    Keying on the whole content (not just the first recognized field) means
    benchmarks whose rows use other column names (tau_bench ``conversations``,
    bigcodebench ``code_prompt``) can never collide across dataset revisions,
    and the seed (which drives e.g. GPQA option shuffling) is part of the
    identity. A resume therefore only reuses results that are truly the same
    sample."""
    parts: list[str] = []
    if settings is not None:
        parts.append(f"seed={settings.seed}")
    if bench is not None:
        parts.append(
            f"{bench.dataset}|{bench.subset or ''}|{bench.split}|{bench.revision or ''}"
            f"|n={bench.num_samples}"
        )
    raw = "|".join(parts) + "|" + json.dumps(questions, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
