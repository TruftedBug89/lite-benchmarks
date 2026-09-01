"""Benchmark saturation detection and replace/rerun guidance.

A 100% score means the benchmark can no longer separate the tested model
from the ceiling: the number stops measuring capability and starts measuring
recall (contamination) or an exhausted task pool. The methodology (see
"LLM Benchmark Methodology 2026", arXiv 2602.16763) is to retire the
saturated benchmark and swap in a harder successor, re-running all models
on the new benchmark so the leaderboard stays comparable.

This module detects the condition and produces the operator actions; it
never mutates results on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import Config


@dataclass(frozen=True)
class Saturation:
    """One (model, benchmark) pair that hit the ceiling."""

    model: str
    benchmark: str
    correct: int
    total: int

    @property
    def rerun_hint(self) -> str:
        return (
            f"Benchmark '{self.benchmark}' is saturated by '{self.model}' "
            f"({self.correct}/{self.total}). To replace it: add a harder "
            f"benchmark to config.yaml under a class_path or dataset key, "
            f"disable this one (enabled: false), then run all models on the "
            f"new benchmark with mode=continue — completed benchmarks are "
            f"skipped, so only the new one is executed."
        )


def detect_saturation(
    results: dict, config: Config, threshold: float = 1.0
) -> list[Saturation]:
    """Find every (model, benchmark) whose score reached ``threshold``.

    Only completed, non-partial benchmark entries count: a 100% on a
    3-question partial run is noise, not saturation.
    """
    enabled = set(config.enabled_benchmarks().keys())
    out: list[Saturation] = []
    if isinstance(results.get("models"), dict):
        results = results["models"]
    for mname, mdata in results.items():
        if not isinstance(mdata, dict):
            continue
        for bname in enabled:
            entry = mdata.get(bname)
            if not isinstance(entry, dict):
                continue
            score = entry.get("score")
            if not isinstance(score, (int, float)) or score < threshold:
                continue
            if entry.get("partial"):
                continue
            total = int(entry.get("total") or 0)
            if total <= 0:
                continue
            out.append(Saturation(
                model=mname,
                benchmark=bname,
                correct=int(entry.get("correct") or 0),
                total=total,
            ))
    return out


def saturation_report(results: dict, config: Config) -> str | None:
    """Human-readable summary for the dashboard log, or None when clean."""
    sats = detect_saturation(results, config)
    if not sats:
        return None
    lines = [
        "⚠️ Benchmark saturation detected — the following benchmark(s) can no "
        "longer distinguish models at the ceiling:"
    ]
    seen: set[str] = set()
    for s in sats:
        lines.append(f"  • {s.model} → {s.benchmark}: {s.correct}/{s.total} (100%)")
        if s.benchmark not in seen:
            seen.add(s.benchmark)
            lines.append(f"    {s.rerun_hint}")
    return "\n".join(lines)
