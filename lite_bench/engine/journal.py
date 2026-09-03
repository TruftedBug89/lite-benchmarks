"""Per-question checkpoint journal for benchmark crash recovery."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..logging_utils import get_logger

log = get_logger("engine")


def _journal_path(results_dir: str, model_name: str, bench_name: str) -> Path:
    """Compute safe file path for per-benchmark question journal."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{model_name}__{bench_name}").strip("_")[:150]
    return Path(results_dir) / "checkpoints" / f"{safe}.jsonl"


def _journal_start(path: Path, q_hash: str) -> bool:
    """Create (or reset) the journal for a fresh benchmark run. Returns False
    when the checkpoint directory is unwritable — journaling is then disabled
    for this benchmark, never fatal."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as jf:
            jf.write(json.dumps({"question_hash": q_hash}) + "\n")
        return True
    except OSError as e:
        log.warning(f"checkpoint journal unavailable at {path}: {e}")
        return False


def _journal_append(path: Path, q_hash: str, detail: dict) -> None:
    """Append one completed question to the journal (caller holds results lock)."""
    try:
        with path.open("a", encoding="utf-8") as jf:
            jf.write(
                json.dumps(
                    {
                        "question_hash": q_hash,
                        "question_id": detail.get("question_id"),
                        "detail": detail,
                    },
                    default=str,
                )
                + "\n"
            )
            jf.flush()
    except OSError as e:
        log.warning(f"checkpoint journal append failed for {path}: {e}")


def _journal_replay(path: Path, q_hash: str) -> dict[int, dict]:
    """Replay a journal into {question_id: detail}. Cancelled questions are
    NOT replayed (they must be retried); a hash mismatch marks journal stale."""
    done: dict[int, dict] = {}
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn final line after a crash — ignore it
                if not isinstance(rec, dict):
                    continue
                if rec.get("question_hash") != q_hash:
                    return {}
                qi = rec.get("question_id")
                d = rec.get("detail")
                if (
                    isinstance(qi, int)
                    and isinstance(d, dict)
                    and d.get("status") not in ("cancelled", "http_error", "network_error")
                    and not d.get("is_http_error")
                ):
                    done[qi] = d
    except OSError:
        return {}
    return done
