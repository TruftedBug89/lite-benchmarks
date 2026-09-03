"""Session store for fast benchmark recordings with atomic persistence.

Records are saved to ``results/recordings/{session_id}.json``.
Each question completed is saved atomically so progress is never lost.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import ModelConfig
from ..results_store.json_utils import atomic_write_json

RECORDINGS_DIR = "results/recordings"
SCHEMA_VERSION = 1


def _slugify(text: str) -> str:
    """Sanitize string for safe filenames."""
    s = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[-\s]+", "_", s)[:32] or "session"


def generate_session_id(model_name: str, bench_name: str | None = None) -> str:
    """Generate a unique timestamped session ID."""
    now_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    model_slug = _slugify(model_name)
    bench_slug = _slugify(bench_name) if bench_name else "multi"
    return f"rec_{now_str}_{model_slug}_{bench_slug}"


@dataclass
class RecordedQuestion:
    """A single recorded benchmark question and model response."""

    question_id: int
    benchmark: str
    q: dict[str, Any]
    prompt: str
    response: str
    thinking_text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0
    total_time_ms: float | None = None
    tokens_per_second: float | None = None
    finish_reason: str | None = None
    is_truncated: bool = False
    recorded_at: str = ""
    judged: bool = False
    judgment: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecordedQuestion:
        return cls(
            question_id=int(data.get("question_id", 0)),
            benchmark=str(data.get("benchmark", "")),
            q=dict(data.get("q", {})),
            prompt=str(data.get("prompt", "")),
            response=str(data.get("response", "")),
            thinking_text=str(data.get("thinking_text", "")),
            input_tokens=int(data.get("input_tokens", 0) or 0),
            output_tokens=int(data.get("output_tokens", 0) or 0),
            thinking_tokens=int(data.get("thinking_tokens", 0) or 0),
            total_tokens=int(data.get("total_tokens", 0) or 0),
            total_time_ms=float(data["total_time_ms"]) if data.get("total_time_ms") is not None else None,
            tokens_per_second=float(data["tokens_per_second"]) if data.get("tokens_per_second") is not None else None,
            finish_reason=data.get("finish_reason"),
            is_truncated=bool(data.get("is_truncated", False)),
            recorded_at=str(data.get("recorded_at", "")),
            judged=bool(data.get("judged", False)),
            judgment=data.get("judgment"),
        )


@dataclass
class RecordingSession:
    """A collection of recorded benchmark questions for a model run."""

    session_id: str
    created_at: str
    model: dict[str, Any]
    benchmarks: list[str]
    status: str = "recording"  # recording, completed, interrupted, judged
    updated_at: str = ""
    records: list[RecordedQuestion] = field(default_factory=list)
    recordings_dir: str = RECORDINGS_DIR

    @property
    def file_path(self) -> Path:
        return Path(self.recordings_dir) / f"{self.session_id}.json"

    @property
    def recorded_count(self) -> int:
        return len(self.records)

    @property
    def judged_count(self) -> int:
        return sum(1 for r in self.records if r.judged)

    def append_record(self, record: RecordedQuestion) -> None:
        """Add a recorded question and atomically write to disk."""
        self.records.append(record)
        self.updated_at = datetime.now(timezone.utc).isoformat()
        self.save()

    def mark_status(self, status: str) -> None:
        """Update session status and save."""
        self.status = status
        self.updated_at = datetime.now(timezone.utc).isoformat()
        self.save()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at or self.created_at,
            "model": self.model,
            "benchmarks": self.benchmarks,
            "status": self.status,
            "total_records": len(self.records),
            "judged_records": self.judged_count,
            "records": [r.to_dict() for r in self.records],
        }

    def get_recorded_qids(self, benchmark: str) -> set[int]:
        """Return set of question IDs already recorded for a benchmark (excluding failed/http_error)."""
        return {
            r.question_id
            for r in self.records
            if r.benchmark == benchmark
            and r.finish_reason != "error"
            and not (isinstance(r.judgment, dict) and r.judgment.get("status") == "http_error")
        }

    def is_benchmark_complete(self, benchmark: str, target_count: int) -> bool:
        """Return True if this benchmark has reached or exceeded target_count in this session."""
        if target_count <= 0:
            return False
        return len(self.get_recorded_qids(benchmark)) >= target_count

    def save(self) -> None:
        """Persist this session to disk atomically."""
        os.makedirs(self.recordings_dir, exist_ok=True)
        atomic_write_json(self.file_path, self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any], recordings_dir: str = RECORDINGS_DIR) -> RecordingSession:
        records_raw = data.get("records", [])
        records = [RecordedQuestion.from_dict(r) for r in records_raw]
        return cls(
            session_id=str(data.get("session_id", "")),
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            model=dict(data.get("model", {})),
            benchmarks=list(data.get("benchmarks", [])),
            status=str(data.get("status", "recording")),
            records=records,
            recordings_dir=recordings_dir,
        )


def create_session(
    model: ModelConfig | dict[str, Any],
    benchmarks: list[str],
    recordings_dir: str = RECORDINGS_DIR,
    session_id: str | None = None,
) -> RecordingSession:
    """Initialize a new recording session and persist it to disk."""
    if isinstance(model, ModelConfig):
        model_dict: dict[str, Any] = {
            "id": model.id,
            "name": model.name,
            "thinking_effort": model.thinking_effort,
            "max_tokens": model.max_tokens,
            "api_base": model.api_base,
            "api_key_env": model.api_key_env,
            "quantization": model.quantization,
            "kv_quant": model.kv_quant,
            "flash_attention": model.flash_attention,
            "extra_params": model.extra_params,
        }
    else:
        model_dict = dict(model)

    now_iso = datetime.now(timezone.utc).isoformat()
    if not session_id:
        bench_hint = benchmarks[0] if len(benchmarks) == 1 else "multi"
        session_id = generate_session_id(model_dict.get("name") or model_dict.get("id", "model"), bench_hint)

    session = RecordingSession(
        session_id=session_id,
        created_at=now_iso,
        updated_at=now_iso,
        model=model_dict,
        benchmarks=benchmarks,
        status="recording",
        records=[],
        recordings_dir=recordings_dir,
    )
    session.save()
    return session


def load_session(session_path_or_id: str | Path, recordings_dir: str = RECORDINGS_DIR) -> RecordingSession:
    """Load a recording session from disk."""
    p = Path(session_path_or_id)
    if not p.is_file():
        p = Path(recordings_dir) / f"{session_path_or_id}.json"
    if not p.is_file():
        raise FileNotFoundError(f"Recording session not found at: {p}")

    with open(p, encoding="utf-8") as f:
        data = json.load(f)

    return RecordingSession.from_dict(data, recordings_dir=str(p.parent))


def list_sessions(recordings_dir: str = RECORDINGS_DIR) -> list[dict[str, Any]]:
    """List all available recording sessions with summaries."""
    p = Path(recordings_dir)
    if not p.is_dir():
        return []

    summaries: list[dict[str, Any]] = []
    for entry in p.glob("*.json"):
        try:
            with open(entry, encoding="utf-8") as f:
                data = json.load(f)
            records = data.get("records", [])
            summaries.append({
                "session_id": data.get("session_id", entry.stem),
                "path": str(entry),
                "created_at": data.get("created_at", ""),
                "updated_at": data.get("updated_at", ""),
                "model_name": data.get("model", {}).get("name", "Unknown"),
                "model_id": data.get("model", {}).get("id", "Unknown"),
                "benchmarks": data.get("benchmarks", []),
                "status": data.get("status", "unknown"),
                "total_records": len(records),
                "judged_records": sum(1 for r in records if r.get("judged")),
            })
        except Exception:
            continue

    # Sort descending by updated_at / created_at
    summaries.sort(key=lambda s: s.get("updated_at") or s.get("created_at") or "", reverse=True)
    return summaries


def delete_session(session_id: str, recordings_dir: str = RECORDINGS_DIR) -> bool:
    """Delete a recording session file."""
    p = Path(recordings_dir) / f"{session_id}.json"
    if p.is_file():
        try:
            p.unlink()
            return True
        except OSError:
            return False
    return False


def find_latest_session_for_model(
    model_id_or_name: str,
    recordings_dir: str = RECORDINGS_DIR,
    must_have_records: bool = False,
) -> RecordingSession | None:
    """Find the most recent recording session for a model."""
    sessions = list_sessions(recordings_dir)
    target = model_id_or_name.strip().lower()

    def _eligible(s_info: dict) -> bool:
        if must_have_records and int(s_info.get("total_records", 0)) == 0:
            return False
        return True

    # Pass 1: exact id or name match (avoids cross-model resume, e.g. "LFM"
    # substring hitting a different LFM variant's session).
    for s_info in sessions:
        m_id = str(s_info.get("model_id", "")).lower()
        m_name = str(s_info.get("model_name", "")).lower()
        if target and (target == m_id or target == m_name):
            if not _eligible(s_info):
                continue
            try:
                return load_session(s_info["session_id"], recordings_dir=recordings_dir)
            except Exception:
                continue
    # Pass 2: legacy substring fallback.
    for s_info in sessions:
        m_id = str(s_info.get("model_id", "")).lower()
        m_name = str(s_info.get("model_name", "")).lower()
        if target and (target in m_name or m_id in target):
            if not _eligible(s_info):
                continue
            try:
                return load_session(s_info["session_id"], recordings_dir=recordings_dir)
            except Exception:
                continue
    return None
