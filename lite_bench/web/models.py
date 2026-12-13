"""Web dashboard data models for live benchmark tracking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class QuestionStatus:
    index: int
    prompt: str
    status: str = "pending"  # pending, running, success, eval_error, error
    score: float = 0.0
    expected_answer: str = ""
    extracted_answer: str = ""
    judge_response: str = ""
    response_text: str = ""
    error_msg: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0
    time_ms: float | None = None
    tps: float | None = None
    cost_usd: float | None = None


@dataclass
class LiveModelState:
    id: str
    name: str
    thinking_effort: str | None = None
    quantization: str | None = None
    kv_quant: str | None = None
    flash_attention: bool | None = None
    status: str = "Idle"
    current_benchmark: str = ""
    current_benchmark_display: str = ""
    active_question_id: int | None = None
    in_flight: int = 0
    q_index: int = 0
    q_total: int = 0
    correct: float = 0.0
    scored: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0
    rate_limit_count: int = 0
    truncated_count: int = 0
    provider_error_count: int = 0
    eval_error_count: int = 0
    avg_tps: float | None = None
    latest_snippet: str = ""
    last_error: str | None = None
    retry_note: str | None = None
    is_finished: bool = False
    is_failed: bool = False
    is_paused: bool = False
    fatal_error: str | None = None
    benchmark_scores: dict[str, float] = field(default_factory=dict)
    recent_events: list[str] = field(default_factory=list)
    questions: list[dict] = field(default_factory=list)
    # Live token stream. stream_text is a rolling tail of the actual
    # generated response; stream_reasoning is a separate tail of the model's
    # thinking tokens (delta.reasoning_content); _token_times feeds a rolling
    # tok/s estimate.
    stream_text: str = ""
    stream_reasoning: str = ""
    stream_tokens: int = 0
    _token_times: deque = field(default_factory=lambda: deque(maxlen=512))
    _q_token_started: bool = False  # reset per question for prefill detection

    def add_event(self, msg: str) -> None:
        self.recent_events.append(msg)
        if len(self.recent_events) > 8:
            self.recent_events.pop(0)

    @property
    def accuracy(self) -> float | None:
        return (self.correct / self.scored) if self.scored > 0 else None
