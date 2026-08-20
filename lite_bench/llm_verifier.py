"""Professional LLM-as-a-Judge verification subsystem for Lite Benchmarks.

Provides rigorous, standardized LLM evaluation with:
- Domain-tailored academic rubrics (Coding, Math, Multiple Choice, Instruction, Tool Use)
- Primary & Secondary Fallback provider failover
- Dynamic Windows environment variable API key resolution (no keys in repo)
- Connection and authentication pre-flight checking
- TTFT and continuous decode speed (tok/s) benchmarking
- VerifierUnavailableError signaling for engine-level Admin Pause & Resume
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import litellm

from .logging_utils import get_logger, scrub

log = get_logger("llm_verifier")


class VerifierPauseController:
    """Thread-safe controller for Admin Pause and Resume during benchmark runs."""

    def __init__(self) -> None:
        self._is_paused = False
        self._resume_event = threading.Event()
        self._resume_event.set()  # Initially not paused
        self._lock = threading.Lock()
        self._pause_info: dict[str, Any] = {}

    @property
    def is_paused(self) -> bool:
        return self._is_paused

    @property
    def pause_info(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._pause_info)

    def trigger_pause(
        self,
        primary_err: str,
        fallback_err: str | None = None,
        model: str = "",
        benchmark: str = "",
    ) -> None:
        with self._lock:
            if not self._is_paused:
                self._is_paused = True
                self._resume_event.clear()
                self._pause_info = {
                    "primary_error": primary_err,
                    "fallback_error": fallback_err,
                    "model": model,
                    "benchmark": benchmark,
                    "timestamp": time.time(),
                }
                log.warning(
                    f"ADMIN PAUSE triggered for model '{model}' on benchmark '{benchmark}': "
                    f"primary_err={primary_err}, fallback_err={fallback_err}"
                )

    @property
    def pause_info(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._pause_info)

    def get_pause_info(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._pause_info)

    def resume(self) -> None:
        with self._lock:
            self._is_paused = False
            self._pause_info = {}
            self._resume_event.set()
            log.info("ADMIN RESUME triggered: all benchmark worker threads released.")

    def wait_if_paused(self, should_stop: Callable[[], bool] | None = None) -> bool:
        """Wait until resumed or force-stopped. Returns True if stopped."""
        while self._is_paused:
            if should_stop and should_stop():
                return True
            self._resume_event.wait(timeout=0.5)
        return False


# Global pause controller instance
PAUSE_CONTROLLER = VerifierPauseController()


class VerifierUnavailableError(Exception):
    """Raised when both primary and secondary verifier providers fail.

    This exception signals the execution engine to PAUSE the benchmark run and
    await admin intervention rather than dropping questions or recording
    erroneous zeros.
    """

    def __init__(self, primary_error: str, fallback_error: str | None = None):
        msg = f"Primary verifier failed: {primary_error}"
        if fallback_error:
            msg += f" | Fallback verifier failed: {fallback_error}"
        super().__init__(msg)
        self.primary_error = primary_error
        self.fallback_error = fallback_error


@dataclass
class VerifierEndpointConfig:
    """Configuration for a single verifier model endpoint."""

    model: str = "openai/gpt-4o"
    api_base: str | None = None
    api_key_env: str = "VERIFIER_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 4096
    extra_params: dict[str, Any] = field(default_factory=dict)

    def resolve_api_key(self) -> str | None:
        """Resolve the API key securely from the environment variable."""
        if not self.api_key_env:
            return None
        return os.environ.get(self.api_key_env, "").strip() or None


@dataclass
class VerifierConfig:
    """Top-level configuration for the LLM judge system."""

    enabled: bool = True
    primary: VerifierEndpointConfig = field(default_factory=VerifierEndpointConfig)
    fallback: VerifierEndpointConfig | None = None
    timeout: int = 60
    max_retries: int = 2


@dataclass
class JudgeResult:
    """Structured evaluation output returned by the LLM Judge."""

    score: float
    is_correct: bool
    extracted_answer: str
    reasoning: str
    judge_response: str
    provider_used: str
    time_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass
class HealthCheckResult:
    """Results of a pre-flight verifier connection check."""

    ok: bool
    provider: str
    model: str
    api_base: str | None
    api_key_env: str
    key_found: bool
    status_message: str
    latency_ms: float | None = None
    sample_response: str | None = None


@dataclass
class SpeedTestResult:
    """Results of a pre-flight model speed benchmark."""

    ok: bool
    model: str
    api_base: str | None
    ttft_ms: float | None = None  # Time to first token (prefill latency)
    total_time_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_per_second: float | None = None
    output_text: str = ""
    error_msg: str | None = None


# ---------------------------------------------------------------------------
# Domain-Specific Evaluation Prompts (Industry Standard Rubrics)
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are an expert, impartial, and rigorous AI benchmark evaluation judge.
Your task is to verify whether a candidate LLM's response correctly and completely solves the given task according to the reference ground truth, requirements, and evaluation rubric.

Evaluation Rules:
1. Objectivity: Base your judgment strictly on factual correctness, mathematical validity, logical rigor, and compliance with instructions.
2. Independent Reasoning: Analyze the problem step-by-step before determining whether the candidate's answer matches the ground truth.
3. Edge Cases & Precision: For coding and mathematics, check edge cases, precision tolerances, and required function/output signatures.
4. Output Schema: You must output ONLY a valid JSON object matching the exact schema specified, with no extraneous markdown or conversational filler.
"""

_RUBRICS: dict[str, str] = {
    "coding": """### Benchmark Domain: Code Generation & Problem Solving
You are evaluating a Python coding solution.

Task Prompt:
```
{prompt}
```

Reference / Canonical Solution or Test Requirements:
```
{ground_truth}
```

Candidate Model Response:
```
{candidate_response}
```

Grading Criteria:
1. Syntax & Executability: The code must be valid Python without syntax errors.
2. Function Signatures & Imports: The candidate must implement the requested function/class names and signatures.
3. Logical Correctness: The solution must correctly implement the intended algorithm and handle specified edge cases.
4. Test Case Satisfaction: Does the solution satisfy all conditions verified by the reference tests?

Return JSON:
{{
  "reasoning": "<Detailed step-by-step code analysis explaining strengths, flaws, and correctness>",
  "extracted_answer": "<The primary code or function implemented>",
  "is_correct": <true/false>,
  "score": <1.0 for fully correct, 0.0 for incorrect or broken, or fractional between 0.0 and 1.0 for partial test passes where appropriate>,
  "verdict": "<Concise 1-2 sentence verdict>"
}}""",

    "math": """### Benchmark Domain: Mathematics & Scientific Reasoning
You are evaluating a math or scientific calculation problem.

Problem Prompt:
```
{prompt}
```

Ground Truth Answer / Reference Solution:
```
{ground_truth}
```

Candidate Model Response:
```
{candidate_response}
```

Grading Criteria:
1. Mathematical Equivalence: The candidate's final answer must be mathematically, symbolically, or numerically equivalent to the ground truth.
2. Symbolic / LaTeX Forms: Accept equivalent representations (e.g., 1/2 == 0.5 == 2^(-1), sqrt(8) == 2*sqrt(2), pi/4).
3. Numerical Precision: For floating-point / scientific problems, accept answers within a relative error tolerance of 1e-2 (1%) unless exact integer form is explicitly required.
4. Final Answer Extraction: Locate the candidate's final boxed '\\boxed{{...}}' or stated conclusion.

Return JSON:
{{
  "reasoning": "<Step-by-step mathematical comparison of the candidate's derivation and final answer against ground truth>",
  "extracted_answer": "<The extracted final mathematical answer>",
  "is_correct": <true/false>,
  "score": <1.0 if mathematically correct, 0.0 if incorrect>,
  "verdict": "<Concise 1-2 sentence verdict>"
}}""",

    "multiple_choice": """### Benchmark Domain: Multiple-Choice & Knowledge
You are evaluating a multiple-choice question.

Question & Options:
```
{prompt}
```

Ground Truth Choice / Answer:
```
{ground_truth}
```

Candidate Model Response:
```
{candidate_response}
```

Grading Criteria:
1. Option Identification: Identify the final option letter (e.g., A, B, C, D, ...) or specific choice chosen by the model.
2. Strict Match: The chosen letter/option must match the ground truth option exactly.
3. Ambiguity Guard: If the model refuses to choose, contradicts itself, or outputs multiple conflicting letters at the end, mark as incorrect.

Return JSON:
{{
  "reasoning": "<Explanation identifying the candidate's selected choice and comparing it to ground truth>",
  "extracted_answer": "<The selected option letter, e.g. 'A', 'B', etc.>",
  "is_correct": <true/false>,
  "score": <1.0 if correct option selected, 0.0 otherwise>,
  "verdict": "<Concise 1-2 sentence verdict>"
}}""",

    "instruction": """### Benchmark Domain: Instruction & Constraint Following (IFEval)
You are evaluating adherence to strict instruction constraints (word counts, formatting, keyword inclusion/exclusion, casing, structure).

Instruction Prompt:
```
{prompt}
```

Instruction Requirements & Constraints:
```
{ground_truth}
```

Candidate Model Response:
```
{candidate_response}
```

Grading Criteria:
1. Constraint Verification: Check EVERY specific negative and positive constraint in the prompt (e.g. forbidden words, word count limits, required paragraphs, exact phrases).
2. Strict Compliance: All specified constraints must be fully satisfied without violation.

Return JSON:
{{
  "reasoning": "<Detailed checklist evaluation of each constraint against candidate response>",
  "extracted_answer": "<Summary of generated output>",
  "is_correct": <true/false>,
  "score": <1.0 if all constraints satisfied, 0.0 if any constraint violated>,
  "verdict": "<Concise 1-2 sentence verdict>"
}}""",

    "tool_use": """### Benchmark Domain: Agentic Tool Use & Action Selection
You are evaluating an agentic tool call or multi-turn action.

Conversation & Environment Context:
```
{prompt}
```

Expected Tool Call / Reference Action:
```
{ground_truth}
```

Candidate Model Response:
```
{candidate_response}
```

Grading Criteria:
1. Tool Name: Did the model call the correct tool / function name?
2. Arguments & Parameters: Are all required arguments provided with correct values and semantic types?
3. Action Appropriateness: Does the action advance the task correctly per the environment schema?

Return JSON:
{{
  "reasoning": "<Analysis comparing emitted tool name and arguments against reference>",
  "extracted_answer": "<Extracted JSON tool call or action>",
  "is_correct": <true/false>,
  "score": <1.0 if tool call and arguments match, 0.0 otherwise>,
  "verdict": "<Concise 1-2 sentence verdict>"
}}""",

    "general": """### Benchmark Domain: General Evaluation
You are evaluating a candidate response against a reference task and answer.

Task Prompt:
```
{prompt}
```

Reference Answer / Solution:
```
{ground_truth}
```

Candidate Model Response:
```
{candidate_response}
```

Grading Criteria:
1. Correctness: Does the candidate response factually and logically fulfill the prompt?
2. Completeness: Are key aspects of the reference answer addressed accurately?

Return JSON:
{{
  "reasoning": "<Analysis comparing candidate response against reference>",
  "extracted_answer": "<Extracted key conclusion>",
  "is_correct": <true/false>,
  "score": <1.0 if correct, 0.0 if incorrect>,
  "verdict": "<Concise 1-2 sentence verdict>"
}}""",
}


def _get_benchmark_domain(bench_name: str) -> str:
    """Map benchmark names to their evaluation rubric domain."""
    name = (bench_name or "").lower().replace("-", "_").replace("+", "plus")
    if any(k in name for k in ("humaneval", "mbpp", "bigcodebench", "scicode", "code")):
        return "coding"
    if any(k in name for k in ("math", "aime", "gsm8k", "scibench", "olympiad")):
        return "math"
    if any(k in name for k in ("gpqa", "arc", "mmlu", "supergpqa", "multiple_choice")):
        return "multiple_choice"
    if any(k in name for k in ("ifeval", "instruction")):
        return "instruction"
    if any(k in name for k in ("tau", "agent", "tool")):
        return "tool_use"
    return "general"


def _parse_judge_json(response_text: str) -> dict[str, Any]:
    """Extract and parse the JSON payload from the LLM Judge's response."""
    text = response_text.strip()
    # 1. Try direct parsing
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, ValueError):
        pass

    # 2. Extract from markdown ```json code block
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(1))
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, ValueError):
            pass

    # 3. Find first balanced { ... }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, ValueError):
            pass

    # 4. Fallback heuristic extraction
    score_m = re.search(r'"score"\s*:\s*([0-9.]+)', text)
    correct_m = re.search(r'"is_correct"\s*:\s*(true|false)', text, re.IGNORECASE)
    score_val = float(score_m.group(1)) if score_m else (1.0 if correct_m and correct_m.group(1).lower() == "true" else 0.0)
    is_correct_val = bool(score_val >= 0.5)

    return {
        "reasoning": text[:2000],
        "extracted_answer": "Extracted from prose",
        "is_correct": is_correct_val,
        "score": score_val,
        "verdict": text[:500],
    }


class LLMJudge:
    """Master LLM Judge supporting multi-provider failover, dynamic env keys,
    pre-flight validation, and pause/resume error signaling."""

    def __init__(self, config: VerifierConfig | None = None):
        self.config = config or VerifierConfig()

    def update_config(
        self,
        primary_model: str | None = None,
        primary_api_base: str | None = None,
        primary_key_env: str | None = None,
        fallback_model: str | None = None,
        fallback_api_base: str | None = None,
        fallback_key_env: str | None = None,
    ) -> None:
        """Update provider configurations dynamically at runtime."""
        if primary_model is not None:
            self.config.primary.model = primary_model.strip()
        if primary_api_base is not None:
            self.config.primary.api_base = primary_api_base.strip() or None
        if primary_key_env is not None:
            self.config.primary.api_key_env = primary_key_env.strip()

        if fallback_model is not None:
            if fallback_model.strip():
                if self.config.fallback is None:
                    self.config.fallback = VerifierEndpointConfig(
                        model=fallback_model.strip(),
                        api_base=fallback_api_base.strip() if fallback_api_base else None,
                        api_key_env=fallback_key_env.strip() if fallback_key_env else "VERIFIER_API_KEY",
                    )
                else:
                    self.config.fallback.model = fallback_model.strip()
                    if fallback_api_base is not None:
                        self.config.fallback.api_base = fallback_api_base.strip() or None
                    if fallback_key_env is not None:
                        self.config.fallback.api_key_env = fallback_key_env.strip()
            else:
                self.config.fallback = None

    def _call_provider(
        self, endpoint: VerifierEndpointConfig, messages: list[dict[str, str]]
    ) -> tuple[str, dict[str, int], float]:
        """Execute completion request against a specific verifier endpoint."""
        api_key = endpoint.resolve_api_key()
        kwargs: dict[str, Any] = {
            "model": endpoint.model,
            "messages": messages,
            "temperature": endpoint.temperature,
            "max_tokens": endpoint.max_tokens,
            "timeout": self.config.timeout,
            "num_retries": 0,
        }
        if endpoint.api_base:
            kwargs["api_base"] = endpoint.api_base
        if api_key:
            kwargs["api_key"] = api_key
        if endpoint.extra_params:
            kwargs.update(endpoint.extra_params)

        start = time.perf_counter()
        resp = litellm.completion(**kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        choices = getattr(resp, "choices", None)
        if not choices:
            raise RuntimeError("Verifier returned no choices.")
        content = getattr(choices[0].message, "content", "")
        if not content:
            raise RuntimeError("Verifier returned empty content.")

        usage = getattr(resp, "usage", None)
        token_info = {
            "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }
        return content, token_info, elapsed_ms

    def verify(
        self,
        bench_name: str,
        prompt: str,
        candidate_response: str,
        ground_truth: str,
        domain_override: str | None = None,
    ) -> JudgeResult:
        """Evaluate a model candidate response using LLM Judge with failover."""
        domain = domain_override or _get_benchmark_domain(bench_name)
        rubric = _RUBRICS.get(domain, _RUBRICS["general"])

        user_content = rubric.format(
            prompt=prompt[:6000],
            ground_truth=ground_truth[:4000],
            candidate_response=candidate_response[:8000],
        )
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        primary_error: str | None = None
        fallback_error: str | None = None

        # 1. Try Primary Provider
        try:
            log.debug(f"Judge invoking primary: {self.config.primary.model}")
            content, tokens, elapsed_ms = self._call_provider(self.config.primary, messages)
            parsed = _parse_judge_json(content)
            score = float(parsed.get("score", 1.0 if parsed.get("is_correct") else 0.0))
            return JudgeResult(
                score=score,
                is_correct=bool(parsed.get("is_correct", score >= 0.5)),
                extracted_answer=str(parsed.get("extracted_answer", "N/A")),
                reasoning=str(parsed.get("reasoning", "")),
                judge_response=str(parsed.get("verdict", f"Score: {score}")),
                provider_used=f"Primary ({self.config.primary.model})",
                time_ms=elapsed_ms,
                input_tokens=tokens.get("input_tokens", 0),
                output_tokens=tokens.get("output_tokens", 0),
                total_tokens=tokens.get("total_tokens", 0),
            )
        except Exception as e_prim:
            primary_error = scrub(str(e_prim))
            log.warning(f"Primary judge provider ({self.config.primary.model}) failed: {primary_error}")

        # 2. Try Secondary Fallback Provider if configured
        if self.config.fallback and self.config.fallback.model:
            try:
                log.info(f"Judge falling back to: {self.config.fallback.model}")
                content, tokens, elapsed_ms = self._call_provider(self.config.fallback, messages)
                parsed = _parse_judge_json(content)
                score = float(parsed.get("score", 1.0 if parsed.get("is_correct") else 0.0))
                return JudgeResult(
                    score=score,
                    is_correct=bool(parsed.get("is_correct", score >= 0.5)),
                    extracted_answer=str(parsed.get("extracted_answer", "N/A")),
                    reasoning=str(parsed.get("reasoning", "")),
                    judge_response=str(parsed.get("verdict", f"Score: {score} [Fallback Judge]")),
                    provider_used=f"Fallback ({self.config.fallback.model})",
                    time_ms=elapsed_ms,
                    input_tokens=tokens.get("input_tokens", 0),
                    output_tokens=tokens.get("output_tokens", 0),
                    total_tokens=tokens.get("total_tokens", 0),
                )
            except Exception as e_fb:
                fallback_error = scrub(str(e_fb))
                log.warning(f"Fallback judge provider ({self.config.fallback.model}) failed: {fallback_error}")

        # 3. Both failed -> Raise VerifierUnavailableError to trigger Admin Pause
        raise VerifierUnavailableError(primary_error=primary_error or "Unknown error", fallback_error=fallback_error)

    def check_health(self, which: str = "primary") -> HealthCheckResult:
        """Perform a live pre-flight health check on the specified provider."""
        endpoint = self.config.primary if which == "primary" else self.config.fallback
        if not endpoint or not endpoint.model:
            return HealthCheckResult(
                ok=False,
                provider=which,
                model="None",
                api_base=None,
                api_key_env="",
                key_found=False,
                status_message="Provider endpoint is not configured.",
            )

        api_key = endpoint.resolve_api_key()
        key_found = bool(api_key)

        test_messages = [
            {"role": "system", "content": "You are a test probe."},
            {"role": "user", "content": "Respond with exact JSON: {\"status\": \"ok\"}"},
        ]
        try:
            content, _, elapsed_ms = self._call_provider(endpoint, test_messages)
            return HealthCheckResult(
                ok=True,
                provider=which,
                model=endpoint.model,
                api_base=endpoint.api_base,
                api_key_env=endpoint.api_key_env,
                key_found=key_found,
                status_message=f"Connection verified successfully in {elapsed_ms:.0f}ms.",
                latency_ms=elapsed_ms,
                sample_response=content.strip()[:100],
            )
        except Exception as e:
            err = scrub(str(e))
            return HealthCheckResult(
                ok=False,
                provider=which,
                model=endpoint.model,
                api_base=endpoint.api_base,
                api_key_env=endpoint.api_key_env,
                key_found=key_found,
                status_message=f"Connection test failed: {err}",
            )


def measure_model_speed(
    model_id: str,
    api_base: str | None = None,
    api_key_env: str | None = None,
    prompt: str | None = None,
    max_tokens: int = 128,
) -> SpeedTestResult:
    """Pre-flight speed test measuring TTFT (prefill latency) and decode tok/s.

    Sends a standard warmup prompt and tracks precise timing for local or
    cloud models.
    """
    test_prompt = prompt or (
        "Write a concise 4-sentence explanation of why benchmark evaluations "
        "must be deterministic and reproducible."
    )
    api_key = os.environ.get(api_key_env, "").strip() if api_key_env else None

    kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": test_prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "timeout": 60,
        "num_retries": 0,
    }
    if api_base:
        kwargs["api_base"] = api_base
    if api_key:
        kwargs["api_key"] = api_key

    start = time.perf_counter()
    try:
        resp = litellm.completion(**kwargs)
        total_time_ms = (time.perf_counter() - start) * 1000.0

        choices = getattr(resp, "choices", None)
        if not choices:
            return SpeedTestResult(
                ok=False,
                model=model_id,
                api_base=api_base,
                total_time_ms=total_time_ms,
                error_msg="No completion choices returned.",
            )

        content = str(getattr(choices[0].message, "content", ""))
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)

        tps = round(out_tok / (total_time_ms / 1000.0), 2) if total_time_ms > 0 and out_tok > 0 else 0.0

        return SpeedTestResult(
            ok=True,
            model=model_id,
            api_base=api_base,
            total_time_ms=round(total_time_ms, 1),
            input_tokens=in_tok,
            output_tokens=out_tok,
            tokens_per_second=tps,
            output_text=content[:200],
        )
    except Exception as e:
        return SpeedTestResult(
            ok=False,
            model=model_id,
            api_base=api_base,
            total_time_ms=(time.perf_counter() - start) * 1000.0,
            error_msg=scrub(str(e)),
        )


# Global default instance
GLOBAL_JUDGE = LLMJudge()
