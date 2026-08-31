"""Unified model provider via litellm — one API for 100+ providers.

Tracks per-request telemetry:
  - Token counts: input, output, thinking (reasoning), total
  - Timing: total wall-clock time, tokens-per-second (all models)
  - Cost in USD (where supported by LiteLLM)
  - Parameter adjustments: params a provider rejected (dropped after logging)
    and context-overflow max_tokens clamps, recorded on the GenerationResult
    so a run's effective sampling conditions are auditable.
"""

from __future__ import annotations

import ipaddress
import threading
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import litellm
from rich.console import Console

from .config import ModelConfig, Settings
from .logging_utils import get_logger, scrub

console = Console()
log = get_logger("providers")

litellm.suppress_debug_info = True
# litellm.drop_params stays OFF (its default): silently dropping a parameter
# the config asked for (e.g. temperature on a reasoning model) changes sampling
# conditions with no trace in the results. Unsupported parameters are instead
# caught in _completion_with_fallback, LOGGED, and recorded on the
# GenerationResult via params_dropped.

# LiteLLM response objects trigger noisy Pydantic v2 serializer warnings
# (optional fields not always populated). Harmless — silence them.
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

def redact_secrets(text: Any, *known: str) -> str:
    """Return ``text`` with credential material replaced by ``[REDACTED]``.

    Two passes, because either alone leaks:
    - exact replacement of every secret the caller knows it handed to the SDK
      (a key need not look like a key — LiteLLM happily accepts opaque router
      tokens, and ``kwargs["api_key"]`` is echoed verbatim by some errors);
    - a pattern pass (:func:`scrub`) for key-shaped material this module never
      saw, e.g. a key litellm picked up from the environment on its own.

    Every exception crossing this module's boundary and every error string the
    engine renders goes through here, so no key can reach a log line, a
    traceback, a console print or a results file."""
    out = str(text)
    for secret in known:
        if secret:
            out = out.replace(secret, "[REDACTED]")
    return scrub(out)


def _redact_exception(exc: Exception, *known: str) -> Exception:
    """Return ``exc`` with its text redacted, preserving type and traceback.

    Provider SDKs embed the request headers (``Authorization: Bearer sk-…``)
    in ``str(exc)``, and litellm echoes the ``api_key`` kwarg back. Re-raising
    that verbatim prints the key in every traceback that renders it.
    If the concrete type cannot be rebuilt from a single string argument the
    redacted text is carried by a plain ``RuntimeError`` instead — never the
    original, unredacted exception."""
    original = str(exc)
    safe = redact_secrets(original, *known)
    if safe == original:
        return exc
    try:
        new_exc = type(exc)(safe)
    except Exception:
        new_exc = RuntimeError(safe)
    new_exc.__traceback__ = exc.__traceback__
    # Callers MUST re-raise this with ``from None``: raising inside an except
    # block makes the interpreter link the unredacted original as __context__,
    # and only __suppress_context__ keeps it out of rendered tracebacks.
    return new_exc


LOCAL_PREFIXES = ("lm_studio/", "ollama/")

# Remember which (model, env-var) pairs we've already warned about so the
# "api_key_env not set" notice prints once, not once per question.
_warned_missing_keys: set[tuple[str, str]] = set()
_warned_keys_lock = threading.Lock()

# Remember which (model, param) drops were already announced on the console
# (the log file always records every drop) to avoid per-question spam.
_warned_dropped: set[tuple[str, str]] = set()
_warned_dropped_lock = threading.Lock()

# Run-level max_tokens clamps after a context-overflow error: once a model has
# needed its budget halved, every subsequent question of that model uses the
# clamped value so all questions of a run share the same conditions.
_max_tokens_overrides: dict[str, int] = {}
_max_tokens_lock = threading.Lock()

# Reasoning-effort ladder used when an endpoint rejects the configured effort:
# instead of dropping reasoning entirely, step DOWN one rung and retry — ship
# the highest effort the endpoint still accepts. The lowest accepted rung is
# persisted per model for the rest of the run (same conditions for every
# question, mirroring _max_tokens_overrides). ``mid``/``min`` are aliases that
# collapse onto their canonical rung before stepping.
_EFFORT_ALIASES = {"mid": "medium", "min": "low"}
_EFFORT_LADDER: tuple[str, ...] = ("max", "xhigh", "ultracode", "high", "medium", "low")
_effort_overrides: dict[str, str] = {}
_effort_lock = threading.Lock()


def _canonical_effort(effort: str) -> str:
    return _EFFORT_ALIASES.get(effort.strip().lower(), effort.strip().lower())


def _effort_rank(effort: str) -> int | None:
    name = _canonical_effort(effort)
    try:
        return _EFFORT_LADDER.index(name)
    except ValueError:
        return None


def _step_down_effort(effort: str) -> str | None:
    """Next-lower ladder rung, or None at the bottom / for unknown names."""
    rank = _effort_rank(effort)
    if rank is None or rank + 1 >= len(_EFFORT_LADDER):
        return None
    return _EFFORT_LADDER[rank + 1]


def _lower_effort_kwarg(kwargs: dict[str, Any], model_key: str, dropped: list[str]) -> bool:
    """Move ``kwargs['reasoning_effort']`` one EFFECTIVE rung down.

    Rungs whose wire value (via ``_map_reasoning_effort``) equals the current
    one are skipped — retrying an identical request can only fail identically.
    Returns True when the kwarg was lowered (caller must retry); False means
    the ladder is exhausted and the caller should drop the parameter.
    """
    cur = str(kwargs.get("reasoning_effort", ""))
    cur_wire = _map_reasoning_effort(cur)
    nxt = _step_down_effort(cur)
    while nxt is not None and _map_reasoning_effort(nxt) == cur_wire:
        nxt = _step_down_effort(nxt)
    if nxt is None:
        # Ladder exhausted: this endpoint rejects reasoning_effort outright.
        # Persist an empty-string marker so later questions omit the parameter
        # instead of re-walking the whole ladder every time.
        with _effort_lock:
            _effort_overrides[model_key] = ""
        return False
    kwargs["reasoning_effort"] = _map_reasoning_effort(nxt)
    dropped.append(f"reasoning_effort:{_canonical_effort(cur)}->{nxt}")
    log.info(
        f"Model {model_key}: rejected reasoning_effort '{_canonical_effort(cur)}'; "
        f"retrying with '{nxt}'"
    )
    with _effort_lock:
        prev = _effort_overrides.get(model_key)
        if prev is None or prev == "" or (_effort_rank(nxt) or 0) > (_effort_rank(prev) or 0):
            _effort_overrides[model_key] = nxt
    return True

_PARAM_ERROR_HINTS = (
    "unsupported",
    "unexpected keyword",
    "not supported",
    "invalid parameter",
    "unrecognized",
    "unknown parameter",
    "invalid_request_error",
)

# Error shapes that mean the PROMPT itself exceeds the context window — no
# completion-budget clamp can ever fix these, so fail the question immediately
# instead of wasting a retried (and billed) request.
_PROMPT_OVERFLOW_HINTS = (
    "prompt is too long",
    "input is too long",
    "reduce the length of the messages",
    "messages too long",
    "prompt_tokens",
    "input tokens",
    "your input",
)

# Error shapes where prompt + requested completion jointly exceed the window —
# halving max_tokens can genuinely fix these.
_COMPLETION_OVERFLOW_HINTS = (
    "context size has been exceeded",
    "context_length_exceeded",
    "maximum context length",
    "context_length",
    "max_tokens",
    "max completion tokens",
    "context window",
)

# Error shapes that mean the server (or a proxy in front of it) killed the
# request mid-generation — typically a per-request time limit on long thinking
# generations (verified: streams die at exactly the proxy's limit). A buffered
# (non-streaming) call loses EVERYTHING at the cut; a streaming call keeps the
# partial text, so we can continue the generation with follow-up requests.
_STREAM_CUT_HINTS = (
    "upstream error",
    "midstreamfallback",
    "during streaming",
    "connection reset",
    "connection was closed",
)

# Models whose endpoint exhibited a mid-generation cut — all their subsequent
# requests go streaming-first instead of paying the buffered-request toll
# (minutes of generation discarded) before every recovery.
_stream_first_models: set[str] = set()
_stream_first_lock = threading.Lock()

_CONTINUE_PROMPT = (
    "Your previous response was cut off by a technical limit. Continue "
    "exactly where you left off: no preamble, no repetition, no apology — "
    "resume mid-sentence if that is where it stopped, and complete the "
    "response."
)

# Streaming continuation bounds: enough segments to finish a max-budget
# generation through several cuts, with a floor so a nearly-exhausted budget
# still gets one last short continuation.
_MAX_STREAM_CONTINUATIONS = 3
_MIN_CONTINUE_BUDGET = 256


def _is_midstream_cut(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(h in msg for h in _STREAM_CUT_HINTS)


def _usage_field(usage: Any, name: str) -> int:
    """Read a token count from a Usage object or plain dict (either shape
    arrives depending on litellm version / chunk provenance)."""
    if usage is None:
        return 0
    val = getattr(usage, name, None)
    if val is None and isinstance(usage, dict):
        val = usage.get(name)
    try:
        return int(val or 0)
    except (TypeError, ValueError):
        return 0


def _usage_thinking(usage: Any) -> int:
    details = getattr(usage, "completion_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
    return _usage_field(details, "reasoning_tokens")


def _stream_once(
    kwargs: dict[str, Any], messages: list[dict[str, Any]], dropped_out: list[str],
    on_token: Callable[[str], None] | None = None,
) -> tuple[str, str | None, Any, bool]:
    """One streaming request. Returns ``(text, finish_reason, usage, was_cut)``.

    ``was_cut`` is True when the stream died mid-generation AFTER producing
    text — the caller can continue the generation from the partial output.
    Parameter rejections are retried once with the offending parameter dropped
    (mirroring the non-streaming fallback, recorded via ``dropped_out``).

    ``on_token`` (optional) is called with each streamed content delta as it
    arrives, so callers (e.g. the live Compute Forge web view) can display the
    ACTUAL tokens being generated in real time rather than waiting for the
    finished response."""
    pieces: list[str] = []
    finish: str | None = None
    usage: Any = None

    def _consume(stream: Any) -> None:
        nonlocal finish, usage
        for chunk in stream:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is None and isinstance(chunk, dict):
                chunk_usage = chunk.get("usage")
            if chunk_usage:
                usage = chunk_usage
            choices = getattr(chunk, "choices", None)
            if choices is None and isinstance(chunk, dict):
                choices = chunk.get("choices")
            if not choices:
                continue
            choice = choices[0]
            delta = getattr(choice, "delta", None)
            if delta is None and isinstance(choice, dict):
                delta = choice.get("delta")
            content = getattr(delta, "content", None)
            if content is None and isinstance(delta, dict):
                content = delta.get("content")
            if isinstance(content, str) and content:
                pieces.append(content)
                if on_token:
                    try:
                        on_token(content)
                    except Exception:
                        pass
            fr = getattr(choice, "finish_reason", None)
            if fr is None and isinstance(choice, dict):
                fr = choice.get("finish_reason")
            if fr:
                finish = str(fr).lower()

    try:
        stream = litellm.completion(
            **{**kwargs, "messages": messages, "stream": True,
               "stream_options": {"include_usage": True}}
        )
        _consume(stream)
        return "".join(pieces), finish, usage, False
    except Exception as e:
        if pieces:
            # The cut lost only the tail — keep what arrived.
            return "".join(pieces), None, usage, True
        msg = str(e).lower()
        if any(h in msg for h in _PARAM_ERROR_HINTS):
            # Reasoning-effort rejections walk the ladder first (ship the
            # highest accepted effort); other parameter errors keep the
            # drop-and-retry-once behavior below.
            model_key = str(kwargs.get("model", ""))
            if "reasoning_effort" in kwargs and ("reasoning" in msg or "reasoning_effort" in msg):
                while True:
                    if not _lower_effort_kwarg(kwargs, model_key, dropped_out):
                        kwargs.pop("reasoning_effort", None)
                        dropped_out.append("reasoning_effort")
                        break
                    try:
                        stream = litellm.completion(
                            **{**kwargs, "messages": messages, "stream": True,
                               "stream_options": {"include_usage": True}}
                        )
                        _consume(stream)
                        return "".join(pieces), finish, usage, False
                    except Exception as e_step:
                        if pieces:
                            return "".join(pieces), None, usage, True
                        e = e_step
                        msg = str(e).lower()
                        if not any(h in msg for h in _PARAM_ERROR_HINTS):
                            raise
                        if not ("reasoning" in msg or "reasoning_effort" in msg):
                            # Different parameter offended — generic handling.
                            break
            core_keys = {"model", "messages", "api_key", "api_base", "timeout",
                         "num_retries", "stream", "stream_options"}
            for key in [k for k in kwargs if k not in core_keys and k.lower() in msg]:
                kwargs.pop(key, None)
                dropped_out.append(key)
            if not dropped_out:
                for fallback_key in ("reasoning_effort", "temperature"):
                    if fallback_key in kwargs:
                        kwargs.pop(fallback_key, None)
                        dropped_out.append(fallback_key)
                        break
            try:
                stream = litellm.completion(
                    **{**kwargs, "messages": messages, "stream": True,
                       "stream_options": {"include_usage": True}}
                )
                _consume(stream)
                return "".join(pieces), finish, usage, False
            except Exception:
                if pieces:
                    return "".join(pieces), None, usage, True
                raise
        raise


def _streaming_completion_with_continue(
    kwargs: dict[str, Any],
    on_token: Callable[[str], None] | None = None,
) -> tuple[str, str | None, Any, int]:
    """Complete a request via streaming, surviving per-request time limits.

    When the endpoint cuts the stream mid-generation, the partial text is kept
    and the generation is continued with follow-up requests ("continue exactly
    where you left off") until the model finishes, the token budget is
    exhausted, or the continuation limit is hit. Returns
    ``(text, finish_reason, usage_totals, continuations)`` where usage_totals
    is a plain dict of summed token counts across segments."""
    base_messages: list[dict[str, Any]] = list(kwargs.get("messages") or [])
    budget = int(kwargs.get("max_tokens") or kwargs.get("max_completion_tokens") or 0)
    dropped: list[str] = []

    texts: list[str] = []
    accumulated = ""
    input_tokens = completion_tokens = thinking_tokens = 0
    finish: str | None = None
    continuations = 0

    for segment in range(_MAX_STREAM_CONTINUATIONS + 1):
        if segment == 0:
            msgs = base_messages
        else:
            msgs = base_messages + [
                {"role": "assistant", "content": accumulated},
                {"role": "user", "content": _CONTINUE_PROMPT},
            ]
            remaining = budget - completion_tokens
            if remaining < _MIN_CONTINUE_BUDGET:
                # Token budget effectively exhausted — the model had its full
                # allowance; treat as a normal length truncation.
                finish = "length"
                break
            seg_kwargs = dict(kwargs)
            if "max_tokens" in seg_kwargs:
                seg_kwargs["max_tokens"] = remaining
            elif "max_completion_tokens" in seg_kwargs:
                seg_kwargs["max_completion_tokens"] = remaining
            kwargs = seg_kwargs

        try:
            text, seg_finish, seg_usage, was_cut = _stream_once(
                kwargs, msgs, dropped, on_token
            )
        except Exception as e:
            # The streaming path bypasses _completion_with_fallback, so nothing
            # has scrubbed this exception yet. ``from None`` also stops the
            # original, key-bearing exception being rendered as __context__.
            raise _redact_exception(e, str(kwargs.get("api_key") or "")) from None
        texts.append(text)
        accumulated = "".join(texts)
        if seg_usage is not None:
            # Continuation segments re-send the FULL accumulated context (base +
            # prior assistant text + continue prompt), so their prompt_tokens
            # double-count the original input. Only segment 0's prompt is true
            # new input; later segments only add completion output.
            if segment == 0:
                input_tokens += _usage_field(seg_usage, "prompt_tokens")
            completion_tokens += _usage_field(seg_usage, "completion_tokens")
            thinking_tokens += _usage_thinking(seg_usage)
        finish = seg_finish or finish
        if not was_cut or finish:
            break
        continuations += 1
        log.info(
            f"stream continue model={kwargs.get('model')}: cut mid-generation "
            f"after {len(accumulated)} chars; continuing (attempt {continuations}/"
            f"{_MAX_STREAM_CONTINUATIONS})"
        )

    if dropped:
        _log_dropped_params(str(kwargs.get("model", "")), dropped)
    # If we exited with accumulated text but no finish reason (a hard cut on the
    # final segment with no follow-up continuation), report it as truncated so
    # the caller records ``is_truncated`` instead of mistaking it for complete.
    if accumulated and finish is None and continuations >= _MAX_STREAM_CONTINUATIONS:
        finish = "length"
    usage_totals = {
        "prompt_tokens": input_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": thinking_tokens,
        "dropped": dropped,
    }
    # Report cuts that actually led to a continuation segment (a final cut with
    # no follow-up must not inflate the attempt count).
    return accumulated, finish, usage_totals, max(0, len(texts) - 1)


def is_local_api_base(api_base: str | None) -> bool:
    """True for local OpenAI-compatible endpoints: loopback (127.0.0.1 /
    localhost / ::1), LM Studio's default port 1234, or a private-LAN host
    (192.168.x / 10.x / 172.16-31.x) such as a self-hosted rig. Parses the URL
    properly instead of substring matching, so a URL that merely contains
    "1234" is not misclassified. Private-LAN hosts are local because they are
    keyless self-hosted servers (no upstream secret), matching how providers
    injects a dummy key and the metadata layer enriches them."""
    if not api_base:
        return False
    try:
        parts = urlsplit(api_base if "//" in api_base else f"http://{api_base}")
    except ValueError:
        return False
    host = (parts.hostname or "").lower().strip("[]")
    if host in ("127.0.0.1", "localhost", "::1"):
        return True
    try:
        if parts.port == 1234:
            return True
    except ValueError:
        pass
    # A numeric private-LAN IP is a local rig (keyless). Hostnames are left to
    # the caller's registry / explicit config.
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(addr.is_private or addr.is_loopback or addr.is_link_local)


def _log_dropped_params(model: str, dropped: list[str]) -> None:
    """Announce parameter drops: log file always, console once per (model, param)."""
    for param in dropped:
        if param.startswith("reasoning_effort:") and "->" in param:
            # Effort-ladder transitions are announced where they happen; only
            # the final outcome (bare "reasoning_effort" drop) is reported here.
            continue
        log.info(f"Model {model}: dropped parameter '{param}' after provider rejection")
        key = (model, param)
        with _warned_dropped_lock:
            already = key in _warned_dropped
            if not already:
                _warned_dropped.add(key)
        if not already:
            console.print(
                f"[yellow]Model {model} rejected parameter '{param}'; "
                f"continuing without it (recorded in results).[/yellow]"
            )


def _completion_with_fallback(kwargs: dict[str, Any]) -> tuple[Any, list[str], int | None]:
    """Call litellm.completion with visible fallbacks for parameter and
    context-overflow errors.

    Returns ``(response, dropped_params, effective_max_tokens)`` — the latter
    two are None/empty unless a fallback fired, so callers can record exactly
    what changed. ``litellm.drop_params`` is deliberately disabled: every drop
    must be logged and recorded, never silent."""
    api_key = kwargs.get("api_key")
    model_key = str(kwargs.get("model", ""))

    def _sanitize(exc: Exception) -> Exception:
        # Redact the key we handed litellm AND anything key-shaped that a
        # provider SDK echoed back — including a key litellm resolved from the
        # environment itself, which never appears in kwargs.
        return _redact_exception(exc, str(api_key) if api_key else "")

    def _current_max() -> int:
        return int(kwargs.get("max_tokens") or kwargs.get("max_completion_tokens") or 0)

    def _set_max(value: int) -> None:
        if "max_tokens" in kwargs:
            kwargs["max_tokens"] = value
        else:
            kwargs["max_completion_tokens"] = value

    try:
        return litellm.completion(**kwargs), [], None
    except Exception as e:
        msg = str(e).lower()
        # A prompt that itself exceeds the window can never succeed at any
        # completion budget — fail the question immediately (the engine marks
        # context errors permanent) instead of a second billed request.
        if any(h in msg for h in _PROMPT_OVERFLOW_HINTS):
            raise _sanitize(e) from None
        # Joint prompt+completion overflow: halve the budget, remember the
        # clamp for the rest of this model's run (consistent conditions), and
        # retry once.
        if any(h in msg for h in _COMPLETION_OVERFLOW_HINTS):
            curr_max = _current_max()
            if curr_max > 512:
                clamped_max = max(512, int(curr_max * 0.5))
                _set_max(clamped_max)
                with _max_tokens_lock:
                    _max_tokens_overrides[model_key] = clamped_max
                console.print(
                    f"[yellow]Context size exceeded; clamping max_tokens to "
                    f"{clamped_max} for the rest of this model's run and retrying.[/yellow]"
                )
                log.warning(
                    f"Context size exceeded for {model_key}; clamped max_tokens "
                    f"to {clamped_max} (persisted for subsequent questions)"
                )
                try:
                    return litellm.completion(**kwargs), [f"max_tokens->{clamped_max}"], clamped_max
                except Exception as e_ctx:
                    raise _sanitize(e_ctx) from None
        if not any(hint in msg for hint in _PARAM_ERROR_HINTS):
            raise _sanitize(e) from None

        dropped: list[str] = []
        if "reasoning_effort" in kwargs and ("reasoning" in msg or "reasoning_effort" in msg):
            # Rejected effort: step DOWN the ladder and retry rather than
            # dropping reasoning outright. Each iteration ships the next-lower
            # rung; when the ladder is exhausted the parameter is dropped.
            while True:
                if not _lower_effort_kwarg(kwargs, model_key, dropped):
                    kwargs.pop("reasoning_effort", None)
                    dropped.append("reasoning_effort")
                    break
                try:
                    return litellm.completion(**kwargs), dropped, None
                except Exception as e_step:
                    e = e_step
                    msg = str(e).lower()
                    if not any(hint in msg for hint in _PARAM_ERROR_HINTS):
                        raise _sanitize(e) from None
                    if not ("reasoning" in msg or "reasoning_effort" in msg):
                        # A different parameter offended now — fall through to
                        # the shared temperature/generic handling below.
                        break
        if "temperature" in kwargs and "temperature" in msg:
            kwargs.pop("temperature", None)
            dropped.append("temperature")
        if "max_tokens" in kwargs and ("max_tokens" in msg or "max_completion_tokens" in msg):
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
            dropped.append("max_tokens->max_completion_tokens")
        if not dropped:
            # The error looks parameter-related but names nothing we recognize:
            # first try to drop whichever of OUR kwargs the message literally
            # mentions; failing that step down / shed the most-likely-optional
            # field.
            core_keys = {"model", "messages", "api_key", "api_base", "timeout", "num_retries"}
            named = [k for k in kwargs if k not in core_keys and k.lower() in msg]
            for key in named[:1]:
                kwargs.pop(key, None)
                dropped.append(key)
            if not dropped:
                if "reasoning_effort" in kwargs and _lower_effort_kwarg(kwargs, model_key, dropped):
                    pass  # kwarg lowered — the retry below ships the lower rung
                elif "reasoning_effort" in kwargs:
                    kwargs.pop("reasoning_effort", None)
                    dropped.append("reasoning_effort")
                elif "temperature" in kwargs:
                    kwargs.pop("temperature", None)
                    dropped.append("temperature")
        if not dropped:
            raise _sanitize(e) from None
        _log_dropped_params(model_key, dropped)
        try:
            return litellm.completion(**kwargs), dropped, None
        except Exception as e2:
            raise _sanitize(e2) from None


@dataclass
class GenerationResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0  # Non-reasoning completion tokens.
    thinking_tokens: int = 0
    total_tokens: int = 0
    total_time_ms: float | None = None  # None for local models
    tokens_per_second: float | None = None  # None for local models
    cost_usd: float | None = None
    finish_reason: str | None = None
    # How many provider calls produced this answer (1 normally; 2 when an
    # empty CoT-truncated completion was retried with a doubled budget).
    attempts: int = 1
    # Non-empty when the provider rejected parameters and the call was retried
    # without them — recorded so runs are auditable (drop_params is off).
    params_dropped: list[str] | None = None
    # True (with the effective budget) when max_tokens was adjusted mid-run.
    params_adjusted: bool = False
    max_tokens_effective: int | None = None

    @property
    def is_truncated(self) -> bool:
        return self.finish_reason == "length"

    @property
    def output_ratio(self) -> float:
        if self.total_tokens == 0:
            return 0.0
        return self.output_tokens / self.total_tokens

    @property
    def thinking_ratio(self) -> float:
        if self.total_tokens == 0:
            return 0.0
        return self.thinking_tokens / self.total_tokens

    def to_dict(self) -> dict:
        d: dict = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "total_tokens": self.total_tokens,
            "output_ratio": round(self.output_ratio, 4),
        }
        if self.finish_reason:
            d["finish_reason"] = self.finish_reason
        if self.total_time_ms is not None:
            d["total_time_ms"] = round(self.total_time_ms, 1)
        if self.tokens_per_second is not None:
            d["tokens_per_second"] = round(self.tokens_per_second, 2)
        if self.cost_usd is not None:
            d["cost_usd"] = round(self.cost_usd, 6)
        if self.attempts > 1:
            d["attempts"] = self.attempts
        if self.params_dropped:
            d["params_dropped"] = list(self.params_dropped)
        if self.params_adjusted and self.max_tokens_effective is not None:
            d["max_tokens_effective"] = self.max_tokens_effective
        return d


def _is_local(model_id: str) -> bool:
    return model_id.startswith(LOCAL_PREFIXES)


def _map_reasoning_effort(effort: str) -> str:
    effort_lower = effort.strip().lower()
    if effort_lower in ("max", "xhigh", "ultracode", "high"):
        return "high"
    elif effort_lower in ("medium", "mid"):
        return "medium"
    elif effort_lower in ("low", "min"):
        return "low"
    return effort_lower


def generate(
    model: ModelConfig | str,
    prompt: str,
    settings: Settings,
    on_token: Callable[[str], None] | None = None,
) -> GenerationResult:
    """Call any LiteLLM-supported model with full telemetry.

    ``on_token`` (optional) receives each streamed content delta as it is
    produced, enabling live token-stream visualization. When the endpoint
    does not stream (buffered path) the callback is never invoked."""
    if isinstance(model, ModelConfig):
        model_id = model.id
        thinking_effort = model.thinking_effort
        max_tokens = model.max_tokens or settings.max_tokens
        extra_params = model.extra_params
        api_base = model.api_base
        api_key_env = model.api_key_env
    else:
        model_id = model
        thinking_effort = None
        max_tokens = settings.max_tokens
        extra_params = {}
        api_base = None
        api_key_env = None

    local = _is_local(model_id)
    clean_base = api_base.strip().rstrip("/") if api_base else None
    from .llm_verifier import _normalize_model_for_litellm

    litellm_model = _normalize_model_for_litellm(model_id, clean_base)

    # Apply a run-level clamp persisted by an earlier context-overflow error so
    # every question of this model runs under the SAME budget.
    params_adjusted = False
    max_tokens_effective: int | None = None
    with _max_tokens_lock:
        persisted_max = _max_tokens_overrides.get(litellm_model)
    if persisted_max is not None and persisted_max < max_tokens:
        max_tokens = persisted_max
        params_adjusted = True
        max_tokens_effective = persisted_max

    kwargs: dict[str, Any] = {
        "model": litellm_model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": settings.temperature,
        "timeout": settings.request_timeout,
        "num_retries": 0,  # Engine handles retries with jitter
    }

    effort_pre_note: str | None = None
    if thinking_effort:
        requested_effort = _canonical_effort(thinking_effort)
        effective_effort = requested_effort
        with _effort_lock:
            persisted_effort = _effort_overrides.get(litellm_model)
        if persisted_effort == "":
            # An earlier question exhausted the whole ladder: the endpoint
            # rejects reasoning_effort outright. Omit it and record that.
            effort_pre_note = f"reasoning_effort:{requested_effort}->dropped"
            log.debug(
                f"generate model={model_id}: omitting reasoning_effort "
                f"(configured '{requested_effort}' was rejected for every "
                f"ladder rung earlier in this run)"
            )
        else:
            if persisted_effort is not None and (
                (_effort_rank(persisted_effort) or 0) > (_effort_rank(effective_effort) or 0)
            ):
                # An earlier question already negotiated the lowest accepted
                # rung for this endpoint — start there so every question of
                # the run shares identical sampling conditions.
                effective_effort = persisted_effort
                effort_pre_note = (
                    f"reasoning_effort:{requested_effort}->{persisted_effort}"
                )
                log.debug(
                    f"generate model={model_id}: applying persisted "
                    f"reasoning_effort '{persisted_effort}' (configured "
                    f"'{requested_effort}' was rejected earlier in this run)"
                )
            kwargs["reasoning_effort"] = _map_reasoning_effort(effective_effort)
    if clean_base:
        kwargs["api_base"] = clean_base
    if api_key_env:
        import os as _os

        resolved_key = _os.environ.get(api_key_env)
        if resolved_key:
            kwargs["api_key"] = resolved_key
        else:
            with _warned_keys_lock:
                already_warned = (model_id, api_key_env) in _warned_missing_keys
                if not already_warned:
                    _warned_missing_keys.add((model_id, api_key_env))
            if not already_warned:
                console.print(
                    f"[yellow]Warning: env var {api_key_env!r} for {model_id} is not set; "
                    f"falling back to litellm's default key lookup.[/yellow]"
                )
                log.warning(
                    f"api_key_env {api_key_env!r} for {model_id} is not set; "
                    f"falling back to litellm's default key lookup"
                )
    # OpenAI-compatible local rigs (192.168.x / loopback / :8787) need an api_key
    # for litellm's openai/ prefix, but the rig itself needs no real secret.
    # Without this, litellm falls back to OPENAI_API_KEY and the rig sees a
    # foreign upstream token (=> upstream_error). Supply a harmless dummy.
    if clean_base and "api_key" not in kwargs:
        host = clean_base.lower()
        if "192.168." in host or ":8787" in host or is_local_api_base(clean_base):
            kwargs["api_key"] = "sk-192-noop"
    if extra_params:
        kwargs.update(extra_params)

    def _content_of(resp: Any) -> str:
        choices = getattr(resp, "choices", None)
        if not choices:
            raise RuntimeError("The provider returned no completion choices.")
        content = getattr(getattr(choices[0], "message", None), "content", None)
        if not isinstance(content, str):
            raise RuntimeError("The provider returned a completion without text content.")
        return content

    def _finish_of(resp: Any) -> str | None:
        finish_reason = getattr(getattr(resp, "choices", [None])[0], "finish_reason", None)
        return finish_reason.lower() if isinstance(finish_reason, str) else finish_reason

    start = time.perf_counter()
    # Adaptive transport: endpoints that enforce a per-request time limit kill
    # long generations mid-stream. After the first such cut the model is marked
    # stream-first so every later request streams (partial text survives a cut)
    # and auto-continues until the generation actually completes.
    stream_usage: dict[str, Any] | None = None
    response = None
    with _stream_first_lock:
        stream_first = litellm_model in _stream_first_models
    if stream_first:
        content, finish_reason, stream_usage, continuations = (
            _streaming_completion_with_continue(kwargs, on_token)
        )
        dropped = list(stream_usage.get("dropped") or [])
        attempts = 1 + continuations
        if content.strip() == "" and finish_reason != "length":
            raise RuntimeError("The provider returned an empty completion.")
    else:
        try:
            response, dropped, eff_max = _completion_with_fallback(kwargs)
        except Exception as e:
            if not _is_midstream_cut(e):
                # generate() is the public boundary: nothing unredacted escapes
                # it, even if a future fallback path forgets to sanitize.
                raise _redact_exception(e, str(kwargs.get("api_key") or "")) from None
            with _stream_first_lock:
                _stream_first_models.add(litellm_model)
            log.warning(
                f"generate model={model_id}: endpoint cut the generation "
                f"mid-stream ({str(e)[:100]}); switching this model to "
                f"streaming with auto-continue"
            )
            content, finish_reason, stream_usage, continuations = (
                _streaming_completion_with_continue(kwargs, on_token)
            )
            dropped = list(stream_usage.get("dropped") or [])
            attempts = 1 + continuations
            if content.strip() == "" and finish_reason != "length":
                raise RuntimeError("The provider returned an empty completion.") from None
        else:
            if eff_max is not None:
                params_adjusted = True
                max_tokens_effective = eff_max
            attempts = 1
            content = _content_of(response)
            finish_reason = _finish_of(response)

    # A reasoning model that spent the whole budget on thinking returns empty
    # text with finish_reason="length". Retry ONCE with a doubled budget
    # before declaring the question truncated (the budget may simply have been
    # configured too small for the model's CoT).
    if content.strip() == "" and finish_reason == "length":
        doubled = min(65536, max_tokens * 2)
        if doubled > max_tokens:
            attempts = 2
            log.info(
                f"generate model={model_id}: empty completion at max_tokens={max_tokens}; "
                f"retrying once with {doubled}"
            )
            if "max_tokens" in kwargs:
                kwargs["max_tokens"] = doubled
            else:
                kwargs["max_completion_tokens"] = doubled
            response, dropped2, eff_max2 = _completion_with_fallback(kwargs)
            dropped = list(dropped or []) + list(dropped2 or [])
            if eff_max2 is not None:
                max_tokens_effective = eff_max2
            content = _content_of(response)
            finish_reason = _finish_of(response)
            if content.strip() == "" and finish_reason == "length":
                # Deterministic failure — the engine must not retry it.
                raise RuntimeError("truncated: no content generated")
        else:
            # Budget already at its ceiling — there is nothing to double, so the
            # empty generation is a real failure, not a tunable-budget one.
            raise RuntimeError("truncated: no content generated")

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    log.debug(
        f"generate OK model={model_id} prompt_len={len(prompt)} chars "
        f"elapsed={elapsed_ms:.0f}ms attempts={attempts}"
    )

    if stream_usage is not None:
        input_tokens = int(stream_usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(stream_usage.get("completion_tokens", 0) or 0)
        thinking_tokens = int(stream_usage.get("reasoning_tokens", 0) or 0)
    else:
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        details = getattr(usage, "completion_tokens_details", None)
        thinking_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)
    # OpenAI-style usage folds reasoning into completion_tokens (subtract it);
    # providers that report reasoning *separately* would otherwise be clamped to
    # 0, so when thinking >= completion we treat completion as the visible output.
    if thinking_tokens and thinking_tokens <= completion_tokens:
        output_tokens = completion_tokens - thinking_tokens
    else:
        output_tokens = completion_tokens
    total_tokens = input_tokens + completion_tokens

    # Speed metrics — computed for all models (remote and local); local numbers
    # reflect the rig's hardware rather than model quality.
    time_ms = elapsed_ms
    tps = None
    if elapsed_ms > 0 and completion_tokens > 0:
        tps = round(completion_tokens / (elapsed_ms / 1000), 1)

    # Cost calculation via LiteLLM. Streaming continuations have no single
    # response object to price — cost stays None for that path.
    cost_usd = None
    if not local and response is not None:
        try:
            cost_val = litellm.completion_cost(completion_response=response)
            if isinstance(cost_val, (int, float)) and cost_val >= 0:
                cost_usd = float(cost_val)
        except Exception:
            cost_usd = None

    if content.strip() == "" and finish_reason != "length":
        raise RuntimeError("The provider returned an empty completion.")

    log.debug(
        f"generate telemetry model={model_id} in={input_tokens} out={output_tokens} "
        f"think={thinking_tokens} total={total_tokens} time={time_ms}ms "
        f"tps={tps} cost={cost_usd} finish={finish_reason}"
    )
    all_dropped = ([effort_pre_note] if effort_pre_note else []) + list(dropped or [])
    return GenerationResult(
        text=content,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
        total_tokens=total_tokens,
        total_time_ms=time_ms,
        tokens_per_second=tps,
        cost_usd=cost_usd,
        finish_reason=finish_reason,
        attempts=attempts,
        params_dropped=all_dropped or None,
        params_adjusted=params_adjusted,
        max_tokens_effective=max_tokens_effective if params_adjusted else None,
    )
