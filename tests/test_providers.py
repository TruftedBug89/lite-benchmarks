"""Provider fallback tests: visible param drops, run-level context clamps,
CoT-truncation retry, and local-endpoint detection."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from lite_bench.config import ModelConfig, Settings
from lite_bench.providers import (
    GenerationResult,
    _completion_with_fallback,
    generate,
    is_local_api_base,
)


def _resp(content: str = "ok", finish: str = "stop", in_tok: int = 10, out_tok: int = 5, think: int = 0):
    r = MagicMock()
    ch = MagicMock()
    ch.message.content = content
    ch.finish_reason = finish
    r.choices = [ch]
    r.usage.prompt_tokens = in_tok
    r.usage.completion_tokens = out_tok
    r.usage.completion_tokens_details.reasoning_tokens = think
    r.usage.total_tokens = in_tok + out_tok
    return r


@pytest.fixture(autouse=True)
def _reset_provider_state():
    from lite_bench import providers

    providers._max_tokens_overrides.clear()
    providers._effort_overrides.clear()
    providers._warned_dropped.clear()
    providers._warned_missing_keys.clear()
    providers._stream_first_models.clear()
    yield
    providers._max_tokens_overrides.clear()
    providers._effort_overrides.clear()
    providers._warned_dropped.clear()
    providers._warned_missing_keys.clear()
    providers._stream_first_models.clear()


MODEL = ModelConfig(id="openai/gpt-4o-mini", name="GPT-4o mini")
SETTINGS = Settings(max_tokens=4096, temperature=0.0, request_timeout=5)

# Deliberately obvious placeholder. No test in this repo may contain — or read
# — a real credential.
FAKE_KEY = "sk-FAKE-TEST-000000"


def _raise_leaky_provider_error(**_kwargs):
    """The shape litellm/openai raise: the request headers come back inside
    ``str(exc)``, so a verbatim re-raise prints the key in every traceback."""
    raise Exception(
        "litellm.AuthenticationError: OpenAIException - Error code: 401 - "
        f"api_key={FAKE_KEY} Authorization: Bearer {FAKE_KEY}"
    )


def test_is_local_api_base():
    assert is_local_api_base("http://127.0.0.1:1234/v1")
    assert is_local_api_base("http://localhost:1234/v1")
    assert is_local_api_base("http://[::1]:1234/v1")
    assert is_local_api_base("http://192.168.5.9:1234")  # port 1234 => LM Studio
    assert not is_local_api_base("https://api.openai.com/v1")
    # The old substring check misclassified URLs that merely contain "1234".
    assert not is_local_api_base("https://router.example.com:8123/v1")
    assert not is_local_api_base("https://model-1234.example.com/v1")
    assert not is_local_api_base(None)


def test_is_local_api_base_detects_lan_rig_and_private_ips():
    # A LAN-hosted keyless rig (e.g. the 192.168.50.57:8787 raspberry pi) and
    # private IPs are local — matching how providers injects a dummy key and the
    # metadata layer enriches them. The old helper only matched port 1234.
    assert is_local_api_base("http://192.168.50.57:8787/v1")
    assert is_local_api_base("http://10.0.0.5:8000/v1")
    assert is_local_api_base("http://172.20.1.9:9999/v1")
    # Public / hostname endpoints stay non-local.
    assert not is_local_api_base("https://api.anthropic.com/v1")
    assert not is_local_api_base("https://193.164.1.2:8787/v1")


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_rejected_parameter_is_dropped_and_recorded(mock_comp, mock_cost):
    mock_comp.side_effect = [
        Exception("400 temperature is not supported with this model"),
        _resp("answer"),
    ]
    result = generate(MODEL, "hi", SETTINGS)
    assert result.text == "answer"
    assert result.params_dropped == ["temperature"]
    assert result.attempts == 1
    assert not result.params_adjusted
    # The retry really dropped the parameter (not just caught the error).
    assert "temperature" not in mock_comp.call_args_list[-1].kwargs


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_context_overflow_clamps_once_and_persists(mock_comp, mock_cost):
    mock_comp.side_effect = [
        Exception(
            "This model's maximum context length is 8192 tokens. However, "
            "you requested 12288 tokens (2048 in the messages, 10240 in the "
            "completion)"
        ),
        _resp("answer"),
    ]
    result = generate(MODEL, "hi", SETTINGS)
    assert result.text == "answer"
    assert result.params_adjusted is True
    assert result.max_tokens_effective == 2048  # 4096 halved

    # The clamp persists for the rest of the model's run: the next question
    # starts at the clamped budget without another error.
    mock_comp.side_effect = [_resp("answer2")]
    result2 = generate(MODEL, "hi again", SETTINGS)
    assert result2.max_tokens_effective == 2048
    assert mock_comp.call_args.kwargs["max_tokens"] == 2048


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_prompt_overflow_fails_immediately_without_retry(mock_comp, mock_cost):
    err = Exception("invalid_request_error: prompt is too long: 9001 tokens > 8192 maximum")
    mock_comp.side_effect = err
    with pytest.raises(Exception, match="prompt is too long"):
        generate(MODEL, "hi", SETTINGS)
    # No second billed request — halving the completion budget cannot fix a
    # too-long prompt.
    assert mock_comp.call_count == 1


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_empty_truncated_completion_retries_with_doubled_budget(mock_comp, mock_cost):
    mock_comp.side_effect = [
        _resp("", finish="length", out_tok=4096),
        _resp("The answer is 4.", finish="stop"),
    ]
    result = generate(MODEL, "hi", SETTINGS)
    assert result.text == "The answer is 4."
    assert result.attempts == 2
    assert mock_comp.call_args_list[1].kwargs["max_tokens"] == 8192


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_still_empty_after_doubled_retry_raises_truncated(mock_comp, mock_cost):
    mock_comp.side_effect = [
        _resp("", finish="length", out_tok=4096),
        _resp("", finish="length", out_tok=8192),
    ]
    with pytest.raises(RuntimeError, match="truncated: no content generated"):
        generate(MODEL, "hi", SETTINGS)
    assert mock_comp.call_count == 2


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_plain_empty_completion_still_raises_without_retry(mock_comp, mock_cost):
    mock_comp.side_effect = [_resp("", finish="content_filter")]
    with pytest.raises(RuntimeError, match="empty completion"):
        generate(MODEL, "hi", SETTINGS)
    assert mock_comp.call_count == 1


def test_generation_result_records_adjustments_in_to_dict():
    res = GenerationResult(
        text="x", attempts=2, params_dropped=["temperature"], params_adjusted=True, max_tokens_effective=512
    )
    d = res.to_dict()
    assert d["attempts"] == 2
    assert d["params_dropped"] == ["temperature"]
    assert d["max_tokens_effective"] == 512
    # Nothing recorded -> nothing extra in the dict.
    assert "params_dropped" not in GenerationResult(text="x").to_dict()


def test_completion_with_fallback_reports_dropped_params():
    kwargs = {"model": "openai/x", "messages": [], "max_tokens": 100, "temperature": 0.0}
    with patch("lite_bench.providers.litellm.completion") as mock_comp:
        mock_comp.side_effect = [Exception("unsupported: temperature"), _resp("ok")]
        response, dropped, eff_max = _completion_with_fallback(kwargs)
    assert dropped == ["temperature"]
    assert eff_max is None
    assert response.choices


# --- Reasoning-effort ladder -------------------------------------------------


def test_step_down_effort_ladder():
    from lite_bench.providers import _step_down_effort

    assert _step_down_effort("max") == "xhigh"
    assert _step_down_effort("xhigh") == "ultracode"
    assert _step_down_effort("high") == "medium"
    assert _step_down_effort("medium") == "low"
    assert _step_down_effort("mid") == "low"  # alias collapses first
    assert _step_down_effort("min") is None
    assert _step_down_effort("low") is None
    assert _step_down_effort("totally-unknown") is None


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_rejected_reasoning_effort_steps_down_to_accepted(mock_comp, mock_cost):
    """high rejected -> medium rejected -> low accepted; the result records
    each transition and the accepted rung persists for the model's run."""
    effort_model = ModelConfig(
        id="openai/o3-mini", name="o3", thinking_effort="max", max_tokens=1024
    )
    mock_comp.side_effect = [
        Exception("400 reasoning_effort 'high' is not supported by this model"),
        Exception("400 unrecognized reasoning_effort: medium"),
        _resp("done"),
    ]
    result = generate(effort_model, "hi", SETTINGS)
    assert result.text == "done"
    # max/xhigh/ultracode all map to the same wire value as high, so the first
    # EFFECTIVE step down is to medium.
    assert result.params_dropped == [
        "reasoning_effort:high->medium",
        "reasoning_effort:medium->low",
    ]

    # The next question starts at the persisted rung without any rejection.
    mock_comp.side_effect = [_resp("ok2")]
    result2 = generate(effort_model, "hi again", SETTINGS)
    assert result2.text == "ok2"
    assert mock_comp.call_args.kwargs["reasoning_effort"] == "low"
    assert result2.params_dropped == ["reasoning_effort:max->low"]


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_rejected_reasoning_effort_drops_after_ladder_exhausted(mock_comp, mock_cost):
    """Every rung rejected -> parameter dropped (old behavior), recorded."""
    effort_model = ModelConfig(
        id="openai/o3-mini", name="o3", thinking_effort="max", max_tokens=1024
    )
    reject = Exception("400 reasoning_effort is not supported by this model")
    mock_comp.side_effect = [reject, reject, reject, _resp("final")]
    result = generate(effort_model, "hi", SETTINGS)
    assert result.text == "final"
    assert result.params_dropped[-1] == "reasoning_effort"
    # The successful call shipped WITHOUT the parameter.
    assert "reasoning_effort" not in mock_comp.call_args_list[-1].kwargs
    # Ladder exhausted -> the empty-string marker persists so later questions
    # omit the parameter entirely instead of re-walking the ladder.
    from lite_bench import providers

    assert providers._effort_overrides.get("openai/o3-mini") == ""

    # Next question: no reasoning_effort sent, omission recorded.
    mock_comp.side_effect = [_resp("ok2")]
    result2 = generate(effort_model, "hi again", SETTINGS)
    assert result2.text == "ok2"
    assert "reasoning_effort" not in mock_comp.call_args_list[-1].kwargs
    assert result2.params_dropped == ["reasoning_effort:max->dropped"]


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_non_reasoning_param_error_skips_ladder(mock_comp, mock_cost):
    """A temperature rejection on an effort-configured model must NOT walk the
    effort ladder — the old single-drop path stays intact."""
    effort_model = ModelConfig(
        id="openai/o3-mini", name="o3", thinking_effort="high", max_tokens=1024
    )
    mock_comp.side_effect = [
        Exception("400 temperature is not supported with this model"),
        _resp("answer"),
    ]
    result = generate(effort_model, "hi", SETTINGS)
    assert result.text == "answer"
    assert result.params_dropped == ["temperature"]
    assert mock_comp.call_args_list[-1].kwargs["reasoning_effort"] == "high"


# --- Streaming + auto-continue (endpoints that kill long generations) --------


class _Chunk:
    """Minimal streaming chunk shaped like litellm's ModelResponseStream."""

    def __init__(self, content=None, finish=None, usage=None):
        delta = MagicMock()
        delta.content = content
        choice = MagicMock()
        choice.delta = delta
        choice.finish_reason = finish
        self.choices = [choice]
        self.usage = usage


def _stream(*chunks):
    return iter(chunks)


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_midstream_cut_falls_back_to_streaming_and_marks_model(mock_comp, mock_cost):
    """A buffered request dying with the server's mid-generation signature must
    retry via streaming; the model is marked stream-first for later calls."""
    cut = Exception("litellm.InternalServerError: OpenAIException - upstream error")
    usage1 = MagicMock()
    usage1.prompt_tokens = 10
    usage1.completion_tokens = 900
    usage1.completion_tokens_details.reasoning_tokens = 400
    usage2 = MagicMock()
    usage2.prompt_tokens = 12
    usage2.completion_tokens = 500
    usage2.completion_tokens_details.reasoning_tokens = 100
    # Call 1: buffered attempt dies with the cut signature.
    # Call 2: stream segment 1 cut mid-way; call 3: continuation finishes.
    seg1 = _stream(_Chunk("partial answer be"), _Chunk(usage=usage1))
    seg2 = _stream(_Chunk("cause 42."), _Chunk(finish="stop", usage=usage2))

    def fake_completion(**kwargs):
        if not kwargs.get("stream"):
            raise cut
        # First streaming call -> cut after partial content.
        if not hasattr(fake_completion, "_seg1_used"):
            fake_completion._seg1_used = True
            it = iter(seg1)

            def gen():
                yield from it
                raise Exception("An error occurred during streaming")

            return gen()
        return seg2

    mock_comp.side_effect = fake_completion
    res = generate(MODEL, "prompt", SETTINGS)
    assert "partial answer because 42." == res.text
    assert res.finish_reason == "stop"
    assert res.attempts == 2  # 1 cut segment + 1 continuation
    # input_tokens = the original prompt only (segment 0). Continuation segments
    # re-submit the accumulated context, so their prompt_tokens must NOT be
    # counted as new input (previously double-counted).
    assert res.input_tokens == 10
    assert res.output_tokens == (900 - 400) + (500 - 100)
    from lite_bench import providers

    assert "openai/gpt-4o-mini" in providers._stream_first_models


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_stream_first_model_streams_immediately_without_buffered_attempt(mock_comp, mock_cost):
    from lite_bench import providers

    providers._stream_first_models.add("openai/gpt-4o-mini")
    usage = MagicMock()
    usage.prompt_tokens = 7
    usage.completion_tokens = 20
    usage.completion_tokens_details.reasoning_tokens = 0
    mock_comp.return_value = _stream(_Chunk("hello world"), _Chunk(finish="stop", usage=usage))
    res = generate(MODEL, "prompt", SETTINGS)
    assert res.text == "hello world"
    assert res.finish_reason == "stop"
    # Only one provider call — the buffered attempt was skipped entirely.
    assert mock_comp.call_count == 1
    assert mock_comp.call_args.kwargs.get("stream") is True


# --- Credential redaction (audit 4.2) ---------------------------------------


def test_redact_secrets_catches_known_and_key_shaped_material():
    from lite_bench.providers import redact_secrets

    # Exact match: a router token need not LOOK like a key, so a pattern scan
    # alone would miss it.
    opaque = "rt-9f2c1a7b4e8d0c3a6b5f"
    assert opaque not in redact_secrets(f"Authorization: Bearer {opaque}", opaque)
    # Pattern pass: key-shaped material this module never saw (e.g. a key
    # litellm resolved from the environment by itself) is caught too.
    assert FAKE_KEY not in redact_secrets(f"boom: {FAKE_KEY}")
    assert FAKE_KEY not in redact_secrets(f"api_key={FAKE_KEY}")
    # Ordinary provider text is left alone.
    assert redact_secrets("429 rate limit exceeded") == "429 rate limit exceeded"


@patch("lite_bench.providers.litellm.completion")
def test_buffered_errors_never_render_the_api_key(mock_comp):
    """A key litellm picked up from the environment never appears in kwargs, so
    an exact-match scrub is not enough — the pattern pass must catch it before
    the exception leaves generate()."""
    mock_comp.side_effect = _raise_leaky_provider_error
    with pytest.raises(Exception) as excinfo:
        generate(MODEL, "hi", SETTINGS)
    assert FAKE_KEY not in str(excinfo.value)
    assert "[REDACTED]" in str(excinfo.value)


@patch("lite_bench.providers.litellm.completion")
def test_streaming_errors_never_render_the_api_key(mock_comp):
    """The streaming path bypasses _completion_with_fallback entirely, so it
    needs its own scrub at the boundary (and must not leave the original,
    key-bearing exception hanging off as __context__)."""
    from lite_bench import providers

    providers._stream_first_models.add("openai/gpt-4o-mini")
    mock_comp.side_effect = _raise_leaky_provider_error
    with pytest.raises(Exception) as excinfo:
        generate(MODEL, "hi", SETTINGS)
    assert FAKE_KEY not in str(excinfo.value)
    assert "[REDACTED]" in str(excinfo.value)
    # The unredacted original is still linked as __context__ (the interpreter
    # does that on any raise inside an except block), so the re-raise MUST
    # suppress it — otherwise every traceback renders the key after it.
    assert excinfo.value.__suppress_context__ is True


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_non_cut_errors_are_not_treated_as_midstream_cuts(mock_comp, mock_cost):
    """A plain rate-limit error must propagate to the engine's retry loop —
    the streaming fallback is only for mid-generation kills."""
    mock_comp.side_effect = Exception("litellm.RateLimitError: 429 rate limit")
    with pytest.raises(Exception, match="429"):
        generate(MODEL, "prompt", SETTINGS)


@patch("lite_bench.providers.litellm.completion_cost", side_effect=Exception("no cost"))
@patch("lite_bench.providers.litellm.completion")
def test_stream_exhausted_continuations_reports_truncation(mock_comp, mock_cost):
    """When every continuation is cut and the budget runs out, the result is
    marked finish_reason=length (is_truncated) rather than silently wrong."""
    from lite_bench import providers

    providers._stream_first_models.add("openai/gpt-4o-mini")
    calls = {"n": 0}

    def fake_completion(**kwargs):
        calls["n"] += 1
        it = iter(_stream(_Chunk(f"seg{calls['n']} ")))

        def gen():
            yield from it
            raise Exception("upstream error")

        return gen()

    mock_comp.side_effect = fake_completion
    res = generate(MODEL, "prompt", SETTINGS)
    # 1 initial + 3 continuations, then the continuation limit stops the loop.
    assert calls["n"] == 4
    assert res.text.startswith("seg1")
    assert "seg4" in res.text
    assert res.attempts == 4
