from __future__ import annotations

from lite_bench.benchmarks import TauBenchBenchmark
from lite_bench.config import BenchmarkConfig, Settings


def test_tau_bench_function_and_argument_matching():
    cfg = BenchmarkConfig(name="tau_bench", enabled=True, dataset="amityco/tau-bench", num_samples=5)
    settings = Settings()
    bench = TauBenchBenchmark(cfg, settings)

    question = {
        "answer": [
            {
                "tool_calls": [
                    {
                        "function": {
                            "name": "cancel_order",
                            "arguments": {"order_id": "12345", "reason": "user_request"},
                        }
                    }
                ]
            }
        ]
    }

    # Match name AND arguments -> 1.0
    correct_resp = '{"name": "cancel_order", "arguments": {"order_id": "12345", "reason": "user_request"}}'
    assert bench.evaluate(question, correct_resp) == 1.0

    # Match name but WRONG argument -> 0.0
    wrong_arg_resp = '{"name": "cancel_order", "arguments": {"order_id": "99999", "reason": "user_request"}}'
    assert bench.evaluate(question, wrong_arg_resp) == 0.0

    # Match name but missing argument -> 0.0
    missing_arg_resp = '{"name": "cancel_order", "arguments": {"order_id": "12345"}}'
    assert bench.evaluate(question, missing_arg_resp) == 0.0


def test_tau_bench_malformed_arguments_are_not_awarded():
    """Invalid tool arguments must never score, even against zero-arg golds.

    Regression: a non-dict / unparseable `arguments` value used to fall back
    to {}, which awarded 1.0 whenever the gold tool expected no arguments.
    """
    cfg = BenchmarkConfig(name="tau_bench", enabled=True, dataset="amityco/tau-bench", num_samples=5)
    settings = Settings()
    bench = TauBenchBenchmark(cfg, settings)

    zero_arg_question = {
        "answer": [
            {"tool_calls": [{"function": {"name": "get_user", "arguments": {}}}]}
        ]
    }

    # A genuinely valid zero-argument call still scores.
    valid_resp = '{"name": "get_user", "arguments": {}}'
    assert bench.evaluate(zero_arg_question, valid_resp) == 1.0

    # Unparseable arguments JSON is an invalid tool call -> 0.0
    bad_json_resp = '{"name": "get_user", "arguments": "{invalid json"}'
    assert bench.evaluate(zero_arg_question, bad_json_resp) == 0.0

    # Non-dict arguments -> 0.0
    list_args_resp = '{"name": "get_user", "arguments": [1, 2, 3]}'
    assert bench.evaluate(zero_arg_question, list_args_resp) == 0.0
    int_args_resp = '{"name": "get_user", "arguments": 42}'
    assert bench.evaluate(zero_arg_question, int_args_resp) == 0.0
    null_args_resp = '{"name": "get_user", "arguments": null}'
    assert bench.evaluate(zero_arg_question, null_args_resp) == 0.0
