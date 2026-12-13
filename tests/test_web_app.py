"""Unit and HTTP integration tests for web_app.py and lite_bench.web."""

from __future__ import annotations

import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

import web_app
from lite_bench.config import BenchmarkConfig, Config, ModelConfig, Settings
from lite_bench.web import runtime, utils


@pytest.fixture
def live_server(tmp_path, monkeypatch):
    """Spin up DashboardRequestHandler on an ephemeral localhost port."""
    custom_file = tmp_path / "custom_models.json"
    custom_file.write_text("[]", encoding="utf-8")
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "models:\n"
        "  - id: openai/gpt-4o\n"
        "    name: GPT-4o\n"
        "    api_key_env: OPENAI_API_KEY\n"
        "benchmarks:\n"
        "  math_500:\n"
        "    enabled: true\n"
        "    dataset: HuggingFaceH4/MATH-500\n"
        "    num_samples: 5\n"
        "categories:\n"
        "  math:\n"
        "    benchmarks:\n"
        "      - math_500\n"
        "settings:\n"
        "  results_dir: results\n"
        "  charts_dir: charts\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(utils, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(utils, "CUSTOM_MODELS_FILE", custom_file)
    monkeypatch.setattr(utils, "CONFIG_FILE", cfg_file)
    utils.set_bound_host("127.0.0.1")

    server = ThreadingHTTPServer(("127.0.0.1", 0), web_app.DashboardRequestHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], custom_file, cfg_file
    finally:
        server.shutdown()
        server.server_close()


def _request(
    port: int,
    method: str,
    path: str,
    body: dict | str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = dict(headers or {})
    raw_body: bytes | None = None
    if body is not None:
        if isinstance(body, dict):
            raw_body = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        else:
            raw_body = body.encode("utf-8")
    conn.request(method, path, body=raw_body, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read()
    resp_headers = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, resp_headers, data


def test_web_app_facade_reexports():
    expected = (
        "DashboardEngine",
        "DashboardRequestHandler",
        "EngineCallbacksBridge",
        "QuestionStatus",
        "LiveModelState",
        "RecorderService",
        "ENGINE",
        "RECORDER",
        "main",
        "load_custom_models",
        "save_custom_models",
        "host_header_allowed",
        "is_same_origin",
        "CSP",
    )
    missing = [name for name in expected if not hasattr(web_app, name)]
    assert not missing


def test_web_modules_under_500_loc():
    root = Path(web_app.__file__).resolve().parent
    files = [root / "web_app.py", *(root / "lite_bench" / "web").glob("*.py")]
    for f in files:
        lines = len(f.read_text(encoding="utf-8").splitlines())
        assert lines < 500, f"{f.name} has {lines} lines (must be < 500)"


@pytest.mark.parametrize("route", ["/", "/index.html", "/visualizer", "/inspector", "/recorder"])
def test_html_pages_serve_with_security_headers(live_server, route):
    port, _, _ = live_server
    status, hdrs, body = _request(port, "GET", route)
    assert status == 200
    assert hdrs.get("x-frame-options") == "DENY"
    assert hdrs.get("x-content-type-options") == "nosniff"
    assert "frame-ancestors 'none'" in hdrs.get("content-security-policy", "")
    assert b"<!DOCTYPE html>" in body


def test_path_traversal_blocked(live_server):
    port, _, _ = live_server
    for path in ("/charts/../../config.yaml", "/../../config.yaml", "/../web_app.py"):
        status, _, _ = _request(port, "GET", path)
        assert status == 404


def test_host_header_validation():
    utils.set_bound_host("127.0.0.1")
    assert utils.host_header_allowed("127.0.0.1:8000") is True
    assert utils.host_header_allowed("localhost:8000") is True
    assert utils.host_header_allowed("[::1]:8000") is True
    assert utils.host_header_allowed("192.168.1.42:8000") is True
    assert utils.host_header_allowed("127.evil.com:8000") is False
    assert utils.host_header_allowed("evil.com") is False
    assert utils.host_header_allowed("") is False


def test_http_rejects_disallowed_host_and_csrf(live_server):
    port, _, _ = live_server

    status, _, _ = _request(port, "GET", "/api/status", headers={"Host": "evil.com"})
    assert status == 403

    status, _, _ = _request(
        port,
        "POST",
        "/api/stop",
        body="{}",
        headers={"Content-Type": "text/plain"},
    )
    assert status == 415

    status, _, _ = _request(
        port,
        "POST",
        "/api/stop",
        body={},
        headers={"Content-Type": "application/json", "Origin": "https://evil.com"},
    )
    assert status == 403

    status, _, _ = _request(
        port,
        "POST",
        "/api/stop",
        body="not-json",
        headers={"Content-Type": "application/json"},
    )
    assert status == 400

    status, _, _ = _request(
        port,
        "POST",
        "/api/stop",
        body="[]",
        headers={"Content-Type": "application/json"},
    )
    assert status == 400


def test_custom_models_add_and_delete(live_server):
    port, _, _ = live_server

    # Valid add with api_base + api_key_env (verifies `re` is not shadowed!)
    status, _, data = _request(
        port,
        "POST",
        "/api/custom-models",
        body={
            "action": "add",
            "id": "lm_studio/qwen-test",
            "name": "Qwen Test",
            "api_base": "http://localhost:1234/v1",
            "api_key_env": "MY_CUSTOM_KEY",
        },
    )
    assert status == 200
    parsed = json.loads(data)
    assert parsed["status"] == "added"
    assert len(parsed["models"]) == 1
    assert parsed["models"][0]["api_key_env"] == "MY_CUSTOM_KEY"

    # Invalid api_key_env rejected cleanly
    status, _, data = _request(
        port,
        "POST",
        "/api/custom-models",
        body={
            "action": "add",
            "id": "openai/bad",
            "api_key_env": "BAD-KEY!",
        },
    )
    assert status == 400

    # Invalid api_base scheme rejected cleanly
    status, _, _ = _request(
        port,
        "POST",
        "/api/custom-models",
        body={"action": "add", "id": "openai/bad2", "api_base": "file:///etc/passwd"},
    )
    assert status == 400

    # Delete
    status, _, data = _request(
        port,
        "POST",
        "/api/custom-models",
        body={"action": "delete", "id": "lm_studio/qwen-test"},
    )
    assert status == 200
    assert json.loads(data)["models"] == []


def test_endpoint_registry_allowlist_enforced(live_server):
    port, _, _ = live_server

    # Reject unknown api_base on /api/speed-test
    status, _, data = _request(
        port,
        "POST",
        "/api/speed-test",
        body={"model": "openai/gpt-4o", "api_base": "https://attacker.example/v1"},
    )
    assert status == 400
    assert "registry" in json.loads(data)["error"]

    # Reject unknown api_key_env on /api/speed-test
    status, _, data = _request(
        port,
        "POST",
        "/api/speed-test",
        body={"model": "openai/gpt-4o", "api_key_env": "SECRET_NONREG_KEY"},
    )
    assert status == 400
    assert "registry" in json.loads(data)["error"]

    # Reject unknown api_base on /api/verifier/check
    status, _, _ = _request(
        port,
        "POST",
        "/api/verifier/check",
        body={"model": "openai/gpt-4o", "api_base": "https://attacker.example/v1"},
    )
    assert status == 400

    # Reject unknown api_base on /api/verifier/update (F402 fix check)
    status, _, data = _request(
        port,
        "POST",
        "/api/verifier/update",
        body={"primary_api_base": "https://attacker.example/v1"},
    )
    assert status == 400
    assert "primary_api_base" in json.loads(data)["error"]

    # Allowed server-registered api_key_env works on /api/speed-test
    with patch("lite_bench.web.routes_post.measure_model_speed") as mock_speed:
        from dataclasses import dataclass

        @dataclass
        class _Res:
            ok: bool = True
            tokens_per_second: float = 42.0

        mock_speed.return_value = _Res()
        status, _, data = _request(
            port,
            "POST",
            "/api/speed-test",
            body={"model": "openai/gpt-4o", "api_key_env": "OPENAI_API_KEY"},
        )
        assert status == 200
        assert json.loads(data)["ok"] is True


def test_dashboard_engine_build_run_config_and_callbacks(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "CUSTOM_MODELS_FILE", tmp_path / "missing_custom.json")
    cfg = Config(
        models=[
            ModelConfig(
                id="openai/gpt-4o",
                name="GPT-4o",
                api_base="https://api.example.com/v1",
                api_key_env="OPENAI_API_KEY",
            )
        ],
        benchmarks={"math_500": BenchmarkConfig(name="math_500", enabled=True, num_samples=10)},
        settings=Settings(results_dir=str(tmp_path / "results")),
    )
    eng = web_app.DashboardEngine()

    # Client-supplied api_base/api_key_env are ignored in favor of server registry
    models, benchmarks, cfg_run, _unsafe, mode = eng._build_run_config(
        {
            "models": [
                {
                    "id": "openai/gpt-4o",
                    "name": "GPT-4o",
                    "api_base": "https://evil.example/v1",
                    "api_key_env": "AWS_SECRET",
                }
            ],
            "benchmarks": ["math_500"],
            "mode": "fresh",
        },
        cfg,
    )
    assert mode == "fresh"
    assert models[0].api_base == "https://api.example.com/v1"
    assert models[0].api_key_env == "OPENAI_API_KEY"
    assert "math_500" in benchmarks
    assert cfg_run.settings.seed == cfg.settings.seed

    # Validation errors
    with pytest.raises(ValueError, match="thinking_effort"):
        eng._build_run_config(
            {"models": [{"id": "openai/gpt-4o", "thinking_effort": "bogus"}]}, cfg
        )
    with pytest.raises(ValueError, match="Unknown settings"):
        eng._build_run_config(
            {"models": [{"id": "openai/gpt-4o"}], "settings": {"bad_key": 1}}, cfg
        )

    # Callbacks lifecycle and status snapshot
    eng.states["GPT-4o"] = web_app.LiveModelState(id="openai/gpt-4o", name="GPT-4o")
    cb = web_app.EngineCallbacksBridge(eng)
    cb.on_benchmark_start("GPT-4o", "math_500", 2)
    cb.on_question_start("GPT-4o", "math_500", 0, 2)
    assert eng.get_status_dict()["models"]["GPT-4o"]["phase"] == "prefill"
    cb.on_token("GPT-4o", "thought", is_reasoning=True)
    cb.on_token("GPT-4o", "42", is_reasoning=False)
    st = eng.get_status_dict()["models"]["GPT-4o"]
    assert st["phase"] == "generating"
    assert st["stream"]["reasoning"] == "thought"
    assert st["stream"]["text"] == "42"
    cb.on_question_done(
        "GPT-4o",
        "math_500",
        {"question_id": 0, "status": "success", "score": 1.0, "response": "42"},
    )
    cb.on_model_done("GPT-4o", "completed")
    assert eng.get_status_dict()["models"]["GPT-4o"]["phase"] == "done"
    assert runtime.ENGINE is web_app.ENGINE
