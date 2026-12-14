"""Subscription isolation, actual usage, refusal paths and cluster queue integrity."""

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import time

import pytest

from rhca.llm import LLMError, LiveClient, ReplayClient, provider, sealed_call
from rhca.llm import codex
from rhca.util import read_json, write_json


def codex_provider(**overrides):
    return provider(**{**dict(backend="codex-exec", endpoint="codex://chatgpt",
                              models_endpoint="codex://model-catalog", model="gpt-6.2-sol",
                              catalog_name=r"GPT-6\.2[- ]Sol", returned_model=r"gpt-6\.2-sol",
                              reasoning_effort="high", service_tier="standard"), **overrides})


def events(output=30):
    return "\n".join(json.dumps(row) for row in [
        {"type": "thread.started", "thread_id": "test-thread"},
        {"type": "item.completed", "item": {"type": "reasoning", "text": "not retained"}},
        {"type": "turn.completed", "usage": {"input_tokens": 150, "cached_input_tokens": 100,
                                               "output_tokens": output, "reasoning_output_tokens": 20}},
    ])


def test_subscription_command_and_environment_cannot_select_api_billing(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "api-key-placeholder")
    monkeypatch.setenv("CODEX_API_KEY", "api-key-placeholder")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://invalid.example")
    monkeypatch.setattr(codex, "_binary", lambda: "codex")
    command = codex._command(codex_provider(), tmp_path, tmp_path / "i", tmp_path / "s", tmp_path / "a")
    assert command[command.index("--model") + 1] == "gpt-6.2-sol"
    assert 'model_reasoning_effort="high"' in command and 'forced_login_method="chatgpt"' in command
    assert "--ignore-user-config" in command and "features.shell_tool=false" in command
    assert 'model_providers.rhca-chatgpt.supports_websockets=false' in command
    assert not any("service_tier" in value for value in command)  # Standard, no saved priority tier
    assert not {"OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"} & codex._environment().keys()


def test_api_key_signin_is_rejected(monkeypatch):
    monkeypatch.setattr(codex, "_binary", lambda: "codex")
    monkeypatch.setattr(codex, "_run", lambda *a, **kw: subprocess.CompletedProcess([], 0, "", "Logged in using an API key"))
    with pytest.raises(LLMError, match="API-key authentication") as exc:
        codex._auth()
    assert exc.value.sent is False


def test_codex_usage_is_preserved_and_reasoning_is_not_recorded():
    answer, receipt = codex._decode(events(), '{"answer":"{\\"ok\\":true}"}', codex_provider(), 100, 1.2)
    assert json.loads(answer) == {"ok": True}
    assert receipt["usage"]["completion_tokens"] == 30
    assert receipt["usage"]["completion_tokens_details"]["reasoning_tokens"] == 20
    assert receipt["authentication"] == "chatgpt" and receipt["service_tier"] == "standard"
    assert receipt["token_limit_enforced_by_provider"] is False
    assert "not retained" not in json.dumps(receipt)


def test_excess_output_is_rejected_without_hiding_actual_usage():
    with pytest.raises(LLMError, match="token budget") as exc:
        codex._decode(events(130), '{"answer":"{}"}', codex_provider(), 100, 1)
    assert exc.value.usage["completion_tokens"] == 130
    assert not exc.value.transient


@pytest.mark.parametrize("extra", [
    {"type": "error", "message": "usage limit reached"},
    {"type": "item.started", "item": {"type": "command_execution"}},
])
def test_transport_errors_or_tools_fail_closed(extra):
    with pytest.raises(LLMError, match="tools or reported transport errors"):
        codex._decode(events() + "\n" + json.dumps(extra), '{"answer":"{}"}', codex_provider(), 100, 1)


def test_codex_response_seals_and_replays_without_another_call(tmp_path, monkeypatch):
    calls = []
    monkeypatch.delenv("RHCA_CODEX_QUEUE", raising=False)
    def reply(p, messages, max_tokens):
        calls.append(messages)
        return codex._decode(events(), '{"answer":"{}"}', p, max_tokens, 1)
    monkeypatch.setattr(codex, "_chat", reply)
    client = LiveClient(codex_provider())
    first = sealed_call(tmp_path / "call", client, "design", "Return JSON", {}, 100)
    second = sealed_call(tmp_path / "call", ReplayClient(client.identity()), "design", "Return JSON", {}, 100)
    assert first == second and len(calls) == 1
    assert first[2]["unknown_output_tokens_is_upper_bound"]


def test_cluster_queue_checks_request_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("RHCA_CODEX_QUEUE", str(tmp_path))
    with ThreadPoolExecutor() as pool:
        future = pool.submit(codex.dispatch, codex_provider(timeout_seconds=5), "auth")
        deadline = time.monotonic() + 3
        paths = []
        while not paths and time.monotonic() < deadline:
            paths = list(tmp_path.glob("*/request.json"))
            time.sleep(0.01)
        assert paths
        request = read_json(paths[0])
        assert "API_KEY" not in json.dumps(request)
        write_json(paths[0].with_name("response.json"), {"sha256": "wrong-request", "result": "ok"})
        with pytest.raises(LLMError, match="does not match"):
            future.result()
