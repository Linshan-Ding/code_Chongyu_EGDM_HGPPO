"""Crash/retry identity, cross-batch isolation and read-only quota gating."""
import time

import pytest

from rhca.llm import CallFailed, LiveClient, provider, sealed_call
from rhca.llm import codex
from rhca.llm.quota import summarize
from rhca.study.runner import Stage, StudyError
from rhca.config import raw
from rhca.util import json_digest, read_json, write_json
from tests.test_codex import codex_provider, events


def test_paused_queue_resumes_same_physical_attempt_and_distinguishes_runs(tmp_path, monkeypatch):
    queue = tmp_path / "queue"
    monkeypatch.setenv("RHCA_CODEX_QUEUE", str(queue))
    write_json(queue / "control.json", {"paused": True, "heartbeat": time.time()})
    client = LiveClient(codex_provider(), batch_id="new-formal-batch")
    def call(seed):
        return sealed_call(tmp_path / str(seed), client, "design", "JSON", {}, 100,
                           context={"method": "pce", "seed": seed, "call": "round-1"})
    with pytest.raises(CallFailed, match="paused"):
        call(1)
    with pytest.raises(CallFailed, match="paused"):
        call(1)
    requests = list(queue.glob("*/request.json"))
    assert len(requests) == 1
    assert len(list((tmp_path / "1").glob("attempt-*.json"))) == 1
    request = read_json(requests[0])
    monkeypatch.setattr(codex, "_chat", lambda p, m, n: codex._decode(events(), '{"answer":"{}"}', p, n, 1))
    result = codex.execute(request["packet"])
    write_json(requests[0].with_name("response.json"), {"sha256": request["sha256"], "result": result})
    answer, _, charge = call(1)
    assert answer == "{}" and charge["unknown_output_tokens"] == 0 and charge["attempts"] == 1
    with pytest.raises(CallFailed):
        call(2)
    assert len(list(queue.glob("*/request.json"))) == 2
    response = read_json(tmp_path / "1/response.json")
    response["receipt"]["batch_id"] = "old-probe"
    write_json(tmp_path / "1/response.json", response)
    with pytest.raises(ValueError, match="another batch"):
        call(1)


def test_error_response_new_attempt_preserves_reported_usage(tmp_path, monkeypatch):
    client = LiveClient(codex_provider())
    count = []
    def reply(p, messages, max_tokens):
        count.append(1)
        if len(count) == 1:
            raise codex.LLMError("transport failed", usage={"completion_tokens": 55})
        return codex._decode(events(), '{"answer":"{}"}', p, max_tokens, 1)
    monkeypatch.setattr(codex, "_chat", reply)
    args = (tmp_path / "call", client, "design", "JSON", {}, 100)
    with pytest.raises(CallFailed):
        sealed_call(*args)
    _, _, charge = sealed_call(*args)
    assert charge["attempts"] == 2 and charge["unknown_output_tokens"] == 55


def test_cached_completed_run_cannot_bypass_current_model(tmp_path):
    stage = Stage("confirmatory", tmp_path, "fixed-namespace", raw("study.yaml"))
    entry = stage.method("pce")
    write_json(stage.directory("pce", 0) / "run.json", {
        "method": "pce", "seed": stage.seed("pce", 0), "settings": entry["settings"],
        "budget": entry["budget"], "client": {"source": "provider", "model": "deepseek"}})
    write_json(stage.directory("pce", 0) / "result.json", {"program": "old"})
    with pytest.raises(StudyError, match="registered model"):
        stage.results()


def test_quota_unknown_or_exhausted_never_allows_inference():
    def state(percent):
        return {"rateLimitsByLimitId": {"codex": {"primary": {"usedPercent": percent, "resetsAt": 42}}}}
    assert summarize(state(99))["allowed"]
    assert not summarize(state(100))["allowed"]
    assert not summarize(state(None))["allowed"]
    with pytest.raises(codex.LLMError, match="unavailable"):
        summarize({"rateLimits": {"primary": None}})
