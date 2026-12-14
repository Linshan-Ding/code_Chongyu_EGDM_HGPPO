"""The checks before a stage, with a local stand-in for the provider: nothing leaves the machine."""

import hashlib
import json
import random
import threading

from rhca.llm import calls as calls_module
from rhca.search import stubs
from rhca.study import preflight, runner
from tests.test_study_pipeline import small_panel
from tests.test_llm import legacy_provider

KEY = "0123abcd-" + "4567-89ef-0123-456789abcdef"  # the form of a key, not a key


def local_provider(monkeypatch, tmp_path, outcomes):
    """Answer every request with the offline responders; ``outcomes`` counts the requests."""
    key = tmp_path / "key"
    key.write_text(KEY + "\n", encoding="utf8")
    monkeypatch.setenv("DEEPSEEK_KEY_FILE", str(key))
    monkeypatch.setattr(preflight, "provider", legacy_provider)
    monkeypatch.setattr(runner, "panel", small_panel)
    monkeypatch.setattr(preflight, "probe", lambda p: {
        "catalog": {"name": "DeepSeek-V4.1-Flash"}, "seconds": 2.0, "completion_tokens": 30, "reasoning_tokens": 20})
    table, local = stubs.responders(), threading.local()
    original = calls_module.LiveClient.complete

    def complete(self, directory, request):
        local.role = request["role"]
        return original(self, directory, request)

    def chat(p, messages, max_tokens, *, opener=None):
        outcomes.append(local.role)
        rng = random.Random(hashlib.sha256(messages[-1]["content"].encode()).digest())
        answer = table[local.role](json.loads(messages[-1]["content"]), rng)
        usage = {"prompt_tokens": 9000, "prompt_cache_hit_tokens": 8000, "completion_tokens": 5000,
                 "completion_tokens_details": {"reasoning_tokens": 4000}}
        receipt = {**p.public(), "returned_model": "deepseek-flash", "request_id": "local", "created": 0,
                   "finish_reason": "stop", "usage": usage, "reasoning_characters": 0, "seconds": 3.0,
                   "seconds_to_first_token": 1.0}
        return json.dumps(answer), receipt

    monkeypatch.setattr(calls_module.LiveClient, "complete", complete)
    monkeypatch.setattr(calls_module, "chat", chat)


def test_online_checks_run_one_round_of_the_main_method_afresh(tmp_path, monkeypatch):
    requests = []
    local_provider(monkeypatch, tmp_path, requests)
    root = tmp_path / "preflight"
    record = preflight.preflight(str(root), workers=1)
    checks = {row["check"]: row for row in record["checks"]}
    for name in ("python", "file locks", "authentication", "minimal request", "one round of the main method"):
        assert checks[name]["ok"], checks[name]
    assert "DeepSeek-V4.1-Flash" in checks["minimal request"]["detail"]
    assert record["calls"] and len(record["calls"]) == len(requests) <= 3
    assert {call["role"] for call in record["calls"]} >= {"diagnosis", "design"}
    assert all(call["finish_reason"] == "stop" and call["completion_tokens"] == 5000
               and call["cached_prompt_tokens"] == 8000 and call["attempts"] == 1 for call in record["calls"])
    assert json.loads((root / "preflight.json").read_text(encoding="utf8"))["calls"] == record["calls"]
    assert KEY not in (root / "preflight.json").read_text(encoding="utf8")
    # A second preflight asks again instead of reusing the sealed answers of the first.
    first = len(requests)
    preflight.preflight(str(root), workers=1)
    assert len(requests) == 2 * first
    assert len(list((root / "design" / "preflight").iterdir())) == 2


def test_a_bad_key_file_stops_the_online_checks_before_any_request(tmp_path, monkeypatch):
    requests = []
    local_provider(monkeypatch, tmp_path, requests)
    (tmp_path / "key").write_text("key: " + KEY + "\n", encoding="utf8")
    record = preflight.preflight(str(tmp_path / "preflight"), workers=1)
    checks = {row["check"]: row for row in record["checks"]}
    assert not checks["authentication"]["ok"] and "Expected exactly one API key" in checks["authentication"]["detail"]
    assert KEY not in checks["authentication"]["detail"]
    assert "minimal request" not in checks and not record["passed"] and requests == []
