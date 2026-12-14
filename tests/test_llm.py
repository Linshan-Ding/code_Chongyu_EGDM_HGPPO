"""Language-model layer against a local server: streaming, receipts, sealing, retries, replay."""

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from rhca.llm import (
    CallFailed,
    LLMError,
    LiveClient,
    ReplayClient,
    StubClient,
    chat,
    model_info,
    parse_reply,
    provider,
    read_key,
    sealed_call,
)
from rhca.llm.transport import probe, usage_counts
from rhca.util import read_json

KEY = "sk-" + "test0123456789abcdef"
UUID_KEY = "0123abcd-" + "4567-89ef-0123-456789abcdef"  # keys without the sk- prefix are accepted


class Server:
    """A scripted chat-completions endpoint. ``script`` lists one behaviour per request."""

    def __init__(self):
        self.script, self.requests = [], []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                body = json.dumps({"data": [{"id": "deepseek-flash", "name": "DeepSeek-V4.1-Flash"}]})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body.encode())

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append((dict(self.headers), payload))
                behaviour = server.script.pop(0) if server.script else "ok"
                if isinstance(behaviour, int):
                    self.send_response(behaviour)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                answer = behaviour if isinstance(behaviour, dict) else {"content": '{"ok": true}'}
                text = answer.get("content", "")
                chunks = [
                    {"id": "req-1", "model": "deepseek-flash", "created": 1,
                     "choices": [{"delta": {"reasoning_content": "thinking "}, "finish_reason": None}],
                     "usage": None},
                    {"id": "req-1", "model": "deepseek-flash",
                     "choices": [{"delta": {"content": text[: len(text) // 2]}, "finish_reason": None}]},
                    {"id": "req-1", "model": answer.get("model", "deepseek-flash"),
                     "choices": [{"delta": {"content": text[len(text) // 2:]}, "finish_reason": None}]},
                ]
                final = {"id": "req-1", "model": answer.get("model", "deepseek-flash"),
                         "choices": [{"delta": {}, "finish_reason": answer.get("finish", "stop")}],
                         "usage": answer.get("usage", {
                             "prompt_tokens": 120, "prompt_cache_hit_tokens": 100,
                             "prompt_cache_miss_tokens": 20, "completion_tokens": 50,
                             "completion_tokens_details": {"reasoning_tokens": 30}})}
                self.wfile.write(b": keep-alive\n\n")
                for chunk in chunks:
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                if behaviour == "cut":
                    return
                self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"


@pytest.fixture()
def server():
    s = Server()
    yield s
    s.httpd.shutdown()


@pytest.fixture()
def local(server, tmp_path, monkeypatch):
    key_file = tmp_path / "key.txt"
    key_file.write_text(f"{KEY}\n", encoding="utf8")
    monkeypatch.setenv("DEEPSEEK_KEY_FILE", str(key_file))
    p = legacy_provider(endpoint=server.url + "/chat/completions", models_endpoint=server.url + "/models",
                 retry_seconds=(0, 0))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return p, opener


MESSAGES = [{"role": "system", "content": "Answer in JSON."}, {"role": "user", "content": "{}"}]


def legacy_provider(**overrides):
    return provider(**{**dict(backend="chat-completions", model="deepseek-flash", reasoning_effort="max",
                            catalog_name=r"DeepSeek-V4\.1-Flash(?:-\d{4,8})?",
                            returned_model=r"deepseek-(?:flash|v4\.1-flash)(?:-\d{4,8})?", attempts=6),
                       **overrides})


def test_default_provider_is_deepseek_v41_flash_high():
    p = provider()
    assert (p.backend, p.endpoint, p.model, p.thinking, p.reasoning_effort) == (
        "chat-completions", "https://api.deepseek.com/chat/completions", "deepseek-flash", "enabled", "high")
    assert p.timeout_seconds == 3600 and p.key_file_variable == "DEEPSEEK_KEY_FILE"
    assert p.attempts == 1


def test_streamed_request_and_receipt(server, local):
    p, opener = local
    answer, receipt = chat(p, MESSAGES, 4000, opener=opener)
    headers, payload = server.requests[0]
    assert json.loads(answer) == {"ok": True}
    assert headers["Authorization"] == "Bearer " + KEY
    assert payload["model"] == "deepseek-flash" and payload["stream"] is True
    assert payload["thinking"] == {"type": "enabled"} and payload["reasoning_effort"] == "max"
    assert payload["max_tokens"] == 4000 and payload["response_format"] == {"type": "json_object"}
    assert "temperature" not in payload  # it has no effect in thinking mode
    assert receipt["finish_reason"] == "stop" and receipt["reasoning_characters"] == 9
    assert usage_counts(receipt, 4000) == {
        "completion_tokens": 50, "reasoning_tokens": 30, "content_tokens": 20,
        "prompt_tokens": 120, "cached_prompt_tokens": 100}
    assert KEY not in json.dumps(receipt)
    assert model_info(p, opener=opener)["name"] == "DeepSeek-V4.1-Flash"
    report = probe(p, opener=opener)
    assert report["catalog"]["id"] == "deepseek-flash" and report["content_tokens"] == 20


@pytest.mark.parametrize(("field", "value"), [("batch_id", "other"), ("logical_request_hash", "other"),
                                             ("reasoning_effort", "max"), ("returned_model", "deepseek-v4-pro")])
def test_formal_flash_receipt_rejects_other_identity(tmp_path, server, local, field, value):
    from dataclasses import replace
    from rhca.util import write_json
    p, opener = local
    client = LiveClient(replace(p, reasoning_effort="high"), opener=opener, batch_id="fresh-flash")
    directory = tmp_path / "formal"
    args = ("design", "Return JSON", {}, 200)
    result = sealed_call(directory, client, *args)
    replay = ReplayClient(client.identity())
    assert sealed_call(directory, replay, *args) == result
    assert server.requests[0][1]["reasoning_effort"] == "high"
    response = read_json(directory / "response.json")
    response["receipt"][field] = value
    write_json(directory / "response.json", response)
    with pytest.raises(ValueError, match="receipt"):
        sealed_call(directory, replay, *args)
    assert len(server.requests) == 1


def test_transport_errors_are_classified(server, local):
    p, opener = local
    server.script = [401, 503, 429, "cut", {"model": "another-model"},
                     {"finish": "insufficient_system_resource"}]
    with pytest.raises(LLMError) as rejected:
        chat(p, MESSAGES, 100, opener=opener)
    assert not rejected.value.sent and not rejected.value.transient
    for _ in range(2):  # an error status comes instead of a stream: nothing was generated
        with pytest.raises(LLMError) as busy:
            chat(p, MESSAGES, 100, opener=opener)
        assert not busy.value.sent and busy.value.transient
    with pytest.raises(LLMError) as cut:
        chat(p, MESSAGES, 100, opener=opener)
    assert cut.value.sent and cut.value.transient
    with pytest.raises(LLMError, match="served model"):
        chat(p, MESSAGES, 100, opener=opener)
    with pytest.raises(LLMError, match="ended the answer early") as ended:
        chat(p, MESSAGES, 100, opener=opener)
    assert ended.value.sent and ended.value.transient and ended.value.usage["completion_tokens"] == 50


def test_key_file_is_required(tmp_path, monkeypatch):
    p = provider()
    monkeypatch.delenv("DEEPSEEK_KEY_FILE", raising=False)
    with pytest.raises(LLMError, match="DEEPSEEK_KEY_FILE"):
        read_key(p)
    path = tmp_path / "keys.txt"
    monkeypatch.setenv("DEEPSEEK_KEY_FILE", str(path))
    for text in (f"{KEY}\n{KEY}x\n", f"my key: {KEY}\n", "short-key\n", f"KEY={KEY}", ""):
        path.write_text(text, encoding="utf8")
        with pytest.raises(LLMError, match="exactly one") as error:
            read_key(p)
        assert KEY not in str(error.value)
    for key in (KEY, UUID_KEY):
        path.write_bytes(b"\xef\xbb\xbf" + key.encode() + b"\r\n")
        assert read_key(p) == key


def test_sealed_call_is_asked_once_and_replayed(server, local, tmp_path):
    p, opener = local
    client = LiveClient(p, opener=opener, pause=lambda s: None)
    directory = tmp_path / "calls" / "0001-design"
    answer, finish, charge = sealed_call(directory, client, "design", "system", {"a": 1}, 4000,
                                         context={"run": "r1", "round": 1})
    assert (json.loads(answer), finish) == ({"ok": True}, "stop")
    assert charge["output_tokens_charged"] == 50 and charge["attempts"] == 1
    assert charge["reasoning_tokens"] == 30 and charge["content_tokens"] == 20
    again = sealed_call(directory, client, "design", "system", {"a": 1}, 4000,
                        context={"run": "r1", "round": 1})
    assert again == (answer, finish, charge) and len(server.requests) == 1
    replayed = sealed_call(directory, ReplayClient(client.identity()), "design", "system", {"a": 1},
                           4000, context={"run": "r1", "round": 1})
    assert replayed == (answer, finish, charge)
    with pytest.raises(ValueError, match="Immutable"):  # another packet in the same place
        sealed_call(directory, client, "design", "system", {"a": 2}, 4000,
                    context={"run": "r1", "round": 1})
    with pytest.raises(CallFailed):
        sealed_call(tmp_path / "calls" / "0002-design", ReplayClient(client.identity()), "design",
                    "system", {"a": 1}, 4000)
    assert KEY not in "".join(f.read_text() for f in directory.iterdir())


def test_only_received_answers_are_charged(server, local, tmp_path):
    p, opener = local
    client = LiveClient(p, opener=opener, pause=lambda s: None)
    server.script = [503, "cut", {"finish": "aborted"}, "ok"]
    directory = tmp_path / "calls" / "0001-design"
    _, _, charge = sealed_call(directory, client, "design", "system", {}, 4000)
    # The interrupted stream reported nothing (its full limit is listed); the
    # aborted answer reported 50 tokens. Neither is charged to the budget.
    assert charge["attempts"] == 4 and charge["unknown_output_tokens"] == 4050
    assert charge["output_tokens_charged"] == charge["completion_tokens"] == 50
    statuses = [read_json(f)["status"] for f in sorted(directory.glob("attempt-*.json"))]
    assert statuses == ["rejected", "unknown", "unknown", "received"]

    server.script = [401]
    with pytest.raises(CallFailed):
        sealed_call(tmp_path / "calls" / "0002-design", client, "design", "system", {}, 4000)
    rejected = read_json(tmp_path / "calls" / "0002-design" / "attempt-0001.json")
    assert rejected["status"] == "rejected"

    server.script = ["cut"] * p.attempts
    with pytest.raises(CallFailed):
        sealed_call(tmp_path / "calls" / "0003-design", client, "design", "system", {}, 4000)
    # A resumed call continues the attempt numbering and keeps the earlier attempts.
    _, _, resumed = sealed_call(tmp_path / "calls" / "0003-design", client, "design", "system", {}, 4000)
    assert resumed["attempts"] == p.attempts + 1
    assert resumed["unknown_output_tokens"] == 4000 * p.attempts and resumed["output_tokens_charged"] == 50


def test_stub_client_is_deterministic_and_labelled(tmp_path):
    stub = StubClient({"design": lambda packet, rng: {"edits": [{"value": rng.randrange(1000)}],
                                                      "seen": packet["n"]}})
    first = sealed_call(tmp_path / "a", stub, "design", "system", {"n": 3}, 500)
    second = sealed_call(tmp_path / "b", stub, "design", "system", {"n": 3}, 500)
    other = sealed_call(tmp_path / "c", stub, "design", "system", {"n": 4}, 500)
    assert first[0] == second[0] != other[0]
    assert first[2]["source"] == "offline-stub" and first[2]["reasoning_tokens"] == 0
    assert json.loads(first[0])["seen"] == 3


def test_parse_reply_is_strict_and_recovers_complete_items():
    assert parse_reply('{"edits": [{"a": 1}]}') == ({"edits": [{"a": 1}]}, None)
    assert parse_reply('{"a": 1, "a": 2}')[1] is not None
    assert parse_reply('{"a": NaN}')[1] is not None
    assert parse_reply("[1, 2]")[1] is not None
    cut = '{"edits": [{"a": 1}, {"b": 2}, {"c": '
    assert parse_reply(cut, "length") == ({"edits": [{"a": 1}, {"b": 2}]}, "output limit reached")
    assert parse_reply(cut, "stop")[0] == {}
    assert parse_reply('{"edits": []}', "content_filter") == ({"edits": []}, "finish reason 'content_filter'")
    assert parse_reply('{"a": 1}', "length") == ({"a": 1}, "output limit reached")
