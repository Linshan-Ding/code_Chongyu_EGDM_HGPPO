"""Streaming transport to an OpenAI-compatible chat-completions endpoint.

The default configuration (configs/study.yaml) addresses DeepSeek-V4.1-Flash
with thinking enabled at High reasoning effort. Responses are streamed
so that a long reasoning phase does not hit a read timeout; the last chunk
carries the token usage. The reasoning text is counted and discarded: records
keep the final answer and the token counts only.

Failures are classified for the sealed calls (rhca/llm/calls.py). An HTTP
error status arrives instead of a stream, so the provider generated nothing
(``sent`` is False). A connection that fails after the request was sent, an
interrupted stream and an answer that the provider ended early for lack of
resources may have been billed (``sent`` is True). Whether a later attempt may
succeed is ``transient``.
"""

import http.client
import json
import os
import re
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from rhca.config import raw

TRANSIENT = {408, 409, 425, 429, 500, 502, 503, 504, 529}
# Finish reasons with which the provider ends an answer for reasons of its own;
# the answer is incomplete and the request is asked again.
INTERRUPTED = {"insufficient_system_resource", "aborted"}
# The key file holds one token and nothing else; the provider does not
# document a format, so any token of these characters is accepted.
KEY = re.compile(rb"[A-Za-z0-9._-]{16,512}")


class LLMError(RuntimeError):
    """The request failed. ``sent`` is False when the provider did not accept it.

    ``usage`` is the token usage that the provider reported for a failed
    answer, where it reported one.
    """

    def __init__(self, message, *, transient=False, sent=True, usage=None, pending=False):
        super().__init__(message)
        self.transient = transient
        self.sent = sent
        self.usage = usage
        self.pending = pending


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class Provider:
    endpoint: str
    models_endpoint: str
    model: str
    catalog_name: str
    returned_model: str
    thinking: str
    reasoning_effort: str
    json_output: bool
    key_file_variable: str
    timeout_seconds: float
    idle_seconds: float
    attempts: int
    retry_seconds: tuple
    backend: str = "chat-completions"
    service_tier: str = "standard"

    def public(self):
        """The settings that identify what was asked of the provider."""
        record = {
            "endpoint": self.endpoint,
            "model": self.model,
            "thinking": self.thinking,
            "reasoning_effort": self.reasoning_effort,
            "json_output": self.json_output,
        }
        if self.backend == "codex-exec":
            record.update(backend=self.backend, authentication="chatgpt", service_tier=self.service_tier,
                          token_limit_enforcement="accepted-reply")
        return record


def provider(**overrides):
    """The provider of configs/study.yaml, optionally with changed fields."""
    settings = {**raw("study.yaml")["llm"], **overrides}
    settings["retry_seconds"] = tuple(settings["retry_seconds"])
    return Provider(**settings)


def read_key(p):
    """The API key from the file named by the configured environment variable."""
    name = os.environ.get(p.key_file_variable)
    if not name:
        raise LLMError(
            f"Set {p.key_file_variable} to the path of the key file", sent=False
        )
    try:
        data = Path(name).read_bytes()
    except OSError as exc:
        raise LLMError(f"Key file cannot be read ({type(exc).__name__})", sent=False) from None
    tokens = data.removeprefix(b"\xef\xbb\xbf").split()
    if len(tokens) != 1 or not KEY.fullmatch(tokens[0]):
        # The message never repeats the content of the file.
        raise LLMError("Expected exactly one API key in the key file and nothing else "
                       "(letters, digits, '-', '_' or '.', at least 16 characters)", sent=False)
    return tokens[0].decode("ascii")


def authenticate(p):
    """Check authentication without exposing credentials."""
    if p.backend == "codex-exec":
        from rhca.llm.codex import dispatch
        return dispatch(p, "auth")
    read_key(p)
    return f"one key in the file named by {p.key_file_variable}"


def _open(p, url, payload, opener):
    request = urllib.request.Request(
        url,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + read_key(p),
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if payload and payload.get("stream") else "application/json",
        },
    )
    opener = opener or urllib.request.build_opener(_NoRedirect())
    try:
        return opener.open(request, timeout=p.idle_seconds)
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        # An error status comes instead of the stream: nothing was generated.
        raise LLMError(f"HTTP {code}", transient=code in TRANSIENT, sent=False) from None
    except (TimeoutError, OSError, http.client.HTTPException) as exc:
        raise LLMError(f"connection failed ({type(exc).__name__})", transient=True) from None


def model_info(p, *, opener=None):
    """Check that the provider catalog maps the model identifier to the expected model."""
    if p.backend == "codex-exec":
        from rhca.llm.codex import dispatch
        return dispatch(p, "model_info")
    with _open(p, p.models_endpoint, None, opener) as response:
        catalog = json.load(response)
    entry = next((x for x in catalog.get("data", []) if x.get("id") == p.model), {})
    name = entry.get("name") or entry.get("id") or ""
    if not re.fullmatch(p.catalog_name, name, re.IGNORECASE):
        raise LLMError(f"The catalog maps {p.model} to {name!r}, not to the registered model")
    return {"id": p.model, "name": name}


def chat(p, messages, max_tokens, *, opener=None, queue_context=None):
    """Send one streamed request; return (answer text, receipt).

    Raises ``LLMError``; ``transient`` tells whether a later attempt may succeed
    and ``sent`` whether the provider may have generated (and billed) tokens.
    """
    if p.backend == "codex-exec":
        from rhca.llm.codex import dispatch
        return tuple(dispatch(p, "chat", messages=messages, max_tokens=max_tokens,
                              **({"context": queue_context} if queue_context else {})))
    if p.backend != "chat-completions":
        raise LLMError(f"Unsupported language-model backend {p.backend!r}", sent=False)
    payload = {
        "model": p.model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "thinking": {"type": p.thinking},
        "reasoning_effort": p.reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if p.json_output:
        payload["response_format"] = {"type": "json_object"}
    start = monotonic()
    answer, reasoning_characters = [], 0
    first = finish = usage = model = request_id = created = None
    done = False
    response = _open(p, p.endpoint, payload, opener)
    try:
        with response:
            for line in response:
                if monotonic() - start > p.timeout_seconds:
                    raise LLMError("request exceeded the time limit", transient=True)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue  # comments and keep-alive lines
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise LLMError("provider reported an error in the stream", transient=True)
                model = chunk.get("model") or model
                request_id = chunk.get("id") or request_id
                created = chunk.get("created") or created
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content"):
                        reasoning_characters += len(delta["reasoning_content"])
                        first = first or monotonic()
                    if delta.get("content"):
                        answer.append(delta["content"])
                        first = first or monotonic()
                    finish = choice.get("finish_reason") or finish
    except LLMError:
        raise
    except (TimeoutError, socket.timeout, OSError, http.client.HTTPException, ValueError) as exc:
        raise LLMError(f"stream interrupted ({type(exc).__name__})", transient=True) from None
    if not done or finish is None or not isinstance(usage, dict):
        raise LLMError("stream ended without a finish reason and usage", transient=True)
    if finish in INTERRUPTED:
        raise LLMError(f"the provider ended the answer early ({finish})", transient=True, usage=usage)
    if not re.fullmatch(p.returned_model, model or "", re.IGNORECASE):
        raise LLMError(f"unexpected served model identifier {model!r}")
    receipt = {
        **p.public(),
        "returned_model": model,
        "request_id": request_id,
        "created": created,
        "finish_reason": finish,
        "usage": usage,
        "reasoning_characters": reasoning_characters,
        "seconds": round(monotonic() - start, 3),
        "seconds_to_first_token": None if first is None else round(first - start, 3),
    }
    return "".join(answer), receipt


def usage_counts(receipt, max_tokens):
    """Validated token counts of a receipt.

    The provider counts reasoning tokens inside the completion tokens, and
    ``max_tokens`` limits their sum.
    """
    usage = receipt.get("usage")
    completion = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if type(completion) is not int or not 0 <= completion <= max_tokens:
        raise ValueError("receipt lacks a completion-token count within the requested limit")
    details = usage.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens", 0) if isinstance(details, dict) else None
    if type(reasoning) is not int or not 0 <= reasoning <= completion:
        raise ValueError("invalid reasoning-token count in the receipt")
    prompt = usage.get("prompt_tokens", 0)
    cached = usage.get("prompt_cache_hit_tokens", 0)
    if type(prompt) is not int or type(cached) is not int or not 0 <= cached <= max(prompt, cached):
        raise ValueError("invalid prompt-token count in the receipt")
    return {
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "content_tokens": completion - reasoning,
        "prompt_tokens": prompt,
        "cached_prompt_tokens": cached,
    }


def probe(p, *, opener=None, max_tokens=8192):
    """A minimal live request: catalog entry, one answer and its receipt."""
    catalog = model_info(p, opener=opener)
    answer, receipt = chat(
        p,
        [
            {"role": "system", "content": "Reply with a JSON object and nothing else."},
            {"role": "user", "content": 'Reply with the JSON object {"ok": true}.'},
        ],
        max_tokens,
        opener=opener,
    )
    if receipt["finish_reason"] != "stop" or json.loads(answer) != {"ok": True}:
        raise LLMError("the provider did not return the probe result")
    return {"catalog": catalog, **receipt, **usage_counts(receipt, max_tokens)}
