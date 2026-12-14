"""Sealed language-model requests: one directory per logical request.

    request.json       what was asked (written once; a changed request is an error)
    attempt-000k.json  one record per physical attempt
    response.json      the answer and its receipt (written once)

A design run reads an existing response instead of asking again, so a run can
be resumed and replayed from its records. Three clients fill a response:

  LiveClient    the configured provider (rhca/llm/transport.py)
  StubClient    deterministic offline responders, for tests and the smoke run
  ReplayClient  never asks; a missing response is an error

Token accounting. The budget of a design run is charged with the completion
tokens (reasoning included) of the answers it received, and with nothing else:
a failed attempt gives the run no answer, and its cost depends on the network
and the provider, not on the method. Failed attempts that the provider may
have billed (status ``unknown``, or ``dispatched`` when a process stopped
during the request) are listed separately as ``unknown_output_tokens``: the
completion tokens that the provider reported for the attempt, or its full
``max_tokens`` where it reported none. Charged and unknown tokens together are
an upper bound only when the provider enforces the token limit. For Codex,
unknown usage without a receipt is a budget estimate, not an upper bound.
"""

import hashlib
import json
import os
import random
import re
from datetime import datetime, timezone
from time import sleep

from rhca.llm.transport import LLMError, chat, usage_counts
from rhca.util import immutable, json_digest, read_json, write_json


class CallFailed(RuntimeError):
    """No response could be obtained now; the run can be resumed later."""


def _now():
    return datetime.now(timezone.utc).isoformat()


def _strict_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("repeated JSON field")
    return value


def _nonfinite(text):
    raise ValueError(f"nonfinite JSON constant {text}")


DECODER = json.JSONDecoder(object_pairs_hook=_strict_object, parse_constant=_nonfinite)


def parse_reply(answer, finish_reason="stop", list_field="edits"):
    """Decode an answer into (object, problem).

    A reply that was cut off at the output limit keeps the complete items of
    its ``list_field`` array; ``problem`` then says that the limit was reached.
    """
    try:
        value = DECODER.decode(answer)
    except (ValueError, RecursionError):
        value = None
    if isinstance(value, dict):
        if finish_reason == "stop":
            return value, None
        return value, "output limit reached" if finish_reason == "length" else f"finish reason {finish_reason!r}"
    pattern = r'\s*\{\s*"' + re.escape(list_field) + r'"\s*:\s*\[\s*'
    if finish_reason == "length" and (match := re.match(pattern, answer)):
        items, rest = [], answer[match.end():].lstrip()
        while rest.startswith("{"):
            try:
                item, end = DECODER.raw_decode(rest)
            except (ValueError, RecursionError):
                break
            rest = rest[end:].lstrip()
            if rest and rest[0] not in ",]":
                break
            items.append(item)
            if not rest.startswith(","):
                break
            rest = rest[1:].lstrip()
        return {list_field: items}, "output limit reached"
    return {}, f"expected a JSON object (finish reason {finish_reason!r})"


def _attempts(directory):
    return [read_json(path) for path in sorted(directory.glob("attempt-*.json"))]


class LiveClient:
    """Asks the configured provider, with a bounded number of physical attempts."""

    source = "provider"

    def __init__(self, provider, *, opener=None, pause=sleep, batch_id=None):
        self.provider = provider
        self.opener = opener
        self.pause = pause
        self.batch_id = batch_id

    def identity(self):
        identity = {"source": self.source, **self.provider.public()}
        if self.batch_id:
            identity["batch_id"] = self.batch_id
            if self.provider.backend == "chat-completions":
                identity.update(backend=self.provider.backend, returned_model_pattern=self.provider.returned_model)
        return identity

    def complete(self, directory, request):
        p = self.provider
        attempts = _attempts(directory)
        previous = len(attempts)
        # A killed school process may have a completed reply in the durable
        # workstation outbox. Reattach to that attempt, never send it twice.
        resume = (p.backend == "codex-exec" and os.environ.get("RHCA_CODEX_QUEUE")
                  and attempts and attempts[-1]["status"] == "dispatched")
        if resume:
            previous -= 1
        for local in range(p.attempts):
            if local:
                self.pause(p.retry_seconds[min(local, len(p.retry_seconds)) - 1])
            number = previous + local + 1
            path = directory / f"attempt-{number:04d}.json"
            record = {
                "request_hash": request["request_hash"],
                "attempt": number,
                "max_tokens": request["max_tokens"],
                "at": _now(),
                "status": "dispatched",
            }
            if p.backend == "codex-exec":
                record["token_limit_enforced_by_provider"] = False
            if resume and local == 0:
                record = attempts[-1]
            immutable(path, record)
            try:
                extra = {"queue_context": {"request_hash": request["request_hash"],
                                          "attempt": number, "client": request["client"],
                                          **request["context"]}} if p.backend == "codex-exec" else {}
                answer, receipt = chat(p, request["messages"], request["max_tokens"],
                                       opener=self.opener, **extra)
                usage_counts(receipt, request["max_tokens"])
            except (LLMError, ValueError) as exc:
                if getattr(exc, "pending", False):
                    # Transport waiting/paused is not a new inference attempt.
                    raise CallFailed(f"{request['role']}: {exc}") from exc
                sent = getattr(exc, "sent", True)
                transient = getattr(exc, "transient", False)
                usage = getattr(exc, "usage", None)
                reported = usage.get("completion_tokens") if isinstance(usage, dict) else None
                write_json(path, {
                    **record,
                    "status": "unknown" if sent else "rejected",
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                    "reported_at": _now(),
                    **({"completion_tokens": reported}
                       if type(reported) is int and reported >= 0 else {}),
                })
                if not transient or local + 1 == p.attempts:
                    raise CallFailed(f"{request['role']}: {exc}") from exc
                continue
            if p.backend == "chat-completions" and self.batch_id:
                receipt = {**receipt, "backend": p.backend, "batch_id": self.batch_id,
                           "logical_request_hash": request["request_hash"]}
            response = immutable(directory / "response.json", {
                "request_hash": request["request_hash"],
                "source": self.source,
                "answer": answer,
                "receipt": receipt,
                "attempt": number,
                "received_at": _now(),
            })
            write_json(path, {**record, "status": "received", "request_id": receipt.get("request_id")})
            return response
        raise AssertionError("unreachable")


class StubClient:
    """Offline responders: ``responders[role](packet, rng) -> JSON-serialisable answer``.

    The random generator is seeded by the request content, so a stub run is
    reproducible. Stub responses carry no receipt and are never accepted where
    provider responses are required.
    """

    source = "offline-stub"

    def __init__(self, responders, *, label="default"):
        self.responders = responders
        self.label = label

    def identity(self):
        return {"source": self.source, "stub": self.label}

    def complete(self, directory, request):
        seed = int.from_bytes(hashlib.sha256(request["request_hash"].encode()).digest()[:8], "big")
        packet = json.loads(request["messages"][-1]["content"])
        answer = self.responders[request["role"]](packet, random.Random(seed))
        text = json.dumps(answer, ensure_ascii=False)
        return immutable(directory / "response.json", {
            "request_hash": request["request_hash"],
            "source": self.source,
            "answer": text,
            "receipt": None,
            "attempt": 0,
            # A stub has no token counts; characters / 4 keeps the budget logic exercised.
            "stub_tokens": min(request["max_tokens"], max(1, len(text) // 4)),
        })


class ReplayClient:
    """Reads sealed responses only."""

    def __init__(self, identity):
        self._identity = identity
        self.source = identity["source"]

    def identity(self):
        return self._identity

    def complete(self, directory, request):
        raise CallFailed(f"{request['role']}: no sealed response to replay in {directory}")


def _unknown_tokens(attempts, answered=None):
    """Failed-attempt token accounting (only a budget estimate for Codex timeouts).

    ``answered`` is the attempt that gave the response; its record may still
    read ``dispatched`` when the process stopped after the response was sealed.
    """
    return sum(a.get("completion_tokens", a["max_tokens"]) for a in attempts
               if a["status"] == "unknown" or (a["status"] == "dispatched" and a["attempt"] != answered))


def spent(directory):
    """Reported failed usage, or a budget estimate where usage is unknown."""
    return _unknown_tokens(_attempts(directory))


def sealed_call(directory, client, role, system, packet, max_tokens, *, context=None):
    """One logical request. Returns (answer text, finish reason, charge).

    ``context`` (run, round, ...) is sealed with the request so that a response
    can never be reused for another place of the study.
    """
    payload = {
        "context": context or {},
        "client": client.identity(),
        "role": role,
        "max_tokens": int(max_tokens),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(packet, separators=(",", ":"), allow_nan=False,
                                                   ensure_ascii=False)},
        ],
    }
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "request.json"
    if path.exists():
        # A resumed call keeps the limit it was first issued with.
        payload["max_tokens"] = read_json(path)["max_tokens"]
    request = immutable(path, {**payload, "request_hash": json_digest(payload)})
    response_path = directory / "response.json"
    response = read_json(response_path) if response_path.exists() else client.complete(directory, request)
    if response.get("request_hash") != request["request_hash"] or response.get("source") != client.source:
        raise ValueError(f"sealed response does not belong to its request: {directory}")
    if not isinstance(response.get("answer"), str):
        raise ValueError(f"sealed response has no answer: {directory}")
    identity = client.identity()
    if identity.get("backend") == "codex-exec" or identity.get("batch_id"):
        receipt = response.get("receipt") or {}
        fields = ("backend", "endpoint", "authentication", "model", "thinking", "json_output",
                  "reasoning_effort", "service_tier")
        if any(receipt.get(key) != identity.get(key) for key in fields):
            raise ValueError(f"Provider receipt differs from the registered model: {directory}")
        pattern = identity.get("returned_model_pattern")
        if pattern and (not receipt.get("request_id") or not re.fullmatch(pattern, receipt.get("returned_model") or "", re.I)):
            raise ValueError(f"Provider receipt lacks the registered served model or request ID: {directory}")
        if identity.get("batch_id") and receipt.get("batch_id") != identity["batch_id"]:
            raise ValueError(f"Provider receipt belongs to another batch: {directory}")
        if identity.get("batch_id") and receipt.get("logical_request_hash") != request["request_hash"]:
            raise ValueError(f"Provider receipt belongs to another logical request: {directory}")
    attempts = _attempts(directory)
    unknown = _unknown_tokens(attempts, response.get("attempt"))
    if response["receipt"] is None:
        tokens = response["stub_tokens"]
        counts = {"completion_tokens": tokens, "reasoning_tokens": 0, "content_tokens": tokens,
                  "prompt_tokens": 0, "cached_prompt_tokens": 0}
        finish, seconds = "stop", 0.0
    else:
        counts = usage_counts(response["receipt"], request["max_tokens"])
        finish, seconds = response["receipt"]["finish_reason"], response["receipt"]["seconds"]
    charge = {
        "role": role,
        "request_hash": request["request_hash"],
        "source": response["source"],
        "max_tokens": request["max_tokens"],
        **counts,
        "unknown_output_tokens": unknown,
        "output_tokens_charged": counts["completion_tokens"],
        "attempts": len(attempts),
        "finish_reason": finish,
        "seconds": seconds,
    }
    if client.identity().get("backend") == "codex-exec":
        charge["unknown_output_tokens_is_upper_bound"] = not any(
            a.get("token_limit_enforced_by_provider") is False and "completion_tokens" not in a
            for a in attempts if a["status"] == "unknown" or
            (a["status"] == "dispatched" and a["attempt"] != response.get("attempt")))
    return response["answer"], finish, charge
