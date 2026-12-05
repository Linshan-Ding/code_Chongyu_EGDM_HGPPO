"""Durable official DeepSeek requests for one method, seed and round."""

import json
import re
from datetime import datetime, timezone
from time import sleep

from agent.paper.deepseek_api import (
    ENDPOINT,
    MODEL,
    TransientDeepSeekError,
    chat,
    default_key_file,
    model_info,
)
from agent.paper.storage import json_digest, read_json, write_json

from .protocol import LIMIT, PCE_PROFILE, immutable

ROLES = {"diagnosis": "01-diagnosis", "design": "02-design", "repair": "03-repair"}
REJECTED_HTTP = {400, 401, 402, 403, 404, 405, 413, 415, 422, 429}
MAX_PHYSICAL = 3


class PendingInner(RuntimeError):
    def __init__(self, status, path, error):
        super().__init__(error)
        self.status = status
        self.path = path


def _now():
    return datetime.now(timezone.utc).isoformat()


def _error(exc):
    return f"{type(exc).__name__}: {exc}"


def _strict_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Repeated JSON field")
    return value


def _nonfinite(text):
    raise ValueError(f"Nonfinite JSON constant {text}")


DECODER = json.JSONDecoder(object_pairs_hook=_strict_object, parse_constant=_nonfinite)


def parse_reply(record):
    """Decode the provider result, retaining only complete edits if cut off."""
    raw = record["answer"]
    finish = (record["receipt"] or {}).get("finish_reason", "stop")
    try:
        value = DECODER.decode(raw)
    except (ValueError, RecursionError):
        value = None
    if finish in ("stop", "length") and isinstance(value, dict):
        return value, None if finish == "stop" else "Output cap reached"
    if finish == "length" and (match := re.match(r'\s*\{\s*"edits"\s*:\s*\[\s*', raw)):
        items, rest = [], raw[match.end() :].lstrip()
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
        return {"edits": items}, "Output cap reached"
    return {}, f"Expected a JSON object, provider finish reason {finish!r}"


def _fixture_answer(role, packet):
    if role == "diagnosis":
        return {
            "hypothesis": "Exercise the request and audit paths with independently specified legal edits."
        }
    tasks = packet["slots"] if role == "repair" else packet["slots"][:-1]
    edits = []
    for task in tasks:
        slot, op = task["slot"], task["operator"]
        item = {"slot": slot, "idea": f"Diagnostic engineering edit {slot}"}
        if packet["representation"] == "edge-priority":
            item["priority"] = f"-{slot + 1}*slack - {slot + 2}*p + tail"
        else:
            if op == "parameters":
                item["changes"] = {"margin": (slot + 1) / 100}
            elif slot % 2:
                item["changes"] = {"dispatch": f"atc - {slot + 1}*relp / 10"}
            else:
                item["changes"] = {"layout": f"z + {slot + 1}*flow / 20"}
            if op == "crossover":
                item["copy"] = "dispatch"
            if packet["representation"] == "paired-program":
                item["condition"] = f"queue - {slot + 1} / 10"
        edits.append(item)
    return {"edits": edits}


def _verify_response(response, request):
    if response.get("request_hash") != request["request_hash"] or not isinstance(
        response.get("answer"), str
    ):
        raise ValueError("DeepSeek response does not match its request")
    receipt = response.get("receipt")
    if request["identity"]["execution"] == "diagnostic-fixture":
        if (
            receipt is not None
            or response.get("source") != "independent-engineering-fixture"
        ):
            raise ValueError("Invalid engineering fixture record")
        return 0
    if (
        response.get("source") != "official-deepseek"
        or not isinstance(receipt, dict)
        or (
            receipt.get("requested_model"),
            receipt.get("reasoning_effort"),
            receipt.get("thinking"),
        )
        != (MODEL, "high", "enabled")
        or not isinstance(receipt.get("catalog_name"), str)
        or not re.fullmatch(
            r"DeepSeek-V4\.1-Flash(?:-\d{4,8})?", receipt["catalog_name"], re.IGNORECASE
        )
        or not isinstance(receipt.get("returned_model"), str)
        or not re.fullmatch(
            r"deepseek-(?:flash|v4\.1-flash)(?:-\d{4,8})?",
            receipt["returned_model"],
            re.IGNORECASE,
        )
        or not isinstance(receipt.get("request_id"), str)
        or not receipt["request_id"]
    ):
        raise ValueError("Missing official DeepSeek V4.1 Flash High receipt")
    usage = receipt.get("usage")
    total = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if type(total) is not int or not 0 <= total <= request["max_tokens"]:
        raise ValueError(
            "Official receipt lacks valid completion-token usage within the requested cap"
        )
    details = usage.get("completion_tokens_details") or {}
    reasoning = (
        details.get("reasoning_tokens", 0) if isinstance(details, dict) else None
    )
    if type(reasoning) is not int or not 0 <= reasoning <= total:
        raise ValueError("Invalid reasoning-token count in official receipt")
    return total


def _last_attempt(directory):
    attempts = sorted(directory.glob("attempt-*.json"))
    return len(attempts), read_json(attempts[-1]) if attempts else None


def _check_catalog(directory, request, key_file):
    previous = len(list(directory.glob("preflight-*.json")))
    for attempt in range(MAX_PHYSICAL):
        try:
            model_info(key_file)
        except Exception as exc:
            immutable(
                directory / f"preflight-{previous + attempt + 1:04d}.json",
                {
                    "request_hash": request["request_hash"],
                    "at": _now(),
                    "error": _error(exc),
                },
            )
            if (
                not isinstance(exc, TransientDeepSeekError)
                or attempt + 1 == MAX_PHYSICAL
            ):
                raise PendingInner("inner_error", directory, _error(exc)) from exc
            sleep(2 ** (attempt + 1))
        else:
            return


def _dispatch(directory, request):
    attempts, last = _last_attempt(directory)
    if last is not None:
        if (
            last.get("request_hash") != request["request_hash"]
            or last.get("attempt") != attempts
        ):
            raise ValueError(
                "Transport attempt does not match its logical DeepSeek request"
            )
        status = last["status"]
        if status in ("received", "uncertain-permanent"):
            raise PendingInner(
                "inner_uncertain",
                directory,
                last.get(
                    "error",
                    "Provider receipt was recorded but its response file is missing",
                ),
            )
        if status == "rejected-permanent" or attempts >= MAX_PHYSICAL:
            pending = (
                "inner_error" if status.startswith("rejected") else "inner_uncertain"
            )
            raise PendingInner(
                pending,
                directory,
                last.get("error", "Physical attempt limit reached without a receipt"),
            )
    key_file = default_key_file()
    _check_catalog(directory, request, key_file)

    for attempt in range(attempts + 1, MAX_PHYSICAL + 1):
        if request["identity"]["profile"] == PCE_PROFILE:
            remaining = _remaining_output(directory.parent.parent)
            if request["max_tokens"] > remaining:
                raise PendingInner(
                    "inner_uncertain",
                    directory,
                    "A prior dispatch has an unknown receipt. Reissuing this "
                    "request would exceed the registered output-token ceiling.",
                )
        if attempt > 1:
            sleep(2 ** (attempt - 1))
        path = directory / f"attempt-{attempt:04d}.json"
        dispatch = {
            "request_hash": request["request_hash"],
            "at": _now(),
            "status": "dispatched",
            "attempt": attempt,
            "max_tokens": request["max_tokens"],
        }
        immutable(path, dispatch)
        try:
            raw, receipt = chat(
                key_file,
                request["messages"],
                max_tokens=request["max_tokens"],
                effort="high",
            )
        except Exception as exc:
            match = re.fullmatch(r"DeepSeek HTTP (\d+)", str(exc))
            rejected = bool(match and int(match[1]) in REJECTED_HTTP)
            retryable = isinstance(exc, TransientDeepSeekError)
            status = ("rejected" if rejected else "uncertain") + (
                "" if retryable else "-permanent"
            )
            write_json(
                path,
                {
                    **dispatch,
                    "status": status,
                    "error": _error(exc),
                    "reported_at": _now(),
                },
            )
            if not retryable or attempt == MAX_PHYSICAL:
                raise PendingInner(
                    "inner_error" if rejected else "inner_uncertain",
                    directory,
                    _error(exc),
                ) from exc
        else:
            result = {
                "request_hash": request["request_hash"],
                "source": "official-deepseek",
                "answer": raw,
                "receipt": receipt,
                "received_at": _now(),
                "attempt": attempt,
            }
            immutable(directory / "response.json", result)
            write_json(
                path,
                {
                    **dispatch,
                    "status": "received",
                    "receipt_id": receipt.get("request_id"),
                },
            )
            return result
    raise AssertionError("Exhausted DeepSeek retry loop")


def transport_totals(round_directory):
    scope = round_directory / "inner"
    totals = {
        "logical_requests_dispatched": 0,
        "physical_attempts": 0,
        "preflight_failures": 0,
        "definitive_rejections": 0,
        "unknown_receipts": 0,
        "unknown_output_token_upper_bound": 0,
        "known_physical_output_tokens": 0,
    }
    for role in ROLES.values():
        directory = scope / role
        attempts = [
            read_json(path) for path in sorted(directory.glob("attempt-*.json"))
        ]
        totals["preflight_failures"] += len(list(directory.glob("preflight-*.json")))
        if not attempts:
            continue
        totals["logical_requests_dispatched"] += 1
        totals["physical_attempts"] += len(attempts)
        response_path = directory / "response.json"
        response = read_json(response_path) if response_path.exists() else {}
        receipt = response.get("receipt") or {}
        usage = receipt.get("usage") or {}
        tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        for attempt in attempts:
            if attempt["status"].startswith("rejected"):
                totals["definitive_rejections"] += 1
            elif (
                attempt["attempt"] == response.get("attempt")
                and type(tokens) is int
                and 0 <= tokens <= attempt["max_tokens"]
            ):
                totals["known_physical_output_tokens"] += tokens
            else:
                totals["unknown_receipts"] += 1
                totals["unknown_output_token_upper_bound"] += attempt["max_tokens"]
    return totals


def _remaining_output(round_directory):
    transport = transport_totals(round_directory)
    return (
        LIMIT["output_tokens"]
        - transport["known_physical_output_tokens"]
        - transport["unknown_output_token_upper_bound"]
    )


def request_inner(round_directory, identity, role, system, packet, max_tokens, *, live):
    """Return the sealed response and the charge for this single logical request."""
    directory = round_directory / "inner" / ROLES[role]
    if identity["profile"] == PCE_PROFILE:
        previous = directory / "request.json"
        if previous.exists():
            recorded = read_json(previous)["max_tokens"]
            if type(recorded) is not int or not 0 < recorded <= max_tokens:
                raise ValueError("Saved request exceeds its role's token allocation")
            max_tokens = recorded
        else:
            max_tokens = min(max_tokens, _remaining_output(round_directory))
        if max_tokens < 1:
            raise PendingInner(
                "inner_uncertain", directory, "Round output-token budget exhausted"
            )
    payload = {
        "identity": identity,
        "role": role,
        "endpoint": ENDPOINT,
        "model": MODEL,
        "thinking": {"type": "enabled"},
        "reasoning_effort": "high",
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": json.dumps(packet, separators=(",", ":"), allow_nan=False),
            },
        ],
    }
    request = immutable(
        directory / "request.json", {**payload, "request_hash": json_digest(payload)}
    )
    response_path = directory / "response.json"
    if response_path.exists():
        result = read_json(response_path)
    elif identity["execution"] == "diagnostic-fixture":
        if identity["profile"] != "smoke" or live:
            raise ValueError("Engineering fixture requested outside isolated smoke")
        result = immutable(
            response_path,
            {
                "request_hash": request["request_hash"],
                "source": "independent-engineering-fixture",
                "receipt": None,
                "answer": json.dumps(_fixture_answer(role, packet)),
            },
        )
    elif not live:
        _, prior = _last_attempt(directory)
        error = (prior or {}).get(
            "error", "Official DeepSeek receipt is unavailable for replay"
        )
        raise PendingInner("awaiting_inner", directory, error)
    else:
        result = _dispatch(directory, request)
    try:
        tokens = _verify_response(result, request)
    except ValueError as exc:
        raise PendingInner("inner_uncertain", directory, str(exc)) from exc
    return result, {
        "role": role,
        "request_hash": request["request_hash"],
        "source": result["source"],
        "max_tokens": max_tokens,
        "output_tokens": tokens,
        "receipt": result["receipt"],
        "path": response_path.relative_to(round_directory).as_posix(),
    }
