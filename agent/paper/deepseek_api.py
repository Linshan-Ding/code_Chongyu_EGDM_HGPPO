"""Official DeepSeek chat transport for the research design runs."""

import argparse
import http.client
import json
import os
import re
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

MODEL = "deepseek-flash"
EFFORT = "high"
ENDPOINT = "https://api.deepseek.com/chat/completions"
MODEL_ENDPOINT = "https://api.deepseek.com/models"
KEY_FILE = Path(r"D:\GPT通用\API文件\deepseek.txt")


class TransientDeepSeekError(RuntimeError):
    """The service did not return a complete response to this request."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def default_key_file():
    return Path(os.environ.get("DEEPSEEK_KEY_FILE", KEY_FILE))


def request_json(endpoint, key_file, payload=None):
    if endpoint not in (ENDPOINT, MODEL_ENDPOINT):
        raise ValueError("Unsupported API endpoint")
    raw = Path(key_file).read_bytes()
    keys = re.findall(rb"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_-])", raw)
    if len(keys) != 1:
        raise ValueError("Expected one DeepSeek API key in the configured file")
    req = urllib.request.Request(
        endpoint,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + keys[0].decode("ascii"),
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=180) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        if exc.code in (408, 429, 500, 502, 503, 504):
            raise TransientDeepSeekError(f"DeepSeek HTTP {exc.code}") from None
        raise RuntimeError(f"DeepSeek HTTP {exc.code}") from None
    except (TimeoutError, OSError, http.client.IncompleteRead) as exc:
        raise TransientDeepSeekError(
            f"DeepSeek connection failed ({type(exc).__name__})"
        ) from None


@lru_cache(maxsize=4)
def model_info(key_file):
    catalog = request_json(MODEL_ENDPOINT, key_file)
    entry = next((x for x in catalog["data"] if x["id"] == MODEL), {})
    name = entry.get("name", "")
    if not re.fullmatch(r"DeepSeek-V4\.1-Flash(?:-\d{4,8})?", name, re.IGNORECASE):
        raise RuntimeError(
            "Official catalog does not map deepseek-flash to the requested V4.1-Flash family"
        )
    return {"id": MODEL, "name": name}


def chat(key_file, messages, max_tokens=8192, *, effort=EFFORT):
    if effort not in ("high", "max"):
        raise ValueError("Research design requests require high or max reasoning effort")
    catalog = model_info(key_file)
    payload = {
        "model": MODEL,
        "reasoning_effort": effort,
        "thinking": {"type": "enabled"},
        "temperature": 0.7,
        "max_tokens": max_tokens,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    reply = request_json(ENDPOINT, key_file, payload)
    name = reply.get("model", "")
    # Some responses use the canonical alias, others include the served model date.
    if not re.fullmatch(
        r"deepseek-(?:flash|v4\.1-flash)(?:-\d{4,8})?", name, re.IGNORECASE
    ):
        raise RuntimeError(f"Unexpected served model identifier: {name!r}")
    choice = reply["choices"][0]
    usage = reply.get("usage", {})
    meta = {
        "requested_model": MODEL,
        "catalog_name": catalog["name"],
        "returned_model": name,
        "reasoning_effort": effort,
        "thinking": "enabled",
        "requested_temperature": 0.7,
        "request_id": reply.get("id"),
        "created": reply.get("created"),
        "finish_reason": choice.get("finish_reason"),
        "usage": usage,
    }
    # Store the final answer and numerical token counts, not the model's intermediate reasoning.
    return choice["message"].get("content") or "", meta


def probe(key_file, effort=EFFORT):
    catalog = model_info(key_file)
    raw, info = chat(
        key_file,
        [{"role": "user", "content": 'Reply with the JSON object {"ok":true}.'}],
        2048 if effort == "max" else 1024,
        effort=effort,
    )
    if json.loads(raw) != {"ok": True} or info["finish_reason"] != "stop":
        raise RuntimeError("DeepSeek did not return the probe result")
    return {"catalog": catalog, **info}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("probe",))
    parser.add_argument("--key-file", type=Path, default=default_key_file())
    parser.add_argument("--effort", choices=("high", "max"), default=EFFORT)
    args = parser.parse_args()
    print(json.dumps(probe(args.key_file, args.effort), ensure_ascii=True))


if __name__ == "__main__":
    main()
