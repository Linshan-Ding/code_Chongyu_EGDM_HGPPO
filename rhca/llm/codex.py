"""Official Codex CLI transport, authenticated by the local ChatGPT subscription.

No credential file is opened by this module. A cluster may set RHCA_CODEX_QUEUE
to a private shared directory and let a signed-in workstation service its JSON
requests. Only prompts, final answers and usage metadata cross that queue.
"""

from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import uuid

from rhca.config import ROOT
from rhca.llm.transport import LLMError, Provider, usage_counts
from rhca.util import file_hash, immutable, json_digest, read_json, write_json


def _environment():
    env = dict(os.environ)
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "DEEPSEEK_API_KEY",
                 "DEEPSEEK_KEY_FILE", "RHCA_CODEX_QUEUE"):
        env.pop(name, None)
    return env


def _binary():
    command = os.environ.get("RHCA_CODEX_EXECUTABLE", "codex")
    path = shutil.which(command)
    if not path:
        raise LLMError("Codex CLI is missing; install/sign in locally or set RHCA_CODEX_QUEUE", sent=False)
    return path


def _run(args, *, timeout=30, input=None):
    try:
        return subprocess.run(args, input=input, text=True, encoding="utf-8", capture_output=True,
                              env=_environment(), timeout=timeout,
                              creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    except subprocess.TimeoutExpired:
        raise LLMError("Codex CLI timed out; subscription usage may be unknown") from None
    except OSError as exc:
        raise LLMError(f"Codex CLI could not start ({type(exc).__name__})", sent=False) from None


def _auth():
    result = _run([_binary(), "-c", 'forced_login_method="chatgpt"', "login", "status"])
    if result.returncode or "Logged in using ChatGPT" not in result.stdout + result.stderr:
        raise LLMError("Codex must be signed in with ChatGPT; API-key authentication is not accepted", sent=False)
    return "Codex CLI signed in with ChatGPT; subscription allowance; no API-key fallback"


def _catalog(p):
    path = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "models_cache.json"
    try:
        models = read_json(path)["models"]
        entry = next(model for model in models if model.get("slug") == p.model)
    except (OSError, ValueError, KeyError, StopIteration):
        raise LLMError("Requested model is absent from the local Codex catalog; refresh Codex sign-in/catalog", sent=False) from None
    if p.reasoning_effort not in {row["effort"] for row in entry.get("supported_reasoning_levels", [])}:
        raise LLMError(f"Codex catalog does not support {p.reasoning_effort!r} for {p.model}", sent=False)
    name = entry.get("display_name", "")
    if not re.fullmatch(p.catalog_name, name, re.IGNORECASE):
        raise LLMError(f"Unexpected Codex catalog model name {name!r}", sent=False)
    if p.service_tier != "standard":
        raise LLMError("This subscription transport requires Standard speed", sent=False)
    return {"id": p.model, "name": name, "reasoning_effort": p.reasoning_effort,
            "service_tier": "standard", "verification": "local Codex catalog plus explicit CLI selection"}


def _command(p, directory, instructions, schema, answer):
    config = {
        "model_reasoning_effort": p.reasoning_effort,
        "model_reasoning_summary": "none",
        "forced_login_method": "chatgpt",
        "hide_agent_reasoning": True,
        "project_doc_max_bytes": 0,
        "web_search": "disabled",
        "approval_policy": "never",
        "model_instructions_file": instructions.as_posix(),
        # A distinct supported provider configuration keeps the official Codex
        # authentication/default endpoint and avoids this host's broken WebSocket.
        "model_provider": "rhca-chatgpt",
        "model_providers.rhca-chatgpt.name": "Codex subscription HTTP",
        "model_providers.rhca-chatgpt.requires_openai_auth": True,
        "model_providers.rhca-chatgpt.supports_websockets": False,
        "model_providers.rhca-chatgpt.stream_max_retries": 0,
        "model_providers.rhca-chatgpt.request_max_retries": 0,
    }
    for feature in ("shell_tool", "shell_snapshot", "multi_agent", "multi_agent_v2", "apps", "plugins",
                    "browser_use", "computer_use", "view_image", "memories"):
        config[f"features.{feature}"] = False
    args = [_binary(), "exec", "--ignore-user-config", "--ephemeral", "--sandbox", "read-only",
            "--skip-git-repo-check", "--model", p.model, "--json", "--color", "never", "-C", str(directory)]
    for key, value in config.items():
        args += ["-c", key + "=" + json.dumps(value, ensure_ascii=False)]
    # Ignoring user config intentionally removes a saved Fast/priority selection.
    # An absent speed override selects the CLI's Standard default.
    return args + ["--output-schema", str(schema), "--output-last-message", str(answer), "-"]


def _decode(stdout, answer_text, p, max_tokens, seconds):
    usage = thread = None
    problems, tools = [], []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("type")
        if kind == "thread.started":
            thread = event.get("thread_id")
        elif kind == "turn.completed":
            usage = event.get("usage")
        elif kind in {"error", "turn.failed"}:
            problems.append(str(event.get("message") or event.get("error") or kind)[:300])
        elif kind in {"item.started", "item.completed"}:
            item = event.get("item", {})
            if item.get("type") == "error":
                problems.append(str(item.get("message", "Codex item error"))[:300])
            elif item.get("type") not in {"agent_message", "reasoning"}:
                tools.append(item.get("type"))
        # Reasoning content is deliberately discarded.
    if not isinstance(usage, dict):
        raise LLMError("Codex returned no completed turn with token usage: " + "; ".join(problems))
    mapped = {"completion_tokens": usage.get("output_tokens"), "prompt_tokens": usage.get("input_tokens", 0),
              "prompt_cache_hit_tokens": usage.get("cached_input_tokens", 0),
              "completion_tokens_details": {"reasoning_tokens": usage.get("reasoning_output_tokens", 0)}}
    if tools or problems:
        raise LLMError("Codex call used tools or reported transport errors: " + str(tools or problems)[:300], usage=mapped)
    receipt = {**p.public(), "returned_model": p.model, "model_verification": "explicit CLI selection",
               "request_id": thread, "created": int(time.time()), "finish_reason": "stop", "usage": mapped,
               "reasoning_characters": 0, "seconds": round(seconds, 3), "seconds_to_first_token": None,
               "token_limit_enforced_by_provider": False, "tool_calls": 0}
    try:
        usage_counts(receipt, max_tokens)
    except ValueError as exc:
        raise LLMError(f"Codex reply rejected by the study token budget: {exc}", usage=mapped) from None
    try:
        answer = json.loads(answer_text)["answer"]
        if not isinstance(answer, str):
            raise ValueError("answer is not text")
    except (ValueError, KeyError, TypeError):
        raise LLMError("Codex did not return the structured answer envelope", usage=mapped) from None
    return answer, receipt


def _chat(p, messages, max_tokens):
    _auth()
    _catalog(p)
    work = Path(os.environ.get("RHCA_CODEX_TMP", str(ROOT / "runs" / "codex-tmp")))
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="call-", dir=work) as temporary:
        directory = Path(temporary)
        instructions, schema, answer = (directory / name for name in ("instructions.md", "schema.json", "answer.json"))
        system = "\n\n".join(item["content"] for item in messages if item["role"] == "system")
        instructions.write_text(system + "\n\nThis is a text-only research inference. Use no tools, files, "
                                "network search or other agents. Return the requested response inside an outer JSON "
                                "object with one field, answer, whose string value encodes the original JSON response. "
                                f"Keep total output, including reasoning, within {max_tokens} tokens.\n", encoding="utf-8")
        write_json(schema, {"type": "object", "properties": {"answer": {"type": "string"}},
                            "required": ["answer"], "additionalProperties": False})
        prompt = "\n\n".join(item["content"] for item in messages if item["role"] != "system")
        start = time.monotonic()
        result = _run(_command(p, directory, instructions, schema, answer), input=prompt, timeout=p.timeout_seconds)
        text = answer.read_text(encoding="utf-8") if answer.exists() else ""
        if result.returncode and not text and '"turn.completed"' not in result.stdout:
            # Only error events are surfaced; do not expose transcripts or credentials.
            errors = []
            for line in result.stdout.splitlines():
                try:
                    event = json.loads(line)
                    if event.get("type") in {"error", "turn.failed"}:
                        errors.append(str(event.get("message") or event.get("error"))[:300])
                except ValueError:
                    pass
            raise LLMError(f"Codex CLI exited {result.returncode}: " + "; ".join(errors))
        decoded, receipt = _decode(result.stdout, text, p, max_tokens, time.monotonic() - start)
        receipt["cli_version"] = _run([_binary(), "--version"]).stdout.strip()
        receipt["instructions_sha256"] = file_hash(instructions)
        return decoded, receipt


def execute(packet):
    """Service a queue request locally; never accepts commands from the queue."""
    p = Provider(**packet["provider"])
    if (p.backend != "codex-exec" or p.model != "gpt-6.2-sol" or p.reasoning_effort != "high"
            or p.service_tier != "standard"):
        raise LLMError("Queue request differs from GPT-6.2 Sol / High / Standard", sent=False)
    operation = packet["operation"]
    if operation == "auth":
        return _auth()
    if operation == "model_info":
        return _catalog(p)
    if operation == "chat":
        answer, receipt = _chat(p, packet["messages"], packet["max_tokens"])
        context = packet.get("context", {})
        if context.get("client", {}).get("batch_id"):
            receipt["batch_id"] = context["client"]["batch_id"]
            receipt["logical_request_hash"] = context["request_hash"]
        return answer, receipt
    raise LLMError(f"Unsupported Codex queue operation {operation!r}", sent=False)


def dispatch(p, operation, **payload):
    # Normalise tuples (e.g. retry_seconds) before write-once comparisons.
    packet = json.loads(json.dumps({"provider": asdict(p), "operation": operation, **payload}))
    queue = os.environ.get("RHCA_CODEX_QUEUE")
    if not queue:
        return execute(packet)
    digest = json_digest(packet)
    # The context includes batch, method/seed/call, sealed request hash and
    # physical attempt. Equal prompts from independent runs remain independent.
    stable = operation == "chat" and packet.get("context", {}).get("request_hash")
    directory = Path(queue) / (digest if stable else uuid.uuid4().hex)
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    request_path = directory / "request.json"
    record = {"packet": packet, "sha256": digest}
    if not stable:
        record["deadline"] = time.time() + p.timeout_seconds
    immutable(request_path, record)
    # Queue residence and inference execution have separate limits. A queue
    # timeout releases the simulation job, while its request remains resumable.
    wait = float(os.environ.get("RHCA_CODEX_QUEUE_WAIT", "1800")) if stable else p.timeout_seconds
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if (directory / "response.json").exists():
            response = read_json(directory / "response.json")
            if response.get("sha256") != digest:
                raise LLMError("Codex queue response does not match its request", sent=False)
            if "error" in response:
                raise LLMError(response["error"], sent=response.get("sent", True), usage=response.get("usage"))
            return response["result"]
        control = Path(queue) / "control.json"
        if stable and control.exists():
            state = read_json(control)
            if state.get("paused") or time.time() - state.get("heartbeat", 0) > 180:
                raise LLMError("Codex queue paused or worker heartbeat expired; resume the same request later",
                               sent=False, pending=True)
        time.sleep(0.5)
    if stable:
        raise LLMError("Codex queue waiting limit reached; request retained for resumption",
                       sent=False, pending=True)
    write_json(directory / "abandoned.json", {"at": time.time()})
    raise LLMError("Codex workstation queue timed out; check the signed-in worker")
