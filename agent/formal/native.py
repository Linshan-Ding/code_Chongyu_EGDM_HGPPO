"""Run an isolated, authenticated Codex subagent for one registered outer request."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from agent.paper.storage import read_json, write_json

from .outer import NATIVE, outer_request, round_dir, submit_outer
from .protocol import immutable


def read_turn(events):
    session = answer = usage = None
    complete = False
    error = ""
    notices = []
    for line in events.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("type")
        if kind == "thread.started":
            session = event.get("thread_id")
        elif kind in {"item.started", "item.completed"}:
            item = event["item"]
            role = item["type"]
            if role == "agent_message" and kind == "item.completed":
                answer = item.get("text")
            elif role == "error":
                # Codex emits an informational Item::Error when an authenticated
                # WebSocket stream reconnects over HTTPS. A successful final
                # turn is still mandatory and every tool item is rejected.
                notices.append(str(item.get("message", ""))[:350])
            elif role not in {"agent_message", "reasoning", "plan_update"}:
                raise RuntimeError(f"Outer used an unauthorized item type: {role}")
        elif kind == "turn.completed":
            complete, usage = True, event.get("usage")
        elif kind == "turn.failed":
            complete = False
            error = str(event.get("error", ""))[:350]
        elif kind == "error":
            error = str(event.get("message", ""))[:350]
    return session, answer, usage, complete, error, notices


def codex_plan(root, method, seed, generation):
    folder = round_dir(root, method, seed, generation)
    req = outer_request(root, method, seed, generation)
    if (folder / "outer-plan.json").exists():
        return read_json(folder / "outer-plan.json")
    executable = shutil.which("codex")
    if not executable:
        raise RuntimeError(
            "Authenticated Codex executable unavailable; native outer request is pending"
        )
    env = dict(os.environ)
    for key in (
        "OPENAI_API_KEY",
        "CODEX_API_KEY",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_KEY_FILE",
    ):
        env.pop(key, None)
    login = subprocess.run(
        [executable, "login", "status"], capture_output=True, env=env, timeout=30
    )
    if (
        login.returncode
        or b"using chatgpt" not in (login.stdout + login.stderr).lower()
    ):
        raise RuntimeError(
            "GPT outer requires an authenticated ChatGPT-plan Codex session"
        )
    prompt = (
        "You are the independent outer framework-design agent for the experiment below. "
        "Your sole data source is the following JSON. Use no tools, files, network or other context. "
        "Return a JSON object containing precisely hypothesis and edits, i.e. ONLY the inner plan object. "
        "Each edit must have field, value, when:{metric,op,value}. An edit's value must be a literal "
        "from edit_space[field]. The hypothesis is a short testable explanation. Up to eight edits.\n"
        + json.dumps(req, ensure_ascii=True)
    )
    properties = {
        "hypothesis": {"type": "string"},
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "value": {"type": "string"},
                    "when": {
                        "type": "object",
                        "properties": {
                            "metric": {"type": "string"},
                            "op": {"type": "string"},
                            "value": {"type": "number"},
                        },
                        "required": ["metric", "op", "value"],
                        "additionalProperties": False,
                    },
                },
                "required": ["field", "value", "when"],
                "additionalProperties": False,
            },
        },
    }
    schema = {
        "type": "object",
        "properties": properties,
        "required": ["hypothesis", "edits"],
        "additionalProperties": False,
    }
    with tempfile.TemporaryDirectory(prefix="schedule-outer-") as tmp:
        work = Path(tmp)
        contract = work / "contract.json"
        contract.write_text(json.dumps(schema), encoding="utf8")
        args = [
            executable,
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--cd",
            str(work),
            "--model",
            "gpt-6.2-sol",
            "-c",
            'model_reasoning_effort="max"',
            "--json",
            "--output-schema",
            str(contract),
            "-",
        ]
        for attempt in range(2):
            run = subprocess.run(
                args,
                input=prompt.encode(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                cwd=work,
                timeout=600,
            )
            session, answer, usage, complete, error, notices = read_turn(
                run.stdout.decode("utf8", errors="replace")
            )
            if run.returncode or not complete or not session or not answer:
                if not error:
                    error = run.stderr.decode("utf8", errors="replace").splitlines()[
                        -1:
                    ] or ["no final answer"]
                write_json(
                    folder / "outer-unavailable.json",
                    dict(model=NATIVE["model"], error=str(error)[:500]),
                )
                raise RuntimeError(f"Native Codex outer unavailable: {error}")
            try:
                plan = json.loads(answer)
                sub = dict(
                    request_hash=req["request_hash"],
                    provenance={**NATIVE, "agent_id": session},
                    plan=plan,
                )
                result = submit_outer(root, method, seed, generation, sub)
            except (ValueError, TypeError, KeyError) as exc:
                immutable(
                    folder / f"outer-rejected-{attempt}.json",
                    dict(agent_id=session, answer=answer, error=str(exc)),
                )
                if attempt:
                    raise
                prompt += (
                    "\nThe preceding reply failed schema validation: "
                    + str(exc)
                    + ". Return a corrected plan."
                )
                continue
            immutable(
                folder / "outer-native-receipt.json",
                dict(
                    auth="ChatGPT",
                    thread_id=session,
                    model=NATIVE["model"],
                    reasoning_effort="max",
                    request_hash=req["request_hash"],
                    usage=usage,
                    transport_notices=notices,
                ),
            )
            return result
