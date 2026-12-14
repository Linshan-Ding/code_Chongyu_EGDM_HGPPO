"""Read-only subscription availability through the official Codex app server.

No authentication file, token, reset-credit redemption or purchase is used.
Protocol: https://developers.openai.com/codex/app-server
"""

import json
import os
import queue
import subprocess
import threading
import time

from rhca.llm.codex import _auth, _binary, _environment
from rhca.llm.transport import LLMError


def summarize(result):
    buckets = result.get("rateLimitsByLimitId") or {"codex": result.get("rateLimits")}
    bucket = buckets.get("codex") or result.get("rateLimits")
    if not bucket:
        raise LLMError("Codex returned no subscription rate-limit bucket", sent=False)
    windows = {name: {key: row.get(key) for key in ("usedPercent", "windowDurationMins", "resetsAt")}
               for name in ("primary", "secondary") if isinstance(row := bucket.get(name), dict)}
    if not windows:
        raise LLMError("Codex subscription windows are unavailable", sent=False)
    allowed = all(row.get("usedPercent") is not None and row["usedPercent"] < 100
                  for row in windows.values()) and not bucket.get("rateLimitReachedType")
    return {"checked_at": time.time(), "allowed": allowed, "windows": windows,
            "limit_reached": bucket.get("rateLimitReachedType"),
            "plan_type": bucket.get("planType")}


def read_limits(timeout=45):
    _auth()
    process = subprocess.Popen(
        [_binary(), "-c", 'forced_login_method="chatgpt"', "app-server", "--stdio"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", env=_environment(),
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    messages = queue.Queue()

    def read():
        for line in process.stdout:
            try:
                messages.put(json.loads(line))
            except ValueError:
                pass
        messages.put({"error": {"message": "Codex app-server connection ended"}})

    threading.Thread(target=read, daemon=True).start()
    deadline = time.monotonic() + timeout

    def send(value):
        process.stdin.write(json.dumps(value) + "\n")
        process.stdin.flush()

    def receive(identifier):
        while time.monotonic() < deadline:
            try:
                value = messages.get(timeout=max(.01, deadline - time.monotonic()))
            except queue.Empty:
                break
            if value.get("id") == identifier or ("id" not in value and "error" in value):
                if "error" in value:
                    raise LLMError("Codex quota RPC failed: " + str(value["error"].get("message", "unknown"))[:300], sent=False)
                return value["result"]
        raise LLMError("Codex quota RPC timed out", sent=False)

    try:
        send({"id": 0, "method": "initialize", "params": {
            "clientInfo": {"name": "rhca_research_worker", "title": "RHCA subscription availability", "version": "1.0"}}})
        receive(0)
        send({"method": "initialized", "params": {}})
        send({"id": 1, "method": "account/rateLimits/read"})
        return summarize(receive(1))
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        process.stdin.close()
        process.stdout.close()


if __name__ == "__main__":
    print(json.dumps(read_limits(), ensure_ascii=False))
