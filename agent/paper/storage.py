"""Atomic experiment records and stable content identities."""

import hashlib
import json
import os
import time
import uuid
from pathlib import Path


def json_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Monitor and final reporter can publish the same curve concurrently.
    # Each writer needs its own temporary file before the atomic replacement.
    temp = path.with_name(f"{uuid.uuid4().hex[:20]}.tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    for attempt in range(100):
        try:
            os.replace(temp, path)
            break
        except PermissionError:
            # Windows can briefly hold the destination open during another
            # publisher's rename or a dashboard read. Retry without truncation.
            if os.name != "nt" or attempt == 99:
                raise
            time.sleep(0.01)


def read_json(path):
    return json.loads(Path(path).read_text("utf-8"))
