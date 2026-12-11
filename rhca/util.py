"""Content identities, atomic records, write-once files and worker pools."""

import gzip
import hashlib
import json
import multiprocessing
import os
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from filelock import FileLock


def json_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _replace(temp, path):
    for attempt in range(100):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            # Windows can hold the destination open briefly during a concurrent read.
            if os.name != "nt" or attempt == 99:
                raise
            time.sleep(0.01)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{uuid.uuid4().hex[:20]}.tmp")
    try:
        temp.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        _replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text("utf-8"))


def packed_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{uuid.uuid4().hex[:20]}.tmp")
    try:
        with gzip.open(temp, "wt", encoding="utf8", compresslevel=2) as stream:
            json.dump(value, stream, allow_nan=False, separators=(",", ":"))
        _replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def packed_read(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return json.load(stream)


def immutable(path, value):
    """Write ``value`` once; a later call with another value is an error."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path.parent / ".immutable.lock"), timeout=120):
        if path.exists():
            if read_json(path) != value:
                raise ValueError(f"Immutable record changed: {path}")
        else:
            write_json(path, value)
    return value


def seed_for(label):
    """A 32-bit seed that depends only on the label text."""
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "big")


def usable_cpus():
    """CPUs this process may use (the allocation of a batch job, not the whole node).

    A Slurm cluster does not always bind a job to its CPUs, so the CPUs a
    Slurm job was given count as well when the scheduler names them.
    """
    count = os.process_cpu_count() or 1
    for name in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        value = os.environ.get(name, "").strip()
        if value.isdigit() and int(value) > 0:
            return max(1, min(count, int(value)))
    return count


def process_pool(workers):
    """A pool of freshly started interpreters.

    Workers are started with "spawn" on every platform: a forked child of a
    process that also runs threads (the concurrent model calls) can inherit a
    held lock, and Windows has no fork. The functions sent to the pool must
    therefore be importable and must not rely on state set after import.
    """
    return ProcessPoolExecutor(max(1, int(workers)), mp_context=multiprocessing.get_context("spawn"))
