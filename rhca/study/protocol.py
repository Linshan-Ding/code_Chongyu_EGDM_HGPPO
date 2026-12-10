"""Protocol lock of the study.

The study has three stages. In the development stage anything may change, and
only the development, validation, tuning and pilot panels are used. The lock
(``python -m rhca.cli lock``) hashes the source code, the configuration with
the prompts, the pinned dependencies and the written protocol, and stores the
result in ``protocol.lock.json``. In the confirmatory stage the seeds of the
confirmatory cases and of the design runs derive from the hash of the lock,
so neither can be generated before the lock exists, and any change of the
locked material would have produced other cases.

Confirmatory work is refused unless the present source equals the approved
source. A change after the lock needs an amendment with a reason
(``lock --amend --reason ...``). Amendments are listed in the lock file and in
the report; they do not change the hash from which the seeds derive.
"""

import subprocess
from datetime import datetime, timezone

from rhca.config import ROOT
from rhca.util import file_hash, json_digest, read_json, write_json

LOCK = ROOT / "protocol.lock.json"
COVERED = ("rhca/**/*.py", "configs/**/*", "requirements.txt", "docs/protocol.md")
STUDY = "rhca-v2"


class ProtocolError(RuntimeError):
    """The requested step is not allowed in the present state of the protocol."""


def source_files(root=None):
    """Hash of every file that the lock covers, by repository path."""
    root = root or ROOT
    files = {}
    for pattern in COVERED:
        for path in root.glob(pattern):
            if path.is_file() and "__pycache__" not in path.parts:
                files[path.relative_to(root).as_posix()] = file_hash(path)
    return dict(sorted(files.items()))


def source_hash(files=None):
    return json_digest({"study": STUDY, "files": source_files() if files is None else files})


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(root):
    """Commit and state of the working tree, or None where git is not available."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, timeout=30, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                               text=True, timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": commit, "clean": not dirty}


def read(path=None):
    """The lock record, or None before the lock."""
    path = path or LOCK
    return read_json(path) if path.exists() else None


def approved(record):
    """(hash, files) of the source that the lock and its amendments approve."""
    files = dict(record["files"])
    for amendment in record["amendments"]:
        for name, value in amendment["changed"].items():
            if value is None:
                files.pop(name, None)
            else:
                files[name] = value
    return source_hash(files), dict(sorted(files.items()))


def differences(old, new):
    """Changed files between two file tables: path -> new hash, or None if removed."""
    return {name: new.get(name) for name in sorted(old.keys() | new.keys()) if old.get(name) != new.get(name)}


def lock(*, path=None, root=None, checks=()):
    """Write the lock. ``checks`` are callables that raise when a precondition fails."""
    path, root = path or LOCK, root or ROOT
    if path.exists():
        raise ProtocolError(f"{path.name} exists: a change after the lock needs "
                            "`lock --amend --reason ...`")
    if not (root / "docs" / "protocol.md").is_file():
        raise ProtocolError("docs/protocol.md is missing: the written protocol is part of the lock")
    for check in checks:
        check()
    files = source_files(root)
    record = {
        "study": STUDY,
        "locked_at": _now(),
        "lock_hash": source_hash(files),
        "files": files,
        "git": _git(root),
        "amendments": [],
    }
    write_json(path, record)
    return record


def amend(reason, *, path=None, root=None):
    """Approve the present source as an amendment of the locked protocol."""
    path, root = path or LOCK, root or ROOT
    record = read(path)
    if record is None:
        raise ProtocolError("there is no lock to amend")
    if not isinstance(reason, str) or len(reason.strip()) < 20:
        raise ProtocolError("an amendment needs a reason of at least 20 characters")
    _, old = approved(record)
    changed = differences(old, source_files(root))
    if not changed:
        raise ProtocolError("the source equals the approved protocol: nothing to amend")
    record["amendments"].append({
        "at": _now(),
        "reason": reason.strip(),
        "changed": changed,
        "source_sha256": source_hash(source_files(root)),
        "git": _git(root),
    })
    write_json(path, record)
    return record


def require_lock(*, path=None, root=None):
    """The lock record; raises ``ProtocolError`` unless the present source is approved."""
    path, root = path or LOCK, root or ROOT
    record = read(path)
    if record is None:
        raise ProtocolError("the confirmatory stage needs the protocol lock: run `python -m rhca.cli lock`")
    expected, old = approved(record)
    files = source_files(root)
    if source_hash(files) != expected:
        changed = differences(old, files)
        raise ProtocolError(
            f"the source differs from the approved protocol in {len(changed)} file(s), first "
            f"{next(iter(changed))}: restore the locked files, or record the change with "
            "`python -m rhca.cli lock --amend --reason ...`")
    return record


def state(*, path=None, root=None):
    """Summary for reports: locked or not, hashes, amendments, whether the source is approved."""
    path, root = path or LOCK, root or ROOT
    record = read(path)
    present = source_hash(source_files(root))
    if record is None:
        return {"locked": False, "source_sha256": present}
    expected, _ = approved(record)
    return {
        "locked": True,
        "lock_hash": record["lock_hash"],
        "locked_at": record["locked_at"],
        "git": record["git"],
        "approved_source_sha256": expected,
        "source_sha256": present,
        "source_is_approved": present == expected,
        "amendments": [{k: a[k] for k in ("at", "reason", "source_sha256")} | {"files": sorted(a["changed"])}
                       for a in record["amendments"]],
    }
