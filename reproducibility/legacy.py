"""Keep old formal commands usable after the registered code has been archived."""

import subprocess
import sys

from filelock import FileLock

from agent.formal.evidence import file_hash
from agent.paper.storage import read_json

from .release import (
    ARCHIVE,
    DEFAULT_WORK,
    PROJECT,
    RELEASE,
    archive_command,
    check_inputs,
    checked_snapshot,
    prepare,
)

ORIGINAL_RUN = PROJECT / "result/formal-v4/formal"
ORIGINAL_ENGINE = "38d98e9b4430c15ed9aed432928a0ab96dc68ad98c7d55556521b4e40485b6ef"


def _arguments(args):
    result = [
        "--profile",
        args.profile,
        "--phase",
        args.phase,
        "--offline",
        "--workers",
        str(args.workers),
        "--design-workers",
        str(args.design_workers),
        "--outer",
        args.outer,
    ]
    for name in ("method", "seed", "through"):
        if getattr(args, name) is not None:
            result.extend(["--" + name, str(getattr(args, name))])
    return result


def handle(args, root):
    """Return true if a request was served by the authenticated original release."""
    if not RELEASE.is_dir():
        return False
    canonical = root == ORIGINAL_RUN
    if any(
        root.is_relative_to(path)
        for path in (RELEASE, PROJECT / ".cleanup-work", PROJECT / ".git")
    ):
        raise ValueError(
            "Choose a working directory outside the published release and historical archives"
        )
    if args.phase == "solve":
        if args.root is not None and root.is_relative_to(ORIGINAL_RUN):
            raise ValueError("Choose a separate root for single-case results")
        return False
    if root != ORIGINAL_RUN and root.is_relative_to(ORIGINAL_RUN):
        raise ValueError("Choose a separate root outside the archived formal run")
    if args.profile != "formal":
        if canonical:
            raise ValueError("Choose a separate root for the smoke profile")
        return False
    if not canonical:
        engine = root / "engine.json"
        snapshot = root / "reproduction-code"
        if (
            args.phase == "restore"
            or not snapshot.is_dir()
            or not engine.is_file()
            or file_hash(engine) != ORIGINAL_ENGINE
        ):
            return False
        archive = (args.evidence or RELEASE / ARCHIVE).resolve()
        check_inputs([ARCHIVE], archive)
        snapshot = checked_snapshot(root, archive)
        if args.phase == "all":
            for phase in ("verify", "report"):
                archive_command(
                    snapshot, root, ["--phase", phase, "--workers", str(args.workers)]
                )
        else:
            archive_command(snapshot, root, _arguments(args))
        return True
    if args.phase in ("all", "report", "verify"):
        options = ["--verify-schedules"] if args.phase != "report" else []
        if args.evidence is not None:
            options.extend(["--evidence", str(args.evidence.resolve())])
        subprocess.run(
            [
                sys.executable,
                str(PROJECT / "scripts/reproduce.py"),
                *options,
                "--workers",
                str(args.workers),
            ],
            check=True,
        )
        return True
    if args.phase == "pack":
        check_inputs([ARCHIVE, ARCHIVE + ".sha256"])
        print(RELEASE / ARCHIVE)
        return True
    if args.phase == "protocol-pdf":
        check_inputs(["框架与伪代码.pdf"])
        print(RELEASE / "框架与伪代码.pdf")
        return True
    if args.phase == "status" and (root / "registry.json").is_file():
        from agent.formal.study import status

        print(status(root, read_json(root / "registry.json")))
        return True
    if args.phase == "restore" and not args.evidence:
        raise ValueError("restore requires --evidence")
    archive = (args.evidence or RELEASE / ARCHIVE).resolve()
    digest = check_inputs([ARCHIVE], archive)[ARCHIVE]
    DEFAULT_WORK.mkdir(parents=True, exist_ok=True)
    with FileLock(str(DEFAULT_WORK / ".reproduce.lock"), timeout=2):
        snapshot = prepare(DEFAULT_WORK, archive, digest)
        if args.phase != "restore":
            archive_command(snapshot, DEFAULT_WORK, _arguments(args))
    return True
