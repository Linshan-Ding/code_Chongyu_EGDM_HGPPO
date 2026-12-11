"""Authenticate the published release and run its archived verification code."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from agent.formal.evidence import file_hash, restore
from agent.paper.storage import read_json, write_json

PROJECT = Path(__file__).resolve().parents[1]
RELEASE = PROJECT / "outputs/formal-v4/formal"
MANIFEST = Path(__file__).with_name("formal-v4-sha256.json")
ARCHIVE = "正式实验证据.zip"
GRAPH_CHECKPOINT = "deployment/graph/101/epoch-030.pt"
DELIVERY = "交付复现核验.json"
DEFAULT_WORK = PROJECT / "result/reproduction/formal-v4"
DEFAULT_OUTPUT = PROJECT / "outputs/paper"


def check_inputs(names=None, evidence=None):
    checks = read_json(MANIFEST)
    if len(checks) != 55:
        raise ValueError("Expected the 55-file formal release manifest")
    if names is None:
        actual = {
            p.relative_to(RELEASE).as_posix() for p in RELEASE.rglob("*") if p.is_file()
        }
        unexpected = actual.difference(checks)
        if unexpected:
            raise ValueError(
                f"Unexpected files in the formal release: {sorted(unexpected)}"
            )
    requested = set(checks if names is None else names)
    if ARCHIVE in requested:
        archive = evidence if evidence is not None else RELEASE / ARCHIVE
        if not archive.is_file():
            raise ValueError(
                f"Full replay requires the original evidence ZIP at {archive}. "
                "Use --evidence PATH to specify its location."
            )
        if file_hash(archive) != checks[ARCHIVE]:
            raise ValueError(f"Altered evidence ZIP: {archive}")
        requested.remove(ARCHIVE)
        if GRAPH_CHECKPOINT in requested and not (RELEASE / GRAPH_CHECKPOINT).is_file():
            member = GRAPH_CHECKPOINT.removeprefix("deployment/")
            with ZipFile(archive) as bundle, bundle.open(member) as checkpoint:
                digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
            if digest != checks[GRAPH_CHECKPOINT]:
                raise ValueError(f"Altered archived checkpoint: {member}")
            requested.remove(GRAPH_CHECKPOINT)
    for name in sorted(requested):
        path = RELEASE / name
        if not path.is_file() or file_hash(path) != checks[name]:
            raise ValueError(f"Missing or altered release file: {path}")
    return checks


def isolated(path, *, manuscript=False):
    path = path.resolve()
    protected = (
        PROJECT / "outputs/formal-v4",
        PROJECT / "outputs/pce-ablation-v1",
        DEFAULT_OUTPUT if manuscript else PROJECT / "outputs/manuscript",
        PROJECT / "result/formal-v4",
        PROJECT / "reproducibility",
        PROJECT / "paper_assets",
        PROJECT / ".cleanup-work",
        PROJECT / ".git",
    )
    if manuscript:
        protected += (PROJECT / "result/pce-ablation-v1", PROJECT / "result/school-results")
    if any(path.is_relative_to(p) or p.is_relative_to(path) for p in protected):
        raise ValueError(f"Choose a separate reproduction directory: {path}")
    return path


def prepare(work, archive, digest):
    marker = work / ".reproduction-source.json"
    identity = {"release_sha256": digest}
    if marker.exists():
        if read_json(marker) != identity:
            raise ValueError("Working directory belongs to a different release")
    else:
        if any(p.name != ".reproduce.lock" for p in work.iterdir()):
            raise ValueError(f"Choose an empty work directory: {work}")
        write_json(marker, identity)
    restore(work, archive)
    return checked_snapshot(work, archive)


def checked_snapshot(work, archive):
    """Authenticate the report code as well as the registered scientific sources."""
    snapshot = work / "reproduction-code"
    with ZipFile(archive) as bundle:
        checks = json.loads(bundle.read("checksums.json"))
    expected = {
        name: digest
        for name, digest in checks.items()
        if name.startswith("reproduction-code/")
    }
    for name, digest in expected.items():
        if file_hash(work / name) != digest:
            raise ValueError(f"Archived source mismatch: {name}")
    for path in snapshot.rglob("*"):
        if (
            path.suffix in (".py", ".pyd", ".so", ".yaml")
            and path.relative_to(work).as_posix() not in expected
        ):
            raise ValueError(f"Unexpected source in the restored snapshot: {path}")
    signed = read_json(work / "engine.json")["scientific_sources"]
    if any(
        expected.get("reproduction-code/" + name) != value
        for name, value in signed.items()
    ):
        raise ValueError(
            "Archived scientific sources differ from the registered engine"
        )
    return snapshot


def archive_command(snapshot, work, args):
    env = os.environ.copy()
    for key in (
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_KEY_FILE",
        "OPENAI_API_KEY",
        "PYTHONPATH",
    ):
        env.pop(key, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(snapshot / "scripts/run_all.py"),
            "--root",
            str(work),
            *args,
        ],
        cwd=snapshot,
        env=env,
        check=True,
    )


def check_rebuilt(work, *, schedules):
    import pymupdf

    original = read_json(RELEASE / DELIVERY)
    published = work / "published"
    hashes = original["byte_identical_rebuilt_files"]
    for name, expected in hashes.items():
        if file_hash(published / name) != expected:
            raise ValueError(f"Rebuilt file differs from the published record: {name}")
    pdfs = {}
    for name, expected in original["rebuilt_pdf_text"].items():
        with pymupdf.open(published / name) as doc:
            content = "\f".join(page.get_text() for page in doc)
            pixels = [
                hashlib.sha256(page.get_pixmap(alpha=False).samples).hexdigest()
                for page in doc
            ]
            text_digest = hashlib.sha256(content.encode()).hexdigest()
            if len(doc) != expected["pages"] or text_digest != expected["text_sha256"]:
                raise ValueError(f"Rebuilt PDF pagination or text differs: {name}")
            pdfs[name] = {
                "pages": len(doc),
                "text_sha256": text_digest,
                "render_matches_original": pixels == expected["rendered_page_sha256"],
            }
    panels = {}
    for split, expected in original["verified_panels"].items():
        result = read_json(published / split / "summary.json")
        counts = (
            len(result["methods"]),
            result["case_count"],
            result["method_cases"],
            result["witness_count"],
        )
        if counts != (
            expected["methods"],
            expected["cases"],
            expected["method_cases"],
            expected["physically_replayed_schedules"],
        ):
            raise ValueError(f"Incomplete rebuilt {split} panel")
        panels[split] = {
            "methods": counts[0],
            "cases": counts[1],
            "method_cases": counts[2],
            "archived_schedules": counts[3],
        }
        orders = read_json(published / split / "order-audit.json")[
            "order_completions_checked"
        ]
        if orders != expected["orders_recalculated"]:
            raise ValueError(f"Incomplete order-level audit for {split}")
        panels[split]["order_completions_checked"] = orders
        if schedules:
            panels[split]["replayed_schedules"] = counts[3]
    return {
        "original_release_files": 55,
        "evidence_sha256": original["archive_sha256"],
        "byte_identical_rebuilt_files": len(hashes),
        "pdfs": pdfs,
        "panels": panels,
    }
