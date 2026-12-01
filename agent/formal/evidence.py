"""Restore and package the authenticated sources and scheduling evidence."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from agent.paper.storage import read_json

from .protocol import PROJECT


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def output(root):
    canonical = PROJECT / "result/formal-v4/formal"
    if (
        root.resolve() == canonical
        and (PROJECT / "outputs/formal-v4/formal/交付复现核验.json").exists()
    ):
        p = PROJECT / "result/reproduction/formal-v4/published"
    elif root.parent.resolve() == (PROJECT / "result" / "formal-v4").resolve():
        p = PROJECT / "outputs" / "formal-v4" / root.name
    else:
        p = root / "published"
    p.mkdir(parents=True, exist_ok=True)
    return p


def pack(root):
    if (
        not (root / "results/blind/verified.json").exists()
        or not (root / "results/transfer/verified.json").exists()
    ):
        raise ValueError("Complete verification before packaging")
    profile = read_json(root / "registry.json")["profile"]
    dest = output(root) / (
        "正式实验证据.zip" if profile == "formal" else "工程验收证据.zip"
    )
    tmp = dest.with_suffix(".partial")
    check = {}
    signed = read_json(root / "engine.json")["scientific_sources"]
    # On a restored run, preserve the exact original reporting code and instructions too.
    source = root / "reproduction-code"
    if not source.is_dir():
        source = PROJECT
    files = set(signed) | {
        "agent/formal/publication.py",
        "README.md",
        "requirements.txt",
    }
    if (source / "AGENTS.md").is_file():
        files.add("AGENTS.md")
    if (source / "pytest.ini").is_file():
        files.add("pytest.ini")
    if (source / "reproducibility").is_dir():
        files.update(
            p.relative_to(source).as_posix()
            for p in (source / "reproducibility").iterdir()
            if p.suffix in (".py", ".json")
        )
    files.update(
        p.relative_to(source).as_posix() for p in (source / "tests").glob("*.py")
    )
    with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
        for key in sorted(files):
            src = source / key
            digest = file_hash(src)
            if key in signed and digest != signed[key]:
                raise ValueError(
                    f"Reproduction source differs from registered engine: {key}"
                )
            archived = "reproduction-code/" + key
            check[archived] = digest
            z.write(src, archived)
        for p in sorted(root.rglob("*")):
            name = p.relative_to(root)
            if (
                not p.is_file()
                or name.parts[0] in ("published", "locks", "reproduction-code")
                or p.suffix in (".lock", ".tmp", ".partial")
                or p.name == "resume.pt"
            ):
                continue
            key = name.as_posix()
            check[key] = file_hash(p)
            z.write(p, key)
        z.writestr("checksums.json", json.dumps(check, sort_keys=True))
    with ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt evidence archive")
    os.replace(tmp, dest)
    checksum = dest.with_name(dest.name + ".sha256")
    pending = checksum.with_suffix(".partial")
    pending.write_text(f"{file_hash(dest)}  {dest.name}\n", encoding="utf-8")
    os.replace(pending, checksum)
    return dest


def restore(root, evidence):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(evidence) as z:
        checks = json.loads(z.read("checksums.json"))
        if sorted(z.namelist()) != sorted([*checks, "checksums.json"]):
            raise ValueError("Evidence manifest and archive differ")
        for i, (name, h) in enumerate(checks.items()):
            if i and i % 20000 == 0:
                print(f"Verified {i:,} of {len(checks):,} archive members", flush=True)
            p = (root / name).resolve()
            if (
                not p.is_relative_to(root)
                or p == root
                or ":" in name
                or "\\" in name
            ):
                raise ValueError("Unsafe archive path")
            if p.exists():
                if file_hash(p) != h:
                    raise ValueError(f"Conflicting evidence for {name}")
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(p.suffix + ".restoring")
            with z.open(name) as source, tmp.open("wb") as dest:
                shutil.copyfileobj(source, dest, 1024 * 1024)
            if file_hash(tmp) != h:
                tmp.unlink()
                raise ValueError(f"Invalid evidence for {name}")
            tmp.replace(p)
    print("Verified and restored", len(checks), "files.", flush=True)
