"""The v1 archive is byte-identical to the files published at commit 1dde96e."""

import hashlib
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "archive" / "v1"


def test_manifest_matches_every_archived_file():
    lines = (ARCHIVE / "MANIFEST.sha256").read_text(encoding="utf8").splitlines()
    assert len(lines) == 110
    listed = set()
    for line in lines:
        digest, name = line.split("  ", 1)
        listed.add(name)
        assert hashlib.sha256((ARCHIVE / name).read_bytes()).hexdigest() == digest, name
    on_disk = {
        p.relative_to(ARCHIVE).as_posix()
        for folder in ("outputs", "reproducibility")
        for p in (ARCHIVE / folder).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    assert on_disk == listed
