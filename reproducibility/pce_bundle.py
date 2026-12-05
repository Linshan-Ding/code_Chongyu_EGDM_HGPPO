"""Create a deterministic Linux handoff from an explicit allowlist of study inputs."""

import gzip
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

from agent.formal.evidence import file_hash
from agent.formal.protocol import PROJECT

from .pce_inputs import REGISTRY_GZ, RELEASE_FILES, registration
from .release import MANIFEST, RELEASE

NAME = "pce-ablation-server"
CONTENTS = "handoff-files.json"


def files():
    paths = [
        PROJECT / n
        for n in ("README.md", "requirements.txt", "pytest.ini", "AGENTS.md")
    ]
    for folder in (
        "agent",
        "configs",
        "data",
        "environment",
        "reproducibility",
        "scripts",
    ):
        for path in (PROJECT / folder).rglob("*"):
            if (
                path.is_file()
                and path.suffix in {".py", ".yaml"}
                and "__pycache__" not in path.parts
            ):
                paths.append(path)
    paths.extend((PROJECT / "tests").glob("test_pce*.py"))
    paths.extend((MANIFEST, REGISTRY_GZ, PROJECT / "scripts/run_pce_ablation.sh"))
    paths.extend(RELEASE / name for name in RELEASE_FILES)
    return {p.relative_to(PROJECT).as_posix(): p for p in sorted(paths)}


def check_manifest(project=PROJECT):
    path = project / CONTENTS
    if not path.exists():
        return None  # Source checkout. The registry and release inputs have independent signatures.
    manifest = json.loads(path.read_bytes())
    for name, digest in manifest.items():
        resolved = (project / name).resolve()
        if (
            not resolved.is_relative_to(project.resolve())
            or file_hash(resolved) != digest
        ):
            raise ValueError(f"Handoff file differs from its manifest: {name}")
    return len(manifest)


def bundle(folder):
    registration()
    entries = files()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{NAME}.tar.gz"
    with NamedTemporaryFile(dir=folder, delete=False, suffix=".tmp") as temp:
        tmp = Path(temp.name)
    try:
        with (
            tmp.open("wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed,
        ):
            with tarfile.open(
                fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT
            ) as tar:

                def add(name, data):
                    info = tarfile.TarInfo(f"{NAME}/{name}")
                    info.size = len(data)
                    info.mode = 0o755 if name.endswith(".sh") else 0o644
                    tar.addfile(info, io.BytesIO(data))

                hashes = {}
                for name, path in entries.items():
                    data = path.read_bytes()
                    hashes[name] = hashlib.sha256(data).hexdigest()
                    add(name, data)
                add(CONTENTS, json.dumps(hashes, sort_keys=True, indent=2).encode())
        digest = file_hash(tmp)
        os.replace(tmp, target)
        with NamedTemporaryFile(
            dir=folder, mode="wb", delete=False, suffix=".tmp"
        ) as sidecar:
            sidecar.write(f"{digest}  {target.name}\n".encode("ascii"))
        os.replace(sidecar.name, target.with_suffix(".gz.sha256"))
        return target, digest
    finally:
        tmp.unlink(missing_ok=True)
