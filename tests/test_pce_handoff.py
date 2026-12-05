"""Exercise the extracted Linux handoff and Slurm's spool-path convention offline."""

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from reproducibility.pce_bundle import CONTENTS, NAME, bundle, check_manifest


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    staging = tmp_path_factory.mktemp("pkg")
    archive, digest = bundle(staging)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
    assert (
        staging / (archive.name + ".sha256")
    ).read_text().strip() == f"{digest}  {archive.name}"
    assert bundle(staging)[1] == digest
    with tarfile.open(archive) as tar:
        names = [p.name for p in tar.getmembers()]
        assert len(names) == len(set(names))
        assert not any(
            p.endswith((".pt", ".zip", ".pyc", ".pem", "deepseek.txt"))
            or "/result/" in p
            for p in names
        )
        tar.extractall(staging, filter="data")
    return staging / NAME


def test_clean_archive_preflight_and_readme_commands(
    extracted, tmp_path_factory, monkeypatch
):
    from agent.formal import pce_study, study
    from agent.formal.pce_study import PHASE_NAMES

    manifest = json.loads((extracted / CONTENTS).read_bytes())
    assert check_manifest(extracted) == len(manifest)
    doc = (extracted / "README.md").read_text(encoding="utf-8")
    for phase in set(PHASE_NAMES) - {"bundle"}:
        assert f"bash scripts/run_pce_ablation.sh {phase}" in doc
    assert "--profile pce-ablation --phase bundle --offline" in doc
    parsed = []
    monkeypatch.setattr(pce_study, "run_supplement", parsed.append)
    for line in doc.splitlines():
        cmd = re.match(r"(?:nohup )?bash scripts/run_pce_ablation\.sh (.+)", line)
        if cmd:
            phase, *flags = shlex.split(cmd[1].split(" >>")[0])
            study.main(["--profile", "pce-ablation", "--phase", phase, *flags])
    assert set(a.phase for a in parsed) == set(PHASE_NAMES) - {"bundle"}
    assert any((a.method, a.seed, a.through) == ("pce-u-only", 211, 30) for a in parsed)
    guard = tmp_path_factory.mktemp("net")
    (guard / "sitecustomize.py").write_text(
        "import sys\ndef guard(event, args):\n"
        "    if event in ('socket.connect', 'socket.getaddrinfo'):\n"
        "        raise RuntimeError('network disabled in handoff test')\nsys.addaudithook(guard)\n",
        encoding="utf-8",
    )
    env = dict(
        os.environ, PYTHONPATH=str(guard), DEEPSEEK_KEY_FILE=str(guard / "absent.txt")
    )
    cli = [sys.executable, "scripts/run_all.py", "--profile", "pce-ablation"]
    for arguments in (["--phase", "preflight", "--offline"], ["--phase", "status"]):
        proc = subprocess.run(
            cli + arguments,
            cwd=extracted,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=90,
        )
        data = json.loads(proc.stdout)
        if arguments[-1] == "--offline":
            assert data["bundle_files_checked"] == len(manifest)
            assert (
                data["development"] == 1260
                and data["rounds"] == 270
                and data["network"] == "offline"
            )
        else:
            assert data["completed"] == 0 and not data["registered"]
    assert not (extracted / "result").exists()
    assert not (extracted / "outputs/pce-ablation-v1").exists()


def test_bash_and_slurm_spool_path(extracted, tmp_path_factory):
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    bash = (
        str(git_bash)
        if os.name == "nt" and git_bash.is_file()
        else shutil.which("bash")
    )
    if not bash:
        pytest.skip("Bash executable unavailable")
    folder = tmp_path_factory.mktemp("slurm")
    script = extracted / "scripts/run_pce_ablation.sh"
    spool = folder / "slurm_script"
    shutil.copyfile(script, spool)
    subprocess.run([bash, "-n", script.as_posix()], check=True, timeout=20)
    engine = folder / "fixture-python.sh"
    engine.write_bytes(
        b'#!/usr/bin/env bash\nif [[ $1 == -c ]]; then echo 5; else printf "%s\\n" "$@"; fi\n'
    )
    engine.chmod(0o755)
    run_root = (folder / "persistent path").as_posix()
    env = dict(
        os.environ,
        PCE_PYTHON=engine.as_posix(),
        PCE_RUN_ROOT=run_root,
        PCE_WORKERS="12",
        PCE_DESIGN_WORKERS="9",
        SLURM_CPUS_PER_TASK="3",
        SLURM_SUBMIT_DIR=extracted.as_posix(),
    )
    for invoked in (spool, script):
        if invoked == script:
            env.pop("SLURM_SUBMIT_DIR")
            env.pop("SLURM_CPUS_PER_TASK")
        result = subprocess.run(
            [
                bash,
                invoked.as_posix(),
                "design",
                "--seed",
                "211",
                "--method",
                "pce-u-only",
            ],
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )
        args = result.stdout.splitlines()
        assert args[:2] == ["-u", "scripts/run_all.py"]
        options = dict(zip(args[2::2], args[3::2], strict=True))
        cap = "3" if invoked == spool else "5"
        assert options == {
            "--method": "pce-u-only",
            "--seed": "211",
            "--profile": "pce-ablation",
            "--phase": "design",
            "--root": run_root,
            "--workers": cap,
            "--design-workers": cap,
        }
    assert not (folder / "persistent path").exists()
