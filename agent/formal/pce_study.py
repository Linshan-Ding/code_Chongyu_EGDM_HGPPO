"""Isolated supplemental study; only design or all can dispatch model requests."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from filelock import FileLock

from agent.paper.storage import json_digest, read_json
from reproducibility.pce_bundle import bundle, check_manifest
from reproducibility.pce_inputs import REGISTRY_DIGEST, SPLITS, registration
from reproducibility.release import isolated

from .assessment import curves
from .audit import verify_design_records
from .figures import chinese_fonts
from .pce_assessment import new_panel, verify_evolution
from .pce_report import publish
from .protocol import PCE_ARMS, PCE_STUDY, PROJECT, immutable
from .selection import freeze
from .study import sign, train_all

PHASE_NAMES = (
    "preflight",
    "bundle",
    "register",
    "design",
    "freeze",
    "curves",
    "evaluate",
    "verify",
    "report",
    "all",
    "status",
)
DEFAULT_ROOT = PROJECT / "result" / PCE_STUDY


def campaign_output(root):
    return (
        PROJECT / "outputs" / PCE_STUDY if root == DEFAULT_ROOT else root / "published"
    )


def preflight(*, offline):
    checked = check_manifest()
    reg = registration()
    import numpy
    import scipy
    import torch

    from .simulation import configuration

    configuration()  # Parse server-side scheduling settings without generating an instance.
    result = dict(
        study=reg["study"],
        registry=REGISTRY_DIGEST,
        bundle_files_checked=checked,
        python=sys.version.split()[0],
        numpy=numpy.__version__,
        scipy=scipy.__version__,
        torch=torch.__version__,
        cjk_font=chinese_fonts()[0].get_name(),
        cases={k: len(reg["panels"][k]) for k in ("diagnostic", "selection", *SPLITS)},
        development=sum(len(v) for k, v in reg["panels"].items() if "/" in k),
        rounds=len(PCE_ARMS) * len(reg["seeds"]) * reg["rounds"],
        network="offline",
    )
    if not offline:
        from agent.paper.deepseek_api import default_key_file, model_info

        result.update(
            network="model-catalog-only", catalog=model_info(default_key_file())
        )
    return result


def status(root, reg):
    chains = {
        f"{m}/{s}": sum(
            (root / f"variants/{m}/seed-{s}/r{n:02}/round.json").is_file()
            for n in range(1, reg["rounds"] + 1)
        )
        for m in PCE_ARMS
        for s in reg["seeds"]
    }
    errors = root / "run-errors.json"
    return dict(
        study=PCE_STUDY,
        root=str(root),
        registered=(root / "registry.json").is_file(),
        completed=sum(chains.values()),
        expected=len(chains) * reg["rounds"],
        chains=chains,
        frozen=(root / "freeze.json").is_file(),
        diagnostic_curves=(root / "results/search-curves.csv").is_file(),
        evaluated=[
            s for s in SPLITS if (root / "results" / s / "summary.json").is_file()
        ],
        verified=[
            s for s in SPLITS if (root / "results" / s / "verified.json").is_file()
        ],
        reported=(campaign_output(root) / "summary.json").is_file(),
        last_errors=read_json(errors) if errors.exists() else [],
    )


def _prepare(root, reg, phase):
    """Authenticate (and, on a fresh root, register) the supplemental campaign."""
    registry_path = root / "registry.json"
    if not registry_path.exists():
        if phase not in ("all", "register"):
            raise RuntimeError("Register this supplemental run first")
        if any(
            p.name not in ("campaign.lock", ".immutable.lock") for p in root.iterdir()
        ):
            raise ValueError(
                "A new supplemental run requires an empty dedicated directory"
            )
    immutable(registry_path, reg)
    engine = root / "engine.json"
    if engine.exists() and phase != "register":
        if read_json(engine).get("registry") != json_digest(reg):
            raise ValueError("Engine record differs from the registered protocol")
        return
    sign(root, reg)


def _execute(root, reg, phase, args):
    dest = campaign_output(root)
    if phase == "register":
        print(f"{reg['study']} registry {json_digest(reg)} at {root}", flush=True)
        return
    if phase == "report":
        publish(root, reg, dest)
        print(dest, flush=True)
        return
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("spawn")
    ) as pool:
        if phase in ("design", "all"):
            train_all(root, reg, pool, args, controls=False)
        if phase in ("freeze", "all"):
            verify_design_records(root, reg)
            freeze(root, reg, pool)
        if phase in ("curves", "all"):
            curves(root, reg, pool)
        if phase in ("evaluate", "all"):
            for split in SPLITS:
                print(split, new_panel(root, reg, pool, split), flush=True)
        if phase in ("verify", "all"):
            verify_evolution(root, reg)
            for split in SPLITS:
                print(
                    split,
                    new_panel(root, reg, pool, split, verify=True),
                    flush=True,
                )
    if phase == "all":
        publish(root, reg, dest)
        print(dest, flush=True)


def run_supplement(args):
    phase = args.phase
    if phase == "bundle":
        path, digest = bundle(PROJECT / "result/handoff")
        print(digest, path)
        return
    if phase == "preflight":
        print(json.dumps(preflight(offline=args.offline), ensure_ascii=True, indent=2))
        return
    root = isolated(args.root or DEFAULT_ROOT)
    if root.is_relative_to(PROJECT) and not root.is_relative_to(PROJECT / "result"):
        raise ValueError(
            "Choose a dedicated supplemental run directory under result/ or outside the project"
        )
    reg = registration()
    if phase == "status":
        print(json.dumps(status(root, reg), indent=2))
        return
    root.mkdir(parents=True, exist_ok=True)
    if phase == "design":
        # Design shards only append to their own method/seed round directories, so
        # several shards may share one root.  Hold the campaign lock just long
        # enough to authenticate the registered campaign before working.
        with FileLock(str(root / "campaign.lock"), timeout=600):
            _prepare(root, reg, phase)
        _execute(root, reg, phase, args)
        return
    with FileLock(str(root / "campaign.lock"), timeout=600):
        _prepare(root, reg, phase)
        _execute(root, reg, phase, args)
