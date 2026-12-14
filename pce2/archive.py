"""Pack and check the order-level records of R2 only, without any API files."""

import argparse
import os
import re
import tarfile
from collections import Counter
from pathlib import Path

from rhca.util import file_hash, immutable, json_digest, read_json

ARCHIVE = "episode-witnesses.tar"
CHECKS = "episode-witnesses.json"
CACHES = ("design", "references", "assessment", "formal-references") + tuple(
    f"formal-sim/{key}/assessment"
    for key in ("formal", "confirmatory", "generalisation", "tiny")
)
MEMBER = re.compile(
    "("
    + "|".join(map(re.escape, CACHES))
    + r")/episodes/[0-9a-f]{24}/[0-9a-f]{24}\.json\.gz"
)


def receipt(home, counts):
    if set(counts) != set(CACHES) or min(counts.values()) <= 0:
        raise ValueError("Empty or unexpected cache")
    path = home / ARCHIVE
    return {
        "batch": home.name,
        "digests": {
            key: json_digest(read_json(home / (key + ".json")))
            for key in ("plan", "lock", "gate", "cache-layout", "complete")
        },
        "counts": dict(counts),
        "bytes": path.stat().st_size,
        "sha256": file_hash(path),
    }


def pack(home):
    if (
        not read_json(home / "complete.json")["verified"]
        or not read_json(home / "gate.json")["passed"]
    ):
        raise ValueError("R2 has not completed")
    if (home / CHECKS).is_file():
        return check(home)
    partial = home / (ARCHIVE + ".part")
    counts = Counter()
    with tarfile.open(partial, mode="w", format=tarfile.USTAR_FORMAT) as dst:
        for cache in CACHES:
            for path in sorted((home / cache / "episodes").glob("*/*.json.gz")):
                name = path.relative_to(home).as_posix()
                if (
                    not MEMBER.fullmatch(name)
                    or path.is_symlink()
                    or not path.is_file()
                    or not path.resolve().is_relative_to(home.resolve())
                    or not path.stat().st_size
                ):
                    raise ValueError("Invalid source file")
                dst.add(path, arcname=name, recursive=False)
                counts[cache] += 1
            print(cache, counts[cache], flush=True)
    os.replace(partial, home / ARCHIVE)
    return immutable(home / CHECKS, receipt(home, counts))


def check(home):
    counts = Counter()
    seen = set()
    with tarfile.open(home / ARCHIVE, "r:") as src:
        for item in src:
            match = MEMBER.fullmatch(item.name)
            if not match or item.name in seen or not item.isfile() or item.size <= 0:
                raise ValueError("Unexpected or duplicate archive member")
            seen.add(item.name)
            counts[match.group(1)] += 1
    result = receipt(home, counts)
    if result != read_json(home / CHECKS):
        raise ValueError("Downloaded archive is inconsistent")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("home", type=Path)
    cli.add_argument("--pack", action="store_true")
    args = cli.parse_args()
    print((pack if args.pack else check)(args.home))
