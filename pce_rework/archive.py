"""Pack simulation witnesses on a compute node. Never include credentials or other jobs."""
import argparse
import os
import re
import tarfile
from collections import Counter
from pathlib import Path

from rhca.util import file_hash, immutable, json_digest, read_json

CACHES = ("design-cache", "evaluation-cache", "reference-cache")
ARCHIVE = "episode-witnesses.tar"
CHECKS = "episode-witnesses.json"
MEMBER = re.compile(r"(design-cache|evaluation-cache|reference-cache)/episodes/[0-9a-f]{24}/[0-9a-f]{24}\.json\.gz")


def receipt(home, counts):
    path = home / ARCHIVE
    if set(counts) != set(CACHES):
        raise ValueError("No records for at least one required cache")
    return {"batch": home.name, "registration": json_digest(read_json(home / "registration.json")),
            "formal": json_digest(read_json(home / "formal-verified.json")),
            "counts": dict(counts), "bytes": path.stat().st_size, "sha256": file_hash(path)}


def pack(home):
    if not (home / "formal-verified.json").is_file() or not read_json(home / "pilot-gate.json")["passed"]:
        raise ValueError("Missing completed study")
    temporary = home / (ARCHIVE + ".part")
    if (home / CHECKS).is_file():
        return check(home)
    counts = Counter()
    with tarfile.open(temporary, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for cache in CACHES:
            for path in sorted((home / cache / "episodes").glob("*/*.json.gz")):
                name = path.relative_to(home).as_posix()
                if (not MEMBER.fullmatch(name) or path.is_symlink() or not path.is_file()
                        or not path.resolve().is_relative_to(home.resolve()) or not path.stat().st_size):
                    raise ValueError("Unexpected episode path")
                tar.add(path, arcname=name, recursive=False)
                counts[cache] += 1
            print(cache, counts[cache], flush=True)
    os.replace(temporary, home / ARCHIVE)
    return immutable(home / CHECKS, receipt(home, counts))


def check(home):
    with tarfile.open(home / ARCHIVE, mode="r:") as tar:
        counts = Counter()
        seen = set()
        for member in tar:
            match = MEMBER.fullmatch(member.name)
            if not (match and member.isfile() and member.size > 0 and member.name not in seen):
                raise ValueError("Unexpected or duplicate archive entry")
            counts[match.group(1)] += 1
            seen.add(member.name)
    result = receipt(home, counts)
    if result != read_json(home / CHECKS):
        raise ValueError("Archive integrity check failed")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("home", type=Path)
    cli.add_argument("--pack", action="store_true")
    args = cli.parse_args()
    print((pack if args.pack else check)(args.home))
