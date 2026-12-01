"""Atomic CSV output shared by historical and paper reports."""

import csv
import os
import uuid


def csv_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot publish an empty table")
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
