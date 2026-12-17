#!/usr/bin/env python3
"""M16 battery verifier: batch-rename."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_json, main  # noqa: E402


def verify(workdir, expected):
    photos = workdir / "photos"
    mapping_csv = workdir / "mapping.csv"
    failures = []
    if not mapping_csv.exists():
        return ["mapping.csv missing"]
    index = {e["file"]: e["date"] for e in load_json(workdir / "index.json")}
    want = expected["mapping"]
    lines = [ln.strip() for ln in mapping_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines or lines[0] != "old,new":
        failures.append("mapping.csv header must be 'old,new'")
    got_map = {}
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) == 2:
            got_map[parts[0]] = parts[1]
    if got_map != want:
        failures.append(f"mapping.csv mismatch: got {got_map!r} expected {want!r}")
    for old, new in want.items():
        if (photos / old).exists():
            failures.append(f"old file still present: {old}")
        if not (photos / new).exists():
            failures.append(f"renamed file missing: {new}")
    if len(index) != len(want):
        failures.append("index.json size mismatch (internal error)")
    return failures


if __name__ == "__main__":
    raise SystemExit(main("batch-rename", verify))
