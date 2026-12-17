#!/usr/bin/env python3
"""M16 battery verifier: jsonl-normalize."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402


def verify(workdir, expected):
    out = workdir / "clean.jsonl"
    if not out.exists():
        return ["clean.jsonl missing"]
    try:
        got = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    except Exception as exc:
        return [f"clean.jsonl has invalid JSON: {exc}"]
    want = sorted(expected["records"], key=lambda r: r["user_id"])
    if got != want:
        return [f"clean.jsonl mismatch: {len(got)} records, expected {len(want)} with snake_case keys, last-wins dedupe, sorted by user_id"]
    return []


if __name__ == "__main__":
    raise SystemExit(main("jsonl-normalize", verify))
