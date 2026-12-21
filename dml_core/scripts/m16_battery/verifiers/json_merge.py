#!/usr/bin/env python3
"""M16 battery verifier: json-merge."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_json, main  # noqa: E402


def verify(workdir, expected):
    out = workdir / "merged.json"
    if not out.exists():
        return ["merged.json missing"]
    try:
        got = load_json(out)
    except Exception as exc:
        return [f"merged.json is not valid JSON: {exc}"]
    if got != expected["merged"]:
        return [f"merged.json mismatch: got {got!r} expected {expected['merged']!r}"]
    return []


if __name__ == "__main__":
    raise SystemExit(main("json-merge", verify))
