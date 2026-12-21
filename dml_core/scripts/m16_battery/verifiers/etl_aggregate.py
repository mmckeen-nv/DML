#!/usr/bin/env python3
"""M16 battery verifier: etl-aggregate."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_json, main  # noqa: E402


def verify(workdir, expected):
    out = workdir / "stats.json"
    if not out.exists():
        return ["stats.json missing"]
    try:
        got = load_json(out)
    except Exception as exc:
        return [f"stats.json is not valid JSON: {exc}"]
    if got != expected["stats"]:
        return [f"stats.json mismatch: got {got!r} expected {expected['stats']!r}"]
    return []


if __name__ == "__main__":
    raise SystemExit(main("etl-aggregate", verify))
