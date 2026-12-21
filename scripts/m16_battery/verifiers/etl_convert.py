#!/usr/bin/env python3
"""M16 battery verifier: etl-convert."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_json, main  # noqa: E402


def verify(workdir, expected):
    out = workdir / "clean.json"
    if not out.exists():
        return ["clean.json missing"]
    try:
        got = load_json(out)
    except Exception as exc:
        return [f"clean.json is not valid JSON: {exc}"]
    if got != expected["clean"]:
        return [f"clean.json mismatch: {len(got) if isinstance(got, list) else '?'} rows, expected {len(expected['clean'])} typed rows"]
    return []


if __name__ == "__main__":
    raise SystemExit(main("etl-convert", verify))
