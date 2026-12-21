#!/usr/bin/env python3
"""M16 battery verifier: ini-to-json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_json, main  # noqa: E402


def verify(workdir, expected):
    out = workdir / "config.json"
    if not out.exists():
        return ["config.json missing"]
    try:
        got = load_json(out)
    except Exception as exc:
        return [f"config.json is not valid JSON: {exc}"]
    if got != expected:
        return [f"config.json mismatch: got {got!r} expected {expected!r}"]
    return []


if __name__ == "__main__":
    raise SystemExit(main("ini-to-json", verify))
