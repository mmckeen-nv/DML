#!/usr/bin/env python3
"""M16 battery verifier: word-stats."""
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
    failures = []
    files = got.get("files")
    if files != expected["per_file"]:
        failures.append(f"files={files!r} expected {expected['per_file']!r}")
    top = got.get("top_words")
    want = [[w, c] for w, c in expected["top5"]]
    if top != want:
        failures.append(f"top_words={top!r} expected {want!r}")
    return failures


if __name__ == "__main__":
    raise SystemExit(main("word-stats", verify))
