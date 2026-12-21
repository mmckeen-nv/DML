#!/usr/bin/env python3
"""M16 battery verifier: md-toc."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402


def verify(workdir, expected):
    out = workdir / "toc.md"
    if not out.exists():
        return ["toc.md missing"]
    lines = [ln.rstrip() for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    failures = []
    for want in expected["toc_lines"]:
        if want not in lines:
            failures.append(f"toc.md missing line: {want!r}")
    if len(lines) != len(expected["toc_lines"]):
        failures.append(f"toc.md has {len(lines)} non-blank lines, expected {len(expected['toc_lines'])}")
    return failures


if __name__ == "__main__":
    raise SystemExit(main("md-toc", verify))
