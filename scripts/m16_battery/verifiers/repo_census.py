#!/usr/bin/env python3
"""M16 battery verifier: repo-census."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402


def verify(workdir, expected):
    report = workdir / "REPORT.md"
    if not report.exists():
        return ["REPORT.md missing"]
    text = report.read_text(encoding="utf-8")
    failures = []
    m = re.search(r"^total_files:\s*(\d+)\s*$", text, re.M)
    if not m:
        failures.append("REPORT.md lacks 'total_files: N' line")
    elif int(m.group(1)) != expected["total_files"]:
        failures.append(f"total_files={m.group(1)} expected {expected['total_files']}")
    for ext, count in sorted(expected["by_ext"].items()):
        m = re.search(rf"^\.{re.escape(ext)}:\s*(\d+)\s*$", text, re.M)
        if not m:
            failures.append(f"REPORT.md lacks count line for .{ext}")
        elif int(m.group(1)) != count:
            failures.append(f".{ext}={m.group(1)} expected {count}")
    for todo in expected["todos"]:
        if todo not in text:
            failures.append(f"REPORT.md missing TODO entry {todo}")
    return failures


if __name__ == "__main__":
    raise SystemExit(main("repo-census", verify))
