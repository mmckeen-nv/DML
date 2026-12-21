#!/usr/bin/env python3
"""M16 battery verifier: log-triage."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402


def verify(workdir, expected):
    failures = []
    report = workdir / "report.md"
    if not report.exists():
        return ["report.md missing"]
    text = report.read_text(encoding="utf-8")
    m = re.search(r"^total_errors:\s*(\d+)\s*$", text, re.M)
    if not m:
        failures.append("report.md lacks 'total_errors: N' line")
    elif int(m.group(1)) != expected["total_errors"]:
        failures.append(f"total_errors={m.group(1)} expected {expected['total_errors']}")
    for code, count in sorted(expected["counts"].items()):
        m = re.search(rf"^{re.escape(code)}:\s*(\d+)\s*$", text, re.M)
        if not m:
            failures.append(f"report.md lacks line for {code}")
        elif int(m.group(1)) != count:
            failures.append(f"{code}={m.group(1)} expected {count}")
    return failures


if __name__ == "__main__":
    raise SystemExit(main("log-triage", verify))
