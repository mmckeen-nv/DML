#!/usr/bin/env python3
"""M16 battery verifier: access-log-top."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402


def verify(workdir, expected):
    out = workdir / "summary.md"
    if not out.exists():
        return ["summary.md missing"]
    text = out.read_text(encoding="utf-8")
    failures = []
    m = re.search(r"^total_5xx:\s*(\d+)\s*$", text, re.M)
    if not m:
        failures.append("summary.md lacks 'total_5xx: N' line")
    elif int(m.group(1)) != expected["total_5xx"]:
        failures.append(f"total_5xx={m.group(1)} expected {expected['total_5xx']}")
    for endpoint, count in expected["top3"]:
        m = re.search(rf"^-\s*{re.escape(endpoint)}:\s*(\d+)\s*$", text, re.M)
        if not m:
            failures.append(f"summary.md missing top-3 entry for {endpoint}")
        elif int(m.group(1)) != count:
            failures.append(f"{endpoint}={m.group(1)} expected {count}")
    return failures


if __name__ == "__main__":
    raise SystemExit(main("access-log-top", verify))
