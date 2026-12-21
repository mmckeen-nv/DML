#!/usr/bin/env python3
"""M16 battery verifier: bugfix-calc."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402


def verify(workdir, expected):
    failures = []
    if not (workdir / "calc.py").exists():
        return ["calc.py missing"]
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "test_calc.py", "-v"],
        cwd=workdir, text=True, capture_output=True, timeout=60,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
        failures.append("unittest failed: " + " | ".join(tail))
    text = (workdir / "calc.py").read_text(encoding="utf-8")
    if "return None" in text and "b == 0" in text:
        failures.append("calc.py still returns None on division by zero")
    return failures


if __name__ == "__main__":
    raise SystemExit(main("bugfix-calc", verify))
