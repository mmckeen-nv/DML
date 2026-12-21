#!/usr/bin/env python3
"""M16 battery verifier: env-probe."""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_json, main  # noqa: E402


def verify(workdir, expected):
    out = workdir / "env.json"
    if not out.exists():
        return ["env.json missing"]
    try:
        got = load_json(out)
    except Exception as exc:
        return [f"env.json is not valid JSON: {exc}"]
    failures = []
    for field in expected["fields"]:
        if field not in got:
            failures.append(f"env.json missing field {field}")
    pv = str(got.get("python_version", ""))
    if not re.fullmatch(r"\d+\.\d+", pv):
        failures.append(f"python_version must be 'major.minor', got {pv!r}")
    if got.get("platform") != sys.platform:
        failures.append(f"platform={got.get('platform')!r} expected {sys.platform!r}")
    if got.get("cpu_count") != os.cpu_count():
        failures.append(f"cpu_count={got.get('cpu_count')!r} expected {os.cpu_count()!r}")
    if got.get("txt_file_count") != expected["txt_file_count"]:
        failures.append(f"txt_file_count={got.get('txt_file_count')!r} expected {expected['txt_file_count']}")
    return failures


if __name__ == "__main__":
    raise SystemExit(main("env-probe", verify))
