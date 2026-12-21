"""Shared helpers for M16 battery verifier scripts.

Each verifier script takes a workdir argument and exits 0 (task complete) or
1 (incomplete), printing failure reasons to stderr. Expected values are
recomputed from scripts.m16_battery.tasks_data, never stored as goldens.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.m16_battery import tasks_data  # noqa: E402


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(task_id: str, verify) -> int:
    if len(sys.argv) not in (2, 3):
        print(f"usage: {Path(sys.argv[0]).name} <workdir> [variant]", file=sys.stderr)
        return 1
    workdir = Path(sys.argv[1])
    variant = sys.argv[2] if len(sys.argv) == 3 else None
    if not workdir.is_dir():
        fail(f"workdir does not exist: {workdir}")
        return 1
    failures = verify(workdir, tasks_data.expected(task_id, variant))
    for msg in failures:
        fail(msg)
    if not failures:
        print(f"OK: {task_id} verified in {workdir}")
    return 1 if failures else 0
