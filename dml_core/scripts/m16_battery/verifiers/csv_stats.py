#!/usr/bin/env python3
"""M16 battery verifier: csv-stats."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import main  # noqa: E402


def verify(workdir, expected):
    out = workdir / "summary.csv"
    if not out.exists():
        return ["summary.csv missing"]
    with out.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    failures = []
    if not rows or rows[0] != ["sensor_id", "count", "mean", "max"]:
        return ["summary.csv header must be sensor_id,count,mean,max"]
    got = {r[0]: r for r in rows[1:] if r}
    if sorted(got) != sorted(expected):
        failures.append(f"sensors {sorted(got)} expected {sorted(expected)}")
    for sensor, exp in expected.items():
        row = got.get(sensor)
        if not row:
            continue
        if int(row[1]) != exp["count"]:
            failures.append(f"{sensor} count={row[1]} expected {exp['count']}")
        if abs(float(row[2]) - exp["mean"]) > 0.005:
            failures.append(f"{sensor} mean={row[2]} expected {exp['mean']}")
        if abs(float(row[3]) - exp["max"]) > 0.005:
            failures.append(f"{sensor} max={row[3]} expected {exp['max']}")
    return failures


if __name__ == "__main__":
    raise SystemExit(main("csv-stats", verify))
