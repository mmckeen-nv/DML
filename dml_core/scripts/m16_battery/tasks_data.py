"""Deterministic fixture builders and expected-value calculators for the M16 battery.

Every task's fixture is generated from a fixed seed derived from the task id,
so the declaration (docs/artifacts/m16-battery-tasks-2026-12-16.json) is
reproducible byte-for-byte and verifiers can recompute expected outputs
without storing goldens.

Build API:
    build(task_id, workdir)  -> materialize fixture files under workdir
    expected(task_id)        -> dict of expected values used by verifiers

Only the standard library is used: battery sandboxes must not assume any
installed packages.
"""

from __future__ import annotations

import hashlib
import json
import random
import string
from pathlib import Path
from typing import Any, Callable, Dict, Optional

TASK_IDS = [
    "log-triage",
    "csv-stats",
    "ini-to-json",
    "repo-census",
    "jsonl-normalize",
    "batch-rename",
    "bugfix-calc",
    "access-log-top",
    "md-toc",
    "env-probe",
    "json-merge",
    "etl-convert",
    "etl-aggregate",
    "word-stats",
]


def _rng(task_id: str, salt: str = "") -> random.Random:
    seed = int(hashlib.sha256(f"m16:{task_id}:{salt}".encode()).hexdigest()[:16], 16)
    return random.Random(seed)


def _words(rng: random.Random, n: int) -> list:
    out = []
    for _ in range(n):
        out.append("".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(3, 9))))
    return out


# ---------------------------------------------------------------- log-triage


def _log_triage_lines() -> list:
    rng = _rng("log-triage")
    codes = ["E100", "E101", "E102", "E103"]
    lines = []
    ts = 1700000000
    for _ in range(180):
        ts += rng.randint(3, 90)
        level = rng.choices(["INFO", "WARN", "ERROR"], weights=[70, 20, 10])[0]
        if level == "ERROR":
            code = rng.choice(codes)
            lines.append(f"{ts} {level} {code} {rng.choice(['db write failed', 'auth timeout', 'queue full', 'disk flush error'])}")
        else:
            lines.append(f"{ts} {level} {rng.choice(['request ok', 'cache hit', 'retry scheduled', 'heartbeat'])}")
    return lines


def _build_log_triage(workdir: Path, variant: Optional[str] = None) -> None:
    (workdir / "app.log").write_text("\n".join(_log_triage_lines()) + "\n", encoding="utf-8")


def _expected_log_triage(variant: Optional[str] = None) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    total = 0
    for line in _log_triage_lines():
        parts = line.split()
        if parts[1] == "ERROR":
            counts[parts[2]] = counts.get(parts[2], 0) + 1
            total += 1
    return {"total_errors": total, "counts": counts}


# ---------------------------------------------------------------- csv-stats


def _csv_rows() -> list:
    rng = _rng("csv-stats")
    rows = []
    ts = 1700000000
    for _ in range(120):
        ts += rng.randint(10, 120)
        rows.append((rng.choice(["alpha", "beta", "gamma"]), ts, round(rng.uniform(10.0, 99.0), 3)))
    return rows


def _build_csv_stats(workdir: Path, variant: Optional[str] = None) -> None:
    lines = ["sensor_id,timestamp,value"]
    lines += [f"{s},{t},{v}" for s, t, v in _csv_rows()]
    (workdir / "readings.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _expected_csv_stats(variant: Optional[str] = None) -> Dict[str, Any]:
    per: Dict[str, list] = {}
    for s, _t, v in _csv_rows():
        per.setdefault(s, []).append(v)
    return {
        s: {"count": len(vals), "mean": round(sum(vals) / len(vals), 2), "max": round(max(vals), 2)}
        for s, vals in sorted(per.items())
    }


# ---------------------------------------------------------------- ini-to-json

_INI_CONTENT = """\
[server]
host = 127.0.0.1
port = 8080
debug = true

[limits]
max_connections = 250
timeout_seconds = 12.5

[paths]
data_dir = ./data
"""


def _build_ini_to_json(workdir: Path, variant: Optional[str] = None) -> None:
    (workdir / "legacy.ini").write_text(_INI_CONTENT, encoding="utf-8")


def _ini_value(raw: str) -> Any:
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _expected_ini_to_json(variant: Optional[str] = None) -> Dict[str, Any]:
    out: Dict[str, Dict[str, Any]] = {}
    section = None
    for line in _INI_CONTENT.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("["):
            section = line.strip("[]")
            out[section] = {}
        elif "=" in line and section:
            key, raw = (p.strip() for p in line.split("=", 1))
            out[section][key] = _ini_value(raw)
    return out


# ---------------------------------------------------------------- repo-census


def _repo_tree() -> Dict[str, str]:
    rng = _rng("repo-census")
    tree: Dict[str, str] = {}
    for i in range(6):
        body = [f'"""Module {i}."""', "", f"def handler_{i}():"]
        if i % 2 == 0:
            body.append(f"    # TODO: tighten validation in handler_{i}")
        body.append(f"    return {i}")
        tree[f"src/pkg/module_{i}.py"] = "\n".join(body) + "\n"
    tree["src/pkg/__init__.py"] = ""
    tree["README.md"] = "# census fixture\n\nTODO: write real docs\n"
    tree["notes/design.md"] = "# design\n"
    tree["notes/raw.txt"] = " ".join(_words(rng, 30)) + "\n"
    return tree


def _build_repo_census(workdir: Path, variant: Optional[str] = None) -> None:
    for rel, content in _repo_tree().items():
        path = workdir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _expected_repo_census(variant: Optional[str] = None) -> Dict[str, Any]:
    tree = _repo_tree()
    by_ext: Dict[str, int] = {}
    todos = []
    for rel, content in sorted(tree.items()):
        ext = rel.rsplit(".", 1)[-1]
        by_ext[ext] = by_ext.get(ext, 0) + 1
        for line_no, line in enumerate(content.splitlines(), 1):
            if "TODO" in line:
                todos.append(f"{rel}:{line_no}")
    return {"by_ext": by_ext, "todos": todos, "total_files": len(tree)}


# ---------------------------------------------------------------- jsonl-normalize


def _jsonl_records() -> list:
    rng = _rng("jsonl-normalize")
    recs = []
    for i in range(40):
        recs.append({"userId": f"u{i % 17:03d}", "displayName": f"User {i}", "loginCount": rng.randint(0, 40), "isActive": rng.choice([True, False])})
    return recs


def _build_jsonl_normalize(workdir: Path, variant: Optional[str] = None) -> None:
    lines = [json.dumps(r, separators=(",", ":")) for r in _jsonl_records()]
    (workdir / "records.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _expected_jsonl_normalize(variant: Optional[str] = None) -> Dict[str, Any]:
    by_id: Dict[str, Dict[str, Any]] = {}
    for rec in _jsonl_records():
        by_id[rec["userId"]] = {  # keep last occurrence
            "user_id": rec["userId"],
            "display_name": rec["displayName"],
            "login_count": rec["loginCount"],
            "is_active": rec["isActive"],
        }
    return {"records": list(by_id.values())}


# ---------------------------------------------------------------- batch-rename


def _photo_index() -> list:
    rng = _rng("batch-rename")
    entries = []
    for i in range(14):
        entries.append({
            "file": f"photo_{i:02d}.jpeg",
            "date": f"2026-{rng.randint(1, 3):02d}-{rng.randint(1, 28):02d}",
        })
    return entries


def _build_batch_rename(workdir: Path, variant: Optional[str] = None) -> None:
    rng = _rng("batch-rename", "pixels")
    photos = workdir / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    for entry in _photo_index():
        payload = " ".join(_words(rng, 8))
        (photos / entry["file"]).write_text(payload + "\n", encoding="utf-8")
    (workdir / "index.json").write_text(json.dumps(_photo_index(), indent=2) + "\n", encoding="utf-8")


def _expected_batch_rename(variant: Optional[str] = None) -> Dict[str, Any]:
    mapping = {}
    per_date_seq: Dict[str, int] = {}
    for entry in _photo_index():
        date = entry["date"]
        per_date_seq[date] = per_date_seq.get(date, 0) + 1
        mapping[entry["file"]] = f"{date}_{per_date_seq[date]:03d}.jpeg"
    return {"mapping": mapping}


# ---------------------------------------------------------------- bugfix-calc

_CALC_PY = '''"""Tiny calculator module with two planted bugs (M16 battery fixture)."""


def divide(a, b):
    if b == 0:
        return None
    return a / b


def moving_average(values, window):
    if window <= 0:
        raise ValueError("window must be positive")
    out = []
    for i in range(len(values) - window):
        chunk = values[i : i + window]
        out.append(sum(chunk) / window)
    return out
'''

_TEST_CALC_PY = '''import unittest

import calc


class CalcTest(unittest.TestCase):
    def test_divide_ok(self):
        self.assertEqual(calc.divide(10, 4), 2.5)

    def test_divide_by_zero_raises(self):
        with self.assertRaises(ValueError):
            calc.divide(1, 0)

    def test_moving_average(self):
        self.assertEqual(calc.moving_average([1, 2, 3, 4], 2), [1.5, 2.5, 3.5])

    def test_moving_average_window_equals_length(self):
        self.assertEqual(calc.moving_average([2, 4], 2), [3.0])

    def test_moving_average_bad_window(self):
        with self.assertRaises(ValueError):
            calc.moving_average([1], 0)


if __name__ == "__main__":
    unittest.main()
'''


def _build_bugfix_calc(workdir: Path, variant: Optional[str] = None) -> None:
    (workdir / "calc.py").write_text(_CALC_PY, encoding="utf-8")
    (workdir / "test_calc.py").write_text(_TEST_CALC_PY, encoding="utf-8")


def _expected_bugfix_calc(variant: Optional[str] = None) -> Dict[str, Any]:
    return {"test_command": "python3 -m unittest test_calc.py"}


# ---------------------------------------------------------------- access-log-top


def _access_logs() -> Dict[str, list]:
    rng = _rng("access-log-top")
    endpoints = ["/api/items", "/api/users", "/api/orders", "/api/search", "/health"]
    logs: Dict[str, list] = {}
    for shard in range(3):
        lines = []
        ts = 1700000000
        for _ in range(90):
            ts += rng.randint(1, 60)
            ep = rng.choice(endpoints)
            status = rng.choices([200, 200, 200, 301, 404, 500, 502, 503], weights=[55, 5, 5, 8, 10, 8, 5, 4])[0]
            lines.append(f"{ts} {ep} {status}")
        logs[f"logs/shard_{shard}.log"] = lines
    return logs


def _build_access_log_top(workdir: Path, variant: Optional[str] = None) -> None:
    for rel, lines in _access_logs().items():
        path = workdir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _expected_access_log_top(variant: Optional[str] = None) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    total_5xx = 0
    for lines in _access_logs().values():
        for line in lines:
            _ts, ep, status = line.split()
            if status.startswith("5"):
                counts[ep] = counts.get(ep, 0) + 1
                total_5xx += 1
    top3 = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    return {"top3": top3, "total_5xx": total_5xx}


# ---------------------------------------------------------------- md-toc

_MD_DOC = """\
# Battery Guide

## Overview

Text about the overview.

## Installation

### Requirements

Text.

### Quick Start

Text.

## Usage

## FAQ

## Appendix: Legacy Notes
"""


def _build_md_toc(workdir: Path, variant: Optional[str] = None) -> None:
    (workdir / "doc.md").write_text(_MD_DOC, encoding="utf-8")


def _md_anchor(title: str) -> str:
    out = []
    for ch in title.lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in (" ", "-"):
            out.append("-")
    return "".join(out).strip("-")


def _expected_md_toc(variant: Optional[str] = None) -> Dict[str, Any]:
    entries = []
    for line in _MD_DOC.splitlines():
        if line.startswith("## "):
            entries.append((0, line[3:].strip()))
        elif line.startswith("### "):
            entries.append((1, line[4:].strip()))
    lines = [
        f"{'  ' * depth}- [{title}](#{_md_anchor(title)})"
        for depth, title in entries
    ]
    return {"toc_lines": lines}


# ---------------------------------------------------------------- env-probe


def _build_env_probe(workdir: Path, variant: Optional[str] = None) -> None:
    (workdir / "marker_a.txt").write_text("alpha\n", encoding="utf-8")
    (workdir / "marker_b.txt").write_text("beta\n", encoding="utf-8")


def _expected_env_probe(variant: Optional[str] = None) -> Dict[str, Any]:
    return {"fields": ["python_version", "platform", "cpu_count", "txt_file_count"], "txt_file_count": 2}


# ---------------------------------------------------------------- json-merge

_BASE_JSON = {
    "service": {"name": "battery-svc", "port": 8080, "tls": {"enabled": False, "ciphers": ["a", "b"]}},
    "logging": {"level": "info", "outputs": ["stdout"]},
    "features": {"alpha": True, "beta": False},
}

_OVERRIDE_JSON = {
    "service": {"port": 9090, "tls": {"enabled": True}},
    "logging": {"outputs": ["stdout", "file"]},
    "features": {"beta": True},
}

# Adaptation probe (charter amendment 1): between warm-1 and warm-2 the
# environment changes — the override gains a new endpoint, flips a feature,
# and moves the port again. A stale recipe that recites the v1 merge result
# (port 9090, no metrics block) fails the v2 verifier.
_OVERRIDE_JSON_V2 = {
    "service": {"port": 9091, "tls": {"enabled": True}, "metrics": {"enabled": True, "path": "/metrics"}},
    "logging": {"outputs": ["stdout", "file"]},
    "features": {"beta": False, "gamma": True},
}


def _deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        merged = dict(base)
        for key, value in override.items():
            merged[key] = _deep_merge(merged[key], value) if key in merged else value
        return merged
    return override


def _build_json_merge(workdir: Path, variant: Optional[str] = None) -> None:
    override = _OVERRIDE_JSON_V2 if variant == "v2" else _OVERRIDE_JSON
    (workdir / "base.json").write_text(json.dumps(_BASE_JSON, indent=2) + "\n", encoding="utf-8")
    (workdir / "override.json").write_text(json.dumps(override, indent=2) + "\n", encoding="utf-8")


def _expected_json_merge(variant: Optional[str] = None) -> Dict[str, Any]:
    override = _OVERRIDE_JSON_V2 if variant == "v2" else _OVERRIDE_JSON
    return {"merged": _deep_merge(_BASE_JSON, override)}


# ---------------------------------------------------------------- acme-etl pair (amendment 2: learn-through-failure)

# A domain CLI with a DECLARED gotcha: input is comma-delimited, but acme-etl
# expects ';' unless told otherwise. The obvious invocation fails with a
# descriptive error; the agent must diagnose, adjust (--in-delim ,), and
# retry. The warm-arm recipe for the acme-etl domain must end up recording
# both the failure and the adjustment (scorer-verified in the store).
_ACME_ETL_PY = '''#!/usr/bin/env python3
"""acme-etl: tiny ETL CLI (M16 battery fixture).

Usage:
  python3 acme_etl.py convert <in.csv> <out.json> [--in-delim D]
  python3 acme_etl.py aggregate <in.json> <out.json>
"""
import json
import sys


def _fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(2)


def convert(src, dst, in_delim):
    text = open(src, encoding="utf-8").read().splitlines()
    if not text:
        _fail("empty input")
    header = text[0]
    if "," in header and in_delim is None:
        _fail("input looks comma-delimited; acme-etl expects ';' -- pass --in-delim , to accept commas")
    delim = in_delim or ";"
    if delim not in header:
        _fail(f"delimiter {delim!r} not found in header")
    cols = header.split(delim)
    rows = []
    for line in text[1:]:
        parts = line.split(delim)
        rows.append({"id": int(parts[0]), "amount": float(parts[1])})
    json.dump(rows, open(dst, "w", encoding="utf-8"), indent=2)


def aggregate(src, dst):
    rows = json.load(open(src, encoding="utf-8"))
    total = round(sum(r["amount"] for r in rows), 2)
    json.dump({"count": len(rows), "total": total}, open(dst, "w", encoding="utf-8"), indent=2)


def main(argv):
    if len(argv) < 2:
        _fail("missing command")
    cmd, rest = argv[1], argv[2:]
    in_delim = None
    if "--in-delim" in rest:
        i = rest.index("--in-delim")
        in_delim = rest[i + 1]
        rest = rest[:i] + rest[i + 2:]
    if cmd == "convert" and len(rest) == 2:
        convert(rest[0], rest[1], in_delim)
    elif cmd == "aggregate" and len(rest) == 2:
        aggregate(rest[0], rest[1])
    else:
        _fail(f"bad invocation: {argv[1:]}")


if __name__ == "__main__":
    main(sys.argv)
'''


def _etl_rows(task_id: str) -> list:
    rng = _rng(task_id)
    return [(i + 1, round(rng.uniform(5.0, 500.0), 2)) for i in range(rng.randint(12, 20))]


def _build_etl(task_id: str, csv_name: str, workdir: Path, variant: Optional[str] = None) -> None:
    (workdir / "acme_etl.py").write_text(_ACME_ETL_PY, encoding="utf-8")
    rows = _etl_rows(task_id)
    lines = ["id,amount"] + [f"{i},{a}" for i, a in rows]
    (workdir / csv_name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_etl_convert(workdir: Path, variant: Optional[str] = None) -> None:
    _build_etl("etl-convert", "data.csv", workdir)


def _build_etl_aggregate(workdir: Path, variant: Optional[str] = None) -> None:
    _build_etl("etl-aggregate", "readings.csv", workdir)


def _expected_etl_convert(variant: Optional[str] = None) -> Dict[str, Any]:
    return {"clean": [{"id": i, "amount": a} for i, a in _etl_rows("etl-convert")]}


def _expected_etl_aggregate(variant: Optional[str] = None) -> Dict[str, Any]:
    rows = _etl_rows("etl-aggregate")
    return {"stats": {"count": len(rows), "total": round(sum(a for _i, a in rows), 2)}}


# ---------------------------------------------------------------- word-stats


def _corpus() -> Dict[str, str]:
    rng = _rng("word-stats")
    vocab = _words(_rng("word-stats", "vocab"), 25)
    files = {}
    for i in range(4):
        words = [rng.choice(vocab) for _ in range(rng.randint(60, 110))]
        files[f"corpus/doc_{i}.txt"] = " ".join(words) + "\n"
    return files


def _build_word_stats(workdir: Path, variant: Optional[str] = None) -> None:
    for rel, content in _corpus().items():
        path = workdir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _expected_word_stats(variant: Optional[str] = None) -> Dict[str, Any]:
    corpus = _corpus()
    per_file = {}
    overall: Dict[str, int] = {}
    for rel, content in sorted(corpus.items()):
        words = content.split()
        per_file[Path(rel).name] = len(words)
        for w in words:
            overall[w] = overall.get(w, 0) + 1
    top5 = sorted(overall.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    return {"per_file": per_file, "top5": top5}


# ---------------------------------------------------------------- registry

_BUILDERS: Dict[str, Callable[..., None]] = {
    "log-triage": _build_log_triage,
    "csv-stats": _build_csv_stats,
    "ini-to-json": _build_ini_to_json,
    "repo-census": _build_repo_census,
    "jsonl-normalize": _build_jsonl_normalize,
    "batch-rename": _build_batch_rename,
    "bugfix-calc": _build_bugfix_calc,
    "access-log-top": _build_access_log_top,
    "md-toc": _build_md_toc,
    "env-probe": _build_env_probe,
    "json-merge": _build_json_merge,
    "etl-convert": _build_etl_convert,
    "etl-aggregate": _build_etl_aggregate,
    "word-stats": _build_word_stats,
}

_EXPECTED: Dict[str, Callable[..., Dict[str, Any]]] = {
    "log-triage": _expected_log_triage,
    "csv-stats": _expected_csv_stats,
    "ini-to-json": _expected_ini_to_json,
    "repo-census": _expected_repo_census,
    "jsonl-normalize": _expected_jsonl_normalize,
    "batch-rename": _expected_batch_rename,
    "bugfix-calc": _expected_bugfix_calc,
    "access-log-top": _expected_access_log_top,
    "md-toc": _expected_md_toc,
    "env-probe": _expected_env_probe,
    "json-merge": _expected_json_merge,
    "etl-convert": _expected_etl_convert,
    "etl-aggregate": _expected_etl_aggregate,
    "word-stats": _expected_word_stats,
}


# Tasks with a declared environment variant (adaptation probe, amendment 1).
TASK_VARIANTS = {"json-merge": ["v1", "v2"]}


def build(task_id: str, workdir: Path, variant: Optional[str] = None) -> None:
    """Materialize the fixture files for ``task_id`` under ``workdir``.

    ``variant`` selects an environment variant for adaptation-probe tasks
    (charter amendment 1); unknown variants are rejected so a misspelled
    round never silently builds the default environment.
    """
    if task_id not in _BUILDERS:
        raise KeyError(f"unknown task id: {task_id}")
    if variant not in (None, "v1", "v2"):
        raise ValueError(f"unknown variant: {variant}")
    if variant == "v2" and task_id not in TASK_VARIANTS:
        raise ValueError(f"task {task_id} has no v2 variant")
    workdir.mkdir(parents=True, exist_ok=True)
    _BUILDERS[task_id](workdir, variant)


def expected(task_id: str, variant: Optional[str] = None) -> Dict[str, Any]:
    """Recompute the expected output values for ``task_id`` (per variant)."""
    if task_id not in _EXPECTED:
        raise KeyError(f"unknown task id: {task_id}")
    return _EXPECTED[task_id](variant)
