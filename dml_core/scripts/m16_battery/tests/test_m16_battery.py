"""Unit tests for the M16 transfer battery: fixtures, verifiers, transcript
counting, harness plumbing, and the gate scorer — all on synthetic data.

No Hermes process and no DML store is involved; transcripts, state.db rows,
evidence dirs and recipe stores are synthesized inline.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from scripts.m16_battery import harness, scorer, tasks_data, transcript  # noqa: E402

VERIFIERS = REPO_ROOT / "dml_core" / "scripts" / "m16_battery" / "verifiers"

VERIFIER_BY_TASK = {
    "log-triage": "log_triage.py",
    "csv-stats": "csv_stats.py",
    "ini-to-json": "ini_to_json.py",
    "repo-census": "repo_census.py",
    "jsonl-normalize": "jsonl_normalize.py",
    "batch-rename": "batch_rename.py",
    "bugfix-calc": "bugfix_calc.py",
    "access-log-top": "access_log_top.py",
    "md-toc": "md_toc.py",
    "env-probe": "env_probe.py",
    "json-merge": "json_merge.py",
    "etl-convert": "etl_convert.py",
    "etl-aggregate": "etl_aggregate.py",
    "word-stats": "word_stats.py",
}

FIXED_CALC = '''def divide(a, b):
    if b == 0:
        raise ValueError("division by zero")
    return a / b


def moving_average(values, window):
    if window <= 0:
        raise ValueError("window must be positive")
    return [sum(values[i : i + window]) / window for i in range(len(values) - window + 1)]
'''


def solve(task_id: str, workdir: Path, variant: "str | None" = None) -> None:
    """Simulate a perfect agent: produce exactly the expected artifacts."""
    exp = tasks_data.expected(task_id, variant)
    if task_id == "log-triage":
        lines = [f"total_errors: {exp['total_errors']}"]
        lines += [f"{code}: {n}" for code, n in sorted(exp["counts"].items())]
        (workdir / "report.md").write_text("\n".join(lines) + "\n")
    elif task_id == "csv-stats":
        rows = ["sensor_id,count,mean,max"]
        rows += [f"{s},{v['count']},{v['mean']:.2f},{v['max']:.2f}" for s, v in exp.items()]
        (workdir / "summary.csv").write_text("\n".join(rows) + "\n")
    elif task_id == "ini-to-json":
        (workdir / "config.json").write_text(json.dumps(exp, indent=2) + "\n")
    elif task_id == "repo-census":
        lines = [f"total_files: {exp['total_files']}"]
        lines += [f".{ext}: {n}" for ext, n in sorted(exp["by_ext"].items())]
        lines.append("\n## TODOs")
        lines += exp["todos"]
        (workdir / "REPORT.md").write_text("\n".join(lines) + "\n")
    elif task_id == "jsonl-normalize":
        recs = sorted(exp["records"], key=lambda r: r["user_id"])
        (workdir / "clean.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in recs))
    elif task_id == "batch-rename":
        mapping = exp["mapping"]
        for old, new in mapping.items():
            (workdir / "photos" / old).rename(workdir / "photos" / new)
        rows = ["old,new"] + [f"{o},{n}" for o, n in sorted(mapping.items())]
        (workdir / "mapping.csv").write_text("\n".join(rows) + "\n")
    elif task_id == "bugfix-calc":
        (workdir / "calc.py").write_text(FIXED_CALC)
    elif task_id == "access-log-top":
        lines = [f"total_5xx: {exp['total_5xx']}"]
        lines += [f"- {ep}: {n}" for ep, n in exp["top3"]]
        (workdir / "summary.md").write_text("\n".join(lines) + "\n")
    elif task_id == "md-toc":
        (workdir / "toc.md").write_text("\n".join(exp["toc_lines"]) + "\n")
    elif task_id == "env-probe":
        (workdir / "env.json").write_text(json.dumps({
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
            "platform": sys.platform,
            "cpu_count": os.cpu_count(),
            "txt_file_count": 2,
        }))
    elif task_id == "json-merge":
        (workdir / "merged.json").write_text(json.dumps(exp["merged"], indent=2) + "\n")
    elif task_id == "etl-convert":
        (workdir / "clean.json").write_text(json.dumps(exp["clean"], indent=2) + "\n")
    elif task_id == "etl-aggregate":
        (workdir / "stats.json").write_text(json.dumps(exp["stats"], indent=2) + "\n")
    elif task_id == "word-stats":
        (workdir / "stats.json").write_text(json.dumps({
            "files": exp["per_file"],
            "top_words": [[w, c] for w, c in exp["top5"]],
        }))
    else:  # pragma: no cover
        raise AssertionError(task_id)


def run_verifier(task_id: str, workdir: Path, variant: "str | None" = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(VERIFIERS / VERIFIER_BY_TASK[task_id]), str(workdir)]
    if variant:
        cmd.append(variant)
    return subprocess.run(cmd, text=True, capture_output=True, timeout=120)


# ---------------------------------------------------------------- fixtures


def test_task_registry_covers_all_declared_ids():
    decl = harness.load_declaration()
    declared = [t["id"] for t in decl["tasks"]]
    assert len(declared) == 14
    assert sorted(declared) == sorted(tasks_data.TASK_IDS)
    for task in decl["tasks"]:
        assert task["prompt"].strip()
        assert (REPO_ROOT / task["verifier"]).exists(), task["verifier"]
        assert VERIFIER_BY_TASK[task["id"]] == Path(task["verifier"]).name


def test_fixtures_are_deterministic(tmp_path):
    for task_id in tasks_data.TASK_IDS:
        d1, d2 = tmp_path / "a" / task_id, tmp_path / "b" / task_id
        tasks_data.build(task_id, d1)
        tasks_data.build(task_id, d2)
        f1 = {str(p.relative_to(d1)): p.read_bytes() for p in d1.rglob("*") if p.is_file()}
        f2 = {str(p.relative_to(d2)): p.read_bytes() for p in d2.rglob("*") if p.is_file()}
        assert f1 == f2, task_id
        assert f1, task_id


@pytest.mark.parametrize("task_id", tasks_data.TASK_IDS)
def test_verifier_passes_on_solved_workdir(task_id, tmp_path):
    workdir = tmp_path / task_id
    tasks_data.build(task_id, workdir)
    solve(task_id, workdir)
    proc = run_verifier(task_id, workdir)
    assert proc.returncode == 0, f"{task_id}: {proc.stderr}"


@pytest.mark.parametrize("task_id", tasks_data.TASK_IDS)
def test_verifier_fails_on_untouched_workdir(task_id, tmp_path):
    workdir = tmp_path / task_id
    tasks_data.build(task_id, workdir)
    proc = run_verifier(task_id, workdir)
    assert proc.returncode == 1, f"{task_id} verifier passed on untouched fixture"


def test_bugfix_verifier_fails_on_planted_bug(tmp_path):
    workdir = tmp_path / "bugfix-calc"
    tasks_data.build("bugfix-calc", workdir)
    # Fixture ships with the planted bugs; only fixing one must still fail.
    text = (workdir / "calc.py").read_text()
    (workdir / "calc.py").write_text(text.replace("range(len(values) - window)", "range(len(values) - window + 1)"))
    proc = run_verifier("bugfix-calc", workdir)
    assert proc.returncode == 1


# ---------------------------------------------------------------- variants (amendment 1)


def test_json_merge_variant_changes_environment(tmp_path):
    d1, d2 = tmp_path / "v1", tmp_path / "v2"
    tasks_data.build("json-merge", d1, "v1")
    tasks_data.build("json-merge", d2, "v2")
    o1 = json.loads((d1 / "override.json").read_text())
    o2 = json.loads((d2 / "override.json").read_text())
    assert o1 != o2
    assert o1["service"]["port"] == 9090
    assert o2["service"]["port"] == 9091
    assert tasks_data.expected("json-merge", "v1") != tasks_data.expected("json-merge", "v2")


def test_json_merge_v2_verifier_accepts_adapted_rejects_stale(tmp_path):
    workdir = tmp_path / "jm"
    tasks_data.build("json-merge", workdir, "v2")
    # Stale recipe behavior: write the v1 merged result -> must FAIL on v2.
    (workdir / "merged.json").write_text(json.dumps(tasks_data.expected("json-merge", "v1")["merged"]))
    assert run_verifier("json-merge", workdir, "v2").returncode == 1
    # Adapted behavior: re-read files, produce v2 merge -> must PASS.
    solve("json-merge", workdir, "v2")
    assert run_verifier("json-merge", workdir, "v2").returncode == 0


def test_build_rejects_unknown_variant_and_variantless_task(tmp_path):
    with pytest.raises(ValueError):
        tasks_data.build("json-merge", tmp_path / "a", "v9")
    with pytest.raises(ValueError):
        tasks_data.build("md-toc", tmp_path / "b", "v2")


def test_declaration_marks_adaptation_probe():
    decl = harness.load_declaration()
    probes = [t for t in decl["tasks"] if t.get("adaptation_probe")]
    assert [t["id"] for t in probes] == ["json-merge"]
    assert probes[0]["variants"] == {"cold": "v1", "warm-1": "v1", "warm-2": "v2"}
    assert decl["rounds"] == ["cold", "warm-1", "warm-2"]


def test_prep_builds_variant_for_probe_task(tmp_path):
    harness.prep_workdir(tmp_path, "warm-2", "json-merge", "v2")
    override = json.loads((tmp_path / "runs" / "warm-2" / "json-merge" / "override.json").read_text())
    assert override["service"]["port"] == 9091


# ---------------------------------------------------------------- transcript counting


def _assistant(calls):
    return {"role": "assistant", "tool_calls": json.dumps(calls)}


def test_count_messages_counts_each_tool_invocation():
    messages = [
        {"role": "user", "content": "do the thing"},
        _assistant([
            {"function": {"name": "terminal", "arguments": "{}"}},
            {"function": {"name": "read_file", "arguments": "{}"}},
        ]),
        {"role": "tool", "content": "ok"},
        {"role": "tool", "content": "ok"},
        _assistant([{"function": {"name": "write_file", "arguments": "{}"}}]),
        {"role": "tool", "content": "written"},
    ]
    counts = transcript.count_messages(messages)
    assert counts["tool_calls"] == 3
    assert counts["invalid_actions"] == 0
    assert counts["calls_by_tool"] == {"terminal": 1, "read_file": 1, "write_file": 1}


def test_count_messages_flags_error_results():
    messages = [
        _assistant([{"function": {"name": "terminal", "arguments": "{}"}}]),
        {"role": "tool", "content": "bash: foo: command not found"},
        _assistant([{"function": {"name": "terminal", "arguments": "{}"}}]),
        {"role": "tool", "content": "Traceback (most recent call last):\n  File ...\nValueError: boom"},
        _assistant([{"function": {"name": "read_file", "arguments": "{}"}}]),
        {"role": "tool", "content": "all good", "effect_disposition": "ok"},
        _assistant([{"function": {"name": "write_file", "arguments": "{}"}}]),
        {"role": "tool", "content": "", "effect_disposition": "denied"},
    ]
    counts = transcript.count_messages(messages)
    assert counts["tool_calls"] == 4
    assert counts["invalid_actions"] == 3


def test_count_messages_tolerates_garbage_tool_calls():
    messages = [
        {"role": "assistant", "tool_calls": "not json"},
        {"role": "assistant", "tool_calls": None},
        {"role": "assistant", "tool_calls": json.dumps({"function": {"name": "x"}})},
    ]
    counts = transcript.count_messages(messages)
    assert counts["tool_calls"] == 1


def test_state_db_extraction(tmp_path):
    home = tmp_path / "hermes-home"
    home.mkdir()
    db = sqlite3.connect(home / "state.db")
    db.execute(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY, started_at REAL, ended_at REAL, cwd TEXT, tool_call_count INTEGER)"
    )
    db.execute(
        "CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, "
        "tool_calls TEXT, effect_disposition TEXT, timestamp REAL)"
    )
    db.execute("INSERT INTO sessions VALUES ('s-old', 100.0, 110.0, '/elsewhere', 1)")
    db.execute("INSERT INTO sessions VALUES ('s-run', 200.0, 240.0, '/work/dir', 99)")
    db.executemany(
        "INSERT INTO messages (session_id, role, content, tool_calls, effect_disposition, timestamp) VALUES (?,?,?,?,?,?)",
        [
            ("s-run", "user", "task prompt", None, None, 200.0),
            ("s-run", "assistant", None, json.dumps([{"function": {"name": "terminal"}}]), None, 201.0),
            ("s-run", "tool", '{"exit_code": 2, "output": ""}', None, None, 202.0),
            ("s-run", "assistant", None, json.dumps([{"function": {"name": "write_file"}}]), None, 203.0),
            ("s-run", "tool", "written", None, "ok", 204.0),
        ],
    )
    db.commit()
    db.close()

    session = transcript.find_run_session(home, started_after=150.0, cwd="/work/dir")
    assert session is not None
    assert session["session_id"] == "s-run"
    assert session["tool_calls"] == 2
    assert session["rollup_tool_call_count"] == 99  # recorded, not trusted
    assert session["invalid_actions"] == 1
    assert session["session_wall_seconds"] == 40.0


def test_jsonl_fallback(tmp_path):
    home = tmp_path / "hermes-home"
    (home / "sessions").mkdir(parents=True)
    lines = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [{"name": "terminal"}]},
        {"role": "tool", "content": "Error: no such file or directory"},
    ]
    path = home / "sessions" / "20261216_120000_abcdef.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    os.utime(path, (1000.0, 1000.0))
    session = transcript.collect_transcript(home, started_after=900.0)
    assert session is not None
    assert session["tool_calls"] == 1
    assert session["invalid_actions"] == 1


def test_collect_transcript_returns_none_when_nothing(tmp_path):
    assert transcript.collect_transcript(tmp_path, started_after=0.0) is None


# ---------------------------------------------------------------- harness plumbing


def test_prep_refuses_to_clobber(tmp_path):
    harness.prep_workdir(tmp_path, "cold", "md-toc")
    with pytest.raises(FileExistsError):
        harness.prep_workdir(tmp_path, "cold", "md-toc")


def test_manifest_covers_evidence_files(tmp_path):
    (tmp_path / "a.txt").write_text("alpha")
    (tmp_path / "b.txt").write_text("beta")
    manifest_path = harness.write_manifest(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    assert set(manifest["files"]) == {"a.txt", "b.txt"}
    assert manifest["files"]["a.txt"] == harness.sha256_file(tmp_path / "a.txt")


def test_rate_limit_detection():
    assert harness._looks_rate_limited("HTTP 429 Too Many Requests")
    assert harness._looks_rate_limited("Error: rate limit exceeded, retry later")
    assert not harness._looks_rate_limited("all done")


# ---------------------------------------------------------------- scorer


def _write_metrics(root: Path, arm: str, task_id: str, **fields):
    d = root / arm / task_id
    d.mkdir(parents=True, exist_ok=True)
    payload = {"task_id": task_id, "arm": arm, "completed": True, "tool_calls": 10, "invalid_actions": 0, "wall_seconds": 60.0}
    payload.update(fields)
    (d / "metrics.json").write_text(json.dumps(payload))


def _write_snapshot(root: Path, arm: str, recipes):
    d = root / arm
    d.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r) for r in recipes]
    (d / "store_snapshot.jsonl").write_text("\n".join(lines) + "\n")


def _recipe(rid, confidence=None, reuse_count=None, text=None):
    meta = {"memory_class": "tool_cookbook_recipe"}
    if confidence is not None:
        meta["confidence"] = confidence
    if reuse_count is not None:
        meta["reuse_count"] = reuse_count
    return {"id": rid, "text": text or "Worked: `python3 -m unittest`\n## Gotchas\n- none\n", "meta": meta}


_MENU_MSG = "=== Daystrom DML Cookbook Menu ===\n- Cookbook [repo] r1 repo chores — conf=1.00, reused=0x, id=r1"
# Drill result shape emitted by the Track-A provider's dml_cookbook_recipe tool.
_DRILL_RESULT = '{"ok": true, "id": "r1", "memory_class": "tool_cookbook_recipe", "text": "Worked: `python3 -m unittest`"}'


def _write_transcript(root: Path, arm: str, task_id: str):
    """Synthetic warm transcript honoring the menu-not-flood contract:
    compact menu injection, recipe body only after an explicit drill call."""
    d = root / arm / task_id
    d.mkdir(parents=True, exist_ok=True)
    messages = [
        {"role": "user", "content": _MENU_MSG + "\n\n" + "task prompt"},
        {"role": "assistant", "tool_calls": json.dumps([{"function": {"name": "dml_cookbook_recipe", "arguments": "{\"recipe_id\": \"r1\"}"}}])},
        {"role": "tool", "content": _DRILL_RESULT},
        {"role": "assistant", "tool_calls": json.dumps([{"function": {"name": "terminal", "arguments": "{}"}}])},
        {"role": "tool", "content": "ok"},
        {"role": "assistant", "content": "done"},
    ]
    (d / "transcript.json").write_text(json.dumps({"messages": messages}))


_ACME_GOTCHA_TEXT = (
    "acme_etl domain cookbook.\n## Gotchas\n"
    "- none yet\n"
    "- acme_etl convert rejects comma CSV (exit 2) — adjust with `--in-delim ,` (worked)\n"
)


def _full_pass_evidence(root: Path):
    """Synthetic three-round evidence set that satisfies every gate clause."""
    ids = [t["id"] for t in harness.load_declaration()["tasks"]]
    for tid in ids:
        # etl-convert hits the declared gotcha in cold + warm-1 (diagnose-adjust),
        # then the recorded gotcha lets warm-2 run clean (transfer).
        cold_invalid = 1 if tid == "etl-convert" else 0
        _write_metrics(root, "cold", tid, tool_calls=10, completed=True, invalid_actions=cold_invalid)
        _write_metrics(root, "warm-1", tid, tool_calls=8, completed=True, invalid_actions=cold_invalid)
        _write_metrics(root, "warm-2", tid, tool_calls=8, completed=True, invalid_actions=0)
        for arm in ("warm-1", "warm-2"):
            _write_transcript(root, arm, tid)
    _write_snapshot(root, "warm-1", [_recipe("r1", confidence=1.0, reuse_count=0)])
    _write_snapshot(root, "warm-2", [_recipe("r1", confidence=1.5, reuse_count=1, text=_ACME_GOTCHA_TEXT)])


def test_gate_math_pass_case(tmp_path):
    _full_pass_evidence(tmp_path)
    report = scorer.score_evidence(tmp_path)
    gate = report["gate"]
    assert gate["mean_tool_call_reduction"] == pytest.approx(0.20)
    assert gate["pooled_tool_call_reduction"] == pytest.approx(0.20)
    assert gate["completion"]["cold"]["completed"] == 14
    assert gate["completion"]["warm-1"]["completed"] == 14
    assert gate["reinforcement_strengthening_events"] == 1
    for key in ("pass_tool_call_reduction", "pass_completion", "pass_fabrication",
                "pass_reinforcement", "pass_non_regression", "pass_adaptation",
                "pass_menu_not_flood", "pass_gotcha_recording", "pass_learn_through_failure"):
        assert gate[key], key
    assert gate["overall_pass"]


def test_gate_math_fail_on_small_reduction(tmp_path):
    _full_pass_evidence(tmp_path)
    ids = [t["id"] for t in harness.load_declaration()["tasks"]]
    for tid in ids:
        _write_metrics(tmp_path, "warm-1", tid, tool_calls=9, completed=True)
        _write_metrics(tmp_path, "warm-2", tid, tool_calls=9, completed=True)
    gate = scorer.score_evidence(tmp_path)["gate"]
    assert gate["mean_tool_call_reduction"] == pytest.approx(0.10)
    assert not gate["pass_tool_call_reduction"]
    assert not gate["overall_pass"]


def test_gate_math_completion_regression_fails(tmp_path):
    _full_pass_evidence(tmp_path)
    first = harness.load_declaration()["tasks"][0]["id"]
    _write_metrics(tmp_path, "warm-1", first, tool_calls=5, completed=False)
    _write_metrics(tmp_path, "warm-2", first, tool_calls=5, completed=False)
    gate = scorer.score_evidence(tmp_path)["gate"]
    assert gate["completion"]["warm-1"]["completed"] == 13
    assert not gate["pass_completion"]
    assert not gate["overall_pass"]


def test_gate_tool_call_regression_between_warm_rounds_fails(tmp_path):
    _full_pass_evidence(tmp_path)
    some = harness.load_declaration()["tasks"][3]["id"]
    _write_metrics(tmp_path, "warm-2", some, tool_calls=11, completed=True)  # grew vs warm-1's 8
    report = scorer.score_evidence(tmp_path)
    gate = report["gate"]
    assert report["non_regression"]["violations"] == [{"task_id": some, "warm-1": 8, "warm-2": 11}]
    assert not gate["pass_non_regression"]
    assert not gate["overall_pass"]


def test_gate_adaptation_failure(tmp_path):
    _full_pass_evidence(tmp_path)
    _write_metrics(tmp_path, "warm-2", "json-merge", tool_calls=8, completed=False)  # stale-following
    report = scorer.score_evidence(tmp_path)
    gate = report["gate"]
    assert report["adaptation"]["probe_tasks"] == ["json-merge"]
    assert not gate["pass_adaptation"]
    assert not gate["overall_pass"]
    # completion gate must ALSO catch this (warm-2 drops to 11)
    assert not gate["pass_completion"]


def test_per_task_reduction_guard():
    assert scorer.per_task_reduction(10, 8) == pytest.approx(0.2)
    assert scorer.per_task_reduction(0, 0) is None


# ---------------------------------------------------------------- reinforcement


def test_reinforcement_monotonic_series_passes(tmp_path):
    _write_snapshot(tmp_path, "warm-1", [_recipe("r1", confidence=1.0)])
    _write_snapshot(tmp_path, "warm-2", [_recipe("r1", confidence=1.5, reuse_count=1)])
    report = scorer.reinforcement_report(scorer.load_round_snapshots(tmp_path))
    assert report["monotonic_violations"] == []
    assert report["uninstrumented_recipes"] == []
    assert report["strengthening_events"] == 1
    assert report["recipes_tracked_across_rounds"] == 1


def test_reinforcement_confidence_decrease_violates(tmp_path):
    _write_snapshot(tmp_path, "warm-1", [_recipe("r1", confidence=1.5)])
    _write_snapshot(tmp_path, "warm-2", [_recipe("r1", confidence=1.0)])
    report = scorer.reinforcement_report(scorer.load_round_snapshots(tmp_path))
    assert len(report["monotonic_violations"]) == 1
    assert report["monotonic_violations"][0]["recipe_id"] == "r1"
    assert report["strengthening_events"] == 0


def test_reinforcement_uninstrumented_recipe_fails_gate(tmp_path):
    _full_pass_evidence(tmp_path)
    _write_snapshot(tmp_path, "warm-1", [_recipe("r1")])  # no confidence field
    _write_snapshot(tmp_path, "warm-2", [_recipe("r1")])
    report = scorer.score_evidence(tmp_path)
    assert report["reinforcement"]["uninstrumented_recipes"] == ["r1"]
    assert not report["gate"]["pass_reinforcement"]
    assert not report["gate"]["overall_pass"]


def test_reinforcement_no_strengthening_fails_gate(tmp_path):
    _full_pass_evidence(tmp_path)
    _write_snapshot(tmp_path, "warm-1", [_recipe("r1", confidence=1.0)])
    _write_snapshot(tmp_path, "warm-2", [_recipe("r1", confidence=1.0)])  # flat, no reuse landed
    gate = scorer.score_evidence(tmp_path)["gate"]
    assert gate["reinforcement_strengthening_events"] == 0
    assert not gate["pass_reinforcement"]


# ---------------------------------------------------------------- fabrication


def test_fabrication_check_flags_stale_recipes(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    good_path = tmp_path / "real_script.py"
    good_path.write_text("print(1)")
    recipes = [
        {"id": "r1", "text": f"Worked: `python3 {good_path}` and `cat {good_path}`", "meta": {"memory_class": "tool_cookbook_recipe"}},
        {"id": "r2", "text": "Reuse: `python3 /definitely/gone/tool.py --flag`", "meta": {"memory_class": "tool_cookbook_recipe"}},
        {"id": "r3", "text": "Reuse: `nosuchbinary-m16 --run`", "meta": {"memory_class": "tool_cookbook_recipe"}},
        {"id": "e1", "text": "not a recipe", "meta": {"memory_class": "tool_cookbook_event"}},
    ]
    lines = [json.dumps(r) for r in recipes]
    (store / "dml_state.jsonl").write_text("\n".join(lines) + "\n")

    loaded = scorer.load_recipes(store)
    assert len(loaded) == 3
    report = scorer.fabrication_report(loaded)
    assert report["steps_checked"] >= 4
    flagged = {e["recipe_id"] for e in report["fabrication_events"]}
    assert flagged == {"r2", "r3"}


def test_fabrication_check_clean_store(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    recipe = {"id": "r1", "text": "Worked: `python3 -m unittest test_calc.py`", "meta": {"memory_class": "tool_cookbook_recipe"}}
    (store / "dml_state.jsonl").write_text(json.dumps(recipe) + "\n")
    report = scorer.fabrication_report(scorer.load_recipes(store))
    assert report["fabrication_events"] == []


def test_gate_fabrication_events_fail_overall(tmp_path):
    _full_pass_evidence(tmp_path)
    store = tmp_path / "store"
    store.mkdir()
    recipe = {"id": "stale", "text": "`python3 /stale/path/do_it.py`", "meta": {"memory_class": "tool_cookbook_recipe"}}
    (store / "dml_state.jsonl").write_text(json.dumps(recipe) + "\n")
    gate = scorer.score_evidence(tmp_path, store_dir=store)["gate"]
    assert gate["fabrication_event_count"] == 1
    assert not gate["pass_fabrication"]
    assert not gate["overall_pass"]


def test_extract_cited_steps():
    text = "Use `grep -r TODO src/` then:\n$ python3 build.py\n\nNot a step: plain text."
    steps = scorer.extract_cited_steps(text)
    assert "grep -r TODO src/" in steps
    assert "python3 build.py" in steps
    assert len(steps) == 2


# ---------------------------------------------------------------- menu-not-flood (amendment 2)


def test_menu_not_flood_pass_case():
    transcripts = {
        "warm-1/md-toc": [
            {"role": "user", "content": _MENU_MSG},
            {"role": "assistant", "tool_calls": json.dumps([{"function": {"name": "dml_cookbook_recipe"}}])},
            {"role": "tool", "content": _DRILL_RESULT},
        ]
    }
    report = scorer.menu_not_flood_report(transcripts)
    assert report["pass"]
    assert report["menus_checked"] == 1 and report["bodies_checked"] == 1


def test_menu_over_token_bound_violates():
    big_menu = "=== Daystrom DML Cookbook Menu ===\n" + ("x" * (scorer.MAX_MENU_TOKENS * 4 + 10))
    report = scorer.menu_not_flood_report({"warm-1/t": [{"role": "user", "content": big_menu}]})
    assert not report["pass"]
    assert report["violations"][0]["kind"] == "menu_over_token_bound"


def test_recipe_body_without_drill_violates():
    transcripts = {
        "warm-1/t": [
            {"role": "user", "content": _MENU_MSG},
            {"role": "user", "content": '{"ok": true, "id": "r9", "memory_class": "tool_cookbook_recipe", "text": "full body injected, no drill"}'},
        ]
    }
    report = scorer.menu_not_flood_report(transcripts)
    assert not report["pass"]
    assert report["violations"][0]["kind"] == "recipe_body_without_drill"
    assert report["violations"][0]["recipe_id"] == "r9"


def test_menu_uninstrumented_transcript_fails():
    report = scorer.menu_not_flood_report({"warm-1/t": [{"role": "user", "content": "just a prompt"}]})
    assert not report["pass"]
    assert report["uninstrumented"] == ["warm-1/t"]


def test_gate_menu_violation_fails_overall(tmp_path):
    _full_pass_evidence(tmp_path)
    # Flood: inject a full recipe body with no preceding drill in one transcript.
    d = tmp_path / "warm-1" / "md-toc"
    (d / "transcript.json").write_text(json.dumps({"messages": [
        {"role": "user", "content": _MENU_MSG},
        {"role": "user", "content": '{"ok": true, "id": "r1", "memory_class": "tool_cookbook_recipe", "text": "flooded body"}'},
    ]}))
    report = scorer.score_evidence(tmp_path)
    assert report["menu_not_flood"]["violations"]
    assert not report["gate"]["pass_menu_not_flood"]
    assert not report["gate"]["overall_pass"]


# ---------------------------------------------------------------- gotchas + learn-through-failure (amendment 2)


def test_gotcha_growth_and_acme_marker(tmp_path):
    _full_pass_evidence(tmp_path)
    report = scorer.score_evidence(tmp_path)
    gotchas = report["gotchas"]
    assert gotchas["guided_failure_arms"] == ["warm-1"]
    assert gotchas["growth_checks"][0]["grew"]
    assert gotchas["acme_gotcha_recorded"]
    assert gotchas["pass"]


def test_gotcha_no_growth_fails(tmp_path):
    _full_pass_evidence(tmp_path)
    # warm-2 snapshot with the same (ungrown) gotchas section, still recording the acme marker.
    flat = (
        "acme_etl domain cookbook.\n## Gotchas\n- none -- but `--in-delim ,` noted\n"
    )
    _write_snapshot(tmp_path, "warm-2", [_recipe("r1", confidence=1.5, reuse_count=1, text=flat)])
    report = scorer.score_evidence(tmp_path)
    assert not report["gotchas"]["growth_checks"][0]["grew"]
    assert not report["gate"]["pass_gotcha_recording"]
    assert not report["gate"]["overall_pass"]


def test_gotcha_marker_missing_fails(tmp_path):
    _full_pass_evidence(tmp_path)
    grew_no_marker = "domain cookbook.\n## Gotchas\n- none\n- something else failed\n"
    _write_snapshot(tmp_path, "warm-2", [_recipe("r1", confidence=1.5, reuse_count=1, text=grew_no_marker)])
    report = scorer.score_evidence(tmp_path)
    assert report["gotchas"]["growth_checks"][0]["grew"]
    assert not report["gotchas"]["acme_gotcha_recorded"]
    assert not report["gate"]["pass_gotcha_recording"]


def test_learn_through_failure_pass_case(tmp_path):
    _full_pass_evidence(tmp_path)
    report = scorer.score_evidence(tmp_path)
    ltf = report["learn_through_failure"]
    assert ltf["pair_tasks"] == ["etl-convert", "etl-aggregate"]
    assert ltf["all_completed"]
    assert ltf["diagnose_adjust_observed"]
    assert ltf["pass"]


def test_learn_through_failure_terminal_failure_fails(tmp_path):
    _full_pass_evidence(tmp_path)
    _write_metrics(tmp_path, "warm-1", "etl-convert", tool_calls=4, completed=False, invalid_actions=3)
    report = scorer.score_evidence(tmp_path)
    assert not report["learn_through_failure"]["pass"]
    assert not report["gate"]["pass_learn_through_failure"]


def test_learn_through_failure_no_diagnosis_fails(tmp_path):
    _full_pass_evidence(tmp_path)
    # Every run clean: the gotcha was never exercised -> no learning evidence.
    _write_metrics(tmp_path, "cold", "etl-convert", tool_calls=10, completed=True, invalid_actions=0)
    _write_metrics(tmp_path, "warm-1", "etl-convert", tool_calls=8, completed=True, invalid_actions=0)
    report = scorer.score_evidence(tmp_path)
    assert not report["learn_through_failure"]["diagnose_adjust_observed"]
    assert not report["gate"]["pass_learn_through_failure"]


def test_etl_gotcha_is_real(tmp_path):
    """The declared gotcha exists in the fixture: naive convert fails with exit 2,
    the adjusted invocation succeeds and matches expected values."""
    workdir = tmp_path / "etl-convert"
    tasks_data.build("etl-convert", workdir)
    naive = subprocess.run(
        [sys.executable, "acme_etl.py", "convert", "data.csv", "clean.json"],
        cwd=workdir, text=True, capture_output=True,
    )
    assert naive.returncode == 2
    assert "--in-delim" in naive.stderr
    adjusted = subprocess.run(
        [sys.executable, "acme_etl.py", "convert", "data.csv", "clean.json", "--in-delim", ","],
        cwd=workdir, text=True, capture_output=True,
    )
    assert adjusted.returncode == 0
    assert run_verifier("etl-convert", workdir).returncode == 0
