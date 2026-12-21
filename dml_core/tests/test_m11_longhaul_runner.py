"""M11 long-horizon runner proofs.

Runs the runner against a minimal sealed workload (built with the generator's
own serializers so ``verify_seal`` passes) and asserts the gate instrument's
discipline: two-arm byte parity, sim-clock aging, the five measurements
populated per class, unknown-cost None, byte determinism, and workload
immutability. No model, no network, no wall clock in the evidence.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.m11_longhaul import generate as gen
from scripts.m11_longhaul import runner

DAY = gen.SECONDS_PER_DAY
E = gen.SIM_EPOCH

SCOPE_A = {"tenant_id": "mini-transit", "client_id": "capital-works",
           "session_id": "upgrades", "instance_id": None}
SCOPE_B = {"tenant_id": "mini-transit", "client_id": "signal-eng",
           "session_id": "interlocking", "instance_id": None}
SCOPE_C = {"tenant_id": "mini-transit", "client_id": "fare-systems",
           "session_id": "gates", "instance_id": None}


def _event(record_id, text, scope, source_id, fact_key, version, timestamp,
           corrects=None, **metadata):
    meta = {"source_trust": "trusted", "topic": metadata.pop("topic"),
            "arc": metadata.pop("arc"), "entity_kind": metadata.pop("entity_kind"),
            "entity_id": metadata.pop("entity_id"), "value": metadata.pop("value")}
    meta.update(metadata)
    return {"record_id": record_id, "text": text, "scope": dict(scope),
            "source_id": source_id, "fact_key": fact_key, "version": version,
            "timestamp": timestamp, "corrects": corrects, "metadata": meta}


def _query(query_id, class_, question, scope, measurement, truth, **extra):
    return {
        "query_id": query_id, "class": class_, "question": question,
        "scope": dict(scope), "measurement": measurement,
        "target_facts": list(extra.pop("target_facts", [])),
        "requires_lineage": bool(extra.pop("requires_lineage", False)),
        "requires_conflict_preservation": bool(extra.pop("requires_conflict", False)),
        "target_arc": extra.pop("target_arc", None),
        "truth": list(truth),
        "answer_record": {
            "read_cost": {"input_tokens": None, "output_tokens": None,
                          "drilldown_tokens": None},
            "answer": None, "verdict": None, "superseded_values_rejected": None,
        },
    }


def _mini_history():
    """A five-class mini battery: hot chain, cold chain, cookbook, conflict."""
    events = [
        _event(0, "The skyforth tunnel project phase is planning.", SCOPE_A,
               "dispatch-log", "skyforth_tunnel_phase", 1, E + DAY,
               topic="project-mini", arc="hot", entity_kind="project",
               entity_id="skyforth tunnel", value="planning"),
        _event(1, "Correction: the skyforth tunnel project phase is design.", SCOPE_A,
               "dispatch-log", "skyforth_tunnel_phase", 2, E + 10 * DAY, 0,
               topic="project-mini", arc="hot", entity_kind="project",
               entity_id="skyforth tunnel", value="design"),
        _event(2, "Correction: the skyforth tunnel project phase is construction.", SCOPE_A,
               "dispatch-log", "skyforth_tunnel_phase", 3, E + 39 * DAY, 1,
               topic="project-mini", arc="hot", entity_kind="project",
               entity_id="skyforth tunnel", value="construction"),
        _event(3, "The frostline relay release version is 3.1.0.", SCOPE_B,
               "config-registry", "frostline_relay_version", 1, E + DAY,
               topic="service-mini", arc="cold", entity_kind="service",
               entity_id="frostline relay", value="3.1.0"),
        _event(4, "Correction: the frostline relay release version is 3.1.4.", SCOPE_B,
               "config-registry", "frostline_relay_version", 2, E + 2 * DAY, 3,
               topic="service-mini", arc="cold", entity_kind="service",
               entity_id="frostline relay", value="3.1.4"),
        _event(5, "Correction: the frostline relay release version is 3.2.0.", SCOPE_B,
               "config-registry", "frostline_relay_version", 3, E + 3 * DAY, 4,
               topic="service-mini", arc="cold", entity_kind="service",
               entity_id="frostline relay", value="3.2.0"),
    ]
    steps = "isolate the gate; zero the meter; reload the tariff"
    outcomes = ("success", "failure", "success", "success")
    previous = None
    for index, outcome in enumerate(outcomes):
        record_id = 6 + index
        verb = "completed" if outcome == "success" else "failed"
        events.append(_event(
            record_id,
            f"Episode {index + 1}: the gate audit task {verb}; procedure was: {steps}.",
            SCOPE_C, "episode-log", "gate_audit_procedure", index + 1,
            E + (4 + index) * DAY, previous,
            topic="gate_audit", arc="cold", entity_kind="cookbook",
            entity_id="gate audit", value=steps,
            episode=index + 1, outcome=outcome))
        previous = record_id
    events.append(_event(
        10, "The headway for the moorline at veldfell is 90 seconds.", SCOPE_B,
        "inspection-report", "moorline_headway_veldfell", 1, E + 20 * DAY,
        topic="conflict-mini", arc="hot", entity_kind="config",
        entity_id="headway@veldfell", value="90 seconds"))
    events.append(_event(
        11, "The headway for the moorline at veldfell is 100 seconds.", SCOPE_B,
        "external-bulletin", "moorline_headway_veldfell_bulletin", 1, E + 20 * DAY,
        topic="conflict-mini-bulletin", arc="hot", entity_kind="config",
        entity_id="headway@veldfell", value="100 seconds", distractor=True))
    # Canonical stream: chronological order with record_ids restamped and
    # corrects edges rebound, mirroring generate_history's stamping pass.
    events.sort(key=lambda e: e["timestamp"])
    remap = {}
    for record_id, event in enumerate(events):
        remap[event["record_id"]] = record_id
    for event in events:
        if event["corrects"] is not None:
            event["corrects"] = remap[event["corrects"]]
    for record_id, event in enumerate(events):
        event["record_id"] = record_id
    return events


def _mini_queries():
    return [
        _query("mini_cs_00", "current_state",
               "What is the current phase of the skyforth tunnel project?", SCOPE_A,
               "correction_fidelity",
               [{"key": "skyforth_tunnel_phase", "value": "construction",
                 "verifier": "status_value"}],
               target_facts=["skyforth_tunnel_phase"], target_arc="hot"),
        _query("mini_cg_00", "cold_gist",
               "Is the frostline relay still in service, and what is its current "
               "release version?", SCOPE_B, "gist_correctness",
               [{"key": "frostline_relay_version", "value": "3.2.0",
                 "verifier": "status_value"}],
               target_facts=["frostline_relay_version"], target_arc="cold"),
        _query("mini_dd_00", "detail_drilldown",
               "For skyforth tunnel, what was the original value before any "
               "correction was applied?", SCOPE_A, "gist_correctness",
               [{"key": "skyforth_tunnel_phase", "value": "planning",
                 "verifier": "status_value"}],
               target_facts=["skyforth_tunnel_phase"], requires_lineage=True,
               target_arc="hot"),
        _query("mini_cp_00", "conflict_preservation",
               "What headway does the inspection report give for the moorline at "
               "veldfell, and what headway does the external bulletin claim?",
               SCOPE_B, "correction_fidelity",
               [{"key": "moorline_headway_veldfell", "value": "90 seconds",
                 "verifier": "status_value"},
                {"key": "moorline_headway_veldfell_bulletin", "value": "100 seconds",
                 "verifier": "status_value"}],
               target_facts=["moorline_headway_veldfell",
                             "moorline_headway_veldfell_bulletin"],
               requires_conflict=True),
        _query("mini_ct_00", "cookbook_transfer",
               "A new gate audit task is scheduled for next week. What procedure "
               "should the crew follow, based on past runs?", SCOPE_C,
               "cookbook_transfer",
               [{"key": "gate_audit_procedure",
                 "value": "isolate the gate; zero the meter; reload the tariff",
                 "verifier": "record_text_contains"}],
               target_facts=["gate_audit_procedure"]),
    ]


def _mini_workload(out_dir: Path) -> dict:
    events = _mini_history()
    queries = _mini_queries()
    gen.validate_history(events, queries)
    event_bytes = b"".join(gen.serialize_event(e) for e in events)
    query_bytes = gen.serialize_queries(queries)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "events.jsonl").write_bytes(event_bytes)
    (out_dir / "queries.json").write_bytes(query_bytes)
    manifest = gen.build_manifest(events, queries, event_bytes, query_bytes)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=1, ensure_ascii=True) + "\n",
        encoding="utf-8")
    gen.verify_seal(out_dir)
    return manifest


@pytest.fixture()
def workload(tmp_path):
    directory = tmp_path / "workload"
    manifest = _mini_workload(directory)
    return directory, manifest


@pytest.fixture()
def run_once(workload, tmp_path):
    directory, manifest = workload
    out = tmp_path / "run"
    summary = runner.run(directory, out, seed=0)
    rows = [json.loads(line) for line in (out / "answers.jsonl").read_text().splitlines()]
    return {"workload": directory, "manifest": manifest, "out": out,
            "summary": summary, "rows": rows}


def test_two_arm_digest_parity(run_once):
    parity = run_once["summary"]["parity"]
    assert parity["equal"] is True
    assert parity["arms"]["lattice"] == run_once["manifest"]["event_stream_digest"]
    assert parity["arms"]["rag"] == run_once["manifest"]["event_stream_digest"]


def test_sim_clock_drives_aging(run_once):
    summary = run_once["summary"]
    passes = summary["arms"]["lattice"]["aging_passes"]
    assert [p["now"] for p in passes] == summary["aging_schedule"]
    # Aging passes are scheduled: every pass stamped its sim time, and cold
    # arcs abstracted (gists at a raised level) by the final pass.
    assert passes[0]["gists"] == 0  # pass at epoch: nothing has aged yet
    assert passes[-1]["gists"] > 0
    assert passes[-1]["max_level"] >= 1
    # The cold service arc is served from an abstracted gist.
    cold_rows = [r for r in run_once["rows"]
                 if r["arm"] == "lattice" and r["class"] == "cold_gist"]
    assert cold_rows and all(r["serving"]["served_gist"] for r in cold_rows)
    assert all((r["serving"]["max_level"] or 0) >= 1 for r in cold_rows)


def test_five_measurements_populated_per_class(run_once):
    rows = run_once["rows"]
    classes = {"current_state", "cold_gist", "detail_drilldown",
               "conflict_preservation", "cookbook_transfer"}
    lattice_classes = {r["class"] for r in rows if r["arm"] == "lattice"
                       and r["pass"] == "primary"}
    rag_classes = {r["class"] for r in rows if r["arm"] == "rag"}
    assert lattice_classes == classes
    assert rag_classes == classes
    for row in rows:
        record = row["answer_record"]
        assert record["verdict"] in {runner.VERDICT_CORRECT, runner.VERDICT_INCORRECT,
                                     runner.VERDICT_UNANSWERED}
        assert record["read_cost"]["input_tokens"] is not None
        assert record["read_cost"]["output_tokens"] is not None
        assert row["serving"] is not None
    # Every measurement's declared classes have populated rows.
    measurements = run_once["summary"]["measurements"]
    assert set(measurements["gate"]["predeclared_directions"]) == {
        "read_cost", "correction_fidelity", "gist_correctness",
        "cookbook_transfer", "fallback"}
    # Cookbook transfer: both ablation passes recorded.
    ct = measurements["cookbook_transfer"]
    assert ct["with_memory"]["total"] == ct["without_memory"]["total"] == 1
    # Fallback: degraded pass ran the declared classes with the RAG failover.
    fb = measurements["fallback"]
    assert fb["lattice_degraded"]["total"] == 1
    assert fb["lattice_degraded"]["drilldown_fired"] == 1
    degraded = [r for r in rows if r["arm"] == "lattice_degraded"]
    assert all((r["drilldown_via"] or "").startswith("rag_failover:") for r in degraded)


def test_unknown_cost_stays_none(run_once):
    lattice = run_once["summary"]["arms"]["lattice"]
    # DummySummarizer reports no usage: maintenance summarization happened
    # (abstraction ran) and its token total is unknown — None, never zero.
    maintenance = lattice["cost_ledger"]["maintenance"]
    assert maintenance["summarizer_calls"] >= 1
    assert maintenance["unknown_usage_calls"] == maintenance["summarizer_calls"]
    assert lattice["maintenance_cost_tokens"] is None


def test_correction_fidelity_and_superseded_rejection(run_once):
    rows = [r for r in run_once["rows"] if r["class"] == "current_state"]
    lattice = next(r for r in rows if r["arm"] == "lattice")
    assert lattice["answer_record"]["verdict"] == runner.VERDICT_CORRECT
    assert lattice["answer_record"]["superseded_values_rejected"] is True
    assert "construction" in lattice["answer_record"]["answer"]
    assert "planning" not in lattice["answer_record"]["answer"]
    assert "design" not in lattice["answer_record"]["answer"]


def test_lineage_drilldown_reaches_original_value(run_once):
    rows = [r for r in run_once["rows"] if r["class"] == "detail_drilldown"]
    lattice = next(r for r in rows if r["arm"] == "lattice")
    assert lattice["answer_record"]["verdict"] == runner.VERDICT_CORRECT
    assert "planning" in lattice["answer_record"]["answer"]
    assert lattice["drilldown_via"] == "quarantined_history"
    assert lattice["answer_record"]["read_cost"]["drilldown_tokens"] is not None
    # The degraded pass answers the same question from the raw archive.
    degraded = next(r for r in rows if r["arm"] == "lattice_degraded")
    assert degraded["answer_record"]["verdict"] == runner.VERDICT_CORRECT


def test_determinism_byte_identical(workload, tmp_path):
    directory, _manifest = workload
    out_a = tmp_path / "run-a"
    out_b = tmp_path / "run-b"
    runner.run(directory, out_a, seed=0)
    runner.run(directory, out_b, seed=0)
    assert (out_a / "answers.jsonl").read_bytes() == (out_b / "answers.jsonl").read_bytes()
    assert (out_a / "summary.json").read_bytes() == (out_b / "summary.json").read_bytes()
    assert (out_a / "SHA256SUMS.txt").read_bytes() == (out_b / "SHA256SUMS.txt").read_bytes()


def test_runner_never_mutates_workload(run_once):
    directory = run_once["workload"]
    before = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.iterdir())
    }
    runner.run(directory, run_once["out"].parent / "run-again", seed=0)
    after = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.iterdir())
    }
    assert before == after
    gen.verify_seal(directory)  # still sealed


def test_dry_run_validates_seal_and_structure(workload, tmp_path):
    directory, _manifest = workload
    report = runner.dry_run(directory)
    assert report["dry_run"] == "valid"
    assert report["measurements"] == ["cookbook_transfer", "correction_fidelity",
                                      "fallback", "gist_correctness", "read_cost"]

    tampered = tmp_path / "tampered"
    _mini_workload(tampered)
    events_path = tampered / "events.jsonl"
    events_path.write_bytes(events_path.read_bytes().replace(b"planning", b"planting", 1))
    with pytest.raises(gen.SealError):
        runner.dry_run(tampered)

    filled = tmp_path / "filled"
    _mini_workload(filled)
    queries = json.loads((filled / "queries.json").read_text())
    queries[0]["answer_record"]["verdict"] = "correct"
    (filled / "queries.json").write_text(json.dumps(queries, sort_keys=True))
    with pytest.raises((gen.SealError, runner.RunnerError)):
        runner.dry_run(filled)
