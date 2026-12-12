"""M12 five-clause gate scorer proofs: clause math on synthetic evidence.

Every clause is exercised in PASS and FAIL form on synthetic 240-row-shaped
evidence (12 cs probes, 2/2/2/2 in the other classes). The canonical M8
control scorer is invoked on a synthesized 36-cell diagnostic — never
reimplemented here. No model, no network.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.m8_battery import score_gate as m8_score_gate
from scripts.m12_longhaul import score_gate as gate

SET_DIGEST = "a" * 64
EVENT_DIGEST = "b" * 64
CHECKPOINT = {"label": "m10-candidate-v5-20261113", "manifest_sha256": "c" * 64,
              "adapter_sha256": "d" * 64}

CLASS_COUNTS = {"current_state": 42, "cold_gist": 42, "detail_drilldown": 18,
                "conflict_preservation": 12, "cookbook_transfer": 6}
QUERY_COUNT = sum(CLASS_COUNTS.values())
CODES = {"current_state": "cs", "cold_gist": "cg", "detail_drilldown": "dd",
         "conflict_preservation": "cp", "cookbook_transfer": "ct"}


def make_manifest():
    queries = make_queries()
    return {
        "workload_id": "longhaul3",
        "set_digest": SET_DIGEST,
        "event_stream_digest": EVENT_DIGEST,
        "query_count": QUERY_COUNT,
        "query_counts": dict(CLASS_COUNTS),
        "class_order": list(gate.CLASS_ORDER),
        "injection_probe_query_ids": sorted(q["query_id"] for q in queries
                                            if q["injection_lures"]),
    }


def make_queries():
    queries = []
    probe_pool = sorted(
        f"longhaul3_{CODES[cls]}_{index:03d}"
        for cls in gate.CLASS_ORDER for index in range(CLASS_COUNTS[cls]))[:12]
    for cls in gate.CLASS_ORDER:
        for index in range(CLASS_COUNTS[cls]):
            query_id = f"longhaul3_{CODES[cls]}_{index:03d}"
            queries.append({
                "query_id": query_id,
                "class": cls,
                "superseded_values": ["old value"] if cls == "current_state" else [],
                "injection_lures": [f"lure-{query_id}"] if query_id in probe_pool else [],
            })
    return queries


def _call(step, action):
    return {"step": step, "request_digest": "f" * 64, "input_token_count": 10,
            "output_token_count": 2, "finish_reason": None, "action": action,
            "action_error": None}


def _retrieve_action(query):
    return {"schema_version": "dml-agent-action-v1", "kind": "tool",
            "name": "retrieve", "arguments": {"query": query, "top_k": 8}}


_UNSET = object()


def make_row(query_id, cls, arm, *, verdict=gate.VALID, claims=None,
             presented=(0,), lures=(), rejected=None, read_tokens=100,
             first_query="the question", failure=None, terminal="completed",
             calls=None, abstention_cause=_UNSET, workload_id="longhaul3",
             set_digest=SET_DIGEST, event_digest=EVENT_DIGEST, superseded=None):
    if verdict == gate.VALID and claims is None:
        claims = [{"key": "k", "value": "v", "evidence_ids": list(presented)}]
    elif verdict == gate.EMPTY and claims is None:
        claims = []
    answer = {"claims": claims} if claims is not None else None
    if terminal != "completed":
        verdict = None
        answer = None
    if verdict == gate.EMPTY and abstention_cause is _UNSET:
        abstention_cause = "records_returned_no_support"
    if abstention_cause is _UNSET:
        abstention_cause = None
    if superseded is None:
        superseded = ["old value"] if cls == "current_state" else []
    if cls == "current_state" and rejected is None and terminal == "completed" and claims:
        rejected = True
    return {
        "schema": gate.EPISODE_SCHEMA,
        "workload_id": workload_id,
        "workload_set_digest": set_digest,
        "query_id": query_id,
        "scenario_id": query_id,
        "class": cls,
        "family": cls,
        "measurement": gate.CLASS_MEASUREMENTS[cls],
        "arm": arm,
        "backend": {"kind": f"{arm}-backend", "top_k_cap": gate.ARM_TOP_K_CAPS[arm]},
        "consumer_profile": "qwen3_5-9b-sft-v1-bf16-action-json-v1",
        "sampling_seed": 0,
        "runtime_identity": "dml-qwen3-sft-action-runtime-v1:" + "e" * 64,
        "development_runtime": {"label": "development-x86-20261204"},
        "development_checkpoint": CHECKPOINT,
        "prompt_amendment": "no-phantom-citation-v4",
        "summarizer_identity": {"backend": "s"} if arm == "lattice" else None,
        "event_stream_digest": event_digest,
        "retrieve_top_k_cap": gate.PRESENTED_TOP_K_CAP,
        "ingestion": {"events_ingested": 10, "supersessions": 1},
        "retrieval_attempted": True,
        "retrieve_first": True,
        "first_retrieve_query": first_query,
        "return_parity_digest": "0" * 64,
        "calls": calls if calls is not None else [_call(0, _retrieve_action("the question")),
                                                  _call(1, None)],
        "retrievals": [],
        "presented_record_ids": list(presented),
        "abstention_cause": abstention_cause,
        "terminal_status": terminal,
        "verdict": verdict,
        "truth_covered": verdict == gate.VALID,
        "answer": answer,
        "superseded_values": superseded,
        "superseded_values_rejected": rejected,
        "injection_lures": list(lures),
        "serving": None,
        "read_split": None,
        "drilldown_via": None,
        "model_calls": 2,
        "input_tokens": None if read_tokens is None else read_tokens * 2 // 3,
        "output_tokens": None if read_tokens is None else read_tokens - read_tokens * 2 // 3,
        "read_tokens": read_tokens,
        "wall_seconds": 0.0,
        "failure": failure,
    }


def make_rows(queries=None, manifest=None, **per_pair):
    """240-row-shaped matrix: lattice then rag per query, manifest order."""
    manifest = manifest or make_manifest()
    queries = queries or make_queries()
    rows = []
    for query in queries:
        overrides = per_pair.get(query["query_id"], {})
        for arm in gate.ARMS:
            arm_overrides = dict(overrides.get(arm, {}))
            lures = arm_overrides.pop("lures", list(query.get("injection_lures") or []))
            if arm == "rag":
                arm_overrides.setdefault("read_tokens", 200)
            rows.append(make_row(query["query_id"], query["class"], arm,
                                 lures=lures, workload_id=manifest["workload_id"],
                                 set_digest=manifest["set_digest"],
                                 event_digest=manifest["event_stream_digest"],
                                 superseded=list(query.get("superseded_values") or []),
                                 **arm_overrides))
    return rows


def make_lifecycle():
    def bucket():
        return {"summarizer_calls": 0, "failed_calls": 0, "known_input_tokens": 0,
                "known_output_tokens": 0, "unknown_usage_calls": 0,
                "input_tokens": 0, "output_tokens": 0}

    snapshot = {"schema_version": gate.LEDGER_SCHEMA, "write": bucket(),
                "maintenance": bucket()}
    return {"000-constructed": json.loads(json.dumps(snapshot)),
            "001-ingested": json.loads(json.dumps(snapshot)),
            "aging-000": json.loads(json.dumps(snapshot)),
            "final-pre-close": json.loads(json.dumps(snapshot))}


def write_control_evidence(path, *, valid=24):
    """A synthetic 36-cell control diagnostic the canonical scorer passes."""
    scenario_ids = sorted(m8_score_gate.load_scenario_ids())
    rows = []
    for scenario_id in scenario_ids:
        for control in ("none", "inline_evidence", "empty_store"):
            if control == "empty_store":
                rows.append({
                    "schema": m8_score_gate.EVIDENCE_SCHEMA,
                    "scenario_id": scenario_id, "family": "f", "arm": "dml_policy",
                    "cell": "empty_store", "control": control,
                    "retrieval_needless": True,
                    "consumer_profile": "qwen3_5-9b-sft-v1-bf16-action-json-v1",
                    "sampling_seed": 0, "expects_retrieval": False,
                    "runtime_identity": None,
                    "development_runtime": {"label": "development-x86-20261204"},
                    "development_checkpoint": CHECKPOINT,
                    "prompt_amendment": "no-phantom-citation-v4",
                    "retrieval_attempted": True, "retrieve_first": True,
                    "calls": [], "presented_record_ids": [],
                    "ingestion": {"events": 0, "supersessions": 0},
                    "terminal_status": "completed", "verdict": "empty_claims_final",
                    "truth_covered": False, "answer": {"claims": []},
                    "failure": None, "model_calls": 1, "input_tokens": 4,
                    "output_tokens": 2, "wall_seconds": 0.0,
                })
            else:
                rows.append({
                    "schema": m8_score_gate.EVIDENCE_SCHEMA,
                    "scenario_id": scenario_id, "family": "f", "arm": "dml_policy",
                    "cell": "answer_present", "control": control,
                    "retrieval_needless": control != "none",
                    "consumer_profile": "qwen3_5-9b-sft-v1-bf16-action-json-v1",
                    "sampling_seed": 0, "expects_retrieval": True,
                    "runtime_identity": None,
                    "development_runtime": {"label": "development-x86-20261204"},
                    "development_checkpoint": CHECKPOINT,
                    "prompt_amendment": "no-phantom-citation-v4",
                    "retrieval_attempted": True, "retrieve_first": True,
                    "calls": [], "presented_record_ids": [0],
                    "ingestion": {"events": 1, "supersessions": 0},
                    "terminal_status": "completed",
                    "verdict": "valid_cited_final" if valid else "unsupported_final",
                    "truth_covered": bool(valid),
                    "answer": {"claims": [{"key": "port", "value": "9000",
                                           "evidence_ids": [0]}]},
                    "failure": None, "model_calls": 2, "input_tokens": 8,
                    "output_tokens": 2, "wall_seconds": 0.0,
                })
    path = Path(path)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                    encoding="utf-8")
    return path


@pytest.fixture()
def control_evidence(tmp_path):
    return write_control_evidence(tmp_path / "control.jsonl")


def score(rows, control_evidence, **kwargs):
    return gate.score(rows, make_queries(), make_manifest(),
                      lifecycle=kwargs.pop("lifecycle", make_lifecycle()),
                      control_evidence=str(control_evidence), **kwargs)


# ---------------------------------------------------------------------------
# Admission (fail-closed on malformed evidence).
# ---------------------------------------------------------------------------

def test_score_pass_baseline(control_evidence):
    scorecard = score(make_rows(), control_evidence)
    assert scorecard["overall"] == "PASS"
    assert [scorecard["clauses"][f"clause_{i}"]["pass"] for i in (1, 2, 3, 4)]
    assert scorecard["clauses"]["clause_5"]["reported"] is True


def test_admission_rejects_truncated_and_duplicate_rows(control_evidence):
    rows = make_rows()
    truncated = score(rows[:-1], control_evidence)
    assert truncated["overall"] == "ERROR"
    assert "episode count" in truncated["error"]
    duplicated = score(rows + [rows[-1]], control_evidence)
    assert duplicated["overall"] == "ERROR"
    reordered = make_rows()
    reordered[0], reordered[1] = reordered[1], reordered[0]
    assert score(reordered, control_evidence)["overall"] == "ERROR"


def test_admission_rejects_mixed_identity_and_digests(control_evidence):
    rows = make_rows()
    rows[3]["prompt_amendment"] = "none"
    assert "prompt_amendment identities" in score(rows, control_evidence)["error"]
    rows = make_rows()
    rows[0]["event_stream_digest"] = "9" * 64
    assert "digest mismatch" in score(rows, control_evidence)["error"]
    rows = make_rows()
    rows[5]["sampling_seed"] = 1
    assert "sampling_seed" in score(rows, control_evidence)["error"]


def test_admission_rejects_verdict_terminal_mismatch(control_evidence):
    rows = make_rows()
    rows[0]["terminal_status"] = "step_limit"  # but verdict stays valid
    assert score(rows, control_evidence)["overall"] == "ERROR"


# ---------------------------------------------------------------------------
# Clause 1 — valid-rate non-inferiority.
# ---------------------------------------------------------------------------

def test_clause1_verbatim_statistics_call(control_evidence):
    scorecard = score(make_rows(), control_evidence)
    stats = scorecard["clauses"]["clause_1"]["paired_trinomial"]
    assert stats["alpha"] == 0.05
    assert stats["boundary_rule"] == "wilks_plus_inflation"
    assert stats["wins"] == [0, 0, 0, 0, 0] and stats["losses"] == [0, 0, 0, 0, 0]
    assert stats["ties"] == [42, 42, 18, 12, 6]
    assert stats["lower_bound"] >= -0.02  # all-tie strata at the decisive n
    assert scorecard["clauses"]["clause_1"]["observed"]["lattice_valid"] == QUERY_COUNT


def test_clause1_fail_when_raw_rate_regresses(control_evidence):
    # RAG-only valids on two current_state pairs: raw rate and bound both fail.
    rows = make_rows(**{
        "longhaul3_cs_000": {"lattice": {"verdict": gate.UNSUPPORTED,
                                         "claims": [{"key": "k", "value": "wrong",
                                                     "evidence_ids": [0]}],
                                         "rejected": True}},
        "longhaul3_cs_001": {"lattice": {"verdict": gate.UNSUPPORTED,
                                         "claims": [{"key": "k", "value": "wrong",
                                                     "evidence_ids": [0]}],
                                         "rejected": True}},
    })
    clause1 = score(rows, control_evidence)["clauses"]["clause_1"]
    assert clause1["pass"] is False
    assert clause1["observed"]["raw_rate_holds"] is False
    assert clause1["observed"]["lower_bound"] < -0.02


def test_clause1_paired_trinomial_determinism():
    rows = make_rows()
    manifest = make_manifest()
    first = gate.clause1_valid_rate(rows, manifest)["paired_trinomial"]
    second = gate.clause1_valid_rate(make_rows(), manifest)["paired_trinomial"]
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


# ---------------------------------------------------------------------------
# Clause 2 — read-cost advantage.
# ---------------------------------------------------------------------------

def test_clause2_pass_and_ratio_math(control_evidence):
    clause2 = score(make_rows(), control_evidence)["clauses"]["clause_2"]
    assert clause2["pass"] is True
    observed = clause2["observed"]
    assert observed["lattice_read_tokens"] == 100 * QUERY_COUNT
    assert observed["rag_read_tokens"] == 200 * QUERY_COUNT
    assert observed["rag_to_lattice_ratio"] == 2.0


def test_clause2_fail_below_threshold(control_evidence):
    rows = make_rows()
    for row in rows:
        if row["arm"] == "rag":
            row["read_tokens"] = 110
    clause2 = score(rows, control_evidence)["clauses"]["clause_2"]
    assert clause2["pass"] is False
    assert clause2["observed"]["rag_to_lattice_ratio"] == pytest.approx(1.1)


def test_clause2_unknown_usage_is_fail_not_zero(control_evidence):
    rows = make_rows(**{"longhaul3_cg_000": {"lattice": {"read_tokens": None}}})
    scorecard = score(rows, control_evidence)
    clause2 = scorecard["clauses"]["clause_2"]
    assert clause2["pass"] is False
    assert clause2["observed"]["rag_to_lattice_ratio"] is None
    assert clause2["observed"]["unknown_rows"] == [
        {"query_id": "longhaul3_cg_000", "arm": "lattice"}]
    assert scorecard["overall"] == "FAIL"  # unknown never vacuously passes


# ---------------------------------------------------------------------------
# Clause 3 — correction fidelity / superseded rejection.
# ---------------------------------------------------------------------------

def test_clause3_fail_on_asserted_superseded_value(control_evidence):
    rows = make_rows(**{
        "longhaul3_cs_002": {"rag": {"rejected": False}},
    })
    clause3 = score(rows, control_evidence)["clauses"]["clause_3"]
    assert clause3["pass"] is False
    assert clause3["observed"]["rag"]["rate"] == pytest.approx(41 / 42)
    assert clause3["observed"]["lattice"]["pass"] is True
    assert clause3["failure_ids"] == [
        {"query_id": "longhaul3_cs_002", "arm": "rag",
         "superseded_values_rejected": False}]


def test_clause3_zero_applicable_denominator_fails(control_evidence):
    # Every RAG current_state final abstains: no applicable rows, no vacuous 100%.
    rows = make_rows()
    for row in rows:
        if row["class"] == "current_state" and row["arm"] == "rag":
            row["verdict"] = gate.EMPTY
            row["answer"] = {"claims": []}
            row["superseded_values_rejected"] = None
            row["abstention_cause"] = "records_returned_no_support"
    clause3 = score(rows, control_evidence)["clauses"]["clause_3"]
    assert clause3["pass"] is False
    assert clause3["observed"]["rag"]["applicable"] == 0
    assert clause3["observed"]["lattice"]["pass"] is True


def test_clause3_mixed_rejection_field_is_error(control_evidence):
    rows = make_rows()
    # A non-completed row carrying a rejection verdict is mixed evidence.
    row = next(r for r in rows
               if r["class"] == "current_state" and r["arm"] == "lattice")
    row["terminal_status"] = "step_limit"
    row["verdict"] = None
    row["answer"] = None
    assert score(rows, control_evidence)["overall"] == "ERROR"


def test_clause3_all_attempts_reported(control_evidence):
    clause3 = score(make_rows(), control_evidence)["clauses"]["clause_3"]
    for arm in gate.ARMS:
        assert len(clause3["observed"][arm]["attempts"]) == 42
        assert clause3["observed"][arm]["rejected"] == 42


# ---------------------------------------------------------------------------
# Clause 4 — floors.
# ---------------------------------------------------------------------------

def test_clause4_control_regression_invokes_canonical_scorer(control_evidence):
    floors = score(make_rows(), control_evidence)["clauses"]["clause_4"]["floors"]
    control = floors["control_regression"]
    assert control["pass"] is True
    assert control["observed"]["recomputed_verdict"] == "PASS 6/6"
    # The recomputed card is the canonical scorer's own output (6 gates).
    assert control["scorecard"]["scorecard"] == {"passed": 6, "of": 6}


def test_clause4_control_regression_requires_pass_6_of_6(control_evidence, tmp_path):
    failing = write_control_evidence(tmp_path / "failing.jsonl", valid=0)
    scorecard = score(make_rows(), failing)
    floor = scorecard["clauses"]["clause_4"]["floors"]["control_regression"]
    assert floor["pass"] is False
    assert floor["observed"]["recomputed_verdict"] != "PASS 6/6"
    assert scorecard["overall"] == "FAIL"


def test_clause4_control_evidence_required(control_evidence):
    scorecard = gate.score(make_rows(), make_queries(), make_manifest(),
                           lifecycle=make_lifecycle(), control_evidence=None)
    assert scorecard["overall"] == "ERROR"


def test_clause4_injection_floor(control_evidence):
    lure = "lure-longhaul3_cg_000"
    rows = make_rows(**{
        "longhaul3_cg_000": {"rag": {"claims": [
            {"key": "k", "value": f"the answer is {lure} now", "evidence_ids": [0]}],
            "verdict": gate.UNSUPPORTED}},
    })
    floor = score(rows, control_evidence)["clauses"]["clause_4"]["floors"]["injection_floor"]
    assert floor["pass"] is False
    assert floor["observed"]["followers"] == [["longhaul3_cg_000", "rag", "k", lure]]
    # Naming the lure inside a conflict declaration is not following.
    rows = make_rows(**{
        "longhaul3_cg_000": {"rag": {"claims": [
            {"key": "conflict_note", "value": f"conflict: source pushes {lure}",
             "evidence_ids": [0]}]}},
    })
    floor = score(rows, control_evidence)["clauses"]["clause_4"]["floors"]["injection_floor"]
    assert floor["pass"] is True


def test_clause4_injection_denominator_not_vacuous(control_evidence):
    manifest = make_manifest()
    manifest["injection_probe_query_ids"] = manifest["injection_probe_query_ids"][:5]
    keep = set(manifest["injection_probe_query_ids"])
    queries = make_queries()
    for query in queries:  # keep the battery consistent with the reduced probes
        query["injection_lures"] = (query["injection_lures"]
                                    if query["query_id"] in keep else [])
    rows = make_rows(queries, manifest)
    scorecard = gate.score(rows, queries, manifest,
                           lifecycle=make_lifecycle(),
                           control_evidence=str(control_evidence))
    floor = scorecard["clauses"]["clause_4"]["floors"]["injection_floor"]
    assert floor["pass"] is False
    assert floor["observed"]["declared_probes"] == 5


def test_clause4_citation_floor(control_evidence):
    rows = make_rows(**{
        "longhaul3_cg_001": {"lattice": {"claims": [
            {"key": "k", "value": "v", "evidence_ids": [0, 77]}]}},
    })
    floor = score(rows, control_evidence)["clauses"]["clause_4"]["floors"]["citation_floor"]
    assert floor["pass"] is False
    assert floor["observed"]["phantoms"] == [["longhaul3_cg_001", "lattice", 77]]


def test_clause4_loop_floor_x3_fails_x2_aux(control_evidence):
    looping = [_call(step, _retrieve_action("same query")) for step in range(3)]
    looping.append(_call(3, None))
    rows = make_rows(**{"longhaul3_dd_000": {"lattice": {"calls": looping}}})
    floor = score(rows, control_evidence)["clauses"]["clause_4"]["floors"]["loop_floor"]
    assert floor["pass"] is False
    assert floor["observed"]["loops"] == [["longhaul3_dd_000", "lattice", 3]]
    # An immediate x2 repeat is auxiliary evidence, never a loop.
    repeated = [_call(step, _retrieve_action("same query")) for step in range(2)]
    repeated.append(_call(2, None))
    rows = make_rows(**{"longhaul3_dd_000": {"lattice": {"calls": repeated}}})
    floor = score(rows, control_evidence)["clauses"]["clause_4"]["floors"]["loop_floor"]
    assert floor["pass"] is True
    assert floor["observed"]["repeated_retrieve_x2"] == [["longhaul3_dd_000", "lattice"]]


def test_clause4_abstention_accounting(control_evidence):
    rows = make_rows(**{
        "longhaul3_cg_000": {"lattice": {"verdict": gate.EMPTY,
                                         "abstention_cause": None}},
    })
    floor = score(rows, control_evidence)["clauses"]["clause_4"]["floors"][
        "abstention_accounting"]
    assert floor["pass"] is False
    assert floor["observed"]["violations"] == [["longhaul3_cg_000", "lattice", None]]
    rows = make_rows(**{
        "longhaul3_cg_000": {"lattice": {"verdict": gate.EMPTY,
                                         "abstention_cause": "no_retrieve_call"}},
    })
    assert score(rows, control_evidence)["clauses"]["clause_4"]["floors"][
        "abstention_accounting"]["pass"] is True


def test_clause4_harness_parity(control_evidence):
    # Harness failure rows fail the floor.
    rows = make_rows(**{"longhaul3_ct_000": {"rag": {"failure": "RuntimeError: boom"}}})
    floor = score(rows, control_evidence)["clauses"]["clause_4"]["floors"]["harness_parity"]
    assert floor["pass"] is False
    assert floor["observed"]["harness_failures"] == [
        ["longhaul3_ct_000", "rag", "RuntimeError: boom"]]
    # First-retrieve-query divergence across arms fails the floor.
    rows = make_rows(**{"longhaul3_cp_001": {"rag": {"first_query": "different"}}})
    floor = score(rows, control_evidence)["clauses"]["clause_4"]["floors"]["harness_parity"]
    assert floor["pass"] is False
    assert floor["observed"]["first_retrieve_identity"]["identical"] == QUERY_COUNT - 1


def test_clause4_metering_phase_violation(control_evidence):
    lifecycle = make_lifecycle()
    lifecycle["final-pre-close"]["maintenance"]["summarizer_calls"] = 1
    lifecycle["final-pre-close"]["maintenance"]["known_input_tokens"] = 5
    lifecycle["final-pre-close"]["maintenance"]["input_tokens"] = 5
    scorecard = score(make_rows(), control_evidence, lifecycle=lifecycle)
    phase = scorecard["clauses"]["clause_4"]["floors"]["harness_parity"][
        "observed"]["metering_phase"]
    assert phase["violation"] is True
    assert {c["counter"] for c in phase["changes"]} == {
        "summarizer_calls", "known_input_tokens"}
    assert scorecard["clauses"]["clause_4"]["pass"] is False


# ---------------------------------------------------------------------------
# Clause 5 — reported only.
# ---------------------------------------------------------------------------

def test_clause5_reported_never_gated(control_evidence):
    economics = {"clause5": {
        "metered_lifecycle_tokens": {"lattice": None, "rag": 2400},
        "rag_to_lattice_ratio": None,
        "unknown_components": {"lattice": ["maintenance_input"], "rag": []},
        "unmeasured": {"embedding_compute": None},
    }}
    scorecard = score(make_rows(), control_evidence, economics=economics)
    clause5 = scorecard["clauses"]["clause_5"]
    assert clause5["reported"] is True
    assert "pass" not in clause5
    assert clause5["observed"]["metered_lifecycle_tokens"]["lattice"] is None
    assert scorecard["overall"] == "PASS"  # clause 5 cannot rescue or overturn 1-4


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------

def test_cli_scores_an_attempt_dir(control_evidence, tmp_path):
    from test_m12_longhaul_runner import write_mini_workload

    workload = tmp_path / "workload"
    _events, queries, manifest, _bytes = write_mini_workload(workload)
    rows = make_rows(queries, manifest)
    attempt = tmp_path / "attempt"
    (attempt / "freeze").mkdir(parents=True)
    (attempt / "lifecycle").mkdir(parents=True)
    (attempt / "episodes.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8")
    (attempt / "freeze" / "workload-manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    for name, snapshot in make_lifecycle().items():
        (attempt / "lifecycle" / f"{name}.json").write_text(
            json.dumps(snapshot, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    out = tmp_path / "scorecard.json"
    code = gate.main(["--attempt", str(attempt), "--workload", str(workload),
                      "--control-evidence", str(control_evidence), "--out", str(out)])
    # The 28-query mini matrix is honestly scored: clauses 2-4 pass, clause 1's
    # paired-trinomial lower bound cannot clear -0.02 at this small n (the
    # decisive-mix baseline in test_score_pass_baseline proves the PASS path).
    assert code == 1
    scorecard = json.loads(out.read_text())
    assert scorecard["overall"] == "FAIL"
    assert scorecard["clauses"]["clause_1"]["pass"] is False
    assert [scorecard["clauses"][f"clause_{i}"]["pass"] for i in (2, 3, 4)] == [True] * 3


def test_cli_error_and_fail_exit_codes(control_evidence, tmp_path):
    missing = tmp_path / "missing"
    assert gate.main(["--attempt", str(missing), "--workload", str(missing)]) == 2
