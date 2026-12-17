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


def _dispatch(served, *, estimated=False, legacy=False):
    """One retrieval dispatch record carrying a served-token count.

    Default is the M13 amendment-3 metered shape (consumer tokenizer,
    explicit estimation flag); ``legacy`` produces the retained-M12 shape
    (estimator-derived read_split only, token_counts_estimated: true).
    """
    if served is None:
        return {"via": "primary", "query": "the question", "requested_top_k": 8,
                "top_k": 8, "items": [0], "serving": None,
                "read_split": {"gist_tokens": None, "record_tokens": None,
                               "served_tokens": None, "drilldown_tokens": None,
                               "token_counts_estimated": True}}
    if legacy:
        return {"via": "primary", "query": "the question", "requested_top_k": 8,
                "top_k": 8, "items": [0], "serving": None,
                "read_split": {"gist_tokens": served, "record_tokens": 0,
                               "served_tokens": served, "drilldown_tokens": None,
                               "token_counts_estimated": True}}
    return {"via": "primary", "query": "the question", "requested_top_k": 8,
            "top_k": 8, "items": [0], "serving": None,
            "read_split": {"gist_tokens": served, "record_tokens": 0,
                           "served_tokens": served, "drilldown_tokens": None,
                           "token_counts_estimated": True},
            "served_tokens": served,
            "served_payload_sha256": "9" * 64,
            "served_tokenizer": "tokenizer-sha256:" + "f" * 64,
            "served_token_counts_estimated": estimated}


_UNSET = object()


def make_row(query_id, cls, arm, *, verdict=gate.VALID, claims=None,
             presented=(0,), lures=(), rejected=None, read_tokens=100,
             first_query="the question", failure=None, terminal="completed",
             calls=None, abstention_cause=_UNSET, workload_id="longhaul3",
             set_digest=SET_DIGEST, event_digest=EVENT_DIGEST, superseded=None,
             served=100, served_estimated=False, served_legacy=False):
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
        "retrievals": [_dispatch(served, estimated=served_estimated,
                                 legacy=served_legacy)],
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
                arm_overrides.setdefault("served", 200)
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
    # Default economics pass clause 5 at both chartered boundaries exactly
    # (maintenance 1,000 tokens/episode; break-even 1,200 episodes).
    return gate.score(rows, make_queries(), make_manifest(),
                      lifecycle=kwargs.pop("lifecycle", make_lifecycle()),
                      economics=kwargs.pop("economics",
                                           _economics_with_maintenance(120_000)),
                      control_evidence=str(control_evidence), **kwargs)


# ---------------------------------------------------------------------------
# Admission (fail-closed on malformed evidence).
# ---------------------------------------------------------------------------

def test_score_pass_baseline(control_evidence):
    scorecard = score(make_rows(), control_evidence)
    assert scorecard["overall"] == "PASS"
    assert [scorecard["clauses"][f"clause_{i}"]["pass"] for i in (1, 2, 3, 4, 5)] == \
        [True] * 5
    assert scorecard["verdict"] == "PASS 5/5"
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
# Clause 2 — served-evidence read-cost advantage (M13 amendment 3 re-scope).
# ---------------------------------------------------------------------------

def test_clause2_pass_and_ratio_math(control_evidence):
    clause2 = score(make_rows(), control_evidence)["clauses"]["clause_2"]
    assert clause2["pass"] is True
    observed = clause2["observed"]
    assert observed["lattice_served_read_tokens"] == 100 * QUERY_COUNT
    assert observed["rag_served_read_tokens"] == 200 * QUERY_COUNT
    assert observed["rag_to_lattice_ratio"] == 2.0
    assert observed["token_counts_estimated"] is False


def test_clause2_fail_below_threshold(control_evidence):
    rows = make_rows(**{q["query_id"]: {"rag": {"served": 110}}
                        for q in make_queries()})
    clause2 = score(rows, control_evidence)["clauses"]["clause_2"]
    assert clause2["pass"] is False
    assert clause2["observed"]["rag_to_lattice_ratio"] == pytest.approx(1.1)


def test_clause2_threshold_boundary_1_25(control_evidence):
    # Exactly 1.25 passes (>=); one served token below fails.
    rows = make_rows(**{q["query_id"]: {"rag": {"served": 125}}
                        for q in make_queries()})
    clause2 = score(rows, control_evidence)["clauses"]["clause_2"]
    assert clause2["observed"]["rag_to_lattice_ratio"] == pytest.approx(1.25)
    assert clause2["pass"] is True
    rows = make_rows(**{q["query_id"]: {"rag": {"served": 124}}
                        for q in make_queries()})
    clause2 = score(rows, control_evidence)["clauses"]["clause_2"]
    assert clause2["observed"]["rag_to_lattice_ratio"] == pytest.approx(1.24)
    assert clause2["pass"] is False


def test_clause2_unknown_served_is_fail_not_zero(control_evidence):
    rows = make_rows(**{"longhaul3_cg_000": {"lattice": {"served": None}}})
    scorecard = score(rows, control_evidence)
    clause2 = scorecard["clauses"]["clause_2"]
    assert clause2["pass"] is False
    assert clause2["observed"]["rag_to_lattice_ratio"] is None
    assert clause2["observed"]["unknown_rows"] == [
        {"query_id": "longhaul3_cg_000", "arm": "lattice"}]
    assert scorecard["overall"] == "FAIL"  # unknown never vacuously passes


def test_clause2_fail_closed_on_estimated_served_counts(control_evidence):
    # Estimated served counts (the M12 replay's shape) fail the real gate
    # closed: ratio None, FAIL, estimation carried through to the scorecard.
    rows = make_rows(**{q["query_id"]: {"lattice": {"served_estimated": True}}
                        for q in make_queries()})
    scorecard = score(rows, control_evidence)
    clause2 = scorecard["clauses"]["clause_2"]
    assert clause2["pass"] is False
    assert clause2["observed"]["rag_to_lattice_ratio"] is None
    assert clause2["observed"]["token_counts_estimated"] is True
    assert len(clause2["observed"]["estimated_rows"]) == QUERY_COUNT
    assert scorecard["overall"] == "FAIL"
    # The declared-estimate analysis-replay seam admits them explicitly.
    replay = gate.score(rows, make_queries(), make_manifest(),
                        lifecycle=make_lifecycle(),
                        control_evidence=str(control_evidence),
                        allow_estimated_served=True)
    clause2 = replay["clauses"]["clause_2"]
    assert clause2["pass"] is True
    assert clause2["observed"]["rag_to_lattice_ratio"] == 2.0
    assert clause2["observed"]["token_counts_estimated"] is True


def test_clause2_legacy_read_split_fallback_is_estimated(control_evidence):
    # Retained M12 dispatch records carry only read_split.served_tokens
    # (token_counts_estimated: true): admissible in replay mode only.
    rows = make_rows(**{q["query_id"]: {"lattice": {"served_legacy": True},
                                        "rag": {"served_legacy": True}}
                        for q in make_queries()})
    clause2 = score(rows, control_evidence)["clauses"]["clause_2"]
    assert clause2["pass"] is False
    assert clause2["observed"]["rag_to_lattice_ratio"] is None
    replay = gate.score(rows, make_queries(), make_manifest(),
                        lifecycle=make_lifecycle(),
                        control_evidence=str(control_evidence),
                        allow_estimated_served=True)
    observed = replay["clauses"]["clause_2"]["observed"]
    assert observed["rag_to_lattice_ratio"] == 2.0
    assert observed["lattice_served_read_tokens"] == 100 * QUERY_COUNT
    assert observed["token_counts_estimated"] is True


def test_clause2_multi_dispatch_episode_sums(control_evidence):
    # served_read_tokens is the sum over EVERY dispatch record of an episode
    # (primary + history + lineage drill-down paths).
    rows = make_rows(**{"longhaul3_dd_000": {"lattice": {"served": 40}}})
    lattice = next(r for r in rows
                   if r["query_id"] == "longhaul3_dd_000" and r["arm"] == "lattice")
    extra = [_dispatch(30), _dispatch(20)]
    for dispatch in extra:
        dispatch["via"] = "history"
    lattice["retrievals"].extend(extra)
    value, estimated = gate.episode_served_tokens(lattice)
    assert (value, estimated) == (90, False)
    clause2 = score(rows, control_evidence)["clauses"]["clause_2"]
    assert clause2["observed"]["lattice_served_read_tokens"] == \
        100 * (QUERY_COUNT - 1) + 90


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
# Clause 5 — lifecycle economics (gated by the M14 charter, 2026-12-14).
# ---------------------------------------------------------------------------

def test_clause5_gate_fail_closed_on_unknown_report_fields(control_evidence):
    # The report fields still carry unknowns honestly (None, never an
    # inferred zero) — and under the M14 charter the unknowns FAIL the gate.
    economics = {"clause5": {
        "metered_lifecycle_tokens": {"lattice": None, "rag": 2400},
        "rag_to_lattice_ratio": None,
        "unknown_components": {"lattice": ["maintenance_input"], "rag": []},
        "unmeasured": {"embedding_compute": None},
    }}
    scorecard = score(make_rows(), control_evidence, economics=economics)
    clause5 = scorecard["clauses"]["clause_5"]
    assert clause5["reported"] is True
    assert clause5["pass"] is False
    assert clause5["observed"]["metered_lifecycle_tokens"]["lattice"] is None
    assert scorecard["overall"] == "FAIL"  # clause 5 gates like clauses 1-4
    assert scorecard["verdict"] == "FAIL 4/5"


def test_clause5_carries_informational_total_read_ratio(control_evidence):
    # M13 amendment 3: the pre-amendment total-token ratio moved here.
    economics = _economics_with_maintenance(120_000)
    economics["clause5"] = {
        "metered_lifecycle_tokens": {"lattice": 1200, "rag": 2400},
        "rag_to_lattice_ratio": 2.0,
        "unknown_components": {"lattice": [], "rag": []},
        "unmeasured": {"embedding_compute": None},
    }
    clause5 = score(make_rows(), control_evidence, economics=economics)[
        "clauses"]["clause_5"]
    totals = clause5["observed"]["policy_total_read_tokens"]
    assert totals["lattice_read_tokens"] == 100 * QUERY_COUNT
    assert totals["rag_read_tokens"] == 200 * QUERY_COUNT
    assert totals["rag_to_lattice_ratio"] == 2.0
    assert "informational" in totals["note"]


def _economics_with_maintenance(maintenance_tokens):
    def bucket(input_tokens=0, output_tokens=0):
        return {"summarizer_calls": 0, "failed_calls": 0,
                "known_input_tokens": input_tokens,
                "known_output_tokens": output_tokens,
                "unknown_usage_calls": 0,
                "input_tokens": input_tokens, "output_tokens": output_tokens}

    snapshot = {"schema_version": gate.LEDGER_SCHEMA, "write": bucket(),
                "maintenance": bucket(maintenance_tokens // 2,
                                      maintenance_tokens - maintenance_tokens // 2)}
    return {"snapshots": {"final-pre-close": snapshot}, "clause5": {}}


def test_clause5_served_break_even_math(control_evidence):
    # Amendment-3 cross-check: (200-100)/episode saved vs maintenance.
    economics = _economics_with_maintenance(120_000)
    clause5 = score(make_rows(), control_evidence, economics=economics)[
        "clauses"]["clause_5"]
    cross = clause5["observed"]["served_evidence_break_even"]
    assert cross["served_read_tokens"] == {"lattice": 100 * QUERY_COUNT,
                                           "rag": 200 * QUERY_COUNT}
    assert cross["token_counts_estimated"] is False
    assert cross["served_savings_tokens_per_episode"] == pytest.approx(100.0)
    assert cross["maintenance_tokens"] == 120_000
    assert cross["maintenance_tokens_per_episode"] == pytest.approx(1000.0)
    assert cross["break_even_episodes"] == pytest.approx(1200.0)
    assert cross["episodes_per_arm"] == QUERY_COUNT
    # Both chartered thresholds are met AT the boundary (<=): the gate passes.
    assert clause5["pass"] is True
    assert clause5["failure_ids"] == []


def test_clause5_maintenance_threshold_boundary(control_evidence):
    # 1,000 tokens/episode passes; one token over fails.
    passing = score(make_rows(), control_evidence,
                    economics=_economics_with_maintenance(120_000))[
        "clauses"]["clause_5"]
    assert passing["observed"]["served_evidence_break_even"][
        "maintenance_tokens_per_episode"] == pytest.approx(1000.0)
    assert passing["pass"] is True
    # Isolate the maintenance failure: savings 200/episode keep break-even at
    # 600.6 episodes while maintenance/episode sits one token over the bar.
    rows = make_rows(**{q["query_id"]: {"rag": {"served": 300}}
                        for q in make_queries()})
    failing = score(rows, control_evidence,
                    economics=_economics_with_maintenance(120_120))[
        "clauses"]["clause_5"]
    cross = failing["observed"]["served_evidence_break_even"]
    assert cross["maintenance_tokens_per_episode"] == pytest.approx(1001.0)
    assert cross["break_even_episodes"] == pytest.approx(600.6)
    assert failing["pass"] is False
    assert failing["failure_ids"] == [
        {"quantity": "maintenance_tokens_per_episode",
         "value": pytest.approx(1001.0)}]


def test_clause5_break_even_threshold_boundary(control_evidence):
    # Break-even 1,200 episodes passes (the default economics sit exactly on
    # it); a smaller per-episode saving pushes break-even past 1,200 and
    # fails while maintenance/episode still clears.
    rows = make_rows(**{q["query_id"]: {"rag": {"served": 199}}
                        for q in make_queries()})
    scorecard = score(rows, control_evidence,
                      economics=_economics_with_maintenance(120_000))
    clause5 = scorecard["clauses"]["clause_5"]
    cross = clause5["observed"]["served_evidence_break_even"]
    assert cross["served_savings_tokens_per_episode"] == pytest.approx(99.0)
    assert cross["maintenance_tokens_per_episode"] == pytest.approx(1000.0)
    assert cross["break_even_episodes"] == pytest.approx(120_000 / 99)
    assert clause5["pass"] is False
    assert [f["quantity"] for f in clause5["failure_ids"]] == ["break_even_episodes"]
    # Only clause 5 fails: the verdict counts all five clauses.
    assert scorecard["overall"] == "FAIL"
    assert scorecard["verdict"] == "FAIL 4/5"
    assert [scorecard["clauses"][f"clause_{i}"]["pass"] for i in (1, 2, 3, 4)] == \
        [True] * 4


def test_clause5_break_even_unknown_stays_none(control_evidence):
    # Unknown maintenance -> no inferred zero, gate FAIL; lattice serving MORE
    # than rag (negative saving) -> no break-even episode count, gate FAIL.
    clause5 = score(make_rows(), control_evidence, economics=None)[
        "clauses"]["clause_5"]
    cross = clause5["observed"]["served_evidence_break_even"]
    assert cross["maintenance_tokens"] is None
    assert cross["break_even_episodes"] is None
    assert cross["served_savings_tokens_per_episode"] == pytest.approx(100.0)
    assert clause5["pass"] is False
    assert {f["quantity"] for f in clause5["failure_ids"]} == {
        "maintenance_tokens_per_episode", "break_even_episodes"}
    rows = make_rows(**{q["query_id"]: {"rag": {"served": 80}}
                        for q in make_queries()})
    cross = gate.served_break_even(gate.served_read_token_totals(rows),
                                   120_000, QUERY_COUNT)
    assert cross["served_savings_tokens_per_episode"] == pytest.approx(-20.0)
    assert cross["break_even_episodes"] is None
    clause5 = score(rows, control_evidence,
                    economics=_economics_with_maintenance(120_000))[
        "clauses"]["clause_5"]
    assert clause5["pass"] is False
    assert any(f["quantity"] == "break_even_episodes"
               for f in clause5["failure_ids"])


def test_clause5_fail_closed_on_estimated_served_counts(control_evidence):
    # Estimated served counts (admissible in analysis replay only) fail the
    # clause-5 gate closed exactly as they fail clause 2.
    rows = make_rows(**{q["query_id"]: {"lattice": {"served_estimated": True}}
                        for q in make_queries()})
    replay = gate.score(rows, make_queries(), make_manifest(),
                        lifecycle=make_lifecycle(),
                        economics=_economics_with_maintenance(120_000),
                        control_evidence=str(control_evidence),
                        allow_estimated_served=True)
    clause5 = replay["clauses"]["clause_5"]
    assert clause5["observed"]["served_evidence_break_even"][
        "token_counts_estimated"] is True
    assert clause5["pass"] is False
    assert any(f.get("error") == "estimated served token count"
               for f in clause5["failure_ids"])


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------

def _write_cli_attempt(tmp_path, rows, queries, manifest, lifecycle=None,
                       extra_lifecycle_files=None):
    attempt = tmp_path / "attempt"
    (attempt / "freeze").mkdir(parents=True)
    (attempt / "lifecycle").mkdir(parents=True)
    (attempt / "episodes.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8")
    (attempt / "freeze" / "workload-manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    for name, snapshot in (lifecycle or make_lifecycle()).items():
        (attempt / "lifecycle" / f"{name}.json").write_text(
            json.dumps(snapshot, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    for name, block in (extra_lifecycle_files or {}).items():
        (attempt / "lifecycle" / name).write_text(
            json.dumps(block, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return attempt


def test_cli_scores_an_attempt_dir(control_evidence, tmp_path):
    from test_m12_longhaul_runner import write_mini_workload

    workload = tmp_path / "workload"
    _events, queries, manifest, _bytes = write_mini_workload(workload)
    rows = make_rows(queries, manifest)
    attempt = _write_cli_attempt(tmp_path, rows, queries, manifest)
    out = tmp_path / "scorecard.json"
    code = gate.main(["--attempt", str(attempt), "--workload", str(workload),
                      "--control-evidence", str(control_evidence), "--out", str(out)])
    # The 28-query mini matrix is honestly scored: clauses 2-4 pass, clause 1's
    # paired-trinomial lower bound cannot clear -0.02 at this small n (the
    # decisive-mix baseline in test_score_pass_baseline proves the PASS path),
    # and without lifecycle economics the clause-5 gate fails closed.
    assert code == 1
    scorecard = json.loads(out.read_text())
    assert scorecard["overall"] == "FAIL"
    assert scorecard["verdict"] == "FAIL 3/5"
    assert scorecard["clauses"]["clause_1"]["pass"] is False
    assert [scorecard["clauses"][f"clause_{i}"]["pass"] for i in (2, 3, 4)] == [True] * 3
    assert scorecard["clauses"]["clause_5"]["pass"] is False


def test_cli_declared_compaction_block_scores_identically_to_api(control_evidence,
                                                                 tmp_path):
    """M14 Track A regression: lifecycle/compaction.json is a declared
    non-snapshot block; the CLI must reproduce the score() API scorecard
    that excluded it (the longhaul6 sealed-scorecard seam)."""
    from test_m12_longhaul_runner import write_mini_workload

    workload = tmp_path / "workload"
    _events, queries, manifest, _bytes = write_mini_workload(workload)
    rows = make_rows(queries, manifest)
    compaction = {"schema_version": "dml.m14.lifecycle-compaction.v1",
                  "policy": "extractive-first", "triggers": []}
    attempt = _write_cli_attempt(tmp_path, rows, queries, manifest,
                                 extra_lifecycle_files={
                                     "compaction.json": compaction})
    out = tmp_path / "scorecard.json"
    code = gate.main(["--attempt", str(attempt), "--workload", str(workload),
                      "--control-evidence", str(control_evidence), "--out", str(out)])
    assert code == 1  # honestly scored FAIL, never the loading-seam ERROR
    cli_scorecard = json.loads(out.read_text())
    api_scorecard = gate.score(rows, queries, manifest, lifecycle=make_lifecycle(),
                               economics=None,
                               control_evidence=str(control_evidence),
                               control_scorecard=None)
    assert cli_scorecard == api_scorecard
    assert cli_scorecard["overall"] == "FAIL"


def test_cli_undeclared_lifecycle_artifact_fails_closed(control_evidence, tmp_path):
    """An unknown lifecycle/*.json matching neither the ledger schema nor the
    declared exclusion list must ERROR, never score."""
    from test_m12_longhaul_runner import write_mini_workload

    workload = tmp_path / "workload"
    _events, queries, manifest, _bytes = write_mini_workload(workload)
    rows = make_rows(queries, manifest)
    attempt = _write_cli_attempt(tmp_path, rows, queries, manifest,
                                 extra_lifecycle_files={
                                     "mystery.json": {"schema_version":
                                                      "dml.m14.undeclared.v1"}})
    out = tmp_path / "scorecard.json"
    code = gate.main(["--attempt", str(attempt), "--workload", str(workload),
                      "--control-evidence", str(control_evidence), "--out", str(out)])
    assert code == 2
    scorecard = json.loads(out.read_text())
    assert scorecard["overall"] == "ERROR"
    assert "mystery.json" in scorecard["error"]
    assert "LIFECYCLE_NON_SNAPSHOT" in scorecard["error"]


def test_cli_error_and_fail_exit_codes(control_evidence, tmp_path):
    missing = tmp_path / "missing"
    assert gate.main(["--attempt", str(missing), "--workload", str(missing)]) == 2
