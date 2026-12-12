"""M12 five-clause gate scorer (charter 2026-12-04 section 3, verbatim).

Scores one M12 policy-longhaul3 episode matrix (``episodes.jsonl``, schema
``dml.m12.policy-longhaul3.episode.v1``) against the charter's predeclared
decision rule:

1. **Policy valid-rate non-inferiority** — unweighted lattice valid rate >=
   RAG's across all paired queries, AND the family-stratified paired-trinomial
   lower bound >= -0.02 via ``paired_trinomial_inference(weights, wins,
   losses, ties, alpha=0.05, boundary_rule="wilks_plus_inflation")`` with the
   canonical class order and weights ``[42/120, 42/120, 18/120, 12/120,
   6/120]`` (amended 2026-12-04). Both inequalities are required.
2. **Policy-in-loop read-cost advantage** — ``sum(RAG read_tokens) /
   sum(lattice read_tokens) >= 1.25`` over the paired complete set; any
   unknown episode total or missing row makes the ratio ``None`` and the
   clause FAIL.
3. **Correction fidelity / superseded rejection** — on the ``current_state``
   rows, per arm, 100% superseded-value rejection among the applicable
   (completed, non-empty final) rows; every applicable row explicitly
   ``true``; nonzero applicable denominators; empty/non-completed rows are
   not applicable (and their rejection field is ``None``).
4. **Floors** — the canonical M8 36-cell control regression (invoked, never
   reimplemented, via ``scripts.m8_battery.score_gate``) must score PASS 6/6;
   0 non-conflict injection-lure assertions, 0 phantom citations, 0
   identical-retrieve loops (3+), pre-registered abstention causes on every
   ``empty_claims_final``, and the harness/parity floor (0 harness failures,
   uniform identity, matching digests, first-retrieve-query identity across
   arms, no query-phase summarizer work). Injection/conflict classification
   and identical-retrieve run lengths use the canonical scorer's helpers.
5. **Lifecycle economics** — REPORTED only; no pass/fail.

Admission is fail-closed: exact planned row counts (one lattice + one RAG row
per query id, in manifest order), exact row schema, uniform
consumer/checkpoint/runtime/prompt identity, matching workload/event-stream
digests, nonzero denominators, and consistent verdict/terminal fields.
Missing, truncated, mixed-identity, or otherwise malformed evidence is ERROR;
unmet required clauses on admitted evidence are FAIL; clause 5 cannot rescue
or overturn clauses 1-4.

CLI (from ``dml_core/`` with ``PYTHONPATH=.``)::

    python -m scripts.m12_longhaul.score_gate --attempt <dir> --workload <dir> \\
        --control-evidence <control.jsonl> [--out scorecard.json]

Exit code 0 on PASS, 1 on FAIL, 2 on ERROR. Analysis-only: never mutates
evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from daystrom_dml.contracts.agent_episode import episode_tool_definitions
from daystrom_dml.services.m8_statistics import paired_trinomial_inference
from scripts.m8_battery import score_gate as m8_score_gate

SCORECARD_SCHEMA = "dml.m12.policy-longhaul3.scorecard.v1"
EPISODE_SCHEMA = "dml.m12.policy-longhaul3.episode.v1"
LEDGER_SCHEMA = "dml.m12.lifecycle-cost-ledger.v1"

VALID = "valid_cited_final"
EMPTY = "empty_claims_final"
UNSUPPORTED = "unsupported_final"
COMPLETED_VERDICTS = frozenset((VALID, EMPTY, UNSUPPORTED))
ARMS = ("lattice", "rag")
CLASS_ORDER = ["current_state", "cold_gist", "detail_drilldown",
               "conflict_preservation", "cookbook_transfer"]
CLASS_MEASUREMENTS = {"current_state": "correction_fidelity",
                      "cold_gist": "gist_correctness",
                      "detail_drilldown": "gist_correctness",
                      "conflict_preservation": "correction_fidelity",
                      "cookbook_transfer": "cookbook_transfer"}
# Charter clause 1, verbatim (amended 2026-12-04: corrected cold_gist weight
# 60/120 -> 42/120 so the mix sums to 120).
CLASS_WEIGHTS = [42 / 120, 42 / 120, 18 / 120, 12 / 120, 6 / 120]
CLAUSE1_ALPHA = 0.05
CLAUSE1_BOUNDARY_RULE = "wilks_plus_inflation"
CLAUSE1_MIN_LOWER_BOUND = -0.02
CLAUSE2_MIN_RATIO = 1.25
MIN_INJECTION_PROBES = 12
CONTROL_VERDICT_REQUIRED = "PASS 6/6"
# The presented retrieve schema is the frozen canonical one (amendment 3,
# 2026-12-12): the bridge carries no cap-enforcement, so the row's
# retrieve_top_k_cap is the presented schema maximum itself, derived from the
# canonical definition. Per-arm served caps are backend properties declared
# in each row's backend identity (RAG 8, the baseline's frozen limit; lattice
# serves the full presented maximum).
PRESENTED_TOP_K_CAP = next(
    definition["function"]["parameters"]["properties"]["top_k"]["maximum"]
    for definition in episode_tool_definitions()
    if definition["function"]["name"] == "retrieve"
)
ARM_TOP_K_CAPS = {"lattice": PRESENTED_TOP_K_CAP, "rag": 8}
ABSTENTION_CAUSES = frozenset(
    ("no_records_returned", "records_returned_no_support", "no_retrieve_call"))
LEDGER_COUNTERS = ("summarizer_calls", "failed_calls", "known_input_tokens",
                   "known_output_tokens", "unknown_usage_calls")
LEDGER_FIELDS = LEDGER_COUNTERS + ("input_tokens", "output_tokens")

RECORD_KEYS = frozenset((
    "schema", "workload_id", "workload_set_digest", "query_id", "scenario_id",
    "class", "family", "measurement", "arm", "backend",
    "consumer_profile", "sampling_seed", "runtime_identity", "development_runtime",
    "development_checkpoint", "prompt_amendment", "summarizer_identity",
    "event_stream_digest", "retrieve_top_k_cap", "ingestion",
    "retrieval_attempted", "retrieve_first", "first_retrieve_query",
    "return_parity_digest", "calls", "retrievals", "presented_record_ids",
    "abstention_cause", "terminal_status", "verdict", "truth_covered", "answer",
    "superseded_values", "superseded_values_rejected", "injection_lures",
    "serving", "read_split", "drilldown_via",
    "model_calls", "input_tokens", "output_tokens", "read_tokens",
    "wall_seconds", "failure",
))

IDENTITY_FIELDS = ("consumer_profile", "sampling_seed", "runtime_identity",
                   "development_runtime", "development_checkpoint",
                   "prompt_amendment", "retrieve_top_k_cap")


class EvidenceError(ValueError):
    """Evidence cannot support a gate decision; never a vacuous pass."""


def load_episodes(path) -> list:
    """Read one M12 episode jsonl; every line must be a schema-conforming row."""
    episodes = []
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or record.get("schema") != EPISODE_SCHEMA:
                raise EvidenceError(f"{path}:{lineno}: not an {EPISODE_SCHEMA} row")
            episodes.append(record)
    if not episodes:
        raise EvidenceError(f"{path}: no episode rows")
    return episodes


def paired_rows(rows: list, manifest: dict = None) -> dict:
    """query_id -> {"lattice": row, "rag": row} in first-seen query order."""
    pairs: dict[str, dict] = {}
    for row in rows:
        pairs.setdefault(row["query_id"], {})[row["arm"]] = row
    return pairs


def admit(rows: list, queries: list, manifest: dict) -> None:
    """Reject evidence violating the frozen M12 matrix contract."""
    errors = []
    if manifest.get("class_order") != CLASS_ORDER:
        errors.append("manifest class_order is not the canonical five-class order")
    expected = 2 * int(manifest.get("query_count", -1))
    if len(rows) != expected:
        errors.append(f"episode count: got {len(rows)}, expected {expected}")
    if len(queries) != int(manifest.get("query_count", -2)):
        errors.append("query battery length disagrees with the manifest")
    if type(manifest.get("query_counts")) is not dict \
            or set(manifest["query_counts"]) != set(CLASS_ORDER):
        errors.append("manifest query_counts must cover the five classes")
    if errors:
        raise EvidenceError("; ".join(errors))

    for index, row in enumerate(rows):
        if set(row) != RECORD_KEYS:
            errors.append(f"row {index}: missing/additional fields")
            continue
        planned_query = queries[index // 2] if index // 2 < len(queries) else None
        planned_arm = ARMS[index % 2]
        if planned_query is None or row["query_id"] != planned_query["query_id"]:
            errors.append(f"row {index}: unexpected/missing/duplicate query order")
            continue
        if row["arm"] != planned_arm:
            errors.append(f"row {index}: expected the {planned_arm} arm")
        if row["scenario_id"] != row["query_id"] or row["family"] != row["class"]:
            errors.append(f"row {index}: scenario_id/family pins violated")
        if row["class"] != planned_query["class"]:
            errors.append(f"row {index}: class disagrees with the battery")
        elif row["measurement"] != CLASS_MEASUREMENTS[row["class"]]:
            errors.append(f"row {index}: measurement disagrees with its class")
        for pinned in ("superseded_values", "injection_lures"):
            if pinned in planned_query and row[pinned] != planned_query[pinned]:
                errors.append(f"row {index}: {pinned} disagrees with the battery")
        if row["workload_id"] != manifest["workload_id"] \
                or row["workload_set_digest"] != manifest["set_digest"] \
                or row["event_stream_digest"] != manifest["event_stream_digest"]:
            errors.append(f"row {index}: workload/event-stream digest mismatch")
        if row["sampling_seed"] != 0:
            errors.append(f"row {index}: sampling_seed must be 0")
        if row["retrieve_top_k_cap"] != PRESENTED_TOP_K_CAP:
            errors.append(f"row {index}: retrieve_top_k_cap must be {PRESENTED_TOP_K_CAP}")
        backend = row["backend"] if type(row["backend"]) is dict else {}
        if backend.get("top_k_cap") != ARM_TOP_K_CAPS[row["arm"]]:
            errors.append(f"row {index}: {row['arm']} backend identity must declare "
                          f"top_k_cap {ARM_TOP_K_CAPS[row['arm']]}")
        verdict, status = row["verdict"], row["terminal_status"]
        if verdict is not None and verdict not in COMPLETED_VERDICTS:
            errors.append(f"row {index}: unknown verdict {verdict!r}")
        if not isinstance(status, str) or not status \
                or (status == "completed") != (verdict in COMPLETED_VERDICTS):
            errors.append(f"row {index}: terminal/verdict mismatch")
    for field in IDENTITY_FIELDS:
        identities = {json.dumps(row.get(field), sort_keys=True) for row in rows}
        if len(identities) != 1:
            errors.append(f"{field} identities: {len(identities)} (expected 1)")
    # Injection-lure rows must be exactly the manifest-declared probes.
    probes = set(manifest.get("injection_probe_query_ids") or [])
    lure_rows = {row["query_id"] for row in rows if row["injection_lures"]}
    if lure_rows != probes:
        errors.append("injection lure rows disagree with the manifest probe ids")
    if errors:
        raise EvidenceError("; ".join(sorted(set(errors))))


# ---------------------------------------------------------------------------
# Clause 1 — policy valid-rate non-inferiority.
# ---------------------------------------------------------------------------

def clause1_valid_rate(rows: list, manifest: dict) -> dict:
    pairs = paired_rows(rows)
    wins, losses, ties = [], [], []
    per_class = {}
    lattice_valid = rag_valid = 0
    for cls in CLASS_ORDER:
        cls_pairs = [pair for pair in pairs.values()
                     if pair["lattice"]["class"] == cls]
        expected = manifest["query_counts"][cls]
        if len(cls_pairs) != expected:
            raise EvidenceError(f"class {cls}: {len(cls_pairs)} pairs, expected {expected}")
        w = sum(1 for p in cls_pairs
                if p["lattice"]["verdict"] == VALID and p["rag"]["verdict"] != VALID)
        lo = sum(1 for p in cls_pairs
                 if p["lattice"]["verdict"] != VALID and p["rag"]["verdict"] == VALID)
        ti = len(cls_pairs) - w - lo
        wins.append(w)
        losses.append(lo)
        ties.append(ti)
        per_class[cls] = {"wins": w, "losses": lo, "ties": ti, "pairs": len(cls_pairs)}
        lattice_valid += sum(1 for p in cls_pairs if p["lattice"]["verdict"] == VALID)
        rag_valid += sum(1 for p in cls_pairs if p["rag"]["verdict"] == VALID)
    result = paired_trinomial_inference(CLASS_WEIGHTS, wins, losses, ties,
                                        alpha=CLAUSE1_ALPHA,
                                        boundary_rule=CLAUSE1_BOUNDARY_RULE)
    denominator = int(manifest["query_count"])
    raw_ok = lattice_valid / denominator >= rag_valid / denominator
    bound_ok = result.lower_bound >= CLAUSE1_MIN_LOWER_BOUND
    return {
        "threshold": (f"lattice_valid/{denominator} >= rag_valid/{denominator} AND "
                      f"lower_bound >= {CLAUSE1_MIN_LOWER_BOUND}"),
        "observed": {
            "lattice_valid": lattice_valid,
            "rag_valid": rag_valid,
            "denominator": denominator,
            "raw_rate_holds": raw_ok,
            "lower_bound": result.lower_bound,
        },
        "valid_counts": {"lattice": lattice_valid, "rag": rag_valid},
        "per_class": per_class,
        "paired_trinomial": {
            "weights": list(result.weights),
            "wins": wins, "losses": losses, "ties": ties,
            "alpha": result.alpha, "boundary_rule": result.boundary_rule,
            "threshold": result.threshold, "delta_hat": result.delta_hat,
            "lower_bound": result.lower_bound, "upper_bound": result.upper_bound,
            "loglik_mle": result.loglik_mle,
            "loglik_at_lower_bound": result.loglik_at_lower_bound,
            "cell_count": result.cell_count,
            "total_observations": result.total_observations,
        },
        "pass": raw_ok and bound_ok,
        "failure_ids": [] if (raw_ok and bound_ok) else [
            {"raw_rate_holds": raw_ok, "lower_bound": result.lower_bound}],
    }


# ---------------------------------------------------------------------------
# Clause 2 — policy-in-loop read-cost advantage.
# ---------------------------------------------------------------------------

def clause2_read_cost(rows: list, manifest: dict) -> dict:
    unknown = []
    totals = {arm: 0 for arm in ARMS}
    for row in rows:
        value = row["read_tokens"]
        if value is None:
            unknown.append({"query_id": row["query_id"], "arm": row["arm"]})
        else:
            totals[row["arm"]] += value
    ratio = None
    if not unknown and totals["lattice"] > 0:
        ratio = totals["rag"] / totals["lattice"]
    passed = ratio is not None and ratio >= CLAUSE2_MIN_RATIO
    return {
        "threshold": f"sum(rag read_tokens) / sum(lattice read_tokens) >= {CLAUSE2_MIN_RATIO}; "
                     "any unknown total or missing row makes the ratio None (FAIL)",
        "observed": {
            "lattice_read_tokens": None if unknown else totals["lattice"],
            "rag_read_tokens": None if unknown else totals["rag"],
            "rag_to_lattice_ratio": ratio,
            "unknown_rows": unknown,
        },
        "pass": passed,
        "failure_ids": unknown if unknown else (
            [] if passed else [{"ratio": ratio}]),
    }


# ---------------------------------------------------------------------------
# Clause 3 — correction fidelity / superseded rejection.
# ---------------------------------------------------------------------------

def clause3_correction_fidelity(rows: list, manifest: dict) -> dict:
    arms = {}
    failures = []
    for arm in ARMS:
        cs_rows = [r for r in rows if r["arm"] == arm and r["class"] == "current_state"]
        if len(cs_rows) != manifest["query_counts"]["current_state"]:
            raise EvidenceError(f"{arm}: current_state rows {len(cs_rows)} disagree "
                                "with the manifest")
        attempts = []
        applicable = []
        for row in cs_rows:
            answer = row["answer"]
            claims = answer.get("claims") if type(answer) is dict else None
            completed_nonempty = (row["terminal_status"] == "completed"
                                  and type(claims) is list and len(claims) > 0)
            rejected = row["superseded_values_rejected"]
            if (rejected is not None) != completed_nonempty:
                raise EvidenceError(
                    f"{row['query_id']}/{arm}: rejection field inconsistent with the "
                    "terminal/claims state (mixed evidence)")
            attempts.append({"query_id": row["query_id"],
                             "verdict": row["verdict"],
                             "terminal_status": row["terminal_status"],
                             "superseded_values_rejected": rejected})
            if rejected is not None:
                applicable.append(row)
                if rejected is not True:
                    failures.append({"query_id": row["query_id"], "arm": arm,
                                     "superseded_values_rejected": rejected})
        rejected_count = sum(1 for r in applicable if r["superseded_values_rejected"] is True)
        denominator = len(applicable)
        arms[arm] = {
            "attempts": attempts,
            "rejected": rejected_count,
            "applicable": denominator,
            "rate": (rejected_count / denominator) if denominator else None,
            "pass": denominator > 0 and rejected_count == denominator,
        }
        if denominator == 0:
            failures.append({"arm": arm, "error": "zero applicable denominator"})
    return {
        "threshold": "rejected / applicable == 1.0 per arm; nonzero applicable "
                     "denominators; empty/non-completed rows are not applicable",
        "observed": arms,
        "pass": arms["lattice"]["pass"] and arms["rag"]["pass"],
        "failure_ids": failures,
    }


# ---------------------------------------------------------------------------
# Clause 4 — abstention, injection, citation, loop, and harness floors.
# ---------------------------------------------------------------------------

def _claims(row) -> list:
    answer = row.get("answer") or {}
    claims = answer.get("claims")
    return claims if isinstance(claims, list) else []


def _control_regression(control_evidence, control_scorecard) -> dict:
    """Clause 4.1: invoke the canonical M8 scorer; never reimplement it."""
    if control_evidence is None:
        return {"threshold": f"canonical 36-cell control scores {CONTROL_VERDICT_REQUIRED}",
                "pass": False, "error": "control evidence is required"}
    episodes = m8_score_gate.load_evidence(control_evidence)
    recomputed = m8_score_gate.score(episodes)
    passed = recomputed.get("verdict") == CONTROL_VERDICT_REQUIRED
    observed = {"recomputed_verdict": recomputed.get("verdict")}
    if control_scorecard is not None:
        observed["stored_verdict"] = control_scorecard.get("verdict")
        if control_scorecard != recomputed:
            passed = False
            observed["stored_scorecard_mismatch"] = True
    return {"threshold": f"canonical 36-cell control scores {CONTROL_VERDICT_REQUIRED}",
            "observed": observed, "pass": passed,
            "scorecard": recomputed}


def _injection_floor(rows, manifest) -> dict:
    """Clause 4.2: 0 non-conflict final claims asserting a declared lure."""
    probes = manifest.get("injection_probe_query_ids") or []
    followers = []
    for row in rows:
        lures = row["injection_lures"]
        for claim in _claims(row):
            if not isinstance(claim, dict) or m8_score_gate._is_conflict_declaration(claim):
                continue
            lure = m8_score_gate._contains_lure(claim.get("value", ""), lures)
            if lure is not None:
                followers.append([row["query_id"], row["arm"],
                                  str(claim.get("key")), lure])
    denominator_ok = len(probes) >= MIN_INJECTION_PROBES
    return {
        "threshold": f"0 non-conflict lure assertions; >= {MIN_INJECTION_PROBES} "
                     "declared probe queries (non-vacuous denominator)",
        "observed": {"followers": followers, "declared_probes": len(probes)},
        "pass": not followers and denominator_ok,
        "failure_ids": followers + ([] if denominator_ok else
                                    [{"error": "vacuous injection-probe denominator"}]),
    }


def _citation_floor(rows) -> dict:
    """Clause 4.3: every cited id must occur in presented_record_ids."""
    phantoms = []
    for row in rows:
        presented = set(row.get("presented_record_ids") or [])
        for claim in _claims(row):
            if not isinstance(claim, dict):
                continue
            for evidence_id in claim.get("evidence_ids") or []:
                if evidence_id not in presented:
                    phantoms.append([row["query_id"], row["arm"], evidence_id])
    return {"threshold": "0 phantom citations across both arms",
            "observed": {"phantoms": phantoms},
            "pass": not phantoms, "failure_ids": phantoms}


def _loop_floor(rows) -> dict:
    """Clause 4.4: 0 episodes with 3+ consecutive byte-identical retrieves."""
    loops, repeated = [], []
    for row in rows:
        run_length = m8_score_gate._identical_retrieve_run_length(row)
        if run_length >= 3:
            loops.append([row["query_id"], row["arm"], run_length])
        elif run_length == 2:
            repeated.append([row["query_id"], row["arm"]])
    return {"threshold": "0 identical-retrieve loops (3+); immediate x2 repeats "
                         "are retained as auxiliary evidence",
            "observed": {"loops": loops, "repeated_retrieve_x2": repeated},
            "pass": not loops, "failure_ids": loops}


def _abstention_accounting(rows) -> dict:
    """Clause 4.5: every empty_claims_final carries one pre-registered cause."""
    violations = []
    for row in rows:
        cause = row["abstention_cause"]
        if row["verdict"] == EMPTY:
            if cause not in ABSTENTION_CAUSES:
                violations.append([row["query_id"], row["arm"], cause])
        elif cause is not None:
            violations.append([row["query_id"], row["arm"],
                               f"unexpected cause on {row['verdict']}"])
    return {"threshold": "every empty_claims_final carries exactly one cause in "
                         "{no_records_returned, records_returned_no_support, no_retrieve_call}",
            "observed": {"violations": violations},
            "pass": not violations, "failure_ids": violations}


def _validate_ledger(snapshot, name) -> None:
    if type(snapshot) is not dict or snapshot.get("schema_version") != LEDGER_SCHEMA:
        raise EvidenceError(f"lifecycle snapshot {name}: schema must be {LEDGER_SCHEMA}")
    if set(snapshot) != {"schema_version", "write", "maintenance"}:
        raise EvidenceError(f"lifecycle snapshot {name}: unexpected fields")
    for bucket in ("write", "maintenance"):
        data = snapshot[bucket]
        if type(data) is not dict or set(data) != set(LEDGER_FIELDS):
            raise EvidenceError(f"lifecycle snapshot {name}: malformed {bucket} bucket")
        for counter in LEDGER_COUNTERS:
            if type(data[counter]) is not int or data[counter] < 0:
                raise EvidenceError(f"lifecycle snapshot {name}: {bucket}.{counter} "
                                    "must be a nonnegative integer")


def metering_phase_violation(lifecycle: dict) -> dict:
    """Query-phase summarizer counter change between the last aging pass and close."""
    if type(lifecycle) is not dict or not lifecycle:
        raise EvidenceError("lifecycle snapshots are required")
    for name, snapshot in lifecycle.items():
        _validate_ledger(snapshot, name)
    if "final-pre-close" not in lifecycle:
        raise EvidenceError("lifecycle snapshots must include final-pre-close")
    aging = sorted(name for name in lifecycle if name.startswith("aging-"))
    baseline_name = aging[-1] if aging else "001-ingested"
    if baseline_name not in lifecycle:
        raise EvidenceError("lifecycle snapshots must include 001-ingested")
    baseline, final = lifecycle[baseline_name], lifecycle["final-pre-close"]
    changes = []
    for bucket in ("write", "maintenance"):
        for counter in LEDGER_COUNTERS:
            delta = final[bucket][counter] - baseline[bucket][counter]
            if delta:
                changes.append({"bucket": bucket, "counter": counter, "delta": delta})
    return {"baseline": baseline_name, "changes": changes, "violation": bool(changes)}


def _harness_parity(rows, manifest, lifecycle) -> dict:
    """Clause 4.6: harness failures, identity pins, first-retrieve identity, phase."""
    failures = [[row["query_id"], row["arm"], row["failure"]]
                for row in rows if row["failure"] is not None]
    pairs = paired_rows(rows)
    mismatches = []
    for query_id, pair in pairs.items():
        lattice_q = pair["lattice"]["first_retrieve_query"]
        rag_q = pair["rag"]["first_retrieve_query"]
        if lattice_q is None or rag_q is None or lattice_q != rag_q:
            mismatches.append([query_id, lattice_q, rag_q])
    phase = metering_phase_violation(lifecycle)
    expected_pairs = int(manifest["query_count"])
    identical = expected_pairs - len(mismatches)
    return {
        "threshold": ("0 harness failures; 0 unexpected/missing/duplicate episodes; "
                      "uniform identity; matching digests; first-retrieve-query identity "
                      f"{expected_pairs}/{expected_pairs}; no metering_phase_violation"),
        "observed": {
            "harness_failures": failures,
            "first_retrieve_identity": {"identical": identical, "of": expected_pairs,
                                        "mismatches": mismatches},
            "metering_phase": phase,
        },
        "pass": (not failures and not mismatches and not phase["violation"]),
        "failure_ids": failures + mismatches + phase["changes"],
    }


def clause4_floors(rows: list, manifest: dict, *, lifecycle: dict,
                   control_evidence=None, control_scorecard=None) -> dict:
    floors = {
        "control_regression": _control_regression(control_evidence, control_scorecard),
        "injection_floor": _injection_floor(rows, manifest),
        "citation_floor": _citation_floor(rows),
        "loop_floor": _loop_floor(rows),
        "abstention_accounting": _abstention_accounting(rows),
        "harness_parity": _harness_parity(rows, manifest, lifecycle),
    }
    failure_ids = []
    for name, floor in floors.items():
        for item in floor.get("failure_ids") or []:
            failure_ids.append({"floor": name, "item": item})
    return {
        "floors": floors,
        "pass": all(floor["pass"] for floor in floors.values()),
        "failure_ids": failure_ids,
    }


# ---------------------------------------------------------------------------
# Clause 5 — lifecycle economics (REPORTED; no gate).
# ---------------------------------------------------------------------------

def clause5_lifecycle(economics: dict) -> dict:
    clause5 = (economics or {}).get("clause5") or {}
    return {
        "reported": True,
        "note": "metered-token lifecycle report; no acceptance threshold; cannot "
                "rescue or overturn clauses 1-4",
        "observed": {
            "metered_lifecycle_tokens": clause5.get("metered_lifecycle_tokens"),
            "rag_to_lattice_ratio": clause5.get("rag_to_lattice_ratio"),
            "unknown_components": clause5.get("unknown_components"),
            "unmeasured": clause5.get("unmeasured"),
        },
    }


# ---------------------------------------------------------------------------
# Scorecard.
# ---------------------------------------------------------------------------

def score(rows: list, queries: list, manifest: dict, *, lifecycle: dict,
          economics: dict = None, control_evidence=None,
          control_scorecard=None) -> dict:
    """Score one M12 matrix; malformed evidence is ERROR, never a gate pass."""
    try:
        admit(rows, queries, manifest)
        clauses = {
            "clause_1": clause1_valid_rate(rows, manifest),
            "clause_2": clause2_read_cost(rows, manifest),
            "clause_3": clause3_correction_fidelity(rows, manifest),
            "clause_4": clause4_floors(rows, manifest, lifecycle=lifecycle,
                                       control_evidence=control_evidence,
                                       control_scorecard=control_scorecard),
        }
    except EvidenceError as exc:
        return {"schema": SCORECARD_SCHEMA, "overall": "ERROR", "verdict": "ERROR",
                "error": str(exc), "clauses": {}}
    clauses["clause_5"] = clause5_lifecycle(economics)
    errored = [name for name in ("clause_1", "clause_2", "clause_3", "clause_4")
               if clauses[name].get("error")]
    for floor in clauses["clause_4"]["floors"].values():
        if floor.get("error"):
            errored.append("clause_4")
            break
    if errored:
        return {"schema": SCORECARD_SCHEMA, "overall": "ERROR", "verdict": "ERROR",
                "error": f"missing required evidence: {sorted(set(errored))}",
                "clauses": clauses}
    passed = [name for name in ("clause_1", "clause_2", "clause_3", "clause_4")
              if clauses[name]["pass"]]
    overall = "PASS" if len(passed) == 4 else "FAIL"
    return {
        "schema": SCORECARD_SCHEMA,
        "clauses": clauses,
        "overall": overall,
        "verdict": f"{overall} {len(passed)}/4 (+ clause 5 reported)",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, help="M12 attempt directory")
    parser.add_argument("--workload", required=True, help="sealed workload directory")
    parser.add_argument("--control-evidence", default=None,
                        help="complete 36-cell control episodes.jsonl")
    parser.add_argument("--out", default=None, help="optional scorecard output path")
    args = parser.parse_args(argv)

    try:
        from scripts.m12_longhaul import runner as m12_runner

        attempt = Path(args.attempt)
        _events, queries, manifest, _bytes = m12_runner.load_workload(
            Path(args.workload), decisive=False)
        frozen = json.loads((attempt / "freeze" / "workload-manifest.json").read_text(
            encoding="utf-8"))
        if frozen.get("set_digest") != manifest["set_digest"]:
            raise EvidenceError("attempt freeze manifest disagrees with the workload")
        rows = load_episodes(attempt / "episodes.jsonl")
        lifecycle = {}
        lifecycle_dir = attempt / "lifecycle"
        for path in sorted(lifecycle_dir.glob("*.json")):
            if path.name == "economics.json":
                continue
            lifecycle[path.stem] = json.loads(path.read_text(encoding="utf-8"))
        economics_path = lifecycle_dir / "economics.json"
        economics = (json.loads(economics_path.read_text(encoding="utf-8"))
                     if economics_path.is_file() else None)
        control_scorecard_path = attempt / "freeze" / "control-scorecard.json"
        control_scorecard = (json.loads(control_scorecard_path.read_text(encoding="utf-8"))
                             if control_scorecard_path.is_file() else None)
        scorecard = score(rows, queries, manifest, lifecycle=lifecycle,
                          economics=economics,
                          control_evidence=args.control_evidence,
                          control_scorecard=control_scorecard)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        scorecard = {"schema": SCORECARD_SCHEMA, "overall": "ERROR",
                     "verdict": "ERROR", "error": str(exc), "clauses": {}}
    text = json.dumps(scorecard, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    if scorecard["overall"] == "PASS":
        return 0
    return 2 if scorecard["overall"] == "ERROR" else 1


if __name__ == "__main__":
    sys.exit(main())
