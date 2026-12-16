"""M14 clause-5 gate sealed-evidence regression pins (2026-12-16).

Re-scores the sealed longhaul5 gate attempt (the M14 one-shot, 2026-12-15)
with the clause-5 gate the M14 charter (docs/m14-charter-2026-12-14.md, "The
gate") declared but the shipped scorer did not implement: maintenance
tokens/episode <= 1,000 AND break-even <= 1,200 episodes, fail-closed.

Evidence: pulled copies committed under ``tests/fixtures/m14_longhaul5/``
(provenance: /home/test/dml-debug/m14-gate-longhaul5-20261215/attempt-1/ and
/home/test/dml-debug/m14-workload-longhaul5/, pulled 2026-12-16; every pulled
file sha-verified against the attempt's sealed SHA256SUMS.txt — committed as
``attempt-1/SHA256SUMS.txt`` — and the workload manifest matches the frozen
``freeze/workload-manifest.json`` digest 4624437a…; the 36-cell control
evidence is byte-identical to the m13_clause2 fixture's, sha 492b3258…).

Pins (docs/m14-gate-longhaul5-2026-12-15.md):

* clauses 1-4 reproduce the sealed scorecard EXACTLY (clause 1's
  paired-trinomial chi-square threshold is compared to 12 decimals — the
  only field that moves across scipy versions);
* the gated clause 5 FAILS the chartered thresholds: maintenance
  906,488 tokens over 120 episodes = 7,554.06… tokens/episode > 1,000 and
  break-even 22,804.72… episodes > 1,200 (served savings 39.75
  tokens/episode);
* the verdict counts all five clauses: clause 2 also failed (served ratio
  1.19447… < 1.25), so the chartered verdict is FAIL 3/5 — the sealed
  scorecard's "FAIL 3/4 (+ clause 5 reported)" was produced by the
  report-only scorer (charter/scorer discrepancy, disclosed in the gate
  doc; sealed scorecard sha c45b12de…).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from scripts.m12_longhaul import score_gate as gate

FIXTURES = Path(__file__).parent / "fixtures" / "m14_longhaul5"

# The sealed attempt dir's lifecycle/ also carries economics.json and the
# M14 aux compaction.json; the scorer is invoked exactly as the runner
# invokes it (matrix["lifecycle"] = ledger snapshots only).
AUX_LIFECYCLE_FILES = ("economics", "compaction")

CLAUSE5_PINS = {"maintenance_tokens": 906_488,
                "maintenance_tokens_per_episode": 7554.066666666667,
                "break_even_episodes": 22804.729559748426,
                "served_savings_tokens_per_episode": 39.75,
                "served_read_tokens": {"lattice": 24_528, "rag": 29_298},
                "episodes_per_arm": 120}


def _read_json_gz(path):
    return json.loads(gzip.open(path, "rt", encoding="utf-8").read())


@pytest.fixture()
def workload():
    manifest = json.loads((FIXTURES / "workload" / "manifest.json").read_text())
    queries = _read_json_gz(FIXTURES / "workload" / "queries.json.gz")
    return queries, manifest


@pytest.fixture()
def control(tmp_path):
    path = tmp_path / "control.jsonl"
    path.write_bytes(gzip.decompress(
        (FIXTURES / "control" / "control.jsonl.gz").read_bytes()))
    scorecard = json.loads(
        (FIXTURES / "attempt-1" / "freeze" / "control-scorecard.json").read_text())
    return str(path), scorecard


def _lifecycle(run_dir):
    return {p.stem: json.loads(p.read_text())
            for p in sorted((run_dir / "lifecycle").glob("*.json"))
            if p.stem not in AUX_LIFECYCLE_FILES}


def rescore(workload, control):
    queries, manifest = workload
    control_evidence, control_scorecard = control
    run_dir = FIXTURES / "attempt-1"
    rows = [json.loads(line) for line in
            gzip.open(run_dir / "episodes.jsonl.gz", "rt", encoding="utf-8")]
    economics = json.loads((run_dir / "lifecycle" / "economics.json").read_text())
    return gate.score(rows, queries, manifest, lifecycle=_lifecycle(run_dir),
                      economics=economics, control_evidence=control_evidence,
                      control_scorecard=control_scorecard)


def test_sealed_clauses_1_to_4_reproduced_exactly(workload, control):
    scorecard = rescore(workload, control)
    sealed = json.loads((FIXTURES / "attempt-1" / "scorecard.json").read_text())
    for clause in ("clause_1", "clause_2", "clause_3", "clause_4"):
        assert scorecard["clauses"][clause]["pass"] == \
            sealed["clauses"][clause]["pass"], clause
    # clause_2/3/4 are byte-identical; clause_1 is identical up to the
    # chi-square critical value's last-decimal scipy float noise.
    for clause in ("clause_2", "clause_3", "clause_4"):
        assert json.dumps(scorecard["clauses"][clause], sort_keys=True) == \
            json.dumps(sealed["clauses"][clause], sort_keys=True), clause
    rescore_c1 = dict(scorecard["clauses"]["clause_1"])
    sealed_c1 = dict(sealed["clauses"]["clause_1"])
    rescore_tri = dict(rescore_c1.pop("paired_trinomial"))
    sealed_tri = dict(sealed_c1.pop("paired_trinomial"))
    assert rescore_tri.pop("threshold") == pytest.approx(
        sealed_tri.pop("threshold"), rel=0, abs=1e-12)
    assert json.dumps(rescore_c1, sort_keys=True) == \
        json.dumps(sealed_c1, sort_keys=True)
    assert json.dumps(rescore_tri, sort_keys=True) == \
        json.dumps(sealed_tri, sort_keys=True)


def test_clause5_gate_fails_under_chartered_thresholds(workload, control):
    """The chartered clause-5 gate on the sealed longhaul5 evidence: FAIL."""
    scorecard = rescore(workload, control)
    clause5 = scorecard["clauses"]["clause_5"]
    assert clause5["pass"] is False
    assert clause5["reported"] is True  # the amendment-3 report fields stay
    cross = clause5["observed"]["served_evidence_break_even"]
    assert cross["maintenance_tokens"] == CLAUSE5_PINS["maintenance_tokens"]
    assert cross["maintenance_tokens_per_episode"] == \
        CLAUSE5_PINS["maintenance_tokens_per_episode"]
    assert cross["break_even_episodes"] == CLAUSE5_PINS["break_even_episodes"]
    assert cross["served_savings_tokens_per_episode"] == \
        CLAUSE5_PINS["served_savings_tokens_per_episode"]
    assert cross["served_read_tokens"] == CLAUSE5_PINS["served_read_tokens"]
    assert cross["episodes_per_arm"] == CLAUSE5_PINS["episodes_per_arm"]
    assert cross["token_counts_estimated"] is False  # real metering
    assert clause5["failure_ids"] == [
        {"quantity": "maintenance_tokens_per_episode",
         "value": CLAUSE5_PINS["maintenance_tokens_per_episode"]},
        {"quantity": "break_even_episodes",
         "value": CLAUSE5_PINS["break_even_episodes"]}]


def test_chartered_verdict_is_fail_3_of_5(workload, control):
    """The sealed "FAIL 3/4 (+ clause 5 reported)" becomes FAIL 3/5 under
    the charter: clause 2 (served ratio 1.19447… < 1.25) and clause 5 both
    fail; clauses 1, 3, 4 pass."""
    scorecard = rescore(workload, control)
    assert scorecard["overall"] == "FAIL"
    assert scorecard["verdict"] == "FAIL 3/5"
    assert [scorecard["clauses"][f"clause_{i}"]["pass"] for i in (1, 2, 3, 4, 5)] == \
        [True, False, True, True, False]
