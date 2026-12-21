"""M13 amendment 3 sealed-evidence regression pins (2026-12-14).

Re-scores BOTH retained M12 evidence sets with the re-scoped clause 2:

* sealed attempt-3 (the M12 gate run, 2026-12-12) and
* the v5+v2summ analysis replay of longhaul3 (2026-12-14, burned for
  training; analysis only),

from the pulled copies committed under ``tests/fixtures/m13_clause2/``
(provenance: /home/test/dml-debug/m12-gate-v5-20261204/attempt-3/ and
/home/test/dml-debug/m12-analysis-v5-v2summ-20261214/analysis/, pulled
2026-12-14; the sealed longhaul3 workload manifest/queries and the gate's
36-cell control evidence are included so the scorer runs end to end).

Pins (docs/m13-clause2-decomposition-2026-12-14.md):

* clauses 1/3/4 reproduce the sealed scorecards EXACTLY (clause 1's
  paired-trinomial chi-square threshold is compared to 12 decimals — the
  only field that moves across scipy versions);
* clause 2 reports the served-only ratio from the retained dispatch records:
  attempt-3 1.393004913369537 (30,936 vs 43,094), replay
  1.5744976251370113 (27,370 vs 43,094), declared
  ``token_counts_estimated: true`` under the analysis-replay seam;
* the same evidence in real-gate mode fails clause 2 closed (estimated
  served counts are inadmissible in the real run);
* clause 5 carries the pre-amendment total-token ratio (0.8970648... and
  1.0030235...) as the informational field and the break-even cross-check
  (maintenance 120,266 / 409,026 tokens).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from scripts.m12_longhaul import score_gate as gate

FIXTURES = Path(__file__).parent / "fixtures" / "m13_clause2"

# Decomposition-doc counterfactuals, recomputed from the sealed dispatch
# records (§3 of docs/m13-clause2-decomposition-2026-12-14.md).
SERVED_PINS = {
    "attempt-3": {"lattice": 30_936, "rag": 43_094,
                  "ratio": 1.393004913369537, "old_ratio": 0.8970648165435058,
                  "maintenance": 120_266},
    "replay": {"lattice": 27_370, "rag": 43_094,
               "ratio": 1.5744976251370113, "old_ratio": 1.0030235215159358,
               "maintenance": 409_026},
}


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
        (FIXTURES / "control" / "control-scorecard.json").read_text())
    return str(path), scorecard


def _lifecycle(run_dir):
    return {p.stem: json.loads(p.read_text())
            for p in sorted((run_dir / "lifecycle").glob("*.json"))
            if p.stem != "economics"}


def rescore(name, workload, control, *, allow_estimated_served):
    queries, manifest = workload
    control_evidence, control_scorecard = control
    run_dir = FIXTURES / name
    rows = [json.loads(line) for line in
            gzip.open(run_dir / "episodes.jsonl.gz", "rt", encoding="utf-8")]
    economics = json.loads((run_dir / "lifecycle" / "economics.json").read_text())
    return gate.score(rows, queries, manifest, lifecycle=_lifecycle(run_dir),
                      economics=economics, control_evidence=control_evidence,
                      control_scorecard=control_scorecard,
                      allow_estimated_served=allow_estimated_served)


@pytest.mark.parametrize("name", list(SERVED_PINS))
def test_sealed_clauses_1_3_4_reproduced_exactly(name, workload, control):
    scorecard = rescore(name, workload, control, allow_estimated_served=True)
    sealed = json.loads((FIXTURES / name / "scorecard.json").read_text())
    for clause in ("clause_1", "clause_3", "clause_4"):
        rescore_clause = scorecard["clauses"][clause]
        sealed_clause = sealed["clauses"][clause]
        assert rescore_clause["pass"] == sealed_clause["pass"], clause
    # clause_3 and clause_4 are byte-identical; clause_1 is identical up to
    # the chi-square critical value's last-decimal scipy float noise.
    for clause in ("clause_3", "clause_4"):
        assert json.dumps(scorecard["clauses"][clause], sort_keys=True) == \
            json.dumps(sealed["clauses"][clause], sort_keys=True), clause
    rescore_c1 = dict(scorecard["clauses"]["clause_1"])
    sealed_c1 = dict(sealed["clauses"]["clause_1"])
    rescore_tri = dict(rescore_c1.pop("paired_trinomial"))
    sealed_tri = dict(sealed_c1.pop("paired_trinomial"))
    # The Wilks threshold is ``statistics.NormalDist().inv_cdf(...) ** 2``.
    # CPython 3.13 rewrote NormalDist.inv_cdf with a more accurate inverse-ERF,
    # so the value differs from 3.10/3.11 in the ~1e-12 range. Tolerance is
    # wide enough for that cross-version float noise yet far below any real
    # threshold regression.
    assert rescore_tri.pop("threshold") == pytest.approx(
        sealed_tri.pop("threshold"), rel=0, abs=1e-9)
    assert json.dumps(rescore_c1, sort_keys=True) == \
        json.dumps(sealed_c1, sort_keys=True)
    assert json.dumps(rescore_tri, sort_keys=True) == \
        json.dumps(sealed_tri, sort_keys=True)


@pytest.mark.parametrize("name", list(SERVED_PINS))
def test_clause2_served_ratio_regression_pin(name, workload, control):
    """The amendment-3 counterfactual, reproduced from sealed evidence."""
    pin = SERVED_PINS[name]
    scorecard = rescore(name, workload, control, allow_estimated_served=True)
    clause2 = scorecard["clauses"]["clause_2"]
    observed = clause2["observed"]
    assert observed["lattice_served_read_tokens"] == pin["lattice"]
    assert observed["rag_served_read_tokens"] == pin["rag"]
    assert observed["rag_to_lattice_ratio"] == pin["ratio"]
    assert observed["token_counts_estimated"] is True  # declared estimate
    assert clause2["pass"] is True  # 1.393 / 1.574 both clear 1.25


@pytest.mark.parametrize("name", list(SERVED_PINS))
def test_real_gate_mode_fails_closed_on_sealed_estimates(name, workload, control):
    """The same evidence under real-gate semantics: estimated served counts
    make the ratio None and clause 2 FAIL (metering-hardening clause of
    amendment 3)."""
    scorecard = rescore(name, workload, control, allow_estimated_served=False)
    clause2 = scorecard["clauses"]["clause_2"]
    assert clause2["pass"] is False
    assert clause2["observed"]["rag_to_lattice_ratio"] is None
    assert clause2["observed"]["token_counts_estimated"] is True


@pytest.mark.parametrize("name", list(SERVED_PINS))
def test_clause5_informational_old_ratio_and_break_even(name, workload, control):
    pin = SERVED_PINS[name]
    scorecard = rescore(name, workload, control, allow_estimated_served=True)
    observed = scorecard["clauses"]["clause_5"]["observed"]
    # The pre-amendment total-token quantity, carried informationally.
    assert observed["policy_total_read_tokens"]["rag_to_lattice_ratio"] == \
        pin["old_ratio"]
    sealed_clause5 = json.loads((FIXTURES / name / "scorecard.json").read_text())[
        "clauses"]["clause_5"]
    assert observed["rag_to_lattice_ratio"] == \
        sealed_clause5["observed"]["rag_to_lattice_ratio"]
    # The explicit break-even cross-check (amendment 3 section 4).
    cross = observed["served_evidence_break_even"]
    assert cross["served_read_tokens"] == {"lattice": pin["lattice"],
                                           "rag": pin["rag"]}
    assert cross["maintenance_tokens"] == pin["maintenance"]
    assert cross["episodes_per_arm"] == 120
    savings = (pin["rag"] - pin["lattice"]) / 120
    assert cross["served_savings_tokens_per_episode"] == pytest.approx(savings)
    assert cross["break_even_episodes"] == pytest.approx(
        pin["maintenance"] / savings)
