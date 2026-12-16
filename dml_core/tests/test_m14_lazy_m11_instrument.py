"""M14 Track A proofs on the M11 deterministic instrument (charter 2026-12-14).

Runs the FULL sealed M11 long-horizon workload (296 events, 40 queries,
7-pass aging schedule) through the M11 runner under both declared
compaction policies with the deterministic estimator double (no model, no
network, no wall clock). Asserts the Track A regression standard:

- the M11 instrument standards hold under the lazy policy at the same
  simulated aging schedule: gist correctness 19/20 (14/14 cold gists served
  from gists) and correction fidelity 18/18 with 18/18 superseded values
  rejected; the gated verdicts and per-row lattice verdicts are identical
  across policies;
- the lazy evidence is complete: the idle-batch window between the aging
  replay and the query phase, the ordering invariant (every cold node below
  the abstraction ceiling holds a gist before the first query), per-trigger
  attribution cross-checked against the metered ledger, and zero query-phase
  maintenance calls;
- maintenance economics are measured, not asserted: on the instrument's
  receipted ingest path the write bucket is an architectural zero under
  BOTH policies, so the policies are at parity there (lazy pays +2 calls to
  close the coverage gap the aging schedule never witnessed); on the same
  event stream driven through the store's direct write path (the gate
  geometry, where eager summarizes every event at ingest), lazy drops
  maintenance+write cost 590 -> 296 calls / 18,936 -> 9,500 estimator
  tokens (1.993x) at the production decay geometry (tau_s=0.1, K=4), and
  606 -> 296 calls (2.047x) where the ladder expresses (tau_s=0.5). The
  charter's >=3.4x target is declared AT GATE SCALE; whether the longhaul5
  gate geometry expresses it is the gate's measurement, not tuned here;
- the policy declaration is fail-closed (runner and CLI) and the eager
  default stays byte-unchanged.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from daystrom_dml import utils
from daystrom_dml.memory_store import MemoryStore
from daystrom_dml.summarizer import DummySummarizer, Summarizer
from scripts.m11_longhaul import generate as gen
from scripts.m11_longhaul import runner

# The M11 adapter's production decay geometry (dml_adapter config defaults).
PRODUCTION_TAU_S = 0.1
PRODUCTION_K = 4

# Measured on the sealed M11 workload (seed 20261205; 296 events, 7 passes).
EAGER_MAINTENANCE_CALLS = 294
LAZY_MAINTENANCE_CALLS = 296  # 294 crossings + 2 idle-batch coverage closures
EAGER_MAINTENANCE_TOKENS = 9436
LAZY_MAINTENANCE_TOKENS = 9500
# Store-level gate geometry (direct write path active), same event stream:
GATE_GEOMETRY_EAGER = {"calls": 590, "tokens": 18936}   # 296 ingest + 294 aging
GATE_GEOMETRY_LAZY = {"calls": 296, "tokens": 9500}     # 294 aging + 2 idle
LADDER_GEOMETRY_EAGER_CALLS = 606   # tau_s=0.5: the ladder expresses
LADDER_GEOMETRY_LAZY_CALLS = 296


class EstimatingSummarizer(Summarizer):
    """Lexical truncation double with estimator-derived usage accounting.

    Mirrors the M11 runner's estimator discipline: exact call counts plus
    ``utils.estimate_tokens`` over each call's input and output text — the
    same estimator the read side uses, so units are comparable.
    """

    def __init__(self):
        self._inner = DummySummarizer()
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def summarize(self, text, max_len=128):
        result = self._inner.summarize(text, max_len=max_len)
        self.calls += 1
        self.input_tokens += utils.estimate_tokens(text)
        self.output_tokens += utils.estimate_tokens(result)
        return result


@pytest.fixture(scope="module")
def instrument_runs(tmp_path_factory):
    """The full sealed M11 workload run under both declared policies."""
    base = tmp_path_factory.mktemp("m14-m11-instrument")
    workload = base / "workload"
    manifest = gen.generate_workload(workload)
    runs = {}
    for policy in ("eager", "lazy"):
        out = base / f"run-{policy}"
        summary = runner.run(workload, out, seed=0, compaction_policy=policy)
        rows = [json.loads(line)
                for line in (out / "answers.jsonl").read_text().splitlines()]
        runs[policy] = {"summary": summary, "rows": rows, "out": out}
    return {"workload": workload, "manifest": manifest, "runs": runs}


# ---------------------------------------------------------------------------
# The regression standard: M11 gist correctness and correction fidelity.
# ---------------------------------------------------------------------------

def test_lazy_holds_the_m11_standards(instrument_runs):
    lazy = instrument_runs["runs"]["lazy"]["summary"]
    measurements = lazy["measurements"]
    gist = measurements["gist_correctness"]["lattice"]
    assert gist["correct"] == 19 and gist["total"] == 20  # the 19/20 standard
    assert gist["cold_gist_served_from_gist"] == {"gist_served": 14, "total": 14}
    fidelity = measurements["correction_fidelity"]["lattice"]
    assert fidelity["correct"] == 18 and fidelity["total"] == 18  # 18/18
    assert fidelity["superseded_values_rejected"] == {
        "correct": 18, "total": 18, "rate": 1.0}
    # The gated verdicts are unchanged by the policy swap.
    assert measurements["gate"]["gated_verdicts"] == {
        "correction_fidelity": "PASS", "read_cost": "PASS"}
    assert measurements["gate"]["overall"] == "PASS"


def test_lazy_vs_eager_verdict_identity_per_row(instrument_runs):
    """Compaction timing must not change WHAT is served: identical verdicts,
    answers and supersession rejection per lattice row across policies."""
    eager_rows = instrument_runs["runs"]["eager"]["rows"]
    lazy_rows = instrument_runs["runs"]["lazy"]["rows"]
    assert len(eager_rows) == len(lazy_rows) == 88
    for eager_row, lazy_row in zip(eager_rows, lazy_rows):
        assert (lazy_row["query_id"], lazy_row["arm"]) == \
               (eager_row["query_id"], eager_row["arm"])
        for key in ("verdict", "answer", "superseded_values_rejected"):
            assert lazy_row["answer_record"][key] == eager_row["answer_record"][key]
    # Cold arcs serve gists under both policies.
    for rows in (eager_rows, lazy_rows):
        cold = [row for row in rows
                if row["arm"] == "lattice" and row["class"] == "cold_gist"]
        assert cold and all(row["serving"]["served_gist"] for row in cold)


# ---------------------------------------------------------------------------
# The lazy evidence: idle window, ordering invariant, attribution.
# ---------------------------------------------------------------------------

def test_lazy_idle_window_ordering_and_attribution(instrument_runs):
    manifest = instrument_runs["manifest"]
    lazy = instrument_runs["runs"]["lazy"]["summary"]
    compaction = lazy["compaction"]
    assert compaction["policy"] == "lazy"

    # The idle-batch window ran between the aging replay and the queries.
    window = compaction["idle_batch_window"]
    assert window["now"] == int(manifest["sim_clock"]["query_at"])
    assert window["trigger"] == "idle_batch"
    assert window["compacted"] == len(window["compacted_ids"]) == 2

    # Ordering invariant: every active cold node below the abstraction
    # ceiling held a gist before the first query.
    assert compaction["ordering_invariant"] == {
        "cold_active": 296, "cold_without_gist": 0,
        "violation_ids": [], "holds": True}

    # Trigger attribution cross-checked against the metered ledger.
    triggers = compaction["trigger_attribution"]["triggers"]
    assert triggers["ingest"]["calls"] == 0
    assert triggers["aging_threshold"]["calls"] == EAGER_MAINTENANCE_CALLS
    assert triggers["idle_batch"]["calls"] == 2
    assert compaction["attribution_complete"] is True
    assert compaction["ledger_summarizer_calls"] == LAZY_MAINTENANCE_CALLS

    # The idle window is its own phase, attributed maintenance; the query
    # phase makes zero summarizer calls (compaction is never on the read
    # path).
    phases = lazy["lifecycle_economics"]["phases"]
    assert [phase["phase"] for phase in phases] == [
        "000-constructed..001-ingested", "001-ingested..002-aged",
        "002-aged..002b-idle-batch", "002b-idle-batch..003-queries-complete"]
    idle_phase = phases[2]
    assert idle_phase["attributed_bucket"] == "maintenance"
    assert idle_phase["estimated_tokens"]["summarizer_calls"] == 2
    query_phase = phases[3]
    assert query_phase["estimated_tokens"]["summarizer_calls"] == 0
    assert query_phase["attributed_bucket"] is None

    # The ablation arm ran the same policy with the same window.
    ablation_window = lazy["arms"]["lattice_no_cookbook"]["idle_batch_window"]
    assert ablation_window is not None
    assert ablation_window["trigger"] == "idle_batch"


def test_eager_default_byte_unchanged(instrument_runs, tmp_path):
    # The fixture's eager run used the explicit flag; one default-argument
    # run must reproduce it byte-for-byte.
    default_out = tmp_path / "run-default"
    runner.run(instrument_runs["workload"], default_out, seed=0)
    explicit_out = instrument_runs["runs"]["eager"]["out"]
    for name in ("answers.jsonl", "summary.json", "SHA256SUMS.txt"):
        assert (default_out / name).read_bytes() == \
               (explicit_out / name).read_bytes()
    eager = instrument_runs["runs"]["eager"]["summary"]
    compaction = eager["compaction"]
    assert compaction["policy"] == "eager"
    assert compaction["idle_batch_window"] is None
    assert eager["arms"]["lattice_no_cookbook"]["idle_batch_window"] is None
    triggers = compaction["trigger_attribution"]["triggers"]
    assert triggers["ingest"]["calls"] == 0
    assert triggers["idle_batch"]["calls"] == 0
    assert triggers["aging_threshold"]["calls"] == EAGER_MAINTENANCE_CALLS
    assert compaction["attribution_complete"] is True
    # The eager instrument standards are the reference the lazy run matches.
    gist = eager["measurements"]["gist_correctness"]["lattice"]
    assert gist["correct"] == 19 and gist["total"] == 20
    fidelity = eager["measurements"]["correction_fidelity"]["lattice"]
    assert fidelity["correct"] == 18 and fidelity["total"] == 18


# ---------------------------------------------------------------------------
# Maintenance economics, measured on the M11 workload.
# ---------------------------------------------------------------------------

def test_maintenance_instrument_path_parity_and_coverage(instrument_runs):
    """On the instrument's receipted ingest path the write bucket is an
    architectural zero under BOTH policies (M12 metering contract), so the
    policies are at parity on maintenance; lazy pays +2 calls to compact the
    crossings the 7-pass schedule never witnessed (eager leaves those nodes
    un-decayed and un-compacted at query time — the coverage gap)."""
    eager = instrument_runs["runs"]["eager"]["summary"]
    lazy = instrument_runs["runs"]["lazy"]["summary"]
    eager_m = eager["lifecycle_economics"]["estimator_derived"]["lattice"]["maintenance"]
    lazy_m = lazy["lifecycle_economics"]["estimator_derived"]["lattice"]["maintenance"]
    assert eager_m["summarizer_calls"] == EAGER_MAINTENANCE_CALLS
    assert eager_m["total_tokens"] == EAGER_MAINTENANCE_TOKENS
    assert lazy_m["summarizer_calls"] == LAZY_MAINTENANCE_CALLS
    assert lazy_m["total_tokens"] == LAZY_MAINTENANCE_TOKENS
    for summary in (eager, lazy):
        write = summary["lifecycle_economics"]["estimator_derived"]["lattice"]["write"]
        assert write["summarizer_calls"] == 0  # receipted ingest, both policies
    # Eager's stored state at query time has 2 fewer cold nodes: it never
    # decayed the lattice to query_at (no idle window exists under eager).
    assert eager["compaction"]["ordering_invariant"]["cold_active"] == \
        EAGER_MAINTENANCE_CALLS


def _store_level_replay(events, schedule, query_at, *, policy, tau_s, K):
    """Drive the sealed M11 event stream through the store's DIRECT write
    path — the gate geometry, where eager summarizes every event at ingest —
    under one declared policy; returns the estimator-derived totals."""
    summarizer = EstimatingSummarizer()
    store = MemoryStore(summarizer, beta_a=0.08, beta_r=0.2, eta=0.1,
                        gamma=0.1, kappa=0.1, tau_s=tau_s, theta_merge=0.95,
                        K=K, capacity=10000, start_aging_loop=False,
                        compaction_policy=policy)
    embedding = np.asarray([1.0, 0.5, 0.25, 0.125], dtype=np.float32)
    try:
        for event in events:
            item = store.add(event["text"], embedding, meta={"no_merge": "1"})
            item.timestamp = float(event["timestamp"])
        for now in schedule:
            store.decay_step(now=float(now))
        if policy == "lazy":
            store.compact_idle_batch(now=float(query_at))
        report = store.compaction_trigger_report()
    finally:
        store.close()
    return {"calls": summarizer.calls,
            "tokens": summarizer.input_tokens + summarizer.output_tokens,
            "triggers": {name: bucket["calls"]
                         for name, bucket in report["triggers"].items()}}


def test_maintenance_drop_gate_geometry_on_m11_workload(instrument_runs):
    """The measured lazy-vs-eager maintenance drop on the M11 event stream
    with the write path active (the gate geometry: same events, same
    7-pass schedule, deterministic estimator double).

    Production decay geometry (tau_s=0.1, K=4): eager 590 calls / 18,936
    estimator tokens -> lazy 296 / 9,500: a 1.993x drop, from the write-path
    elimination alone (every node's crossing lands one rung below the
    abstraction ceiling, so the ladder never fires in either policy).
    Ladder-expressing geometry (tau_s=0.5): eager 606 -> lazy 296 (2.047x):
    lazy compacts each node exactly once while eager re-compacts gists up
    the ladder. The charter's >=3.4x target is declared AT GATE SCALE (the
    longhaul5 horizon's many maintenance rounds per node); whether that
    geometry expresses the full factor is the gate's measurement, never
    tuned here.
    """
    workload = instrument_runs["workload"]
    manifest = instrument_runs["manifest"]
    events, _queries, _ = gen.read_workload(workload)
    schedule = [int(t) for t in manifest["aging_schedule"]]
    query_at = int(manifest["sim_clock"]["query_at"])

    eager = _store_level_replay(events, schedule, query_at, policy="eager",
                                tau_s=PRODUCTION_TAU_S, K=PRODUCTION_K)
    lazy = _store_level_replay(events, schedule, query_at, policy="lazy",
                               tau_s=PRODUCTION_TAU_S, K=PRODUCTION_K)
    assert eager["calls"] == GATE_GEOMETRY_EAGER["calls"]
    assert eager["tokens"] == GATE_GEOMETRY_EAGER["tokens"]
    assert eager["triggers"] == {"ingest": 296, "aging_threshold": 294,
                                 "idle_batch": 0}
    assert lazy["calls"] == GATE_GEOMETRY_LAZY["calls"]
    assert lazy["tokens"] == GATE_GEOMETRY_LAZY["tokens"]
    assert lazy["triggers"] == {"ingest": 0, "aging_threshold": 294,
                                "idle_batch": 2}
    call_factor = eager["calls"] / lazy["calls"]
    token_factor = eager["tokens"] / lazy["tokens"]
    assert lazy["tokens"] < eager["tokens"]  # the drop is real
    assert round(call_factor, 3) == round(590 / 296, 3) == 1.993
    assert round(token_factor, 3) == round(18936 / 9500, 3) == 1.993

    ladder_eager = _store_level_replay(events, schedule, query_at,
                                       policy="eager", tau_s=0.5, K=4)
    ladder_lazy = _store_level_replay(events, schedule, query_at,
                                      policy="lazy", tau_s=0.5, K=4)
    assert ladder_eager["calls"] == LADDER_GEOMETRY_EAGER_CALLS
    assert ladder_lazy["calls"] == LADDER_GEOMETRY_LAZY_CALLS
    assert round(ladder_eager["calls"] / ladder_lazy["calls"], 3) == \
        round(606 / 296, 3) == 2.047


# ---------------------------------------------------------------------------
# Fail-closed policy declaration.
# ---------------------------------------------------------------------------

def test_run_rejects_undeclared_policy(instrument_runs, tmp_path):
    with pytest.raises(runner.RunnerError, match="compaction policy"):
        runner.run(instrument_runs["workload"], tmp_path / "out",
                   seed=0, compaction_policy="sometimes")


def test_cli_compaction_policy_closed_flag(instrument_runs, capsys):
    workload = str(instrument_runs["workload"])
    assert runner.main(["--workload", workload, "--dry-run",
                        "--compaction-policy", "lazy"]) == 0
    json.loads(capsys.readouterr().out)  # the dry-run report stays valid
    assert runner.main(["--workload", workload, "--dry-run"]) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit):  # argparse rejects the undeclared value
        runner.main(["--workload", workload, "--dry-run",
                     "--compaction-policy", "sometimes"])
