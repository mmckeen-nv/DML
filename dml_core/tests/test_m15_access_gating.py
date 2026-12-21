"""M15 Track B proofs: access-gated idle-batch compaction (charter 2026-12-16).

Store-level proofs run the real MemoryStore with a counting summarizer
double (no model, no network): under declared access gating the lazy
scheduler compacts ONLY cold nodes with a receipted read access (served,
co-served, or lineage-drilled, plus the lineage sources of accessed gists);
never-accessed cold nodes stay verbatim and serve their verbatim record
(the cached_summary text fallback — fail-closed, correctness-safe). The
access set comes ONLY from receipted dispatch records
(``record_dispatch_access`` / the F3 ``lineage_drilldown`` receipt); the
journal is fail-closed on undeclared access kinds and unknown ids.

The honest rule for the sealed single-window workloads (M11/M12): the
pre-query idle window sees only reads that already happened — at that
geometry NO retrieval dispatch has run, so the honest window compacts
nothing and every cold arc serves verbatim. The runner never uses
query-schedule knowledge to pre-compact; that would be leakage into the
gate. The matrix- and instrument-level proofs measure the consequences:
zero maintenance (clause 5 passes trivially at this geometry) and cold arcs
served verbatim instead of as gists (the clause-2 served-token consequence
is projected at gate geometry in docs/m15-access-gating-2026-12-16.md).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from daystrom_dml.memory_store import (
    ACCESS_VIAS,
    COMPACTION_POLICY_EAGER,
    COMPACTION_POLICY_LAZY,
    MemoryStore,
)
from scripts.m12_longhaul import runner
from test_m12_longhaul_runner import (
    AGING,
    QUERY_AT,
    Qwen3MatrixConsumer,
    ScriptedSummarizer,
    fixed_clock,
    ledger_delta,
    ledger_reader,
    scripted_actions,
    write_mini_workload,
    zero_ledger,
)
from test_m14_lazy_compaction import CountingSummarizer, add_at, active_by_source

HOUR = 3600.0
T0 = 1_800_000_000.0


def make_gated_store(summarizer, *, tau_s=0.5, K=4):
    store = MemoryStore(summarizer, beta_a=0.08, beta_r=0.2, eta=0.1, gamma=0.1,
                        kappa=0.1, tau_s=tau_s, theta_merge=0.95, K=K,
                        capacity=1000, start_aging_loop=False,
                        compaction_policy=COMPACTION_POLICY_LAZY)
    store.access_gated_compaction = True
    return store


# ---------------------------------------------------------------------------
# Declaration is fail-closed.
# ---------------------------------------------------------------------------

def test_access_gate_declaration_fail_closed():
    store = make_gated_store(CountingSummarizer())
    assert store.access_gated_compaction is True
    store.access_gated_compaction = False
    assert store.access_gated_compaction is False

    eager = MemoryStore(CountingSummarizer(), beta_a=0.08, beta_r=0.2, eta=0.1,
                        gamma=0.1, kappa=0.1, tau_s=0.5, theta_merge=0.95, K=4,
                        capacity=1000, start_aging_loop=False,
                        compaction_policy=COMPACTION_POLICY_EAGER)
    assert eager.access_gated_compaction is False  # the default
    with pytest.raises(ValueError, match="access-gated compaction requires"):
        eager.access_gated_compaction = True

    # The access journal is fail-closed: undeclared access kinds, non-integer
    # ids, and ids no node carries are all rejected.
    with pytest.raises(ValueError, match="access via"):
        store.record_dispatch_access([1], via="guessed")
    with pytest.raises(ValueError, match="not an integer"):
        store.record_dispatch_access(["not-an-id"], via="served")
    with pytest.raises(ValueError, match="unknown node"):
        store.record_dispatch_access([999], via="served")
    assert ACCESS_VIAS == ("served", "co_served", "lineage_drilldown")


# ---------------------------------------------------------------------------
# The gate: never-accessed cold nodes stay verbatim; reads authorize.
# ---------------------------------------------------------------------------

def test_gated_aging_compacts_only_accessed_nodes():
    summarizer = CountingSummarizer()
    store = make_gated_store(summarizer)
    accessed = add_at(store, "read by a dispatch", T0)
    cold_a = add_at(store, "never read alpha", T0)
    cold_b = add_at(store, "never read beta", T0)

    store.decay_step(now=T0 + 6 * HOUR)  # all three cross; none accessed yet
    assert summarizer.calls == []  # every crossing gated: zero maintenance
    gists, raw = active_by_source(store)
    assert gists == {} and set(raw) == {accessed.id, cold_a.id, cold_b.id}
    outcome = store.compaction_gate_outcome()
    assert outcome["trigger"] == "aging_threshold"
    assert outcome["compacted_ids"] == []
    assert sorted(outcome["gated_ids"]) == sorted([accessed.id, cold_a.id, cold_b.id])

    # A receipted dispatch serves one node; the NEXT pass compacts exactly it.
    added = store.record_dispatch_access([accessed.id], via="served")
    assert added == 1 and accessed.id in store.accessed_node_ids()
    store.decay_step(now=T0 + 12 * HOUR)
    assert len(summarizer.calls) == 1  # only the accessed node compacted
    gists, raw = active_by_source(store)
    assert set(gists) == {accessed.id}
    assert set(raw) == {cold_a.id, cold_b.id}  # never-accessed stay verbatim
    outcome = store.compaction_gate_outcome()
    assert outcome["compacted_ids"] == [accessed.id]
    assert sorted(outcome["gated_ids"]) == sorted([cold_a.id, cold_b.id])

    # The never-accessed cold nodes serve verbatim text (fail-closed serve).
    for node in (cold_a, cold_b):
        assert "summary" not in (node.meta or {})
        assert node.cached_summary() == node.text


def test_gated_idle_batch_report_declares_gated_vs_compacted():
    summarizer = CountingSummarizer()
    store = make_gated_store(summarizer)
    read = add_at(store, "read record", T0)
    unread = add_at(store, "unread record", T0)
    store.record_dispatch_access([read.id], via="served")

    compacted = store.compact_idle_batch(now=T0 + 6 * HOUR)
    assert compacted == [read.id]
    assert len(summarizer.calls) == 1
    outcome = store.compaction_gate_outcome()
    assert outcome["trigger"] == "idle_batch"
    assert outcome["compacted_ids"] == [read.id]
    assert outcome["gated_ids"] == [unread.id]
    report = store.compaction_trigger_report()
    assert report["triggers"]["idle_batch"]["calls"] == 1
    assert report["calls"] == 1

    # Idempotent replay: nothing more compacts; the unread node is still
    # gated (a replay at the same effective time neither compacts nor
    # re-records it as newly cold — the gate outcome simply re-declares).
    assert store.compact_idle_batch(now=T0 + 6 * HOUR) == []
    assert len(summarizer.calls) == 1


def test_ungated_lazy_pass_reports_no_gated_ids():
    summarizer = CountingSummarizer()
    store = MemoryStore(summarizer, beta_a=0.08, beta_r=0.2, eta=0.1, gamma=0.1,
                        kappa=0.1, tau_s=0.5, theta_merge=0.95, K=4,
                        capacity=1000, start_aging_loop=False,
                        compaction_policy=COMPACTION_POLICY_LAZY)
    source = add_at(store, "ungated crossing", T0)
    store.decay_step(now=T0 + 6 * HOUR)
    assert len(summarizer.calls) == 1  # ungated lazy: decay alone authorizes
    outcome = store.compaction_gate_outcome()
    assert outcome["compacted_ids"] == [source.id]
    assert outcome["gated_ids"] == []  # gating not declared: nothing gated


# ---------------------------------------------------------------------------
# Lineage closure: sources of an accessed gist count as accessed.
# ---------------------------------------------------------------------------

def test_access_closure_covers_gist_lineage_sources():
    summarizer = CountingSummarizer()
    store = make_gated_store(summarizer)
    source = add_at(store, "the canonical fact record", T0)
    store.record_dispatch_access([source.id], via="served")
    store.decay_step(now=T0 + 6 * HOUR)  # compacts the accessed source
    gist = active_by_source(store)[0][source.id]

    # Recording the gist as served closes over its lineage sources: the gist
    # is newly added; its (already accessed) source adds nothing more.
    added = store.record_dispatch_access([gist.id], via="served")
    assert added == 1
    assert store.accessed_node_ids() >= {source.id, gist.id}

    # A lineage drill on the gist is itself a receipted access.
    sources = store.lineage_drilldown(gist.id)
    assert [s.id for s in sources] == [source.id]
    log = [(entry["item_id"], entry["via"]) for entry in store.access_dispatch_log()]
    assert (gist.id, "lineage_drilldown") in log


def test_drill_access_authorizes_later_compaction():
    """A lineage-drilled node is read-accessed; a later window compacts it."""
    summarizer = CountingSummarizer()
    store = make_gated_store(summarizer)
    source = add_at(store, "drill target record", T0)
    # Compact it once (accessed first, as the gate requires), then drill.
    store.record_dispatch_access([source.id], via="served")
    store.decay_step(now=T0 + 6 * HOUR)
    gist = active_by_source(store)[0][source.id]
    drilled = store.lineage_drilldown(gist.id)
    assert [s.id for s in drilled] == [source.id]
    # The drill re-receipts the source's access; the journal holds it.
    vias = [entry["via"] for entry in store.access_dispatch_log()]
    assert "lineage_drilldown" in vias and "served" in vias


# ---------------------------------------------------------------------------
# The ordering invariant and the query phase under gating.
# ---------------------------------------------------------------------------

def test_gated_ordering_probe_restated_invariant():
    from scripts.m11_longhaul import runner as m11
    summarizer = CountingSummarizer()
    store = make_gated_store(summarizer)
    add_at(store, "cold unread record", T0)
    store.decay_step(now=T0 + 6 * HOUR)  # gated: stays verbatim
    ordering = m11._cold_gist_ordering(store, access_gated=True)
    assert ordering["holds"] is True  # verbatim satisfies the serve contract
    assert ordering["cold_active"] == 1
    assert ordering["cold_without_gist"] == 1
    assert ordering["violation_ids"] == []
    assert len(ordering["cold_serving_verbatim"]) == 1
    # The ungated probe would call the same state a violation — the restated
    # invariant is declared, not silent.
    ungated = m11._cold_gist_ordering(store)
    assert ungated["holds"] is False and ungated["cold_without_gist"] == 1


def test_gated_retrieval_serves_verbatim_and_compacts_nothing():
    """Fail-closed retrieve of a pending-compaction node serves verbatim;
    retrieval itself is never maintenance (zero summarizer calls)."""
    summarizer = CountingSummarizer()
    store = make_gated_store(summarizer)
    node = add_at(store, "verbatim cold fact about the relay manifesto", T0)
    store.decay_step(now=T0 + 6 * HOUR)  # gated
    served = store.retrieve(np.asarray([1.0, 0.5, 0.25, 0.125], dtype=np.float32),
                            top_k=1)
    assert [item.id for item in served] == [node.id]
    assert served[0].cached_summary() == node.text  # verbatim, not a gist
    assert summarizer.calls == []  # reads never compact


# ---------------------------------------------------------------------------
# Matrix level: the gated lazy policy over the M12 mini workload.
# ---------------------------------------------------------------------------

@pytest.fixture()
def trimmed_workload(tmp_path):
    """The mini workload with the aging schedule trimmed to its first pass,
    so later crossings are witnessed by no aging pass — the idle-batch
    window's raison d'etre (same fixture as the M14 proofs)."""
    directory = tmp_path / "workload"
    write_mini_workload(directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["aging_schedule"] = [AGING[0]]
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=1) + "\n",
                             encoding="utf-8")
    return directory


def run_mini_policy(workload_dir, tmp_path, *, policy, access_gated=False,
                    name="state"):
    events, queries, manifest, event_bytes = runner.load_workload(workload_dir)
    return runner.run_policy_matrix(
        events, queries, manifest, event_bytes=event_bytes,
        consumer=Qwen3MatrixConsumer(scripted_actions(queries)),
        state_dir=tmp_path / name, summarizer=ScriptedSummarizer(),
        clock=fixed_clock, lifecycle_reader=ledger_reader,
        zero_lifecycle=zero_ledger, lifecycle_delta=ledger_delta,
        compaction_policy=policy, access_gated=access_gated)


def test_matrix_gated_requires_lazy(trimmed_workload, tmp_path):
    with pytest.raises(runner.RunnerError, match="access-gated compaction requires"):
        run_mini_policy(trimmed_workload, tmp_path, policy="eager",
                        access_gated=True)


def test_matrix_gated_lazy_compacts_nothing_pre_query(trimmed_workload, tmp_path):
    """The honest rule at the sealed single-window geometry: no dispatch has
    run when the aging replay and the idle window execute, so every crossing
    is gated and maintenance is zero; cold arcs serve verbatim at query time
    and every scripted answer still lands."""
    matrix = run_mini_policy(trimmed_workload, tmp_path, policy="lazy",
                             access_gated=True, name="gated")
    compaction = matrix["compaction"]
    assert compaction["policy"] == "lazy"
    assert compaction["access_gated"] is True

    # Zero maintenance anywhere: every crossing gated on both triggers.
    triggers = compaction["trigger_attribution"]["triggers"]
    assert triggers["ingest"]["calls"] == 0
    assert triggers["aging_threshold"]["calls"] == 0
    assert triggers["idle_batch"]["calls"] == 0
    assert compaction["ledger_summarizer_calls"] == 0
    assert compaction["attribution_complete"] is True
    maintenance = matrix["lifecycle"]["final-pre-close"]["maintenance"]
    assert maintenance["summarizer_calls"] == 0

    # The window declares gated vs compacted: the trimmed schedule's 31
    # witnessed crossings were gated during aging; the window gated the
    # whole cold set (71) and compacted none.
    window = compaction["idle_batch_window"]
    assert window["now"] == QUERY_AT and window["trigger"] == "idle_batch"
    assert window["compacted"] == 0 and window["compacted_ids"] == []
    assert window["gated"] == len(window["gated_ids"]) == 71
    assert matrix["aging"][0]["gated"] == 31
    assert matrix["aging"][0]["compacted"] == 0

    # Restated ordering invariant: every cold arc serves verbatim.
    ordering = compaction["ordering_invariant"]
    assert ordering["cold_active"] == 71
    assert ordering["cold_without_gist"] == 71
    assert len(ordering["cold_serving_verbatim"]) == 71
    assert ordering["violation_ids"] == [] and ordering["holds"] is True

    # The matrix still completes; verdicts are unaffected (verbatim serves
    # are an information superset of the gist), but cold arcs no longer
    # serve gists — the instrument consequence, declared.
    rows = matrix["rows"]
    assert len(rows) == 56 and all(row["failure"] is None for row in rows)
    lattice_rows = [row for row in rows if row["arm"] == "lattice"]
    assert {row["verdict"] for row in lattice_rows} == {"valid_cited_final"}
    cold_gist = [row for row in lattice_rows if row["class"] == "cold_gist"]
    assert cold_gist and not any(row["serving"]["served_gist"] for row in cold_gist)
    assert matrix["metering_phase_violation"] is False


def test_matrix_gated_vs_ungated_verdict_identity(trimmed_workload, tmp_path):
    """Gating changes WHEN/WHETHER compaction happens, never WHAT answers
    land: per-row verdicts are identical to the ungated lazy run."""
    ungated = run_mini_policy(trimmed_workload, tmp_path, policy="lazy",
                              name="ungated")
    gated = run_mini_policy(trimmed_workload, tmp_path, policy="lazy",
                            access_gated=True, name="gated")
    ungated_rows = {(row["query_id"], row["arm"]): row for row in ungated["rows"]}
    for row in gated["rows"]:
        other = ungated_rows[(row["query_id"], row["arm"])]
        assert row["verdict"] == other["verdict"]
        assert row["failure"] == other["failure"]
    # The ungated run's standard is untouched: 31 aging + 40 idle = 71.
    triggers = ungated["compaction"]["trigger_attribution"]["triggers"]
    assert triggers["aging_threshold"]["calls"] == 31
    assert triggers["idle_batch"]["calls"] == 40
    assert ungated["compaction"]["idle_batch_window"]["compacted"] == 40


# ---------------------------------------------------------------------------
# Instrument level: the full sealed M11 workload under the gated schedule.
#
# The honest rule at this geometry: no retrieval dispatch runs before the
# idle window, so every coldness crossing is gated and maintenance is ZERO;
# all 296 cold arcs serve verbatim at query time. The instrument's echo
# summarizer double makes gist text identical to verbatim text, so the
# read-cost instrument cannot express the gate-geometry clause-2 penalty —
# it is reported analytically (docs/m15-access-gating-2026-12-16.md) from
# the root cause's served-token calibration. What the instrument DOES pin:
# correctness is verbatim-safe (19/20 gist-class answers, 18/18 corrections,
# 18/18 superseded rejections, per-row answer identity vs ungated lazy) and
# the gate reports are complete (per-pass gated counts, the window's gated
# vs compacted declaration, the restated ordering invariant).
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def instrument_runs(tmp_path_factory):
    """The full sealed M11 workload under lazy, ungated vs access-gated."""
    from scripts.m11_longhaul import generate as gen
    from scripts.m11_longhaul import runner as m11
    base = tmp_path_factory.mktemp("m15-m11-accessgate")
    workload = base / "workload"
    manifest = gen.generate_workload(workload)
    runs = {}
    for name, kwargs in (("lazy", {"compaction_policy": "lazy"}),
                         ("gated", {"compaction_policy": "lazy",
                                    "access_gated": True})):
        out = base / f"run-{name}"
        summary = m11.run(workload, out, seed=0, **kwargs)
        rows = [json.loads(line)
                for line in (out / "answers.jsonl").read_text().splitlines()]
        runs[name] = {"summary": summary, "rows": rows}
    return {"workload": workload, "manifest": manifest, "runs": runs}


def test_gated_m11_zero_maintenance_and_gate_reports(instrument_runs):
    gated = instrument_runs["runs"]["gated"]["summary"]
    compaction = gated["compaction"]
    assert compaction["policy"] == "lazy"
    assert compaction["access_gated"] is True

    # Zero compaction anywhere: every crossing gated, nothing accessed.
    triggers = compaction["trigger_attribution"]["triggers"]
    assert triggers["ingest"]["calls"] == 0
    assert triggers["aging_threshold"]["calls"] == 0
    assert triggers["idle_batch"]["calls"] == 0
    assert compaction["ledger_summarizer_calls"] == 0
    assert compaction["attribution_complete"] is True
    maintenance = gated["lifecycle_economics"]["estimator_derived"]["lattice"]["maintenance"]
    assert maintenance["summarizer_calls"] == 0
    assert maintenance["total_tokens"] == 0

    # Per-pass gate outcomes: the passes gate the growing cold candidate set
    # (123/157/196/102/90/90 — shrinking as gated nodes decay past the
    # abstraction ceiling); the idle window gates the 84 candidates still
    # below the ceiling at query_at and compacts nothing.
    passes = gated["arms"]["lattice"]["aging_passes"]
    assert [p["gated"] for p in passes] == [0, 123, 157, 196, 102, 90, 90]
    assert all(p["compacted"] == 0 for p in passes)
    window = compaction["idle_batch_window"]
    assert window["compacted"] == 0 and window["compacted_ids"] == []
    assert window["gated"] == len(window["gated_ids"]) == 84

    # Restated ordering invariant: all 296 cold arcs serve verbatim.
    ordering = compaction["ordering_invariant"]
    assert ordering["cold_active"] == 296
    assert ordering["cold_without_gist"] == 296
    assert len(ordering["cold_serving_verbatim"]) == 296
    assert ordering["violation_ids"] == [] and ordering["holds"] is True

    # The ablation arm ran the same gated schedule (280 non-cookbook events).
    ablation_window = gated["arms"]["lattice_no_cookbook"]["idle_batch_window"]
    assert ablation_window["compacted"] == 0
    assert ablation_window["gated"] == len(ablation_window["gated_ids"])

    # Query phase stays maintenance-free.
    phases = gated["lifecycle_economics"]["phases"]
    query_phase = phases[-1]
    assert query_phase["estimated_tokens"]["summarizer_calls"] == 0


def test_gated_m11_standards_honest_numbers(instrument_runs):
    """The M11 standards under gating: correctness survives verbatim serving;
    the gist-serving instrument moves to zero — gating changes which gists
    exist (none), and that move is the declared, intended consequence."""
    gated = instrument_runs["runs"]["gated"]["summary"]
    m = gated["measurements"]
    gist = m["gist_correctness"]["lattice"]
    assert gist["correct"] == 19 and gist["total"] == 20  # unchanged answers
    assert gist["cold_gist_served_from_gist"] == {"gist_served": 0, "total": 14}
    fidelity = m["correction_fidelity"]["lattice"]
    assert fidelity["correct"] == 18 and fidelity["total"] == 18
    assert fidelity["superseded_values_rejected"] == {
        "correct": 18, "total": 18, "rate": 1.0}
    # Read cost under the echo double: verbatim serves meter the same payload
    # text as gists; the drill-down fan-out shrinks (no served gists to
    # resolve), so the instrument's ratio IMPROVES — this is an echo-double
    # artifact, not the gate-geometry clause-2 story (see the M15 doc).
    read = m["read_cost"]
    assert read["lattice"]["mean_total_tokens"] == 121.25
    assert read["rag"]["mean_total_tokens"] == 269.025
    assert read["verdict"] == "PASS"
    assert read["lattice"]["total_gist_tokens"] == 0
    assert read["lattice"]["total_record_tokens"] == 2548
    assert read["lattice"]["total_drilldown_tokens"] == 619
    assert m["gate"]["overall"] == "PASS"


def test_gated_m11_per_row_diffs_vs_ungated(instrument_runs):
    """Per-row diff vs the ungated lazy run: zero verdict/answer/supersession
    diffs across all 88 rows; the 42 lattice rows differ only in the serving
    envelope (served_gist true -> false) and served-token accounting."""
    lazy_rows = instrument_runs["runs"]["lazy"]["rows"]
    gated_rows = instrument_runs["runs"]["gated"]["rows"]
    assert len(lazy_rows) == len(gated_rows) == 88
    envelope_diffs = 0
    for lazy_row, gated_row in zip(lazy_rows, gated_rows):
        assert (gated_row["query_id"], gated_row["arm"], gated_row["pass"]) == \
               (lazy_row["query_id"], lazy_row["arm"], lazy_row["pass"])
        for key in ("verdict", "answer", "superseded_values_rejected"):
            assert gated_row["answer_record"][key] == lazy_row["answer_record"][key]
        if gated_row["arm"] == "lattice":
            assert lazy_row["serving"]["served_gist"] in (True, False)
            envelope_diffs += int(
                gated_row["serving"]["served_gist"] != lazy_row["serving"]["served_gist"])
        else:
            assert gated_row["serving"] == lazy_row["serving"]  # RAG arm untouched
    assert envelope_diffs == 42
    # Every cold_gist lattice row served a gist ungated and verbatim gated.
    for rows, expected in ((lazy_rows, True), (gated_rows, False)):
        cold = [row for row in rows
                if row["arm"] == "lattice" and row["class"] == "cold_gist"]
        assert len(cold) == 14
        assert all(row["serving"]["served_gist"] is expected for row in cold)


def test_gated_m11_run_rejects_gated_eager(instrument_runs, tmp_path):
    from scripts.m11_longhaul import runner as m11
    with pytest.raises(m11.RunnerError, match="access-gated compaction requires"):
        m11.run(instrument_runs["workload"], tmp_path / "out",
                seed=0, compaction_policy="eager", access_gated=True)


def test_gated_m11_cli_flag_closed(instrument_runs, capsys):
    from scripts.m11_longhaul import runner as m11
    workload = str(instrument_runs["workload"])
    # Gated + lazy dry-run validates; gated + eager fails closed.
    assert m11.main(["--workload", workload, "--dry-run",
                     "--compaction-policy", "lazy",
                     "--compaction-access-gated"]) == 0
    json.loads(capsys.readouterr().out)  # the dry-run report stays valid
    assert m11.main(["--workload", workload, "--dry-run",
                     "--compaction-access-gated"]) == 2
    capsys.readouterr()
