"""M14 Track A proofs: the declared lazy compaction policy (charter 2026-12-14).

Store-level proofs run the real MemoryStore with a counting summarizer
double (no model, no network): lazy ingest issues zero summarizer calls and
serves verbatim text; the aging loop compacts a node exactly once, at its
coldness crossing; the idle-batch window compacts exactly the cold
uncompacted set. Matrix-level proofs rerun the M12 mini workload through
run_policy_matrix under both policies: eager is the byte-unchanged default,
lazy records the idle-batch window, the ordering invariant, and the
per-trigger attribution cross-checked against the metered ledger.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from daystrom_dml.memory_store import (
    COMPACTION_POLICIES,
    COMPACTION_POLICY_EAGER,
    COMPACTION_POLICY_LAZY,
    MemoryStore,
)
from daystrom_dml.summarizer import Summarizer
from scripts.m12_longhaul import runner
from test_m12_longhaul_runner import (
    AdmittedMatrixConsumer,
    Qwen3MatrixConsumer,
    ScriptedSummarizer,
    AGING,
    QUERY_AT,
    fixed_clock,
    ledger_delta,
    ledger_reader,
    scripted_actions,
    write_control_evidence,
    write_mini_workload,
    zero_ledger,
)

HOUR = 3600.0
T0 = 1_800_000_000.0


class CountingSummarizer(Summarizer):
    """Echo double with consumer-reported usage; records every call."""

    def __init__(self, usage={"input_tokens": 5, "output_tokens": 2}):
        self._usage = usage
        self.calls = []

    @property
    def last_usage(self):
        return self._usage

    def summarize(self, text, max_len=128):
        self.calls.append((text, max_len))
        return text


def make_store(summarizer, *, policy=COMPACTION_POLICY_EAGER, tau_s=0.5, K=4):
    return MemoryStore(summarizer, beta_a=0.08, beta_r=0.2, eta=0.1, gamma=0.1,
                       kappa=0.1, tau_s=tau_s, theta_merge=0.95, K=K,
                       capacity=1000, start_aging_loop=False,
                       compaction_policy=policy)


def add_at(store, text, timestamp):
    item = store.add(text, np.asarray([len(text), 1.0, 0.5, 0.25], dtype=np.float32),
                     meta={"no_merge": "1"})
    item.timestamp = float(timestamp)
    return item


def active_by_source(store):
    """Map abstracted source id -> active gist; raw active ids under themselves."""
    gists = {}
    raw = []
    for item in store.items():
        source = (item.meta or {}).get("abstracted_from")
        if source is None:
            raw.append(item.id)
        else:
            gists[int(source)] = item
    return gists, raw


# ---------------------------------------------------------------------------
# Policy declaration.
# ---------------------------------------------------------------------------

def test_compaction_policy_declaration_fail_closed():
    store = make_store(CountingSummarizer())
    assert store.compaction_policy == COMPACTION_POLICY_EAGER  # default
    assert COMPACTION_POLICIES == ("eager", "lazy")
    store.compaction_policy = COMPACTION_POLICY_LAZY
    assert store.compaction_policy == "lazy"
    with pytest.raises(ValueError, match="compaction policy"):
        store.compaction_policy = "sometimes"
    with pytest.raises(ValueError, match="compaction policy"):
        make_store(CountingSummarizer(), policy="sometimes")


# ---------------------------------------------------------------------------
# Lazy ingest: verbatim level-0 records, zero summarizer calls.
# ---------------------------------------------------------------------------

def test_lazy_ingest_makes_zero_summarizer_calls_and_serves_verbatim():
    summarizer = CountingSummarizer()
    store = make_store(summarizer, policy=COMPACTION_POLICY_LAZY)
    texts = ["alpha relay manifesto", "beta gasket telemetry", "gamma siphon log"]
    items = [add_at(store, text, T0) for text in texts]
    assert summarizer.calls == []  # the lazy write path never calls
    for item, text in zip(items, texts):
        assert item.level == 0 and item.text == text  # fact-dense level-0 record
        assert "summary" not in (item.meta or {})
        assert item.cached_summary() == text  # a hot node serves verbatim text
    report = store.compaction_trigger_report()
    assert report["calls"] == 0
    assert all(bucket["calls"] == 0 for bucket in report["triggers"].values())


def test_eager_ingest_caches_summary_attributed_ingest():
    summarizer = CountingSummarizer()
    store = make_store(summarizer)  # eager default
    items = [add_at(store, f"record {index}", T0) for index in range(3)]
    assert len(summarizer.calls) == 3
    assert all((item.meta or {}).get("summary") for item in items)
    report = store.compaction_trigger_report()
    assert report["triggers"]["ingest"] == {
        "calls": 3, "unknown_usage_calls": 0,
        "input_tokens": 15, "output_tokens": 6}
    assert report["triggers"]["aging_threshold"]["calls"] == 0
    assert report["triggers"]["idle_batch"]["calls"] == 0


# ---------------------------------------------------------------------------
# Aging: one compaction per coldness crossing under lazy.
# ---------------------------------------------------------------------------

def test_aging_threshold_compacts_per_crossing_only():
    # tau_s=0.5, K=4: the crossing lands at level 2, so the gist sits at
    # level 3 < K — eager re-compacts it on the next pass, lazy never does.
    lazy_sum = CountingSummarizer()
    lazy = make_store(lazy_sum, policy=COMPACTION_POLICY_LAZY)
    source = add_at(lazy, "crossing node", T0)
    lazy.decay_step(now=T0 + 6 * HOUR)
    assert len(lazy_sum.calls) == 1  # the crossing, compacted once
    gists, raw = active_by_source(lazy)
    assert raw == [] and source.id in gists
    assert gists[source.id].level == 3 < lazy.K
    lazy.decay_step(now=T0 + 12 * HOUR)
    lazy.decay_step(now=T0 + 24 * HOUR)
    assert len(lazy_sum.calls) == 1  # never re-compacted up the ladder
    report = lazy.compaction_trigger_report()
    assert report["triggers"]["aging_threshold"]["calls"] == 1
    assert report["calls"] == 1

    eager_sum = CountingSummarizer()
    eager = make_store(eager_sum)
    add_at(eager, "crossing node", T0)
    assert len(eager_sum.calls) == 1  # eager summarizes at ingest (write path)
    eager.decay_step(now=T0 + 6 * HOUR)
    assert len(eager_sum.calls) == 2  # the crossing
    eager.decay_step(now=T0 + 12 * HOUR)
    assert len(eager_sum.calls) == 3  # eager climbs the ladder per pass
    eager.decay_step(now=T0 + 24 * HOUR)
    assert len(eager_sum.calls) == 3  # until the gist reaches level K


def test_aging_decay_without_crossing_makes_no_call():
    summarizer = CountingSummarizer()
    store = make_store(summarizer, policy=COMPACTION_POLICY_LAZY)
    add_at(store, "hot node", T0 + 100 * HOUR)
    store.decay_step(now=T0 + 101 * HOUR)  # age one hour: still hot
    assert summarizer.calls == []
    assert store.compaction_trigger_report()["calls"] == 0


# ---------------------------------------------------------------------------
# The idle-batch window: exactly the cold uncompacted set, once.
# ---------------------------------------------------------------------------

def test_idle_batch_compacts_exactly_the_cold_set():
    summarizer = CountingSummarizer()
    store = make_store(summarizer, policy=COMPACTION_POLICY_LAZY)
    aged = add_at(store, "already crossed", T0)
    hot = add_at(store, "still hot", T0 + 49 * HOUR)
    store.decay_step(now=T0 + 6 * HOUR)  # compacts `aged` (aging_threshold)
    assert len(summarizer.calls) == 1
    late = add_at(store, "crossed after the pass", T0 + 5 * HOUR)

    compacted = store.compact_idle_batch(now=T0 + 50 * HOUR)
    assert compacted == [late.id]  # exactly the cold uncompacted set
    assert len(summarizer.calls) == 2
    gists, raw = active_by_source(store)
    assert set(gists) == {aged.id, late.id}  # the aged gist was not re-compacted
    assert raw == [hot.id] and hot.cached_summary() == "still hot"  # verbatim

    report = store.compaction_trigger_report()
    assert report["triggers"]["ingest"]["calls"] == 0
    assert report["triggers"]["aging_threshold"]["calls"] == 1
    assert report["triggers"]["idle_batch"]["calls"] == 1
    assert report["triggers"]["idle_batch"]["input_tokens"] == 5
    assert report["calls"] == 2

    # Idempotent replay at the same effective time: nothing more compacts.
    assert store.compact_idle_batch(now=T0 + 50 * HOUR) == []
    assert len(summarizer.calls) == 2

    # The ordering invariant holds after the window: every cold active node
    # below the abstraction ceiling is a compacted gist.
    ordering = runner._cold_gist_ordering(store)
    assert ordering["holds"] is True
    assert ordering["cold_without_gist"] == 0
    assert ordering["cold_active"] == 2  # `hot` never crossed


def test_idle_batch_unknown_usage_stays_unknown():
    summarizer = CountingSummarizer(usage=None)
    store = make_store(summarizer, policy=COMPACTION_POLICY_LAZY)
    add_at(store, "crossing node", T0)
    assert len(store.compact_idle_batch(now=T0 + 6 * HOUR)) == 1
    log = store.compaction_trigger_log()
    assert [entry["usage_known"] for entry in log] == [False]
    assert log[0]["trigger"] == "idle_batch"
    report = store.compaction_trigger_report()
    assert report["triggers"]["idle_batch"]["unknown_usage_calls"] == 1
    assert report["triggers"]["idle_batch"]["input_tokens"] is None


# ---------------------------------------------------------------------------
# Matrix level: the declared policies over the M12 mini workload.
# ---------------------------------------------------------------------------

def run_mini_policy(workload_dir, tmp_path, *, policy, name="state"):
    events, queries, manifest, event_bytes = runner.load_workload(workload_dir)
    return runner.run_policy_matrix(
        events, queries, manifest, event_bytes=event_bytes,
        consumer=Qwen3MatrixConsumer(scripted_actions(queries)),
        state_dir=tmp_path / name, summarizer=ScriptedSummarizer(),
        clock=fixed_clock, lifecycle_reader=ledger_reader,
        zero_lifecycle=zero_ledger, lifecycle_delta=ledger_delta,
        compaction_policy=policy)


@pytest.fixture()
def mini_workload(tmp_path):
    directory = tmp_path / "workload"
    write_mini_workload(directory)
    return directory


@pytest.fixture()
def trimmed_workload(tmp_path):
    """The mini workload with the aging schedule trimmed to its first pass,
    so later crossings are witnessed by no aging pass — the idle-batch
    window's raison d'etre."""
    directory = tmp_path / "workload"
    write_mini_workload(directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["aging_schedule"] = [AGING[0]]
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=1) + "\n",
                             encoding="utf-8")
    return directory


def test_eager_default_byte_unchanged(mini_workload, tmp_path):
    matrix = run_mini_policy(mini_workload, tmp_path, policy="eager")
    compaction = matrix["compaction"]
    assert compaction["policy"] == "eager"
    assert compaction["idle_batch_window"] is None
    # The historical snapshot set: no idle-batch entry under eager.
    assert list(matrix["lifecycle"]) == ["000-constructed", "001-ingested",
                                         "aging-000", "aging-001",
                                         "final-pre-close"]
    assert list(matrix["lifecycle_deltas"]) == [
        "000-constructed->001-ingested", "001-ingested->aging-000",
        "aging-000->aging-001", "aging-001->final-pre-close"]
    # Every ledger-receipted call is trigger-attributed; eager compacts only
    # in the aging passes on this receipted workload.
    triggers = compaction["trigger_attribution"]["triggers"]
    assert triggers["ingest"]["calls"] == 0
    assert triggers["idle_batch"]["calls"] == 0
    maintenance = matrix["lifecycle"]["final-pre-close"]["maintenance"]
    assert triggers["aging_threshold"]["calls"] == maintenance["summarizer_calls"] > 0
    assert compaction["attribution_complete"] is True
    assert compaction["ledger_summarizer_calls"] == maintenance["summarizer_calls"]


def test_lazy_matrix_idle_batch_and_trigger_attribution(trimmed_workload, tmp_path):
    matrix = run_mini_policy(trimmed_workload, tmp_path, policy="lazy")
    compaction = matrix["compaction"]
    assert compaction["policy"] == "lazy"

    # Zero write-path summarizer calls: verbatim level-0 ingestion.
    for snapshot in matrix["lifecycle"].values():
        assert snapshot["write"]["summarizer_calls"] == 0

    # The idle-batch window ran between the aging replay and the queries.
    assert list(matrix["lifecycle"]) == ["000-constructed", "001-ingested",
                                         "aging-000", "idle-batch",
                                         "final-pre-close"]
    window = compaction["idle_batch_window"]
    assert window["now"] == QUERY_AT and window["trigger"] == "idle_batch"
    assert window["compacted"] == len(window["compacted_ids"]) == 40

    # Trigger attribution: 31 crossings witnessed by the aging pass, the 40
    # later crossings compacted by the idle batch; every metered call is
    # attributed, none unknown.
    triggers = compaction["trigger_attribution"]["triggers"]
    assert triggers["ingest"]["calls"] == 0
    assert triggers["aging_threshold"]["calls"] == 31
    assert triggers["idle_batch"]["calls"] == 40
    assert triggers["aging_threshold"]["input_tokens"] == 31 * 5
    assert triggers["idle_batch"]["input_tokens"] == 40 * 5
    assert compaction["attribution_complete"] is True
    assert compaction["ledger_summarizer_calls"] == 71
    maintenance = matrix["lifecycle"]["final-pre-close"]["maintenance"]
    assert maintenance["summarizer_calls"] == 71
    assert maintenance["unknown_usage_calls"] == 0  # 0 unknown-usage

    # No compaction during the query phase: the window precedes it.
    query_phase = matrix["lifecycle_deltas"]["idle-batch->final-pre-close"]
    for bucket in ("write", "maintenance"):
        assert query_phase[bucket]["summarizer_calls"] == 0
    assert matrix["metering_phase_violation"] is False

    # Ordering invariant: every cold node held a gist before the first query.
    ordering = compaction["ordering_invariant"]
    assert ordering == {"cold_active": 71, "cold_without_gist": 0,
                        "violation_ids": [], "holds": True}

    # The matrix still completes; the lossless double keeps every lattice
    # answer valid, and cold arcs serve gists.
    rows = matrix["rows"]
    assert len(rows) == 56 and all(row["failure"] is None for row in rows)
    lattice_rows = [row for row in rows if row["arm"] == "lattice"]
    assert {row["verdict"] for row in lattice_rows} == {"valid_cited_final"}
    cold_gist = [row for row in lattice_rows if row["class"] == "cold_gist"]
    assert cold_gist and all(row["serving"]["served_gist"] for row in cold_gist)
    assert matrix["economics"]["clause5"]["metered_lifecycle_tokens"]["lattice"] is not None


def test_lazy_vs_eager_policy_contrast(trimmed_workload, tmp_path):
    """Same bytes, both policies: lazy decays to query_at in the idle-batch
    window and compacts the crossings the trimmed schedule never witnessed;
    eager has no idle window, so those nodes sit un-compacted and un-decayed
    at query time — the coverage gap the window closes."""
    lazy = run_mini_policy(trimmed_workload, tmp_path, policy="lazy", name="lazy")
    eager = run_mini_policy(trimmed_workload, tmp_path, policy="eager", name="eager")
    lazy_m = lazy["lifecycle"]["final-pre-close"]["maintenance"]["summarizer_calls"]
    eager_m = eager["lifecycle"]["final-pre-close"]["maintenance"]["summarizer_calls"]
    assert (lazy_m, eager_m) == (71, 31)
    # Stored state at query time: lazy aged everything to query_at and
    # compacted every crossing (71 cold, all gists); eager's stored state is
    # still the day-5 pass (31 cold gists, 40 crossings never witnessed).
    assert lazy["compaction"]["ordering_invariant"] == {
        "cold_active": 71, "cold_without_gist": 0, "violation_ids": [], "holds": True}
    eager_ordering = eager["compaction"]["ordering_invariant"]
    assert eager_ordering["cold_active"] == 31
    assert eager["aging"][-1]["gists"] == 31
    assert "idle-batch" not in eager["lifecycle"]
    # Identical event bytes in both arms of both policies.
    assert lazy["parity"] == eager["parity"]


def test_matrix_rejects_undeclared_policy(mini_workload, tmp_path):
    events, queries, manifest, event_bytes = runner.load_workload(mini_workload)
    with pytest.raises(runner.RunnerError, match="compaction policy"):
        runner.run_policy_matrix(
            events, queries, manifest, event_bytes=event_bytes,
            consumer=Qwen3MatrixConsumer(scripted_actions(queries)),
            state_dir=tmp_path / "state", summarizer=ScriptedSummarizer(),
            clock=fixed_clock, lifecycle_reader=ledger_reader,
            zero_lifecycle=zero_ledger, lifecycle_delta=ledger_delta,
            compaction_policy="sometimes")


# ---------------------------------------------------------------------------
# CLI: the closed flag, the dry-run declaration, launch.json + evidence.
# ---------------------------------------------------------------------------

def test_cli_compaction_policy_closed_flag(mini_workload, capsys):
    assert runner.main(["--workload", str(mini_workload), "--dry-run",
                        "--compaction-policy", "lazy"], decisive=False) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["policy"]["compaction_policy"] == "lazy"
    assert runner.main(["--workload", str(mini_workload), "--dry-run"],
                       decisive=False) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["policy"]["compaction_policy"] == "eager"  # default
    assert runner.main(["--workload", str(mini_workload), "--dry-run",
                        "--compaction-policy", "sometimes"], decisive=False) == 1
    assert "--compaction-policy" in capsys.readouterr().err


def test_cli_lazy_attempt_records_policy_and_compaction_evidence(
        mini_workload, tmp_path, monkeypatch, capsys):
    events, queries, manifest, _ = runner.load_workload(mini_workload)
    control_path = tmp_path / "control.jsonl"
    write_control_evidence(control_path)
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps({
        "label": runner.CHECKPOINT_LABEL,
        "manifest_sha256": "c" * 64,
        "adapter_sha256": runner.ADAPTER_SHA256,
    }))
    out_dir = tmp_path / "attempt-lazy"
    monkeypatch.setenv("DML_DEV_RUNTIME", runner.DEVELOPMENT_RUNTIME_LABEL)
    code = runner.main(
        ["--workload", str(mini_workload), "--out", str(out_dir),
         "--snapshot", str(tmp_path), "--development-checkpoint", str(checkpoint),
         "--summarizer-config", str(tmp_path / "summarizer.json"),
         "--control-evidence", str(control_path), "--development-runtime-x86",
         "--compaction-policy", "lazy"],
        consumer=AdmittedMatrixConsumer(scripted_actions(queries)),
        summarizer=ScriptedSummarizer(), clock=fixed_clock,
        lifecycle_reader=ledger_reader, zero_lifecycle=zero_ledger,
        lifecycle_delta=ledger_delta, decisive=False)
    output = capsys.readouterr().out
    # Same honest miniature scoring as the eager attempt (clause 1 cannot
    # clear at n=28); the policy swap does not move the verdicts.
    assert code == 1, output
    assert json.loads(output)["overall"] == "FAIL"

    # launch.json records the declared policy.
    launch = json.loads((out_dir / "launch.json").read_text())
    assert launch["compaction_policy"] == "lazy"

    # The compaction evidence artifact: policy, idle-batch window, ordering
    # invariant, trigger attribution cross-checked against the ledger.
    compaction = json.loads((out_dir / "lifecycle" / "compaction.json").read_text())
    assert compaction["policy"] == "lazy"
    assert compaction["idle_batch_window"]["trigger"] == "idle_batch"
    assert compaction["idle_batch_window"]["now"] == QUERY_AT
    assert compaction["ordering_invariant"]["holds"] is True
    assert compaction["attribution_complete"] is True
    triggers = compaction["trigger_attribution"]["triggers"]
    maintenance = json.loads(
        (out_dir / "lifecycle" / "final-pre-close.json").read_text())["maintenance"]
    assert (triggers["aging_threshold"]["calls"] + triggers["idle_batch"]["calls"]
            == maintenance["summarizer_calls"]
            == compaction["ledger_summarizer_calls"])
    assert triggers["ingest"]["calls"] == 0
    assert (out_dir / "lifecycle" / "idle-batch.json").is_file()

    # SHA256SUMS covers the new evidence file.
    sums = (out_dir / "SHA256SUMS.txt").read_text()
    assert "lifecycle/compaction.json" in sums
