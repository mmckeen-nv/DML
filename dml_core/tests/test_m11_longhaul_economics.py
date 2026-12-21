"""M11 long-horizon runner lifecycle-economics proofs (M12 metering wiring).

Asserts the write-side metering added on top of the M11 gate instrument:
the metering-wired runner produces the M12 lifecycle ledger; consumer-usage
tokens stay ``None`` while the lexical summarizer reports nothing; the
estimator-derived write/maintenance tokens are declared with their method;
the five gate measurements are unchanged by the wiring; and attribution
fails closed rather than guessing.
"""

from __future__ import annotations

import json

import pytest

from daystrom_dml import utils
from daystrom_dml.services import m12_metering
from daystrom_dml.summarizer import DummySummarizer
from scripts.m11_longhaul import runner

from test_m11_longhaul_runner import _mini_workload  # noqa: E402  (pytest path)


@pytest.fixture()
def run_once(tmp_path):
    directory = tmp_path / "workload"
    manifest = _mini_workload(directory)
    out = tmp_path / "run"
    summary = runner.run(directory, out, seed=0)
    rows = [json.loads(line) for line in (out / "answers.jsonl").read_text().splitlines()]
    return {"workload": directory, "manifest": manifest, "out": out,
            "summary": summary, "rows": rows}


def test_metering_wired_runner_produces_ledger(run_once):
    economics = run_once["summary"]["lifecycle_economics"]
    ledger = economics["consumer_reported"]["lattice"]
    assert ledger["schema_version"] == m12_metering.LEDGER_SCHEMA
    # Aging ran on the mini workload: abstraction summarization is metered.
    assert ledger["maintenance"]["summarizer_calls"] >= 1
    # The estimator view mirrors the exact call counts and carries tokens.
    estimated = economics["estimator_derived"]["lattice"]
    total_calls = sum(estimated[bucket]["summarizer_calls"]
                      for bucket in ("write", "maintenance"))
    ledger_calls = sum(ledger[bucket]["summarizer_calls"]
                       for bucket in ("write", "maintenance"))
    assert total_calls == ledger_calls >= 1
    assert estimated["maintenance"]["input_tokens"] > 0
    assert estimated["maintenance"]["total_tokens"] == (
        estimated["maintenance"]["input_tokens"]
        + estimated["maintenance"]["output_tokens"])
    # Method is declared, and phase attribution is recorded.
    assert economics["estimator_derived"]["method"] == (
        runner.EstimatorUsageSummarizer.ESTIMATOR_METHOD)
    assert economics["estimator_derived"]["token_counts_estimated"] is True
    assert [phase["phase"] for phase in economics["phases"]] == [
        "000-constructed..001-ingested",
        "001-ingested..002-aged",
        "002-aged..003-queries-complete",
    ]
    # No phase touched both buckets, and the query phase made no calls.
    assert all(phase["attributed_bucket"] in (None, "write", "maintenance")
               for phase in economics["phases"])
    query_phase = economics["phases"][-1]
    assert query_phase["estimated_tokens"]["summarizer_calls"] == 0
    assert query_phase["attributed_bucket"] is None


def test_unknown_usage_stays_none(run_once):
    economics = run_once["summary"]["lifecycle_economics"]
    ledger = economics["consumer_reported"]["lattice"]
    maintenance = ledger["maintenance"]
    assert maintenance["unknown_usage_calls"] == maintenance["summarizer_calls"] >= 1
    assert maintenance["input_tokens"] is None
    assert maintenance["output_tokens"] is None
    # The estimator measurement is never folded into the consumer ledger.
    assert maintenance["known_input_tokens"] == maintenance["known_output_tokens"] == 0
    # The write bucket is an exact architectural zero on the mini workload
    # (receipted no_merge ingestion performs no write-time compaction).
    write = ledger["write"]
    assert write["summarizer_calls"] == write["unknown_usage_calls"] == 0
    assert write["input_tokens"] == write["output_tokens"] == 0
    # RAG has no summarizer: exact architectural zeroes, not None.
    rag = economics["consumer_reported"]["rag"]
    assert rag == m12_metering.zero_lifecycle_cost_ledger()
    assert economics["estimator_derived"]["rag"]["write"]["total_tokens"] == 0
    # The net ledger mixes no consumer values: lattice read stays known.
    net = economics["net"]
    assert net["token_counts_estimated"] is True
    assert net["lattice"]["read"]["input_tokens"] is not None
    assert net["lattice"]["write_maintenance_tokens"] == (
        economics["estimator_derived"]["lattice"]["write"]["total_tokens"]
        + economics["estimator_derived"]["lattice"]["maintenance"]["total_tokens"])
    assert net["lattice"]["lifecycle_total_tokens"] == (
        net["lattice"]["read"]["input_tokens"] + net["lattice"]["read"]["output_tokens"]
        + net["lattice"]["write_maintenance_tokens"])
    assert net["rag"]["write_maintenance_tokens"] == 0


def test_five_measurements_unchanged_by_metering(run_once, tmp_path, monkeypatch):
    """The wiring measures; it must not perturb the gate's five measurements."""

    class _CallCountOnlyProbe(DummySummarizer):
        """Pre-wiring behavior: same text path, calls counted, tokens zeroed."""

        ESTIMATOR_METHOD = runner.EstimatorUsageSummarizer.ESTIMATOR_METHOD

        def __init__(self, inner=None) -> None:
            self._calls = 0

        def summarize(self, text: str, max_len: int = 128) -> str:
            self._calls += 1
            return super().summarize(text, max_len=max_len)

        def cumulative(self) -> dict:
            return {"summarizer_calls": self._calls,
                    "input_tokens": 0, "output_tokens": 0}

    out_b = tmp_path / "run-plain"
    monkeypatch.setattr(runner, "EstimatorUsageSummarizer", _CallCountOnlyProbe)
    plain_summary = runner.run(run_once["workload"], out_b, seed=0)
    plain_rows = (out_b / "answers.jsonl").read_bytes()
    assert plain_summary["measurements"] == run_once["summary"]["measurements"]
    assert plain_rows == (run_once["out"] / "answers.jsonl").read_bytes()


def test_lifecycle_economics_deterministic(run_once, tmp_path):
    out_b = tmp_path / "run-b"
    summary_b = runner.run(run_once["workload"], out_b, seed=0)
    assert summary_b["lifecycle_economics"] == run_once["summary"]["lifecycle_economics"]
    assert (out_b / "answers.jsonl").read_bytes() == (
        run_once["out"] / "answers.jsonl").read_bytes()
    assert (out_b / "summary.json").read_bytes() == (
        run_once["out"] / "summary.json").read_bytes()


# ---------------------------------------------------------------------------
# EstimatorUsageSummarizer unit proofs.
# ---------------------------------------------------------------------------

def test_estimator_probe_counts_deterministic_tokens():
    probe = runner.EstimatorUsageSummarizer(DummySummarizer())
    before = probe.cumulative()
    assert before == {"summarizer_calls": 0, "input_tokens": 0, "output_tokens": 0}
    text = "a" * 200  # over the default max_len: the dummy truncates
    result = probe.summarize(text)
    assert result == DummySummarizer().summarize(text)
    after = probe.cumulative()
    assert after == {
        "summarizer_calls": 1,
        "input_tokens": utils.estimate_tokens(text),
        "output_tokens": utils.estimate_tokens(result),
    }
    # Snapshots are detached: mutating one cannot perturb the counters.
    after["summarizer_calls"] = 999
    assert probe.cumulative()["summarizer_calls"] == 1


def test_estimator_probe_never_exposes_consumer_usage():
    probe = runner.EstimatorUsageSummarizer(DummySummarizer())
    probe.summarize("some text to summarize")
    # No last_usage attribute: the adapter's _MeteringSummarizer must keep
    # recording these calls as unknown-usage, never as consumer-reported.
    assert getattr(probe, "last_usage", None) is None
    runner_attr = getattr(probe, "runner", None)
    assert getattr(runner_attr, "last_usage", None) is None


def test_estimator_probe_does_not_count_failures():
    class _Failing(DummySummarizer):
        def summarize(self, text: str, max_len: int = 128) -> str:
            raise RuntimeError("station unreachable")

    probe = runner.EstimatorUsageSummarizer(_Failing())
    with pytest.raises(RuntimeError):
        probe.summarize("text")
    assert probe.cumulative() == {"summarizer_calls": 0,
                                  "input_tokens": 0, "output_tokens": 0}


# ---------------------------------------------------------------------------
# Fail-closed attribution proofs (synthetic checkpoints, no workload).
# ---------------------------------------------------------------------------

def _checkpoint(ledger_write_calls: int, ledger_maint_calls: int, est_calls: int):
    ledger = m12_metering.zero_lifecycle_cost_ledger()
    ledger["write"]["summarizer_calls"] = ledger_write_calls
    ledger["maintenance"]["summarizer_calls"] = ledger_maint_calls
    estimator = {"summarizer_calls": est_calls,
                 "input_tokens": 10 * est_calls, "output_tokens": est_calls}
    # M15 Track A: the tiered compactor's per-bucket counters. Synthetic
    # checkpoints model a model-only compactor (no extractive calls), so the
    # model-call delta equals the ledger call delta per bucket.
    compactor = {
        "write": {"extractive_calls": 0, "model_calls": ledger_write_calls},
        "maintenance": {"extractive_calls": 0, "model_calls": ledger_maint_calls},
    }
    return ("checkpoint", ledger, estimator, compactor)


def test_phase_attribution_assigns_single_active_bucket():
    checkpoints = [_checkpoint(0, 0, 0), _checkpoint(0, 3, 3)]
    result = runner._phase_economics(checkpoints)
    assert result["phases"][0]["attributed_bucket"] == "maintenance"
    assert result["estimated"]["maintenance"] == {
        "summarizer_calls": 3, "input_tokens": 30, "output_tokens": 3,
        "total_tokens": 33}
    assert result["estimated"]["write"]["summarizer_calls"] == 0


def test_phase_attribution_refuses_ambiguous_phase():
    checkpoints = [_checkpoint(0, 0, 0), _checkpoint(1, 1, 2)]
    with pytest.raises(runner.RunnerError, match="both ledger buckets"):
        runner._phase_economics(checkpoints)


def test_phase_attribution_refuses_call_count_divergence():
    checkpoints = [_checkpoint(0, 0, 0), _checkpoint(0, 2, 3)]
    with pytest.raises(runner.RunnerError, match="divergence"):
        runner._phase_economics(checkpoints)
