"""M11 wave-2 adapter integration proofs: gating, router, drill-down, outcome loop, economics.

Each test maps to a charter repair track and its audit probe:
  F1  scratch-leak / failed-outcome gating is the default; opt-ins are explicit
  F5  degraded lattice results fail over to a configured RAG store only
  F6  terminal episode outcomes write back as gated, provenance-carrying records
  F7  router route() decision drives threshold/top_k/kinds and the token budget
      binds the returned context (the audit's 300-requested/370-returned case)
  F8  the retrieval report carries a cost ledger; unknown usage stays None
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from daystrom_dml import utils
from daystrom_dml.agent_schema import MemoryOutcome
from daystrom_dml.dml_adapter import DMLAdapter
from daystrom_dml.multi_rag import MultiRAGStore, RAGBackendDescriptor
from daystrom_dml.services.episode_outcomes import build_terminal, outcome_memory_payload
from daystrom_dml.summarizer import DummySummarizer
from test_agent_episode_contract import ANSWER, final_events, verdict


class _FixedEmbedder:
    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        vector[sum(text.encode("utf-8")) % self.dim] = 1.0
        return vector


class _FakeBackend:
    def __init__(self) -> None:
        self.calls = 0

    def add_document(self, text, embedding, tokens, meta=None) -> None:
        return

    def clear(self) -> None:
        return

    def retrieve(self, embedding, *, top_k):
        self.calls += 1
        return [
            {"text": "archive drill-down detail", "tokens": 5, "meta": {"source": "archive"}}
        ]


def _attach_fake_rag(adapter) -> _FakeBackend:
    backend = _FakeBackend()
    adapter.rag_store = MultiRAGStore(
        adapter.embedder,
        backends=[
            RAGBackendDescriptor(
                identifier="fake-archive",
                label="Fake archive",
                description="test backend",
                factory=lambda: backend,
            )
        ],
    )
    return backend


def _adapter(tmp_path, *, router=None, persistence=True, extra=None) -> DMLAdapter:
    config = {
        "model_name": "dummy",
        "embedding_model": None,
        "storage_dir": str(tmp_path),
        "theta_merge": 2.0,
        "metrics_enabled": False,
        "dpm": {"enable": False, "include_in_context": False},
        "persistence": {"enable": persistence, "path": "dml_state.jsonl", "interval_sec": 0},
        "agentic_mode": {"enabled": True},
        # F5 drill-down is fail-closed: these lattice tests exercise the
        # lattice, not the RAG archive. The shipped default config.yaml enables
        # a persistent faiss backend, so when faiss is installed it would
        # auto-create one and make "no backends configured" false. Disable it
        # explicitly so the fail-closed path is tested regardless of faiss.
        "rag_store": {"enable": False},
    }
    if router is not None:
        config["router"] = router
    config.update(extra or {})
    return DMLAdapter(
        config_overrides=config,
        embedder=_FixedEmbedder(),
        summarizer=DummySummarizer(),
        start_aging_loop=False,
    )


def _provenance(task_id="task-1", episode_id="episode-1"):
    return {
        "task_id": task_id,
        "step_id": "step-1",
        "episode_id": episode_id,
        "timestamp": time.time(),
    }


def _ingest_action(adapter, text, *, outcome="success", task_id="task-1", episode_id="episode-1"):
    return adapter.ingest_agentic(
        text,
        "action",
        {
            "phase": "execute",
            "tool": "docker",
            "outcome": outcome,
            "provenance": _provenance(task_id=task_id, episode_id=episode_id),
        },
    )


def _text_for_index(index: int, dim: int = 8, base: str = "memory note ") -> str:
    text = base
    while sum(text.encode("utf-8")) % dim != index % dim:
        text += "a"
    return text


# ---------------------------------------------------------------------------
# F1 — retrieval gating on promotion state
# ---------------------------------------------------------------------------

def test_scratch_leak_impossible_by_default(tmp_path):
    adapter = _adapter(tmp_path)
    try:
        write = _ingest_action(adapter, "Deployed payments API container to production")
        assert write["accepted"] and write["promotion_state"] == "scratch"

        report = adapter.retrieve_context("payments API deployment", kinds=["action"])
        assert report["items"] == []
        assert str(write["memory_id"]) in report["promotion_gate"]["gated_ids"]
        assert "payments" not in report["raw_context"].lower()

        # Operator inspection opt-in exposes the scratch record explicitly.
        inspection = adapter.retrieve_context(
            "payments API deployment", kinds=["action"], include_scratch=True
        )
        assert [item["id"] for item in inspection["items"]] == [str(write["memory_id"])]
        assert inspection["promotion_gate"]["include_scratch"] is True
    finally:
        adapter.close(persist=False)


def test_failed_outcome_excluded_by_default(tmp_path):
    adapter = _adapter(tmp_path)
    try:
        failed = _ingest_action(adapter, "Deployment failed with crash loop", outcome="fail")
        assert failed["accepted"]

        # Scratch + failed: either flag alone is not enough.
        scratch_only = adapter.retrieve_context(
            "deployment", kinds=["action"], include_scratch=True
        )
        assert scratch_only["items"] == []
        failed_only = adapter.retrieve_context(
            "deployment", kinds=["action"], include_failed=True
        )
        assert failed_only["items"] == []

        both = adapter.retrieve_context(
            "deployment", kinds=["action"], include_scratch=True, include_failed=True
        )
        assert [item["id"] for item in both["items"]] == [str(failed["memory_id"])]

        # Untracked plain-ingest records with an explicit failed outcome are
        # also excluded by default; the pipeline never governed them, so
        # include_failed alone restores them.
        adapter.ingest("legacy record marked as failed", meta={"outcome": "fail", "kind": "note"})
        legacy = adapter.retrieve_context("legacy record", kinds=["note"])
        assert all(item["meta"].get("outcome") != "fail" for item in legacy["items"])
        legacy_opted_in = adapter.retrieve_context(
            "legacy record", kinds=["note"], include_failed=True
        )
        assert any(item["meta"].get("outcome") == "fail" for item in legacy_opted_in["items"])
    finally:
        adapter.close(persist=False)


def test_verified_promotion_makes_record_retrievable(tmp_path):
    adapter = _adapter(tmp_path)
    try:
        write = _ingest_action(adapter, "Verified deployment recipe for payments API")
        entry = next(
            entry for entry in adapter.agentic_promotion.scratch.entries
            if entry.id == write["memory_id"]
        )
        assert adapter.agentic_promotion.promote_to_verified(entry)

        report = adapter.retrieve_context("payments API deployment", kinds=["action"])
        assert [item["id"] for item in report["items"]] == [str(write["memory_id"])]
        assert report["promotion_gate"]["gated_ids"] == []
    finally:
        adapter.close(persist=False)


def test_promotion_gating_survives_restart(tmp_path):
    adapter = _adapter(tmp_path)
    verified = _ingest_action(adapter, "Restart persistence verified recipe")
    scratch = _ingest_action(adapter, "Restart persistence scratch attempt", task_id="task-2", episode_id="episode-2")
    entry = next(
        entry for entry in adapter.agentic_promotion.scratch.entries
        if entry.id == verified["memory_id"]
    )
    assert adapter.agentic_promotion.promote_to_verified(entry)
    adapter.close()

    reopened = _adapter(tmp_path)
    try:
        assert reopened.agentic_promotion.promotion_state(verified["memory_id"]) == "verified"
        assert reopened.agentic_promotion.promotion_state(scratch["memory_id"]) == "scratch"

        report = reopened.retrieve_context("Restart persistence", kinds=["action"])
        returned = {item["id"] for item in report["items"]}
        assert str(verified["memory_id"]) in returned
        assert str(scratch["memory_id"]) not in returned
        assert str(scratch["memory_id"]) in report["promotion_gate"]["gated_ids"]
    finally:
        reopened.close(persist=False)


# ---------------------------------------------------------------------------
# F7 — router decision applied end-to-end, budget enforced
# ---------------------------------------------------------------------------

def test_router_budget_binds_returned_context(tmp_path):
    # The audit case: a coding/devops prompt under the plan phase routed to a
    # profile with token_budget=300 and top_k=12; the old path capped top_k at
    # 10 but ignored the budget and returned 370 tokens. Now the budget binds
    # the returned context and the report shows both the requested decision
    # values and the enforced result.
    adapter = _adapter(tmp_path, router={"enabled": True, "profile": "chat"},
                       extra={"token_budget": 1200, "dml_context_max_items": 10,
                              "dml_context_summary_chars": 320})
    try:
        for index in range(12):
            adapter.ingest(
                f"chat note {index}: " + ("detail " * 60),
                meta={"kind": "note", "source": f"note:{index}"},
            )

        report = adapter.retrieve_context("chat status please", phase="plan")
        decision = report["router_decision"]
        assert decision["api"] == "route" and decision["applied"] is True
        assert decision["profile"] == "chat"
        assert decision["phase"] == "plan"
        assert decision["overrides"]["token_budget"] == 300
        assert decision["overrides"]["top_k"] == 12  # plan modifier request
        assert report["top_k"] == 10  # explicit resolution: global cap wins

        budget = report["budget"]
        assert budget["budget"] == 300
        assert budget["original_tokens"] > 300  # compaction alone would have served more
        assert budget["truncated"] is True
        assert budget["dropped_tokens"] == budget["original_tokens"] - budget["returned_tokens"]
        assert budget["returned_tokens"] <= 300
        assert report["context_tokens"] <= 300
        assert utils.estimate_tokens(report["raw_context"]) <= 300
    finally:
        adapter.close(persist=False)


def test_router_threshold_passed_through_without_mutating_store(tmp_path, monkeypatch):
    adapter = _adapter(tmp_path, router={"enabled": True, "profile": "research"})
    try:
        adapter.ingest(_text_for_index(1), meta={"kind": "note", "source": "note"})
        seen = []
        original = adapter.store.retrieve_filtered
        configured = adapter.store.similarity_threshold

        def spy(*args, **kwargs):
            seen.append(kwargs.get("similarity_threshold"))
            return original(*args, **kwargs)

        monkeypatch.setattr(adapter.store, "retrieve_filtered", spy)
        adapter.retrieve_context("research literature survey", tenant_id="tenant")
        # F7: the research profile's threshold is passed through per-call...
        assert seen and seen[0] == pytest.approx(0.5)
        # ...and the store's configured threshold is never mutated (race-free).
        assert adapter.store.similarity_threshold == configured
    finally:
        adapter.close(persist=False)


def test_router_disabled_records_bypass_without_applying(tmp_path):
    adapter = _adapter(tmp_path, router={"enabled": False, "profile": "chat"})
    try:
        adapter.ingest("unrouted note " + "detail " * 60, meta={"kind": "note", "source": "n"})
        report = adapter.retrieve_context("unrouted note")
        decision = report["router_decision"]
        assert decision["applied"] is False and decision["enabled"] is False
        # No budget enforcement when the router is disabled.
        assert report["budget"]["budget"] is None
        assert report["budget"]["truncated"] is False
    finally:
        adapter.close(persist=False)


# ---------------------------------------------------------------------------
# F5 — RAG drill-down on degraded lattice results
# ---------------------------------------------------------------------------

def test_drilldown_fires_on_empty_post_gating_result(tmp_path):
    adapter = _adapter(tmp_path)
    backend = _attach_fake_rag(adapter)
    try:
        _ingest_action(adapter, "Scratch record that will be gated out")
        report = adapter.retrieve_context("deployment", kinds=["action"])
        assert report["items"] == []  # gated
        drilldown = report["drilldown"]
        assert drilldown is not None
        assert drilldown["failover_reason"] == "empty_result"
        assert drilldown["backend_used"] == "fake-archive"
        assert drilldown["records"] and drilldown["degraded"] is False
        assert backend.calls == 1
        assert report["cost"]["read"]["drilldown_tokens"] == 5
    finally:
        adapter.close(persist=False)


def test_drilldown_fires_on_low_fidelity_result(tmp_path):
    adapter = _adapter(tmp_path)
    backend = _attach_fake_rag(adapter)
    try:
        adapter.ingest("fading note about deployments", meta={"kind": "note", "source": "n"})
        item = adapter.store.items()[0]
        item.fidelity = 0.01
        report = adapter.retrieve_context("deployments", kinds=["note"])
        assert report["items"]  # the degraded record itself is still served
        assert report["drilldown"] is not None
        assert report["drilldown"]["failover_reason"] == "low_fidelity:0.01"
        assert backend.calls == 1
    finally:
        adapter.close(persist=False)


def test_drilldown_fail_closed_without_configured_store_and_silent_when_healthy(tmp_path):
    # No backends configured: no drill-down, no behavior change.
    adapter = _adapter(tmp_path)
    try:
        empty = adapter.retrieve_context("nothing stored", kinds=["action"])
        assert empty["drilldown"] is None
    finally:
        adapter.close(persist=False)

    # Healthy high-fidelity result with a configured store: zero backend calls.
    healthy = _adapter(tmp_path / "healthy")
    backend = _attach_fake_rag(healthy)
    try:
        healthy.ingest("healthy note", meta={"kind": "note", "source": "n"})
        report = healthy.retrieve_context("healthy note", kinds=["note"])
        assert report["items"]
        assert report["drilldown"] is None
        assert backend.calls == 0
    finally:
        healthy.close(persist=False)


# ---------------------------------------------------------------------------
# F6 — outcome loop closure
# ---------------------------------------------------------------------------

def test_outcome_writeback_lands_gated_and_is_retrievable_post_promotion(tmp_path):
    adapter = _adapter(tmp_path)
    try:
        events = final_events(task_id="task-a")
        terminal = build_terminal(
            events, verdict(True), status="completed",
            latency_ms=8, retrieval_ms=0, answer=ANSWER,
        )
        result = adapter.record_outcome(terminal)
        assert result["accepted"] is True
        assert result["promotion_state"] == "scratch"
        assert result["outcome"] == MemoryOutcome.SUCCESS.value
        assert result["task_id"] == "task-a"
        assert result["episode_id"] == "episode"

        stored = next(item for item in adapter.store.items() if item.id == result["memory_id"])
        provenance = stored.meta["provenance"]
        assert provenance["task_id"] == "task-a"
        assert provenance["episode_id"] == "episode"
        assert stored.meta["outcome"] == "success"
        assert stored.meta["evidence_digest"] == terminal["evidence_digest"]

        # Gated out of default retrieval until verification promotes it.
        gated = adapter.retrieve_context("task-a terminal outcome", kinds=["observation"])
        assert all(item["id"] != str(result["memory_id"]) for item in gated["items"])

        entry = next(
            entry for entry in adapter.agentic_promotion.scratch.entries
            if entry.id == result["memory_id"]
        )
        assert adapter.agentic_promotion.promote_to_verified(entry)
        report = adapter.retrieve_context("task-a terminal outcome", kinds=["observation"])
        assert any(item["id"] == str(result["memory_id"]) for item in report["items"])
    finally:
        adapter.close(persist=False)


def test_outcome_writeback_typing_and_unknown_usage(tmp_path):
    events = final_events(task_id="task-b")
    failed = build_terminal(
        events, verdict(False, measured=True), status="runner_error",
        latency_ms=10, retrieval_ms=None, usage_unknown=True,
    )
    payload = outcome_memory_payload(failed)
    assert payload["meta"]["outcome"] == "fail"
    assert payload["meta"]["input_tokens"] is None  # unknown stays None
    assert payload["meta"]["output_tokens"] is None
    with pytest.raises(Exception):
        outcome_memory_payload(failed, outcome="exploded")

    adapter = _adapter(tmp_path)
    try:
        result = adapter.record_outcome(failed)
        assert result["accepted"] is True
        assert result["outcome"] == "fail"
        # Failed outcomes stay gated even from verified promotion.
        entry = next(
            entry for entry in adapter.agentic_promotion.scratch.entries
            if entry.id == result["memory_id"]
        )
        assert adapter.agentic_promotion.promote_to_verified(entry) is False
        assert adapter.agentic_promotion.last_rejection is not None
        report = adapter.retrieve_context(
            "task-b terminal outcome", kinds=["observation"], include_scratch=True
        )
        assert all(item["id"] != str(result["memory_id"]) for item in report["items"])
    finally:
        adapter.close(persist=False)


# ---------------------------------------------------------------------------
# F8 — cost ledger in the retrieval report
# ---------------------------------------------------------------------------

def test_retrieval_report_carries_cost_ledger(tmp_path):
    adapter = _adapter(tmp_path)
    try:
        adapter.ingest("first ledger note", meta={"kind": "note", "source": "a"})
        adapter.ingest("second ledger note", meta={"kind": "note", "source": "b"})

        report = adapter.retrieve_context("ledger note", kinds=["note"])
        cost = report["cost"]
        assert cost["schema_version"] == "dml-cost-ledger-v1"

        read = cost["read"]
        assert read["served_tokens"] == report["context_tokens"]
        assert read["record_tokens"] > 0 and read["gist_tokens"] == 0
        assert read["drilldown_tokens"] is None
        assert read["token_counts_estimated"] is True

        # Write-side compaction: DummySummarizer reports no usage, so call
        # counts are exact but token totals are unknown (None, never zero).
        write = cost["write"]
        assert write["summarizer_calls"] >= 2
        assert write["unknown_usage_calls"] == write["summarizer_calls"]
        assert write["input_tokens"] is None and write["output_tokens"] is None

        # No maintenance has run: exact zero, not fabricated.
        maintenance = cost["maintenance"]
        assert maintenance["summarizer_calls"] == 0
        assert maintenance["input_tokens"] == 0 and maintenance["output_tokens"] == 0
    finally:
        adapter.close(persist=False)


def test_maintenance_tokens_metered_through_aging(tmp_path):
    adapter = _adapter(tmp_path, extra={"tau_s": 0.9})
    try:
        adapter.ingest("aging candidate note", meta={"kind": "note", "source": "old"})
        item = adapter.store.items()[0]
        # Mid-decay state: fidelity below tau_s but level below K, so the
        # decay pass abstracts the node (deep-decayed nodes sit at level K
        # and are never re-abstracted by design).
        item.fidelity = 0.5

        adapter._run_aging()

        report = adapter.retrieve_context("aging candidate", kinds=["note"])
        maintenance = report["cost"]["maintenance"]
        assert maintenance["summarizer_calls"] >= 1
        assert maintenance["unknown_usage_calls"] == maintenance["summarizer_calls"]
        assert maintenance["input_tokens"] is None  # unknown, never hardcoded zero

        # The aged gist is what gets served, and the read split shows it.
        assert report["serving"]["served_gist"] is True
        assert report["cost"]["read"]["gist_tokens"] > 0
    finally:
        adapter.close(persist=False)


def test_gated_scratch_does_not_shadow_verified_slot(tmp_path):
    # C1 (shadowing): a gated scratch record that would rank first must not
    # consume the top-k slot — gating runs before truncation, so the verified
    # record below it is re-filled instead of the result collapsing to [].
    adapter = _adapter(tmp_path)
    try:
        scratch = _ingest_action(adapter, "payments API docker deployment",
                                 task_id="t-scratch", episode_id="e-scratch")
        verified = _ingest_action(adapter, "payments API docker deployment",
                                  task_id="t-verified", episode_id="e-verified")
        entry = next(
            entry for entry in adapter.agentic_promotion.scratch.entries
            if entry.id == verified["memory_id"]
        )
        assert adapter.agentic_promotion.promote_to_verified(entry)

        report = adapter.retrieve_context("payments API docker deployment",
                                          kinds=["action"], top_k=1)
        assert [item["id"] for item in report["items"]] == [str(verified["memory_id"])]
        assert str(scratch["memory_id"]) in report["promotion_gate"]["gated_ids"]
        assert report["top_k"] == 1
    finally:
        adapter.close(persist=False)


def test_stale_gist_never_surfaces_through_literal_path(tmp_path):
    # C2 (stale literal): after a corrected source invalidates its derived gist,
    # the gist remains in store.items() but must not surface through the
    # adapter's literal (or semantic) retrieval path.
    adapter = _adapter(tmp_path, extra={"tau_s": 0.9})
    try:
        adapter.ingest("unique source text " * 40, meta={"kind": "note", "source": "n"})
        src = adapter.store.items()[0]
        src.fidelity = 0.4  # force abstraction on the next pass
        adapter.run_aging(now=src.timestamp + 12 * 3600)
        gist = adapter.store.items()[0]
        assert gist.id != src.id

        assert adapter.store.correct_node(
            src.id, text="corrected text now",
            embedding=adapter._embed_query("corrected text now"),
        )
        assert adapter.store._derived_summary_stale(gist)
        # The store still holds the stale gist, so a literal match was possible.
        assert any(item.id == gist.id for item in adapter.store.items())

        report = adapter.retrieve_context("unique source text", kinds=["note"])
        assert all(item["id"] != str(gist.id) for item in report["items"])
    finally:
        adapter.close(persist=False)


def test_run_aging_accepts_injected_clock_without_wall_time(tmp_path):
    # F8 (clock injection): a simulated timestamp drives aging through the
    # maintenance metering path, so long-horizon workloads can advance weeks in
    # milliseconds without wall-clock.
    adapter = _adapter(tmp_path, extra={"tau_s": 0.9})
    try:
        adapter.ingest("clock-injectable aging candidate",
                       meta={"kind": "note", "source": "n"})
        item = adapter.store.items()[0]
        item.fidelity = 0.5  # drive abstraction on the next pass
        sim_time = item.timestamp + 24 * 3600  # one simulated day, instantly

        adapter.run_aging(now=sim_time)

        aged = adapter.store.items()[0]
        assert aged.meta.get("_aged_at") == sim_time
        assert aged.level >= 1  # abstraction advanced under injected time

        report = adapter.retrieve_context("clock-injectable aging candidate", kinds=["note"])
        assert report["cost"]["maintenance"]["summarizer_calls"] >= 1
    finally:
        adapter.close(persist=False)
