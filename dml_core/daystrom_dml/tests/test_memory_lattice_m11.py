from __future__ import annotations

import copy
import json
import random

import numpy as np
import pytest

from daystrom_dml.memory_store import MemoryStore
from daystrom_dml.services.scoped_retrieval import serving_level_report
from daystrom_dml.summarizer import Summarizer


class CountingSummarizer(Summarizer):
    def __init__(self) -> None:
        self.calls = 0

    def summarize(self, text: str, max_len: int = 128) -> str:
        self.calls += 1
        return f"gist: {text[: max(1, max_len - 6)]}"


def make_store(summarizer: Summarizer | None = None, **overrides) -> MemoryStore:
    settings = dict(
        summarizer=summarizer or CountingSummarizer(),
        beta_a=0.08,
        beta_r=0.2,
        eta=0.0,
        gamma=0.02,
        kappa=0.5,
        tau_s=0.95,
        theta_merge=2.0,
        K=4,
        capacity=100,
        start_aging_loop=False,
        similarity_threshold=-1.0,
    )
    settings.update(overrides)
    return MemoryStore(**settings)


def scoped_meta(index: int = 0) -> dict:
    return {
        "tenant_id": "tenant",
        "client_id": "client",
        "session_id": "session",
        "instance_id": "instance",
        "thread_id": "thread",
        "project_id": "project",
        "relationship_id": "relationship",
        "kind": "observation",
        "phase": "execute",
        "source_trust": "trusted",
        "memory_state": "active",
        "source": f"event-{index}",
        "provenance": {"event_id": f"event-{index}", "revision": 1},
        "expires_at": 10_000_000_000.0,
        "no_merge": True,
    }


def test_memory_aging_properties_are_monotone_and_preserve_authority() -> None:
    for seed in range(8):
        rng = random.Random(seed)
        store = make_store()
        vector = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        originals = {}
        for index in range(3):
            item, _ = store.ingest(
                f"Detailed event {index} " + ("payload " * 80),
                vector,
                meta=scoped_meta(index),
            )
            originals[item.id] = copy.deepcopy(item.meta)

        now = max(item.timestamp for item in store.items())
        previous_active_count = len(store.items())
        for _ in range(8):
            now += rng.choice([0.0, 1.0, 24.0, 168.0]) * 3600.0
            before = copy.deepcopy(store.export_state())
            store.decay_step(now=now)
            after = store.export_state()
            before_lineage = {record["id"]: record for record in before["lineage"]}
            after_lineage = {record["id"]: record for record in after["lineage"]}

            for ident, old in before_lineage.items():
                new = after_lineage[ident]
                assert new["fidelity"] <= old["fidelity"] + 1e-9
                assert new["level"] >= old["level"]
                assert new["timestamp"] == old["timestamp"]

            active = after["items"]
            assert len(active) == previous_active_count
            assert len({record["id"] for record in active}) == len(active)
            assert all(not record["meta"].get("abstracted") for record in active)
            for record in active:
                if record["level"] == 0:
                    continue
                source_id = record["meta"]["abstracted_from"]
                source = after_lineage[source_id]
                original = originals[source_id] if source_id in originals else source["meta"]
                for key in (
                    "tenant_id", "client_id", "session_id", "instance_id",
                    "thread_id", "project_id", "relationship_id", "kind",
                    "phase", "source_trust", "source", "provenance", "expires_at",
                ):
                    assert record["meta"][key] == original[key]
                assert record["meta"]["source_digests"]
                assert record["summary_of"]


def test_memory_same_time_aging_is_byte_identical_without_model_work() -> None:
    summarizer = CountingSummarizer()
    store = make_store(summarizer)
    vector = np.ones(4, dtype=np.float32)
    item, _ = store.ingest("A detailed memory " * 50, vector, meta=scoped_meta())
    now = item.timestamp + 14 * 24 * 3600

    store.decay_step(now=now)
    frozen = json.dumps(store.export_state(), sort_keys=True)
    calls = summarizer.calls
    store.decay_step(now=now)

    assert json.dumps(store.export_state(), sort_keys=True) == frozen
    assert summarizer.calls == calls


def test_memory_source_correction_invalidates_every_derived_summary() -> None:
    store = make_store()
    vector = np.ones(4, dtype=np.float32)
    source, _ = store.ingest("Original uncorrected fact " * 40, vector, meta=scoped_meta())
    store.decay_step(now=source.timestamp + 12 * 3600)
    first_gist = store.items()[0]
    store.decay_step(now=source.timestamp + 36 * 3600)
    ladder_gist = store.items()[0]
    assert ladder_gist.id != first_gist.id

    assert store.correct_node(source.id, text="Corrected current fact", embedding=vector)

    assert ladder_gist.cached_summary() == ""
    assert store.retrieve(vector, top_k=None) == []
    assert store.retrieve_filtered(
        vector,
        tenant_id="tenant",
        client_id="client",
        session_id="session",
        instance_id="instance",
        strict_scope=True,
        top_k=None,
    ) == []


# ---------------------------------------------------------------------------
# F3 — gist-first retrieval
# ---------------------------------------------------------------------------

def test_retrieval_serves_gist_first_with_lineage_drilldown() -> None:
    store = make_store()
    vector = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for index in range(4):
        store.ingest(
            f"Related incident detail {index} " + ("payload " * 60),
            vector,
            meta=scoped_meta(index),
        )
    now = max(item.timestamp for item in store.items()) + 6 * 3600
    store.decay_step(now=now)

    results = store.retrieve(vector, top_k=None)
    assert results
    # Aging replaced raw records in the active projection with their gists.
    assert all(item.level >= 1 for item in results)

    report = serving_level_report(results)
    assert report["served_gist"]
    assert report["max_level"] >= 1
    assert all(entry["level"] >= 1 for entry in report["items"])

    gist = results[0]
    sources = store.lineage_drilldown(
        gist.id,
        tenant_id="tenant",
        client_id="client",
        session_id="session",
        instance_id="instance",
    )
    assert [source.id for source in sources] == [
        source_id for source_id in gist.summary_of if source_id != gist.id
    ]
    assert any("Related incident detail" in source.text for source in sources)

    # The gist answer is cheaper than serving the full source records.
    gist_tokens = len(gist.cached_summary().split())
    full_tokens = sum(len(source.text.split()) for source in sources)
    assert 0 < gist_tokens < full_tokens

    # Drill-down fails closed outside the node's strict scope.
    assert store.lineage_drilldown(gist.id, tenant_id="other-tenant") == []


def test_aging_lineage_and_staleness_survive_export_import() -> None:
    store = make_store()
    vector = np.ones(4, dtype=np.float32)
    source, _ = store.ingest("Durable fact " * 40, vector, meta=scoped_meta())
    store.decay_step(now=source.timestamp + 12 * 3600)
    gist = store.items()[0]
    assert gist.id != source.id

    restored = make_store()
    restored.import_state(store.export_state())
    # Lineage resolves the exact source after a restart boundary.
    sources = restored.lineage_drilldown(gist.id)
    assert [item.id for item in sources] == [source.id]
    assert sources[0].text == source.text

    # A correction after the restore still invalidates the derived summary.
    assert restored.correct_node(source.id, text="Corrected durable fact", embedding=vector)
    assert restored.retrieve(vector, top_k=None) == []


def test_retrieval_level_is_load_bearing_in_ranking() -> None:
    store = make_store()
    vector = np.ones(4, dtype=np.float32)
    raw, _ = store.ingest("raw record", vector, meta=scoped_meta(0))
    gist, _ = store.ingest("gist record", vector, level=3, meta=scoped_meta(1))
    # Identical vectors, salience and fidelity; only the abstraction level
    # can break the tie, and it must favour the gist.
    assert store.retrieve(vector, top_k=1)[0].id == gist.id
    assert store.retrieve(vector, top_k=None)[0].id == gist.id
    report = serving_level_report(store.retrieve(vector, top_k=None))
    assert report["items"][0]["level"] == 3
    assert report["items"][0]["id"] == gist.id
    assert raw.id != gist.id


def test_level_weight_cannot_outrank_strong_current_record() -> None:
    # F3 (bounded): a stale high-level gist with weak similarity must NOT
    # outrank a current level-0 record with strong similarity. level_weight
    # stays load-bearing at similarity 1.0 (see the tie-breaking test above)
    # but its influence is capped by similarity, so level-first can never
    # become level-first regardless of semantic match.
    store = make_store()
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    raw_emb = np.array([0.9, np.sqrt(1 - 0.9**2), 0.0, 0.0], dtype=np.float32)
    gist_emb = np.array([0.5, np.sqrt(1 - 0.5**2), 0.0, 0.0], dtype=np.float32)
    raw, _ = store.ingest("current raw record", raw_emb, meta=scoped_meta(0))
    gist, _ = store.ingest("stale gist record", gist_emb, level=4, meta=scoped_meta(1))
    gist.fidelity = 0.1  # decayed/stale

    # The level bonus (0.25 * 4, uncapped = 1.0) would previously swamp the
    # raw record's 0.9 similarity; the similarity-scaled cap keeps the strong
    # current record on top.
    assert store.retrieve(query, top_k=1)[0].id == raw.id
    # And the ordering guarantee holds for the full ranking too.
    assert store.retrieve(query, top_k=None)[0].id == raw.id


# ---------------------------------------------------------------------------
# F4 — receipted merge semantics
# ---------------------------------------------------------------------------

RECEIPT_SCOPE = dict(
    tenant_id="tenant", client_id="client",
    session_id="session", instance_id="instance",
)
RECEIPT_IDENTITY = {
    "backend": "fixture", "revision": "revision-1", "model": None, "mode": "native",
}


def _append(journal, request, digest, key):
    from daystrom_dml.services.receipt_ingestion import append_receipted

    return append_receipted(
        journal,
        request=request,
        request_digest=digest,
        key=key,
        embed=lambda _text: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        capacity=10,
        embedding_space=lambda: copy.deepcopy(RECEIPT_IDENTITY),
        hydrate=lambda *_: None,
        degraded=lambda _: None,
    )


def _promote(journal, request, digest, key="merge", embed=None, embedding_space=None):
    from daystrom_dml.services.receipt_promotion import promote_receipted

    return promote_receipted(
        journal,
        request=request,
        request_digest=digest,
        key=key,
        embed=embed or (lambda _text: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)),
        embedding_space=embedding_space or (lambda: copy.deepcopy(RECEIPT_IDENTITY)),
        capacity=10,
        hydrate=lambda *_: None,
        degraded=lambda _: None,
    )


def _no_backend(*_args, **_kwargs):
    raise AssertionError("An acknowledged merge must not consult a backend")


def test_receipted_merge_creates_new_receipt_without_mutating_sources(tmp_path) -> None:
    from daystrom_dml.journal import JournalStateStore
    from daystrom_dml.services.receipt_ingestion import canonical_mergeable_request
    from daystrom_dml.services.receipt_lifecycle import memory_digest
    from daystrom_dml.services.receipt_promotion import canonical_promotion_request

    journal = JournalStateStore(tmp_path / "journal.sqlite3", receipt_mode=True)
    for index, text in enumerate(("Alpha incident fact one", "Alpha incident fact two")):
        request, digest = canonical_mergeable_request(
            text, meta={"source_trust": "trusted"}, **RECEIPT_SCOPE
        )
        assert request["schema_version"] == "dml-mergeable-append-request-v1"
        assert request["meta"]["no_merge"] is False
        _append(journal, request, digest, key=f"append-{index}")

    _, before = journal.read_snapshot()
    sources = list(before["items"])
    assert len(sources) == 2
    source_digests = {record["id"]: memory_digest(record) for record in sources}

    request, digest = canonical_promotion_request(
        sources=[
            {"memory_id": record["id"], "expected_memory_digest": source_digests[record["id"]]}
            for record in sources
        ],
        text="Merged gist of the alpha incident",
        reason="explicit receipted merge",
        **RECEIPT_SCOPE,
    )
    receipt = _promote(journal, request, digest)
    merged = receipt["result"]["memory"]
    assert merged["id"] > max(record["id"] for record in sources)
    assert merged["level"] == 1
    assert merged["summary_of"] == merged["children"] == [record["id"] for record in sources]
    assert merged["meta"]["no_merge"] is True
    proof = merged["meta"]["promotion_decision"]
    assert [binding["memory_digest"] for binding in proof["sources"]] == [
        source_digests[record["id"]] for record in sources
    ]

    # Merging never changes existing records: sources are byte-identical and
    # their full-record digests are stable across the merge commit.
    _, after = journal.read_snapshot()
    assert after["items"][:2] == before["items"]
    assert after["lineage"] == before["lineage"]
    assert {record["id"]: memory_digest(record) for record in after["items"][:2]} == source_digests

    # An exact retry replays the durable merge receipt without model work.
    replayed = _promote(
        JournalStateStore(journal.path), request, digest,
        embed=_no_backend, embedding_space=_no_backend,
    )
    assert replayed == receipt


def test_receipted_merge_stays_opt_in_for_default_appends(tmp_path) -> None:
    from daystrom_dml.journal import JournalStateStore
    from daystrom_dml.services.receipt_ingestion import canonical_request
    from daystrom_dml.services.receipt_lifecycle import (
        ReceiptLifecycleConflict,
        memory_digest,
    )
    from daystrom_dml.services.receipt_promotion import canonical_promotion_request

    journal = JournalStateStore(tmp_path / "journal.sqlite3", receipt_mode=True)
    for index, text in enumerate(("Default fact one", "Default fact two")):
        request, digest = canonical_request(
            text, meta={"source_trust": "trusted"}, **RECEIPT_SCOPE
        )
        assert request["meta"]["no_merge"] is True
        _append(journal, request, digest, key=f"append-{index}")

    _, payload = journal.read_snapshot()
    sources = list(payload["items"])
    request, digest = canonical_promotion_request(
        sources=[
            {"memory_id": record["id"], "expected_memory_digest": memory_digest(record)}
            for record in sources
        ],
        text="Forbidden automatic merge",
        reason="attempted merge of no-merge records",
        **RECEIPT_SCOPE,
    )
    with pytest.raises(ReceiptLifecycleConflict):
        _promote(journal, request, digest)

    # The failed merge committed nothing.
    _, after = journal.read_snapshot()
    assert after["items"] == payload["items"]
    assert after["next_id"] == payload["next_id"]

    # Singleton promotion of a default append remains allowed; multi-source
    # merge is the only thing gated behind the opt-in schema.
    request, digest = canonical_promotion_request(
        sources=[{"memory_id": sources[0]["id"],
                  "expected_memory_digest": memory_digest(sources[0])}],
        text="Singleton derivation of one default append",
        reason="explicit singleton promotion",
        **RECEIPT_SCOPE,
    )
    receipt = _promote(journal, request, digest)
    assert receipt["result"]["memory"]["summary_of"] == [sources[0]["id"]]
