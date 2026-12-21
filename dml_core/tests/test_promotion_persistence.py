"""Restart proofs for authoritative agentic promotion state."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from daystrom_dml.promotion_pipeline import MemoryEntry, PromotionPipeline


def _entry(entry_id: int, outcome: str = "success") -> MemoryEntry:
    return MemoryEntry(
        id=entry_id,
        text=f"entry-{entry_id}",
        embedding=np.asarray([1.0, 0.0], dtype=np.float32),
        timestamp=1700000000.0 + entry_id,
        salience=0.6,
        fidelity=0.8,
        kind="action",
        phase="execute",
        outcome=outcome,
        meta={
            "kind": "action",
            "phase": "execute",
            "outcome": outcome,
            "commitment_score": 0.8,
            "provenance": {
                "task_id": f"task-{entry_id}",
                "step_id": "step-1",
                "episode_id": f"episode-{entry_id}",
                "timestamp": 1700000000.0 + entry_id,
            },
        },
    )


def test_jsonl_promotion_state_survives_new_store_instances(tmp_path: Path) -> None:
    state_path = tmp_path / "dml_state.jsonl"
    pipeline = PromotionPipeline(state_path=state_path)
    scratch = _entry(0, "fail")
    verified = _entry(1, "partial")
    durable = _entry(2)
    for entry in (scratch, verified, durable):
        pipeline.ingest_to_scratch(entry)
    assert pipeline.promote_to_verified(verified)
    assert pipeline.promote_to_verified(durable)
    assert pipeline.promote_to_durable(durable)

    restarted = PromotionPipeline(state_path=state_path)

    assert restarted.promotion_state(0) == "scratch"
    assert restarted.promotion_state(1) == "verified"
    assert restarted.promotion_state(2) == "durable"
    assert restarted.promotion_state(999) is None
    assert [entry.id for entry in restarted.scratch.entries] == [0]
    assert [entry.id for entry in restarted.verified.entries] == [1]
    assert [entry.id for entry in restarted.durable.entries] == [2]
    restored = restarted.durable.entries[0]
    assert restored.meta["commitment_score"] == 0.8
    assert restored.meta["provenance"] == durable.meta["provenance"]
    np.testing.assert_allclose(restored.embedding, durable.embedding)


def test_sqlite_promotion_state_survives_new_journal_instances(tmp_path: Path) -> None:
    from daystrom_dml.journal import JournalStateStore

    journal_path = tmp_path / "dml_state.sqlite3"
    pipeline = PromotionPipeline(journal=JournalStateStore(journal_path))
    scratch = _entry(10, "fail")
    durable = _entry(11)
    pipeline.ingest_to_scratch(scratch)
    pipeline.ingest_to_scratch(durable)
    assert pipeline.promote_to_verified(durable)
    assert pipeline.promote_to_durable(durable)

    restarted_journal = JournalStateStore(journal_path)
    restarted = PromotionPipeline(journal=restarted_journal)

    assert restarted.promotion_state(10) == "scratch"
    assert restarted.promotion_state(11) == "durable"
    assert restarted.durable.entries[0].meta["provenance"] == durable.meta["provenance"]
    assert restarted.durable.entries[0].meta["commitment_score"] == 0.8
    _, payload = restarted_journal.read_snapshot()
    assert [record["id"] for record in payload["items"]] == [10, 11]


def test_jsonl_semantic_corruption_fails_closed(tmp_path: Path) -> None:
    import hashlib
    import json

    import pytest

    from daystrom_dml.persistence import PersistenceFormatError

    state_path = tmp_path / "dml_state.jsonl"
    pipeline = PromotionPipeline(state_path=state_path)
    pipeline.ingest_to_scratch(_entry(20))
    lines = state_path.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    record = json.loads(lines[1])
    record["meta"]["promotion_state"] = "unknown"
    lines[1] = json.dumps(record, separators=(",", ":"), sort_keys=True)
    header["checksum"] = hashlib.sha256("\n".join(lines[1:]).encode("utf-8")).hexdigest()
    lines[0] = json.dumps(header, separators=(",", ":"), sort_keys=True)
    state_path.write_text("\n".join(lines), encoding="utf-8")

    with pytest.raises(PersistenceFormatError, match="promotion_state"):
        PromotionPipeline(state_path=state_path)


def test_sqlite_checksum_corruption_fails_closed(tmp_path: Path) -> None:
    import sqlite3

    import pytest

    from daystrom_dml.journal import JournalIntegrityError, JournalStateStore

    journal_path = tmp_path / "dml_state.sqlite3"
    pipeline = PromotionPipeline(journal=JournalStateStore(journal_path))
    pipeline.ingest_to_scratch(_entry(21))
    with sqlite3.connect(journal_path) as connection:
        connection.execute("UPDATE records SET payload='{}' WHERE key='21'")

    with pytest.raises(JournalIntegrityError, match="checksum"):
        PromotionPipeline(journal=JournalStateStore(journal_path))


def test_retrieval_query_api_defaults_to_verified_and_nonfailed(tmp_path: Path) -> None:
    pipeline = PromotionPipeline(state_path=tmp_path / "dml_state.jsonl")
    scratch = _entry(30)
    failed = _entry(31, "fail")
    verified = _entry(32)
    durable = _entry(33)
    for entry in (scratch, failed, verified, durable):
        pipeline.ingest_to_scratch(entry)
    assert pipeline.promote_to_verified(verified)
    assert pipeline.promote_to_verified(durable)
    assert pipeline.promote_to_durable(durable)

    assert not pipeline.is_retrievable(scratch)
    assert not pipeline.is_retrievable(failed, include_scratch=True)
    assert pipeline.is_retrievable(failed, include_scratch=True, include_failed=True)
    assert pipeline.is_retrievable(scratch, include_scratch=True)
    assert pipeline.is_retrievable(verified)
    assert pipeline.is_retrievable(durable.id)
    from daystrom_dml.memory_store import MemoryItem

    raw_item = MemoryItem(
        id=durable.id,
        text=durable.text,
        embedding=durable.embedding,
        timestamp=durable.timestamp,
        salience=durable.salience,
        fidelity=durable.fidelity,
        level=durable.level,
        meta=durable.meta,
    )
    assert pipeline.is_retrievable(raw_item)
    assert not pipeline.is_retrievable(999)
