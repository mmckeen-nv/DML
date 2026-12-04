import numpy as np

from daystrom_dml.multi_rag import MultiRAGStore, RAGBackendDescriptor


class CountingEmbedder:
    def __init__(self):
        self.calls = 0

    def embed(self, text):
        self.calls += 1
        return np.asarray([1.0, 0.0], dtype=np.float32)


class RecordingBackend:
    def __init__(self, records):
        self.records = records
        self.calls = []

    def retrieve(self, query_embedding, *, top_k):
        self.calls.append((query_embedding.copy(), top_k))
        return list(self.records)


def descriptor(identifier, backend):
    return RAGBackendDescriptor(
        identifier=identifier,
        label=identifier,
        description=f"{identifier} test backend",
        factory=lambda: backend,
    )


def test_drill_down_fires_for_low_fidelity_probe_shape():
    backend = RecordingBackend(
        [
            {
                "text": "Archived deployment detail",
                "meta": {"tenant_id": "tenant-a", "source_id": "memory-7"},
                "tokens": 12,
                "score": 0.91,
            }
        ]
    )
    embedder = CountingEmbedder()
    store = MultiRAGStore(embedder, backends=[descriptor("archive", backend)])

    report = store.drill_down(
        "payments API deployment health",
        {"tenant_id": "tenant-a"},
        "low_fidelity:0.01",
    )

    assert report["backend_used"] == "archive"
    assert report["failover_reason"] == "low_fidelity:0.01"
    assert report["records"][0]["meta"]["source_id"] == "memory-7"
    assert report["cost"]["embedding_calls"] == 1
    assert report["cost"]["backend_calls"] == 1
    assert report["cost"]["record_tokens"] == 12
    assert report["degraded"] is False
    assert embedder.calls == 1
    assert len(backend.calls) == 1


def test_drill_down_reports_unavailable_backend_without_calling_embedder():
    def unavailable_factory():
        raise RuntimeError("archive offline")

    embedder = CountingEmbedder()
    store = MultiRAGStore(
        embedder,
        backends=[
            RAGBackendDescriptor(
                identifier="broken",
                label="Broken",
                description="Unavailable archive",
                factory=unavailable_factory,
            )
        ],
    )

    report = store.drill_down("missing lattice detail", {"tenant_id": "tenant-a"}, "lattice_missing")

    assert report["backend_used"] is None
    assert report["records"] == []
    assert report["degraded"] is True
    assert report["error"] == "no_available_backend"
    assert report["backend_reports"] == [
        {
            "id": "broken",
            "available": False,
            "records": 0,
            "error": "archive offline",
        }
    ]
    assert report["cost"]["embedding_calls"] == 0
    assert report["cost"]["backend_calls"] == 0
    assert embedder.calls == 0


def test_drill_down_marks_failed_backend_unavailable_and_uses_next_backend():
    class ExplodingBackend:
        def retrieve(self, query_embedding, *, top_k):
            raise RuntimeError("index disconnected")

    archive = RecordingBackend([{"text": "recovered", "meta": {}, "tokens": 3}])
    store = MultiRAGStore(
        CountingEmbedder(),
        backends=[
            descriptor("broken", ExplodingBackend()),
            descriptor("archive", archive),
        ],
    )

    report = store.drill_down("detail", {}, "backend_failover")

    assert report["backend_used"] == "archive"
    assert [record["text"] for record in report["records"]] == ["recovered"]
    assert report["backend_reports"][0]["available"] is False
    assert report["backend_reports"][0]["error"] == "index disconnected"
    assert store.descriptors()[0]["available"] is False
    assert len(archive.calls) == 1


def test_drill_down_report_is_json_serializable_and_scope_is_copied():
    import json

    backend = RecordingBackend([{"text": "detail", "meta": {"a": 1}, "tokens": 2}])
    store = MultiRAGStore(CountingEmbedder(), backends=[descriptor("archive", backend)])
    scope = {"tenant_id": "tenant-a", "nested": {"thread": "t-1"}}

    report = store.drill_down("q", scope, "low_fidelity:0.01")

    json.dumps(report)  # must be embeddable in a retrieval report
    scope["nested"]["thread"] = "mutated"
    assert report["scope"]["nested"]["thread"] == "t-1"
    assert report["scope"] is not scope


def test_drill_down_respects_top_k():
    backend = RecordingBackend([{"text": "a"}, {"text": "b"}])
    store = MultiRAGStore(CountingEmbedder(), backends=[descriptor("archive", backend)])

    store.drill_down("q", {}, "probe", top_k=7)

    assert backend.calls[0][1] == 7
