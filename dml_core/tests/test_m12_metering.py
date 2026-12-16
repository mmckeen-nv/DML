"""M12 metering: consumer-reported usage, lifecycle ledgers, adapter wiring.

Unknown usage is ``None`` everywhere; nothing is estimated, zero-filled, or
carried over from a prior attempt.  No network: ``build_summarizer`` validates
the station config without dispatching, and the adapter tests use in-process
fake summarizers.
"""

import hashlib
import json

import pytest

from daystrom_dml.dml_adapter import DMLAdapter, _MeteringSummarizer
from daystrom_dml.services import m12_metering as m
from daystrom_dml.summarizer import DummySummarizer, Summarizer


def _identity(**overrides):
    identity = {
        "schema_version": m.IDENTITY_SCHEMA,
        "backend": "test-backend",
        "model_id": "test-model",
        "model_revision": "rev-1",
        "tokenizer_sha256": hashlib.sha256(b"tokenizer").hexdigest(),
        "prompt_template_sha256": hashlib.sha256(b"template").hexdigest(),
        "sampler": {"temperature": 0.0, "seed": 0},
        "transport": "test-transport-v1",
    }
    identity.update(overrides)
    return identity


def _summarizer(transport):
    return m.ConsumerReportedSummarizer(transport, identity=_identity())


# --- ConsumerReportedSummarizer -------------------------------------------------


def test_known_consumer_usage_is_captured():
    summarizer = _summarizer(
        lambda text, max_len: m.SummarizerResponse("gist", 10, 4, "consumer")
    )
    assert summarizer.summarize("some record text") == "gist"
    assert summarizer.last_usage == {"input_tokens": 10, "output_tokens": 4}


@pytest.mark.parametrize(
    "response",
    [
        m.SummarizerResponse("gist", None, None, "consumer"),          # absent
        m.SummarizerResponse("gist", 10, None, "consumer"),            # partial
        m.SummarizerResponse("gist", -1, 4, "consumer"),               # negative
        m.SummarizerResponse("gist", True, 4, "consumer"),             # boolean
        m.SummarizerResponse("gist", 10.0, 4, "consumer"),             # non-integer
        m.SummarizerResponse("gist", 10, 4, "estimator"),              # non-consumer
        m.SummarizerResponse("gist", 10, 4, None),                     # missing source
    ],
)
def test_unknown_usage_stays_none_but_text_is_retained(response):
    summarizer = _summarizer(lambda text, max_len: response)
    assert summarizer.summarize("some record text") == "gist"
    assert summarizer.last_usage is None


def test_last_usage_never_leaks_across_attempts():
    calls = []

    def transport(text, max_len):
        calls.append(text)
        if len(calls) == 1:
            return m.SummarizerResponse("known", 7, 3, "consumer")
        if len(calls) == 2:
            raise RuntimeError("station down")
        return m.SummarizerResponse("unknown", None, None, "consumer")

    summarizer = _summarizer(transport)
    summarizer.summarize("first")
    assert summarizer.last_usage == {"input_tokens": 7, "output_tokens": 3}
    with pytest.raises(RuntimeError):
        summarizer.summarize("second")
    # The exception must not expose the previous call's counts.
    assert summarizer.last_usage is None
    summarizer.summarize("third")
    assert summarizer.last_usage is None


def test_transport_contract_is_enforced():
    summarizer = _summarizer(lambda text, max_len: {"text": "not a response"})
    with pytest.raises(TypeError):
        summarizer.summarize("text")
    summarizer = _summarizer(lambda text, max_len: m.SummarizerResponse(None, 1, 1, "consumer"))
    with pytest.raises(TypeError):
        summarizer.summarize("text")


def test_identity_is_closed_validated_and_detached():
    summarizer = _summarizer(lambda text, max_len: m.SummarizerResponse("g", 1, 1, "consumer"))
    identity = summarizer.identity
    identity["backend"] = "mutated"
    assert summarizer.identity["backend"] == "test-backend"
    json.dumps(summarizer.identity)  # JSON-safe

    with pytest.raises(TypeError):
        m.ConsumerReportedSummarizer("not-callable", identity=_identity())
    with pytest.raises(ValueError):
        _summarizer_identity = m.ConsumerReportedSummarizer(
            lambda t, n: None, identity=_identity(schema_version="other")
        )
    with pytest.raises(ValueError):  # extra key
        m.ConsumerReportedSummarizer(lambda t, n: None, identity=_identity(extra="x"))
    with pytest.raises(ValueError):  # missing key
        identity = _identity()
        del identity["sampler"]
        m.ConsumerReportedSummarizer(lambda t, n: None, identity=identity)
    with pytest.raises(ValueError):  # short digest
        m.ConsumerReportedSummarizer(lambda t, n: None, identity=_identity(tokenizer_sha256="abc"))
    with pytest.raises(ValueError):  # not JSON-safe
        m.ConsumerReportedSummarizer(lambda t, n: None, identity=_identity(sampler=object()))


# --- build_summarizer ------------------------------------------------------------


def _config(tmp_path, **overrides):
    template = "Condense the following into at most {max_len} words:\n{text}"
    config = {
        "schema_version": m.STATION_CONFIG_SCHEMA,
        "endpoint": "http://127.0.0.1:9/summarize",  # nothing listens; never dispatched
        "timeout_seconds": 30,
        "prompt_template": template,
        "identity": _identity(
            transport=m.STATION_TRANSPORT,
            prompt_template_sha256=hashlib.sha256(template.encode("utf-8")).hexdigest(),
        ),
    }
    config.update(overrides)
    path = tmp_path / "station.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_build_summarizer_validates_without_network(tmp_path):
    summarizer = m.build_summarizer(_config(tmp_path))
    assert isinstance(summarizer, m.ConsumerReportedSummarizer)
    assert summarizer.identity["transport"] == m.STATION_TRANSPORT
    assert summarizer.last_usage is None


def test_build_summarizer_rejects_malformed_configs(tmp_path):
    with pytest.raises(ValueError):
        m.build_summarizer(tmp_path / "missing.json")
    with pytest.raises(ValueError):
        m.build_summarizer(_config(tmp_path, schema_version="other"))
    with pytest.raises(ValueError):  # credentials in the endpoint
        m.build_summarizer(_config(tmp_path, endpoint="http://user:pw@127.0.0.1:9/summarize"))
    with pytest.raises(ValueError):
        m.build_summarizer(_config(tmp_path, timeout_seconds=0))
    with pytest.raises(ValueError):  # template must format {text}
        m.build_summarizer(_config(tmp_path, prompt_template="no placeholder"))
    with pytest.raises(ValueError):  # extra config key
        m.build_summarizer(_config(tmp_path, api_key="secret"))
    bad_identity = _config(tmp_path)
    config = json.loads(bad_identity.read_text(encoding="utf-8"))
    config["identity"]["prompt_template_sha256"] = hashlib.sha256(b"other").hexdigest()
    bad_identity.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError):
        m.build_summarizer(bad_identity)


# --- lifecycle ledger shape, zero and delta ---------------------------------------


def test_zero_ledger_is_the_exact_contract_shape():
    ledger = m.zero_lifecycle_cost_ledger()
    assert ledger == {
        "schema_version": "dml.m12.lifecycle-cost-ledger.v1",
        "write": {
            "summarizer_calls": 0, "failed_calls": 0, "known_input_tokens": 0,
            "known_output_tokens": 0, "unknown_usage_calls": 0,
            "input_tokens": 0, "output_tokens": 0,
        },
        "maintenance": {
            "summarizer_calls": 0, "failed_calls": 0, "known_input_tokens": 0,
            "known_output_tokens": 0, "unknown_usage_calls": 0,
            "input_tokens": 0, "output_tokens": 0,
        },
    }


def _ledger(write, maintenance):
    ledger = m.zero_lifecycle_cost_ledger()
    for bucket_name, values in (("write", write), ("maintenance", maintenance)):
        bucket = ledger[bucket_name]
        bucket.update(values)
        if bucket["unknown_usage_calls"]:
            bucket["input_tokens"] = None
            bucket["output_tokens"] = None
        else:
            bucket["input_tokens"] = bucket["known_input_tokens"]
            bucket["output_tokens"] = bucket["known_output_tokens"]
    return ledger


def test_delta_subtracts_known_intervals():
    before = _ledger(
        {"summarizer_calls": 2, "known_input_tokens": 20, "known_output_tokens": 8},
        {"summarizer_calls": 1, "known_input_tokens": 5, "known_output_tokens": 2},
    )
    after = _ledger(
        {"summarizer_calls": 5, "known_input_tokens": 55, "known_output_tokens": 23},
        {"summarizer_calls": 3, "known_input_tokens": 16, "known_output_tokens": 7},
    )
    delta = m.lifecycle_cost_delta(before, after)
    assert delta["write"] == {
        "summarizer_calls": 3, "failed_calls": 0, "known_input_tokens": 35,
        "known_output_tokens": 15, "unknown_usage_calls": 0,
        "input_tokens": 35, "output_tokens": 15,
    }
    assert delta["maintenance"]["input_tokens"] == 11


def test_delta_unknown_propagation_uses_the_delta_counts():
    # An earlier unknown interval does not poison a later fully metered one.
    before = _ledger(
        {"summarizer_calls": 1, "known_input_tokens": 0, "known_output_tokens": 0,
         "unknown_usage_calls": 1},
        {},
    )
    after = _ledger(
        {"summarizer_calls": 3, "known_input_tokens": 30, "known_output_tokens": 12,
         "unknown_usage_calls": 1},
        {"summarizer_calls": 1, "known_input_tokens": 9, "known_output_tokens": 4,
         "unknown_usage_calls": 1},
    )
    delta = m.lifecycle_cost_delta(before, after)
    assert delta["write"]["unknown_usage_calls"] == 0
    assert delta["write"]["input_tokens"] == 30
    assert delta["write"]["output_tokens"] == 12
    # The maintenance interval contains an unknown attempt: tokens are None.
    assert delta["maintenance"]["unknown_usage_calls"] == 1
    assert delta["maintenance"]["input_tokens"] is None
    assert delta["maintenance"]["output_tokens"] is None
    assert delta["maintenance"]["known_input_tokens"] == 9


def test_delta_rejects_regression_and_malformed_ledgers():
    before = _ledger({"summarizer_calls": 4, "known_input_tokens": 40, "known_output_tokens": 9}, {})
    after = _ledger({"summarizer_calls": 3, "known_input_tokens": 30, "known_output_tokens": 7}, {})
    with pytest.raises(ValueError):
        m.lifecycle_cost_delta(before, after)
    with pytest.raises(ValueError):
        m.lifecycle_cost_delta({"schema_version": "other"}, after)
    malformed = m.zero_lifecycle_cost_ledger()
    del malformed["write"]["summarizer_calls"]
    with pytest.raises(ValueError):
        m.lifecycle_cost_delta(malformed, after)
    inconsistent = _ledger({}, {})
    inconsistent["write"]["unknown_usage_calls"] = 1
    inconsistent["write"]["input_tokens"] = 5  # must be None when usage is unknown
    with pytest.raises(ValueError):
        m.lifecycle_cost_delta(inconsistent, after)


# --- _MeteringSummarizer wiring ----------------------------------------------------


def _raw_ledger():
    return {
        bucket: {
            "summarizer_calls": 0, "failed_calls": 0, "known_input_tokens": 0,
            "known_output_tokens": 0, "unknown_usage_calls": 0,
            # M15 Track A: the adapter's raw buckets carry the compactor split.
            "extractive_calls": 0, "model_calls": 0,
        }
        for bucket in ("write", "maintenance")
    }


class _ScriptedSummarizer(Summarizer):
    """In-process stand-in reporting usage like a consumer would (or not)."""

    def __init__(self, script):
        self._script = list(script)
        self.last_usage = None

    def summarize(self, text, max_len=128):
        self.last_usage = None  # reset before the attempt, like the real backend
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        self.last_usage = step
        return text[:max_len]


def test_metering_counts_every_attempt_and_captures_in_finally():
    ledger = _raw_ledger()
    inner = _ScriptedSummarizer([
        {"input_tokens": 10, "output_tokens": 4},   # known
        None,                                        # unknown
        RuntimeError("transport exploded"),          # failed, usage unavailable
        {"input_tokens": "garbage", "output_tokens": None},  # malformed
        {"input_tokens": 6, "output_tokens": 2},     # known again
    ])
    proxy = _MeteringSummarizer(inner, ledger, lambda: False)
    assert proxy.summarize("a") == "a"
    assert proxy.summarize("b") == "b"
    with pytest.raises(RuntimeError):
        proxy.summarize("c")
    assert proxy.summarize("d") == "d"
    assert proxy.summarize("e") == "e"

    write = ledger["write"]
    assert write["summarizer_calls"] == 5          # one per attempted call
    assert write["failed_calls"] == 1
    assert write["known_input_tokens"] == 16       # 10 + 6 only
    assert write["known_output_tokens"] == 6
    # Unknown from the None report, the failed call, and the malformed report;
    # the later success does not clear the earlier unknowns.
    assert write["unknown_usage_calls"] == 3
    # M15: the double declares no compactor tier — every call is model.
    assert write["model_calls"] == 5
    assert write["extractive_calls"] == 0
    assert ledger["maintenance"]["summarizer_calls"] == 0


def test_metering_routes_maintenance_bucket():
    ledger = _raw_ledger()
    inner = _ScriptedSummarizer([{"input_tokens": 3, "output_tokens": 1}])
    proxy = _MeteringSummarizer(inner, ledger, lambda: True)
    proxy.summarize("aging compaction")
    assert ledger["maintenance"]["summarizer_calls"] == 1
    assert ledger["maintenance"]["known_input_tokens"] == 3
    assert ledger["write"]["summarizer_calls"] == 0


# --- adapter lifecycle snapshot ----------------------------------------------------


class _FixedEmbedder:
    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def embed(self, text: str):
        import numpy as np

        vector = np.zeros(self.dim, dtype=np.float32)
        vector[hash(text) % self.dim] = 1.0
        return vector


class _UsageSummarizer(Summarizer):
    def __init__(self, input_tokens=11, output_tokens=5):
        self._usage = {"input_tokens": input_tokens, "output_tokens": output_tokens}
        self.last_usage = None

    def summarize(self, text, max_len=128):
        self.last_usage = dict(self._usage)
        return text[:max_len]


def _adapter(tmp_path, summarizer, extra=None) -> DMLAdapter:
    config = {
        "model_name": "dummy",
        "embedding_model": None,
        "storage_dir": str(tmp_path),
        "theta_merge": 2.0,
        "metrics_enabled": False,
        "dpm": {"enable": False, "include_in_context": False},
        "persistence": {"enable": False, "path": "dml_state.jsonl", "interval_sec": 0},
        "agentic_mode": {"enabled": True},
    }
    config.update(extra or {})
    return DMLAdapter(
        config_overrides=config,
        embedder=_FixedEmbedder(),
        summarizer=summarizer,
        start_aging_loop=False,
    )


def test_lifecycle_ledger_reports_known_write_usage(tmp_path):
    adapter = _adapter(tmp_path, _UsageSummarizer())
    try:
        assert adapter.lifecycle_cost_ledger() == m.zero_lifecycle_cost_ledger()
        adapter.ingest("first ledger note", meta={"kind": "note", "source": "a"})
        adapter.ingest("second ledger note", meta={"kind": "note", "source": "b"})
        ledger = adapter.lifecycle_cost_ledger()
        assert ledger["schema_version"] == "dml.m12.lifecycle-cost-ledger.v1"
        write = ledger["write"]
        assert write["summarizer_calls"] >= 2
        assert write["failed_calls"] == 0
        assert write["unknown_usage_calls"] == 0
        assert write["input_tokens"] == write["known_input_tokens"] == 11 * write["summarizer_calls"]
        assert write["output_tokens"] == write["known_output_tokens"] == 5 * write["summarizer_calls"]
        # No maintenance has run: an exact architectural zero, not None.
        assert ledger["maintenance"] == m.zero_lifecycle_cost_ledger()["maintenance"]
    finally:
        adapter.close(persist=False)


def test_lifecycle_ledger_marks_unknown_usage_none(tmp_path):
    adapter = _adapter(tmp_path, DummySummarizer())
    try:
        adapter.ingest("first ledger note", meta={"kind": "note", "source": "a"})
        adapter.ingest("second ledger note", meta={"kind": "note", "source": "b"})
        write = adapter.lifecycle_cost_ledger()["write"]
        assert write["summarizer_calls"] >= 2
        assert write["unknown_usage_calls"] == write["summarizer_calls"]
        assert write["input_tokens"] is None
        assert write["output_tokens"] is None
    finally:
        adapter.close(persist=False)


def test_lifecycle_ledger_meters_maintenance_and_stays_detached(tmp_path):
    adapter = _adapter(tmp_path, _UsageSummarizer(), extra={"tau_s": 0.9})
    try:
        adapter.ingest("aging candidate note", meta={"kind": "note", "source": "old"})
        before = adapter.lifecycle_cost_ledger()
        item = adapter.store.items()[0]
        item.fidelity = 0.5  # mid-decay: the aging pass abstracts the node
        adapter._run_aging()
        after = adapter.lifecycle_cost_ledger()

        maintenance = after["maintenance"]
        assert maintenance["summarizer_calls"] >= 1
        assert maintenance["unknown_usage_calls"] == 0
        assert maintenance["input_tokens"] == 11 * maintenance["summarizer_calls"]

        delta = m.lifecycle_cost_delta(before, after)
        assert delta["maintenance"]["summarizer_calls"] == maintenance["summarizer_calls"]
        assert delta["maintenance"]["input_tokens"] == maintenance["known_input_tokens"]

        # Snapshots are deep copies: mutating one cannot touch live counters.
        expected_calls = before["write"]["summarizer_calls"]
        expected_known = maintenance["known_input_tokens"]
        after["write"]["summarizer_calls"] = 10**9
        after["maintenance"]["known_input_tokens"] = -1
        fresh = adapter.lifecycle_cost_ledger()
        assert fresh["write"]["summarizer_calls"] == expected_calls
        assert fresh["maintenance"]["known_input_tokens"] == expected_known
    finally:
        adapter.close(persist=False)


def test_zero_ledger_delta_is_zero():
    delta = m.lifecycle_cost_delta(m.zero_lifecycle_cost_ledger(), m.zero_lifecycle_cost_ledger())
    assert delta == m.zero_lifecycle_cost_ledger()
