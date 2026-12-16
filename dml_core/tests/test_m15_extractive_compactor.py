"""M15 Track A proofs: the extractive-first compactor (charter 2026-12-16).

Unit-level proofs pin the deterministic extractive tier
(``daystrom_dml.extractive_compactor`` + ``ExtractiveFirstSummarizer``): the
four enumerated canonical forms (list-valued included) extract verbatim, the
admissibility validator is fail-closed on every violation shape, and every
decline escalates to the model tier. Metering proofs pin the ledger
attribution: store receipts and the adapter's metered split carry
``compactor: extractive|model``; a zero-token extractive call records tokens
0 with usage source ``deterministic-extractive`` and NO station round-trip;
the frozen v1 lifecycle ledger shape is untouched.

Instrument proofs run the FULL sealed M11 long-horizon workload (296 events,
40 queries, 7-pass aging schedule) through the M11 runner under the declared
``extractive-first`` tier for both compaction policies and assert the M15
regression standard: the M11 standards hold (gist correctness 19/20,
correction fidelity 18/18, gated verdicts unchanged), per-row identity vs
the model-only runs (the workload is fully extractable — every compaction is
a verbatim copy, so served evidence is byte-identical), and the measured
extractive/model split: every compaction is extractive, zero model calls,
zero model-tier maintenance tokens.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from daystrom_dml.dml_adapter import DMLAdapter, _MeteringSummarizer
from daystrom_dml.extractive_compactor import (
    EXTRACTOR_IDENTITY,
    USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE,
    extract_gist,
    validate_extractive_gist,
)
from daystrom_dml.memory_store import MemoryStore
from daystrom_dml.services import m12_metering as m
from daystrom_dml.summarizer import (
    DummySummarizer,
    ExtractiveFirstSummarizer,
    Summarizer,
)
from scripts.m11_longhaul import generate as gen
from scripts.m11_longhaul import runner as m11_runner
from scripts.m12_longhaul import runner as m12_runner
from test_m12_longhaul_runner import (
    AdmittedMatrixConsumer,
    Qwen3MatrixConsumer,
    ScriptedSummarizer,
    fixed_clock,
    ledger_delta,
    ledger_reader,
    scripted_actions,
    write_control_evidence,
    write_mini_workload,
    zero_ledger,
)

# The v3 probe's regression records (quoted in
# docs/m13-gist-failure-exemplars-2026-12-12.md) are single-sentence canonical
# ``is`` statements — the exact production summarizer input shape.
REGRESSION_RECORDS = [
    "Frost index dunnavax-3: the reserved span for Dunnavax Cairn is 31 merek.",
    "Frost index droquilin-3: the reserved span for Droquilin Cairn is 28 quen.",
    "Frost index ossiquen-3: the reserved span for Ossiquen Cairn is 16 sural.",
    "Frost index farnoq-3: the reserved span for Farnoq Cairn is 57 quen.",
    "Frost index hyrquain-3: the reserved span for Hyrquain Cairn is 80 orik.",
    "Frost index cirrovex-3: the reserved span for Cirrovex Cairn is 87 sural.",
    "Frost index evelyrix-3: the reserved span for Evelyrix Cairn is 41 sural.",
]

# The M11 standards (pinned by test_m14_lazy_m11_instrument).
EAGER_MAINTENANCE_CALLS = 294
LAZY_MAINTENANCE_CALLS = 296

HOUR = 3600.0
T0 = 1_800_000_000.0


@pytest.fixture()
def mini_workload(tmp_path):
    directory = tmp_path / "workload"
    write_mini_workload(directory)
    return directory


# ---------------------------------------------------------------------------
# The extractor: enumerated forms, verbatim pass-through, fail-closed declines.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", REGRESSION_RECORDS)
def test_regression_records_extract_verbatim(text):
    assert extract_gist(text, max_len=256) == text


@pytest.mark.parametrize("text", [
    # All four enumerated canonical verb forms (v3 rule 1), list-valued included.
    "The holding capacity of Barrowfield Reservoir is 42 mekal.",
    "Smokehouse roster pell-3: the standing method for Pell Smokehouse remains limp the hide; pack the salt; hang the racks.",
    "Galley roster run 4: the morning shift for Dock Galley stands as crew of four.",
    "Whisper insert slip 9: the tide marker for North Quay stands at 3 fathoms.",
    # Unit-bearing and dotted-version values (internal periods are not
    # sentence boundaries).
    "Correction: the frostline relay release version is 3.1.4.",
    "The headway for the moorline at veldfell is 90 seconds.",
    # Single-sentence non-canonical fact records (the margin families):
    # verbatim pass-through — nothing is dropped, so nothing can be lost.
    "Crew dennel-2 stacked 18 brined sacks along rack 7.",
    # Single-sentence record carrying a supersession marker: kept whole.
    "Correction: the skyforth tunnel project phase is construction.",
    # Record label (heading ending in a colon) kept with the statement.
    "Log entry zephyr-1: the service ceiling for the Kestrel-2 glider is 6400 meters.",
])
def test_single_sentence_records_extract_verbatim(text):
    assert extract_gist(text, max_len=256) == text


def test_multi_sentence_prefix_extraction_drops_trailing_prose():
    """The v3 structure rule, deterministically: label + fact statements,
    nothing after the last canonical statement."""
    text = ("Field log meridian-3: the holding capacity of Barrowfield "
            "Reservoir is 42 mekal. Inspectors noted minor seepage along the "
            "north dam on Tuesday and scheduled a follow-up survey for the "
            "spring thaw.")
    gist = extract_gist(text, max_len=256)
    assert gist == ("Field log meridian-3: the holding capacity of Barrowfield "
                    "Reservoir is 42 mekal.")


def test_multi_sentence_two_facts_keep_both_and_terminal():
    text = ("Weather desk quartzfall-1: the overnight low for Quartzfall "
            "Station is 4 celsius. The morning wind speed for Quartzfall "
            "Station is 18 knots. Both readings come from the rebuilt mast.")
    gist = extract_gist(text, max_len=256)
    assert gist == ("Weather desk quartzfall-1: the overnight low for "
                    "Quartzfall Station is 4 celsius. The morning wind speed "
                    "for Quartzfall Station is 18 knots.")
    # Terminal: the frozen status_value partition reads the final statement.
    head, separator, tail = gist[:-1].rpartition(" is ")
    assert separator and head.strip() and tail == "18 knots"


@pytest.mark.parametrize("text", [
    # Multi-sentence with no canonical anchor: terminality unprovable.
    "The Lanternfall festival committee moved the evening procession. Vendors were asked to bring weighted canopies.",
    # Abbreviation mis-split hazard: a boundary after "Dr." would fabricate
    # the truncated statement "... is Dr." — decline, never trust the parse.
    "Personnel note halvern-7: the acting director of the Halvern Institute is Dr. Noa Quist. She assumes the board liaison duties immediately.",
    # Supersession marker in the DROPPED suffix: markers must survive.
    "Weather desk quartzfall-1: the overnight low for Quartzfall Station is 4 celsius. Both readings supersede last week's handheld estimates.",
    # Canonical verb form in the dropped suffix (non-period terminal):
    # the last admitted statement is not provably the last fact.
    "The headway for the moorline at veldfell is 90 seconds. The backup headway is 100 seconds!",
    # Line-broken records are outside the single-paragraph contract.
    "The frostline relay release version is 3.1.0.\nThe audit note follows.",
    # A trailing fragment makes the sentence parse untrustworthy.
    "The frostline relay release version is 3.1.0. trailing fragment",
])
def test_extraction_declines_fail_closed(text):
    assert extract_gist(text, max_len=256) is None


def test_extraction_declines_over_max_len():
    text = " ".join(["word"] * 40) + "."
    assert extract_gist(text, max_len=39) is None
    assert extract_gist(text, max_len=40) == text


def test_extraction_declines_empty_and_nonstring():
    assert extract_gist("") is None
    assert extract_gist("   ") is None
    assert extract_gist(None) is None


# ---------------------------------------------------------------------------
# The validator: independent of extraction, fail-closed on every check.
# ---------------------------------------------------------------------------

SOURCE = ("Depot record samark-6: the calibration interval for the Samark "
          "weighbridge is 90 days. Auditors accepted the interval in the "
          "autumn review.")
GIST = ("Depot record samark-6: the calibration interval for the Samark "
        "weighbridge is 90 days.")


def test_validator_accepts_the_admissible_gist():
    assert validate_extractive_gist(SOURCE, GIST, max_len=256) is True
    # The full multi-sentence source is NOT admissible as its own gist: the
    # trailing prose sits after the last canonical statement (terminal
    # violation) — the extractive tier returns the prefix, never this.
    assert validate_extractive_gist(SOURCE, SOURCE, max_len=256) is False


@pytest.mark.parametrize("gist", [
    "",                                       # empty
    GIST + "\n",                              # single-paragraph violation
    GIST[:-1] + "at 90 days.",                # verb substitution (verbatim violation)
    GIST + " Auditors accepted the interval in the autumn review.",  # terminal violation
    "Depot record samark-6: the calibration interval is 90 days.",   # dropped words: not a verbatim prefix
    "Prefix never present in the source.",    # new facts
    GIST + "\n\n" + "Second paragraph.",      # paragraph break
])
def test_validator_rejects_inadmissible_gists(gist):
    assert validate_extractive_gist(SOURCE, gist, max_len=256) is False


def test_validator_enforces_max_len_words():
    # The admissible gist is exactly 13 words.
    assert len(GIST.split()) == 13
    assert validate_extractive_gist(SOURCE, GIST, max_len=12) is False
    assert validate_extractive_gist(SOURCE, GIST, max_len=13) is True


# ---------------------------------------------------------------------------
# The wrapper: zero-model extractive calls, fail-closed escalation, identity.
# ---------------------------------------------------------------------------

class _RecordingSummarizer(Summarizer):
    """Inner double reporting consumer usage; records every invocation."""

    def __init__(self, usage=None, fail=False):
        self._usage = usage if usage is not None else {"input_tokens": 11, "output_tokens": 5}
        self._fail = fail
        self.calls = []
        self._last = None

    @property
    def last_usage(self):
        return self._last

    @property
    def identity(self):
        return {"schema_version": "dml.m12.summarizer-identity.v1",
                "backend": "recording-double", "model_id": "none",
                "model_revision": "none", "tokenizer_sha256": "0" * 64,
                "prompt_template_sha256": "a" * 64, "sampler": "none",
                "transport": "test-double"}

    def summarize(self, text, max_len=128):
        self.calls.append(text)
        self._last = None
        if self._fail:
            raise RuntimeError("station down")
        self._last = dict(self._usage)
        return f"model-gist({len(self.calls)})"


def test_extractive_call_never_touches_the_model_tier():
    inner = _RecordingSummarizer()
    tier = ExtractiveFirstSummarizer(inner)
    text = "The frostline relay release version is 3.1.0."
    assert tier.summarize(text, max_len=256) == text
    assert inner.calls == []  # no station round-trip
    assert tier.last_compactor == "extractive"
    assert tier.last_usage == {"input_tokens": 0, "output_tokens": 0}
    assert tier.last_usage_source == USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE


def test_declined_record_escalates_to_the_model_tier():
    inner = _RecordingSummarizer()
    tier = ExtractiveFirstSummarizer(inner)
    text = "First sentence here. Second sentence follows."
    assert tier.summarize(text, max_len=256) == "model-gist(1)"
    assert inner.calls == [text]
    assert tier.last_compactor == "model"
    assert tier.last_usage == {"input_tokens": 11, "output_tokens": 5}
    assert tier.last_usage_source == "consumer"


def test_attribution_never_leaks_across_attempts():
    inner = _RecordingSummarizer(fail=True)
    tier = ExtractiveFirstSummarizer(inner)
    assert tier.summarize("The frostline relay release version is 3.1.0.", max_len=256)
    assert tier.last_usage == {"input_tokens": 0, "output_tokens": 0}
    with pytest.raises(RuntimeError):
        tier.summarize("One. Two.", max_len=256)
    # The failed escalation exposes the model attribution but no usage.
    assert tier.last_compactor == "model"
    assert tier.last_usage is None
    assert tier.last_usage_source is None


def test_identity_records_the_escalation_template():
    inner = _RecordingSummarizer()
    tier = ExtractiveFirstSummarizer(inner)
    identity = tier.identity
    # The inner identity is preserved verbatim...
    for key, value in inner.identity.items():
        assert identity[key] == value
    # ...and the compactor block records the tier + the escalation template.
    compactor = identity["compactor"]
    assert compactor["tier"] == "extractive-first-v1"
    assert compactor["extractor"] == EXTRACTOR_IDENTITY
    assert compactor["escalation"] == "model"
    assert compactor["escalation_template_sha256"] == "a" * 64
    assert compactor["escalation_transport"] == "test-double"
    json.dumps(identity)  # JSON-safe


def test_wrapper_requires_a_summarizer():
    with pytest.raises(TypeError):
        ExtractiveFirstSummarizer("not-a-summarizer")


# ---------------------------------------------------------------------------
# Store receipts: compactor attribution on every compaction.
# ---------------------------------------------------------------------------

def _make_store(summarizer, *, policy="eager", tau_s=0.5, K=4):
    return MemoryStore(summarizer, beta_a=0.08, beta_r=0.2, eta=0.1, gamma=0.1,
                       kappa=0.1, tau_s=tau_s, theta_merge=0.95, K=K,
                       capacity=1000, start_aging_loop=False,
                       compaction_policy=policy)


def _add_at(store, text, timestamp):
    item = store.add(text, np.asarray([len(text), 1.0, 0.5, 0.25], dtype=np.float32),
                     meta={"no_merge": "1"})
    item.timestamp = float(timestamp)
    return item


def test_receipts_attribute_extractive_and_model_tiers():
    inner = _RecordingSummarizer()
    store = _make_store(ExtractiveFirstSummarizer(inner), policy="lazy")
    try:
        # One fully extractable record and one the extractor declines.
        _add_at(store, "The frostline relay release version is 3.1.0.", T0)
        _add_at(store, "First sentence here. Second sentence follows.", T0)
        store.compact_idle_batch(now=T0 + 5 * HOUR)
        log = store.compaction_trigger_log()
        assert len(log) == 2
        extractive = next(e for e in log if "frostline" in store._lineage[e["item_id"]].text)
        model = next(e for e in log if e is not extractive)
        # The extractive receipt: true zero, deterministic usage source.
        assert extractive["compactor"] == "extractive"
        assert extractive["usage_known"] is True
        assert extractive["input_tokens"] == 0 and extractive["output_tokens"] == 0
        assert extractive["usage_source"] == "deterministic-extractive"
        assert extractive["trigger"] == "idle_batch"
        # The escalated receipt: model tier, consumer usage.
        assert model["compactor"] == "model"
        assert model["usage_known"] is True
        assert model["input_tokens"] == 11 and model["output_tokens"] == 5
        assert model["usage_source"] == "consumer"
        # The report carries the split.
        compactors = store.compaction_trigger_report()["compactors"]
        assert compactors["extractive"]["calls"] == 1
        assert compactors["model"]["calls"] == 1
        assert compactors["extractive"]["input_tokens"] == 0
        assert compactors["model"]["input_tokens"] == 11
    finally:
        store.close()


def test_undeclared_summarizer_attributes_model_fail_closed():
    store = _make_store(DummySummarizer(), policy="lazy")
    try:
        _add_at(store, "The frostline relay release version is 3.1.0.", T0)
        store.compact_idle_batch(now=T0 + 5 * HOUR)
        (entry,) = store.compaction_trigger_log()
        # DummySummarizer declares no tier: never credited as extractive.
        assert entry["compactor"] == "model"
        assert entry["usage_known"] is False
        assert entry["usage_source"] == "unknown"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Adapter metering: the consumer path under the tiered stack.
# ---------------------------------------------------------------------------

def _raw_ledger():
    return {
        bucket: {
            "summarizer_calls": 0, "failed_calls": 0, "known_input_tokens": 0,
            "known_output_tokens": 0, "unknown_usage_calls": 0,
            "extractive_calls": 0, "model_calls": 0,
        }
        for bucket in ("write", "maintenance")
    }


def test_metering_records_the_zero_token_extractive_call():
    ledger = _raw_ledger()
    inner = _RecordingSummarizer()
    proxy = _MeteringSummarizer(ExtractiveFirstSummarizer(inner), ledger,
                                lambda: True)
    assert proxy.summarize("The frostline relay release version is 3.1.0.",
                           max_len=256)
    maintenance = ledger["maintenance"]
    assert maintenance["summarizer_calls"] == 1
    assert maintenance["extractive_calls"] == 1
    assert maintenance["model_calls"] == 0
    # The true zero is KNOWN usage of zero tokens — not unknown, not faked.
    assert maintenance["unknown_usage_calls"] == 0
    assert maintenance["known_input_tokens"] == 0
    assert maintenance["known_output_tokens"] == 0
    assert inner.calls == []  # no station round-trip


def test_metering_records_escalation_with_consumer_usage():
    ledger = _raw_ledger()
    inner = _RecordingSummarizer()
    proxy = _MeteringSummarizer(ExtractiveFirstSummarizer(inner), ledger,
                                lambda: False)
    proxy.summarize("First sentence. Second sentence.", max_len=256)
    write = ledger["write"]
    assert write["summarizer_calls"] == 1
    assert write["extractive_calls"] == 0
    assert write["model_calls"] == 1
    assert write["known_input_tokens"] == 11
    assert write["known_output_tokens"] == 5


def _adapter(tmp_path, summarizer) -> DMLAdapter:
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
    return DMLAdapter(
        config_overrides=config,
        embedder=_FixedEmbedder(),
        summarizer=summarizer,
        start_aging_loop=False,
    )


class _FixedEmbedder:
    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def embed(self, text: str):
        vector = np.zeros(self.dim, dtype=np.float32)
        vector[hash(text) % self.dim] = 1.0
        return vector


def test_adapter_compactor_attribution_and_frozen_ledger_shape(tmp_path):
    inner = _RecordingSummarizer()
    adapter = _adapter(tmp_path, ExtractiveFirstSummarizer(inner))
    try:
        adapter.ingest("The frostline relay release version is 3.1.0.",
                       meta={"kind": "note", "source": "a"})
        adapter.ingest("First sentence here. Second sentence follows.",
                       meta={"kind": "note", "source": "b"})
        attribution = adapter.compactor_attribution()
        assert attribution["write"] == {"extractive_calls": 1, "model_calls": 1}
        assert attribution["maintenance"] == {"extractive_calls": 0,
                                              "model_calls": 0}
        # The frozen M12 v1 ledger shape is untouched: the extractive call
        # lands as a known zero, the escalation as consumer usage.
        ledger = adapter.lifecycle_cost_ledger()
        assert set(ledger["write"]) == set(m.zero_lifecycle_cost_ledger()["write"])
        write = ledger["write"]
        assert write["summarizer_calls"] == 2
        assert write["unknown_usage_calls"] == 0
        assert write["input_tokens"] == 11 and write["output_tokens"] == 5
        # Attribution is detached: mutating it cannot touch live counters.
        attribution["write"]["extractive_calls"] = 99
        assert adapter.compactor_attribution()["write"]["extractive_calls"] == 1
    finally:
        adapter.close(persist=False)


# ---------------------------------------------------------------------------
# The metering module's extractive-first builder (the consumer path).
# ---------------------------------------------------------------------------

def _station_config(tmp_path):
    from scripts.m12_longhaul.summarizer_station import PROMPT_TEMPLATE_V3

    config = {
        "schema_version": m.STATION_CONFIG_SCHEMA,
        "endpoint": "http://127.0.0.1:9/summarize",  # nothing listens; never dispatched
        "timeout_seconds": 30,
        "prompt_template": PROMPT_TEMPLATE_V3,
        "identity": {
            "schema_version": m.IDENTITY_SCHEMA,
            "backend": "vllm-small",
            "model_id": "qwen3-4b",
            "model_revision": "rev-1",
            "tokenizer_sha256": hashlib.sha256(b"tokenizer").hexdigest(),
            "prompt_template_sha256": hashlib.sha256(
                PROMPT_TEMPLATE_V3.encode("utf-8")).hexdigest(),
            "sampler": {"temperature": 0.0, "seed": 0},
            "transport": m.STATION_TRANSPORT,
        },
    }
    path = tmp_path / "station.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_build_extractive_first_summarizer_no_dispatch(tmp_path):
    summarizer = m.build_extractive_first_summarizer(_station_config(tmp_path))
    assert isinstance(summarizer, ExtractiveFirstSummarizer)
    assert isinstance(summarizer.inner, m.ConsumerReportedSummarizer)
    # The identity records the escalation template: the v3 sha.
    from scripts.m12_longhaul.summarizer_station import PROMPT_TEMPLATE_V3_SHA256

    compactor = summarizer.identity["compactor"]
    assert compactor["escalation_template_sha256"] == PROMPT_TEMPLATE_V3_SHA256
    assert compactor["escalation_transport"] == m.STATION_TRANSPORT
    # An extractive compaction is served with NO station round-trip (the
    # endpoint is dead; any dispatch would raise).
    text = "The frostline relay release version is 3.1.0."
    assert summarizer.summarize(text, max_len=256) == text
    assert summarizer.last_compactor == "extractive"


# ---------------------------------------------------------------------------
# The M12 mini matrix under the tiered stack: identical served evidence.
# ---------------------------------------------------------------------------

def test_m12_mini_matrix_under_extractive_first(mini_workload, tmp_path):
    events, queries, manifest, event_bytes = m12_runner.load_workload(mini_workload)
    inner = ScriptedSummarizer()
    matrix = m12_runner.run_policy_matrix(
        events, queries, manifest, event_bytes=event_bytes,
        consumer=Qwen3MatrixConsumer(scripted_actions(queries)),
        state_dir=tmp_path / "state",
        summarizer=ExtractiveFirstSummarizer(inner),
        clock=fixed_clock, lifecycle_reader=ledger_reader,
        zero_lifecycle=zero_ledger, lifecycle_delta=ledger_delta)
    # The matrix completes: every lattice answer stays valid, cold arcs serve
    # gists.
    assert len(matrix["rows"]) == 56
    assert all(row["failure"] is None for row in matrix["rows"])
    lattice_rows = [row for row in matrix["rows"] if row["arm"] == "lattice"]
    assert {row["verdict"] for row in lattice_rows} == {"valid_cited_final"}
    cold_gist = [row for row in lattice_rows if row["class"] == "cold_gist"]
    assert cold_gist and all(row["serving"]["served_gist"] for row in cold_gist)
    # The compaction evidence carries the tier split, cross-checked against
    # the metered ledger.
    compaction = matrix["compaction"]
    attribution = compaction["compactor_attribution"]
    maintenance = attribution["maintenance"]
    assert (maintenance["extractive_calls"] + maintenance["model_calls"]
            == compaction["ledger_summarizer_calls"])
    # Every mini-matrix record is a single short sentence: fully extractive,
    # the model double never fired, metered maintenance tokens are exactly 0.
    assert maintenance["model_calls"] == 0
    assert inner.calls == []
    final = matrix["lifecycle"]["final-pre-close"]["maintenance"]
    assert final["summarizer_calls"] == maintenance["extractive_calls"] > 0
    assert final["input_tokens"] == 0 and final["output_tokens"] == 0
    assert final["unknown_usage_calls"] == 0


def test_m12_launch_json_exposes_the_compactor(mini_workload, tmp_path,
                                               monkeypatch, capsys):
    events, queries, manifest, _ = m12_runner.load_workload(mini_workload)
    control_path = tmp_path / "control.jsonl"
    write_control_evidence(control_path)
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps({
        "label": m12_runner.CHECKPOINT_LABEL,
        "manifest_sha256": "c" * 64,
        "adapter_sha256": m12_runner.ADAPTER_SHA256,
    }))
    out_dir = tmp_path / "attempt"
    monkeypatch.setenv("DML_DEV_RUNTIME", m12_runner.DEVELOPMENT_RUNTIME_LABEL)
    code = m12_runner.main(
        ["--workload", str(mini_workload), "--out", str(out_dir),
         "--snapshot", str(tmp_path), "--development-checkpoint", str(checkpoint),
         "--summarizer-config", str(tmp_path / "summarizer.json"),
         "--control-evidence", str(control_path), "--development-runtime-x86",
         "--compaction-policy", "lazy"],
        consumer=AdmittedMatrixConsumer(scripted_actions(queries)),
        summarizer=ExtractiveFirstSummarizer(ScriptedSummarizer()),
        clock=fixed_clock, lifecycle_reader=ledger_reader,
        zero_lifecycle=zero_ledger, lifecycle_delta=ledger_delta,
        decisive=False)
    capsys.readouterr()
    assert code == 1  # n=28 miniature cannot clear clause 1; evidence stands
    launch = json.loads((out_dir / "launch.json").read_text())
    # launch.json gains the compactor identity; the summarizer-identity block
    # records the escalation template.
    compactor = launch["compactor"]
    assert compactor["tier"] == "extractive-first-v1"
    assert compactor["escalation_template_sha256"] == "1" * 64  # the double's pin
    identity = launch["summarizer_identity"]
    assert identity["compactor"] == compactor
    assert identity["backend"] == "scripted-lossless"
    compaction = json.loads((out_dir / "lifecycle" / "compaction.json").read_text())
    attribution = compaction["compactor_attribution"]["maintenance"]
    assert attribution["model_calls"] == 0
    assert attribution["extractive_calls"] == compaction["ledger_summarizer_calls"]


# ---------------------------------------------------------------------------
# The M11 instrument under the tiered compactor: the M15 regression standard.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiered_runs(tmp_path_factory):
    """The full sealed M11 workload, model-only vs extractive-first, both
    compaction policies (four runs; the model-only pair is the reference)."""
    base = tmp_path_factory.mktemp("m15-m11-instrument")
    workload = base / "workload"
    manifest = gen.generate_workload(workload)
    runs = {}
    for policy in ("eager", "lazy"):
        for compactor in (m11_runner.COMPACTOR_MODEL_ONLY,
                          m11_runner.COMPACTOR_EXTRACTIVE_FIRST):
            out = base / f"run-{policy}-{compactor}"
            summary = m11_runner.run(workload, out, seed=0,
                                     compaction_policy=policy, compactor=compactor)
            rows = [json.loads(line)
                    for line in (out / "answers.jsonl").read_text().splitlines()]
            runs[(policy, compactor)] = {"summary": summary, "rows": rows}
    return {"workload": workload, "manifest": manifest, "runs": runs}


@pytest.mark.parametrize("policy", ["eager", "lazy"])
def test_tiered_holds_the_m11_standards(tiered_runs, policy):
    summary = tiered_runs["runs"][(policy, m11_runner.COMPACTOR_EXTRACTIVE_FIRST)]["summary"]
    measurements = summary["measurements"]
    gist = measurements["gist_correctness"]["lattice"]
    assert gist["correct"] == 19 and gist["total"] == 20
    assert gist["cold_gist_served_from_gist"] == {"gist_served": 14, "total": 14}
    fidelity = measurements["correction_fidelity"]["lattice"]
    assert fidelity["correct"] == 18 and fidelity["total"] == 18
    assert fidelity["superseded_values_rejected"] == {
        "correct": 18, "total": 18, "rate": 1.0}
    assert measurements["gate"]["gated_verdicts"] == {
        "correction_fidelity": "PASS", "read_cost": "PASS"}
    assert measurements["gate"]["overall"] == "PASS"


@pytest.mark.parametrize("policy", ["eager", "lazy"])
def test_tiered_per_row_identity_vs_model_only(tiered_runs, policy):
    """The workload is fully extractable: every compaction is a verbatim
    copy, so the tiered run's evidence rows are identical to the model-only
    run's — every answer, verdict, read cost and serving record."""
    reference = tiered_runs["runs"][(policy, m11_runner.COMPACTOR_MODEL_ONLY)]["rows"]
    tiered = tiered_runs["runs"][(policy, m11_runner.COMPACTOR_EXTRACTIVE_FIRST)]["rows"]
    assert len(reference) == len(tiered) == 88
    for ref_row, tiered_row in zip(reference, tiered):
        assert tiered_row == ref_row


@pytest.mark.parametrize("policy,expected_calls", [
    ("eager", EAGER_MAINTENANCE_CALLS),
    ("lazy", LAZY_MAINTENANCE_CALLS),
])
def test_tiered_split_is_fully_extractive(tiered_runs, policy, expected_calls):
    """The measured split on the M11 workload: every compaction extractive,
    zero model calls, zero model-tier maintenance tokens."""
    summary = tiered_runs["runs"][(policy, m11_runner.COMPACTOR_EXTRACTIVE_FIRST)]["summary"]
    compaction = summary["compaction"]
    assert compaction["compactor"]["tier"] == m11_runner.COMPACTOR_EXTRACTIVE_FIRST

    # Store receipts: every call extractive, every one the true zero.
    compactors = compaction["trigger_attribution"]["compactors"]
    assert compactors["extractive"]["calls"] == expected_calls
    assert compactors["model"]["calls"] == 0
    assert compactors["extractive"]["input_tokens"] == 0
    assert compactors["extractive"]["output_tokens"] == 0

    # The metered ledger's split agrees (the runner cross-checks fail-closed).
    metered = compaction["compactor"]["metered_attribution"]["maintenance"]
    assert metered == {"extractive_calls": expected_calls, "model_calls": 0}

    # The M12 lifecycle ledger: maintenance tokens are a KNOWN exact zero —
    # not None (unknown), not estimated.
    ledger = summary["lifecycle_economics"]["consumer_reported"]["lattice"]
    maintenance = ledger["maintenance"]
    assert maintenance["summarizer_calls"] == expected_calls
    assert maintenance["unknown_usage_calls"] == 0
    assert maintenance["input_tokens"] == 0
    assert maintenance["output_tokens"] == 0

    # Model-tier maintenance tokens under the tiered policy: exactly 0, vs
    # the model-only reference's estimator-measured volume.
    tiered_est = summary["lifecycle_economics"]["estimator_derived"]["lattice"]["maintenance"]
    assert tiered_est["summarizer_calls"] == 0
    assert tiered_est["total_tokens"] == 0
    reference = tiered_runs["runs"][(policy, m11_runner.COMPACTOR_MODEL_ONLY)]["summary"]
    ref_est = reference["lifecycle_economics"]["estimator_derived"]["lattice"]["maintenance"]
    assert ref_est["summarizer_calls"] == expected_calls
    assert ref_est["total_tokens"] > 0  # the volume the tier eliminates


@pytest.mark.parametrize("policy", ["eager", "lazy"])
def test_model_only_default_unchanged(tiered_runs, policy):
    """The model-only default stays the historical behavior: every call is
    attributed model, and the estimator measures the full volume."""
    summary = tiered_runs["runs"][(policy, m11_runner.COMPACTOR_MODEL_ONLY)]["summary"]
    compaction = summary["compaction"]
    assert compaction["compactor"]["tier"] == m11_runner.COMPACTOR_MODEL_ONLY
    compactors = compaction["trigger_attribution"]["compactors"]
    assert compactors["model"]["calls"] == compaction["ledger_summarizer_calls"]
    assert compactors["extractive"]["calls"] == 0
    metered = compaction["compactor"]["metered_attribution"]
    for bucket in ("write", "maintenance"):
        split = metered[bucket]
        assert split["extractive_calls"] + split["model_calls"] == \
            summary["lifecycle_economics"]["consumer_reported"]["lattice"][bucket]["summarizer_calls"]


def test_run_rejects_undeclared_compactor(tiered_runs, tmp_path):
    with pytest.raises(m11_runner.RunnerError, match="compactor"):
        m11_runner.run(tiered_runs["workload"], tmp_path / "out",
                       seed=0, compactor="sometimes")


def test_cli_compactor_closed_flag(tiered_runs, capsys):
    workload = str(tiered_runs["workload"])
    assert m11_runner.main(["--workload", workload, "--dry-run",
                            "--compactor", "extractive-first"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["compactor"] == "extractive-first"
    assert m11_runner.main(["--workload", workload, "--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["compactor"] == "model-only"  # default
    with pytest.raises(SystemExit):  # argparse rejects the undeclared value
        m11_runner.main(["--workload", workload, "--dry-run",
                         "--compactor", "sometimes"])


# ---------------------------------------------------------------------------
# Store-level gate geometry: the split on the direct write path.
# ---------------------------------------------------------------------------

def test_store_level_gate_geometry_fully_extractive(tiered_runs):
    """The M11 event stream through the store's DIRECT write path (the gate
    geometry) under the tiered stack: every compaction — ingest write-path
    included — is extractive, zero model calls, zero model tokens."""
    workload = tiered_runs["workload"]
    manifest = tiered_runs["manifest"]
    events, _queries, _ = gen.read_workload(workload)
    schedule = [int(t) for t in manifest["aging_schedule"]]
    query_at = int(manifest["sim_clock"]["query_at"])

    inner = _RecordingSummarizer()
    store = MemoryStore(ExtractiveFirstSummarizer(inner),
                        beta_a=0.08, beta_r=0.2, eta=0.1, gamma=0.1,
                        kappa=0.1, tau_s=0.1, theta_merge=0.95, K=4,
                        capacity=10000, start_aging_loop=False,
                        compaction_policy="lazy")
    embedding = np.asarray([1.0, 0.5, 0.25, 0.125], dtype=np.float32)
    try:
        for event in events:
            item = store.add(event["text"], embedding, meta={"no_merge": "1"})
            item.timestamp = float(event["timestamp"])
        for now in schedule:
            store.decay_step(now=float(now))
        store.compact_idle_batch(now=float(query_at))
        report = store.compaction_trigger_report()
    finally:
        store.close()
    assert report["calls"] == 296  # 294 crossings + 2 idle-batch closures
    assert report["compactors"]["extractive"]["calls"] == 296
    assert report["compactors"]["model"]["calls"] == 0
    assert report["compactors"]["extractive"]["input_tokens"] == 0
    assert inner.calls == []  # the model tier never fired
    # Every receipt is usage-known at the true zero.
    assert report["triggers"]["aging_threshold"]["unknown_usage_calls"] == 0
    assert report["triggers"]["idle_batch"]["unknown_usage_calls"] == 0
