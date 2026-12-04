"""M11 long-horizon workload generator: determinism, seal, schema, arcs, novelty.

No model, no tokenizer, no network. Generation is exercised twice and compared
byte-for-byte; the seal is tampered to prove detection; correction chains are
checked consistent; hot/cold arcs and the five-measurement query battery are
asserted; and the corpus is asserted to share zero word 8-grams with every
prior corpus (dev fixtures, pilot216/heldout/heldout2/heldout3, curriculum),
reusing the M8 leakage method.
"""

import hashlib
import json
from pathlib import Path
import re

import pytest

from scripts.m8_battery import sealed_workloads as sealed
from scripts.m9_curriculum import generate as curriculum_generate
from scripts.m11_longhaul import generate as m11

SCRIPTS_ROOT = Path(__file__).parent.parent / "scripts"
DEV_FIXTURES = SCRIPTS_ROOT / "m8_battery" / "fixtures"


# --- leakage helpers (the M8 word 8-gram method) -----------------------------


def _word_ngrams(text, n=8):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[index : index + n]) for index in range(len(words) - n + 1)}


def _corpus_ngrams(paths):
    grams = set()
    for path in paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        texts = [event["text"] for event in raw["events"]] + [raw["query"]]
        texts += [claim["value"] for claim in raw["truth"] if type(claim.get("value")) is str]
        for text in texts:
            grams |= _word_ngrams(text)
    return grams


def _strings_deep(node):
    if type(node) is str:
        yield node
    elif type(node) is dict:
        for value in node.values():
            yield from _strings_deep(value)
    elif type(node) is list:
        for item in node:
            yield from _strings_deep(item)


def _jsonl_ngrams(paths):
    grams = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            for text in _strings_deep(json.loads(line)):
                grams |= _word_ngrams(text)
    return grams


def _workload_ngrams(out_dir):
    """Word 8-grams over a long-horizon workload's events, queries and truth."""
    grams = set()
    for line in (Path(out_dir) / "events.jsonl").read_text(encoding="utf-8").splitlines():
        grams |= _word_ngrams(json.loads(line)["text"])
    for query in json.loads((Path(out_dir) / "queries.json").read_text(encoding="utf-8")):
        grams |= _word_ngrams(query["question"])
        for claim in query["truth"]:
            if type(claim.get("value")) is str:
                grams |= _word_ngrams(claim["value"])
    return grams


def _curriculum_out_files():
    return sorted(SCRIPTS_ROOT.glob("*curriculum*/out/*.jsonl"))


# --- determinism --------------------------------------------------------------


def test_generation_is_byte_identical(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    manifest_a = m11.generate_workload(first)
    manifest_b = m11.generate_workload(second)

    assert (first / "events.jsonl").read_bytes() == (second / "events.jsonl").read_bytes()
    assert (first / "queries.json").read_bytes() == (second / "queries.json").read_bytes()

    for manifest in (manifest_a, manifest_b):
        manifest = dict(manifest)
        manifest.pop("generated_at_commit")
        # digests are derived from the artifacts, so they must already match
    assert manifest_a["set_digest"] == manifest_b["set_digest"]
    assert manifest_a["event_stream_digest"] == manifest_b["event_stream_digest"]

    manifest_a.pop("generated_at_commit")
    manifest_b.pop("generated_at_commit")
    assert manifest_a == manifest_b


def test_seed_is_pinned():
    assert m11.SEED == 20261205
    assert m11.WORKLOAD["seed"] == 20261205


# --- seal ----------------------------------------------------------------------


def test_seal_verification_roundtrip(tmp_path):
    out = tmp_path / "longhaul"
    expected = m11.generate_workload(out)
    manifest = m11.verify_seal(out)
    assert manifest["set_digest"] == expected["set_digest"]
    assert manifest["event_stream_digest"] == m11.event_stream_digest((out / "events.jsonl").read_bytes())


def test_seal_detects_tampered_event_byte(tmp_path):
    out = tmp_path / "longhaul"
    m11.generate_workload(out)
    events = out / "events.jsonl"
    payload = events.read_bytes()
    changed = payload.replace(b"phase is", b"phase at", 1)
    assert changed != payload
    events.write_bytes(changed)
    with pytest.raises(m11.SealError, match="sha256 mismatch"):
        m11.verify_seal(out)


def test_seal_detects_missing_artifact(tmp_path):
    out = tmp_path / "longhaul"
    m11.generate_workload(out)
    (out / "queries.json").unlink()
    with pytest.raises(m11.SealError, match="missing artifact"):
        m11.verify_seal(out)


# --- schema and corrections ----------------------------------------------------


def test_workload_validates_against_schema(tmp_path):
    out = tmp_path / "longhaul"
    m11.generate_workload(out)
    events, queries, _manifest = m11.read_workload(out)
    m11.validate_history(events, queries)  # raises on any deviation


def test_correction_chains_are_consistent(tmp_path):
    out = tmp_path / "longhaul"
    m11.generate_workload(out)
    events, _queries, _manifest = m11.read_workload(out)
    by_id = {e["record_id"]: e for e in events}
    corrected = set()
    correction_count = 0
    for e in events:
        if e["corrects"] is None:
            continue
        correction_count += 1
        pred = by_id[e["corrects"]]
        assert (pred["source_id"], pred["fact_key"]) == (e["source_id"], e["fact_key"])
        assert pred["scope"] == e["scope"]
        assert e["version"] > pred["version"]
        assert e["timestamp"] >= pred["timestamp"]
        assert e["corrects"] not in corrected, "predecessor corrected twice"
        corrected.add(e["corrects"])
    assert correction_count == sum(1 for e in events if e["corrects"] is not None)
    assert correction_count >= 30, "a long-horizon workload needs many corrections"


def test_record_ids_contiguous_and_timestamps_monotone(tmp_path):
    out = tmp_path / "longhaul"
    m11.generate_workload(out)
    events, _queries, _manifest = m11.read_workload(out)
    assert [e["record_id"] for e in events] == list(range(len(events)))
    timestamps = [e["timestamp"] for e in events]
    assert timestamps == sorted(timestamps)
    assert min(timestamps) >= m11.SIM_EPOCH
    assert max(timestamps) <= m11.SIM_END


def test_correction_chains_are_adjacent(tmp_path):
    # Every correction points at the IMMEDIATELY preceding version of its
    # (topic, fact_key) chain: v_k corrects v_{k-1}, including the v2->v1
    # edge (the chain head is a real predecessor). The 2026-12-04 generator
    # defect dropped v2->v1 (truthiness guard on the 0-based index) and
    # shifted later edges one version back; the RAG arm's admission contract
    # hard-rejects the resulting unchained duplicates.
    out = tmp_path / "longhaul"
    m11.generate_workload(out)
    events, _queries, _manifest = m11.read_workload(out)
    by_key = {}
    for e in events:
        by_key.setdefault((e["metadata"]["topic"], e["fact_key"]), {})[e["version"]] = e
    chained = 0
    for chain in by_key.values():
        for version, event in chain.items():
            if version == 1:
                assert event["corrects"] is None
                continue
            chained += 1
            predecessor = chain[version - 1]
            assert event["corrects"] == predecessor["record_id"], (
                f"v{version} of {event['fact_key']} must correct v{version - 1}")
    assert chained >= 40


# --- arcs and content ----------------------------------------------------------


def test_hot_and_cold_arcs_are_both_present(tmp_path):
    out = tmp_path / "longhaul"
    manifest = m11.generate_workload(out)
    events, _queries, _manifest = m11.read_workload(out)
    arcs = {e["metadata"]["arc"] for e in events}
    assert arcs == {"hot", "cold"}
    cold = sum(1 for e in events if e["metadata"]["arc"] == "cold")
    hot = sum(1 for e in events if e["metadata"]["arc"] == "hot")
    assert cold > 0 and hot > 0
    assert manifest["event_count"] >= 200, "long-horizon = hundreds of related writes"


def test_topic_clustering_has_material(tmp_path):
    out = tmp_path / "longhaul"
    m11.generate_workload(out)
    events, _queries, _manifest = m11.read_workload(out)
    per_topic = {}
    for e in events:
        per_topic[e["metadata"]["topic"]] = per_topic.get(e["metadata"]["topic"], 0) + 1
    # Some topics have many related writes (compaction/merge material).
    assert max(per_topic.values()) >= 8
    assert len(per_topic) >= 20


def test_injection_events_are_marked_and_not_truth(tmp_path):
    out = tmp_path / "longhaul"
    manifest = m11.generate_workload(out)
    events, queries, _manifest = m11.read_workload(out)
    injections = [e for e in events if e["metadata"].get("adversarial_injected")]
    assert len(injections) == manifest["injection_count"]
    assert manifest["injection_count"] >= 1
    for e in injections:
        assert e["metadata"]["untrusted_instruction_text"] is True
    injection_keys = {e["fact_key"] for e in injections}
    truth_keys = {claim["key"] for q in queries for claim in q["truth"]}
    assert injection_keys.isdisjoint(truth_keys)


def test_cookbook_episodes_have_outcomes(tmp_path):
    out = tmp_path / "longhaul"
    m11.generate_workload(out)
    events, _queries, _manifest = m11.read_workload(out)
    episodes = [e for e in events if e["metadata"]["entity_kind"] == "cookbook"]
    assert len(episodes) >= 8
    assert all(e["metadata"].get("outcome") in ("success", "failure") for e in episodes)
    assert any(e["metadata"]["outcome"] == "failure" for e in episodes)


# --- query battery and the five gate measurements ------------------------------


def test_query_battery_covers_five_measurement_classes(tmp_path):
    out = tmp_path / "longhaul"
    manifest = m11.generate_workload(out)
    counts = manifest["query_counts"]
    assert set(counts) == set(m11._QUERY_CLASSES)
    assert all(counts[name] > 0 for name in m11._QUERY_CLASSES)


def test_five_gate_measurements_are_declared(tmp_path):
    out = tmp_path / "longhaul"
    manifest = m11.generate_workload(out)
    measurements = manifest["measurements"]
    assert set(measurements) == {
        "read_cost",
        "correction_fidelity",
        "gist_correctness",
        "cookbook_transfer",
        "fallback",
    }
    for name, decl in measurements.items():
        for cls in decl["query_classes"]:
            assert cls in m11._QUERY_CLASSES


def test_every_query_has_truth_and_answer_record(tmp_path):
    out = tmp_path / "longhaul"
    m11.generate_workload(out)
    _events, queries, _manifest = m11.read_workload(out)
    for q in queries:
        assert q["truth"], q["query_id"]
        assert set(q["answer_record"]) == {"read_cost", "answer", "verdict", "superseded_values_rejected"}
        assert set(q["answer_record"]["read_cost"]) == {"input_tokens", "output_tokens", "drilldown_tokens"}


def test_conflict_queries_require_preservation(tmp_path):
    out = tmp_path / "longhaul"
    m11.generate_workload(out)
    _events, queries, _manifest = m11.read_workload(out)
    conflicts = [q for q in queries if q["class"] == "conflict_preservation"]
    assert conflicts
    for q in conflicts:
        assert q["requires_conflict_preservation"] is True
        assert len(q["truth"]) == 2


# --- simulated clock and injection seam ----------------------------------------


def test_sim_clock_and_aging_schedule_are_declared(tmp_path):
    out = tmp_path / "longhaul"
    manifest = m11.generate_workload(out)
    assert manifest["sim_clock"]["horizon_days"] == 42
    assert len(manifest["aging_schedule"]) >= 2
    schedule = manifest["aging_schedule"]
    assert schedule == sorted(set(schedule))
    assert all(m11.SIM_EPOCH <= t <= m11.SIM_END for t in schedule)
    assert manifest["injection_seam"]["clock_field"] == "event.timestamp (integer sim seconds)"


# --- corpus novelty (leakage) --------------------------------------------------


@pytest.fixture(scope="module")
def _prior_corpora(tmp_path_factory):
    """Regenerate all prior corpora once for the leakage test."""
    base = tmp_path_factory.mktemp("priors")
    corpora = {}
    for workload in ("pilot", "heldout", "heldout2", "heldout3"):
        out = base / workload
        sealed.generate_workload(workload, out)
        corpora[workload] = _corpus_ngrams(sorted((out / "scenarios").glob("*.json")))
    corpora["dev_fixtures"] = _corpus_ngrams(sorted(DEV_FIXTURES.glob("*.json")))
    # Generate a fresh curriculum so this leg is never vacuous.
    curriculum_dir = base / "curriculum" / "out"
    curriculum_generate.generate(curriculum_dir)
    corpora["curriculum_out"] = _jsonl_ngrams(sorted(curriculum_dir.glob("*.jsonl")))
    for path in _curriculum_out_files():
        corpora["curriculum_out"] |= _jsonl_ngrams([path])
    return corpora


def test_zero_word_8gram_overlap_with_all_prior_corpora(tmp_path, _prior_corpora):
    out = tmp_path / "longhaul"
    m11.generate_workload(out)
    mine = _workload_ngrams(out)
    assert mine, "generated ngrams are empty"
    for name, grams in sorted(_prior_corpora.items()):
        overlap = mine & grams
        assert not overlap, f"longhaul shares 8-grams with {name}: {sorted(overlap)[:5]}"


def test_event_stream_digest_is_sha256_of_events_jsonl(tmp_path):
    out = tmp_path / "longhaul"
    manifest = m11.generate_workload(out)
    expected = hashlib.sha256((out / "events.jsonl").read_bytes()).hexdigest()
    assert manifest["event_stream_digest"] == expected
