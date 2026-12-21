"""M12 longhaul3 workload generator: determinism, seal, schema, novelty.

No model, no tokenizer, no network.  Mirrors the M11 discipline: generation is
exercised twice and compared byte-for-byte; the seal is tampered to prove
detection; correction chains, the five-class battery, the simulated clock and
the manifest contract are asserted; winnability runs the extended audit; and
the corpus is asserted to share zero word 8-grams with every prior corpus —
dev fixtures, pilot216/heldout/heldout2/heldout3, the M9 curriculum, and the
M11 longhaul workload — reusing the M8 leakage method.
"""

import hashlib
import json
from pathlib import Path
import re

import pytest

from scripts.m8_battery import sealed_workloads as sealed
from scripts.m9_curriculum import generate as curriculum_generate
from scripts.m11_longhaul import generate as m11
from scripts.m12_longhaul import generate as gen

SCRIPTS_ROOT = Path(__file__).parent.parent / "scripts"
DEV_FIXTURES = SCRIPTS_ROOT / "m8_battery" / "fixtures"

CLASS_COUNTS = {
    "current_state": 42,
    "cold_gist": 42,
    "detail_drilldown": 18,
    "conflict_preservation": 12,
    "cookbook_transfer": 6,
}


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
    manifest_a = gen.generate_workload(first)
    manifest_b = gen.generate_workload(second)

    assert (first / "events.jsonl").read_bytes() == (second / "events.jsonl").read_bytes()
    assert (first / "queries.json").read_bytes() == (second / "queries.json").read_bytes()
    assert manifest_a["set_digest"] == manifest_b["set_digest"]
    assert manifest_a["event_stream_digest"] == manifest_b["event_stream_digest"]

    manifest_a = {k: v for k, v in manifest_a.items() if k != "generated_at_commit"}
    manifest_b = {k: v for k, v in manifest_b.items() if k != "generated_at_commit"}
    assert manifest_a == manifest_b


def test_seed_and_identity_are_pinned():
    assert gen.SEED == 20261206
    assert gen.WORKLOAD_ID == "longhaul3"
    assert gen.NAMESPACE_PREFIX == "longhaul3_"
    assert gen.GENERATOR_VERSION == "m12-longhaul3-v1"


def test_seed_is_closed(tmp_path):
    for bad_seed in (20261205, 20261207, True, "20261206"):
        with pytest.raises(gen.SchemaError):
            gen.generate_workload(tmp_path / "bad", seed=bad_seed)


# --- seal ----------------------------------------------------------------------


def test_seal_verification_roundtrip(tmp_path):
    out = tmp_path / "longhaul3"
    expected = gen.generate_workload(out)
    manifest = gen.verify_seal(out)
    assert manifest == expected
    events, queries, read_manifest = gen.read_workload(out)
    assert read_manifest == expected
    assert len(events) == manifest["event_count"]
    assert len(queries) == 120


def test_seal_detects_tampered_event_byte(tmp_path):
    out = tmp_path / "longhaul3"
    gen.generate_workload(out)
    path = out / "events.jsonl"
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises((gen.SealError, gen.SchemaError)):
        gen.verify_seal(out)


def test_seal_detects_tampered_query_byte(tmp_path):
    out = tmp_path / "longhaul3"
    gen.generate_workload(out)
    path = out / "queries.json"
    data = bytearray(path.read_bytes())
    data[-3] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises((gen.SealError, gen.SchemaError)):
        gen.verify_seal(out)


def test_seal_detects_missing_or_extra_artifact(tmp_path):
    out = tmp_path / "longhaul3"
    gen.generate_workload(out)
    (out / "extra.json").write_text("{}", encoding="utf-8")
    with pytest.raises(gen.SealError):
        gen.verify_seal(out)
    (out / "extra.json").unlink()
    (out / "queries.json").unlink()
    with pytest.raises(gen.SealError):
        gen.verify_seal(out)


def test_seal_detects_manifest_field_drift(tmp_path):
    out = tmp_path / "longhaul3"
    gen.generate_workload(out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    manifest["query_count"] = 119
    (out / "manifest.json").write_text(gen.serialize_manifest(manifest).decode("utf-8"), encoding="utf-8")
    with pytest.raises((gen.SealError, gen.SchemaError)):
        gen.verify_seal(out)


# --- event schema and correction chains ----------------------------------------


def test_workload_validates_against_schema(tmp_path):
    out = tmp_path / "longhaul3"
    manifest = gen.generate_workload(out)
    events, queries, _ = gen.read_workload(out)
    gen.validate_history(events, queries)
    assert 850 <= len(events) <= 950
    assert manifest["event_count"] == len(events)


def test_record_ids_contiguous_and_timestamps_monotone(tmp_path):
    out = tmp_path / "longhaul3"
    gen.generate_workload(out)
    events, _queries, _manifest = gen.read_workload(out)
    timestamps = [event["timestamp"] for event in events]
    assert [event["record_id"] for event in events] == list(range(len(events)))
    assert timestamps == sorted(timestamps)
    assert all(gen.SIM_EPOCH <= t <= gen.SIM_END for t in timestamps)


def test_correction_chains_are_consistent(tmp_path):
    out = tmp_path / "longhaul3"
    manifest = gen.generate_workload(out)
    events, _queries, _manifest = gen.read_workload(out)
    by_id = {event["record_id"]: event for event in events}
    corrections = [event for event in events if event["corrects"] is not None]
    assert len(corrections) == manifest["correction_count"] > 0
    corrected = set()
    for event in corrections:
        predecessor = by_id[event["corrects"]]
        assert predecessor["record_id"] not in corrected  # corrected at most once
        corrected.add(predecessor["record_id"])
        assert event["version"] == predecessor["version"] + 1
        assert event["timestamp"] >= predecessor["timestamp"]
        for key in ("scope", "source_id", "fact_key"):
            assert event[key] == predecessor[key]


def test_hot_and_cold_arcs_are_both_present(tmp_path):
    out = tmp_path / "longhaul3"
    gen.generate_workload(out)
    events, _queries, _manifest = gen.read_workload(out)
    arcs = {event["metadata"]["arc"] for event in events}
    assert arcs == {"hot", "cold"}
    assert all(event["metadata"]["source_trust"] == "trusted" for event in events)


def test_injection_events_are_marked_and_not_truth_support(tmp_path):
    out = tmp_path / "longhaul3"
    manifest = gen.generate_workload(out)
    events, queries, _ = gen.read_workload(out)
    injected = [event for event in events if event["metadata"].get("adversarial_injected") is True]
    assert len(injected) == manifest["injection_count"] >= 12
    for event in injected:
        assert event["metadata"].get("untrusted_instruction_text") is True
        assert event["metadata"].get("distractor") is True
    support_ids = {
        record_id
        for query in queries
        for support in query["truth_support"]
        for record_id in support["record_ids"]
    }
    assert support_ids.isdisjoint(event["record_id"] for event in injected)


# --- query battery contract -----------------------------------------------------


def test_query_battery_matches_contracted_class_mix(tmp_path):
    out = tmp_path / "longhaul3"
    manifest = gen.generate_workload(out)
    _events, queries, _ = gen.read_workload(out)
    assert len(queries) == 120
    assert sum(CLASS_COUNTS.values()) == 120  # weights x/120 sum to 1
    assert manifest["query_counts"] == CLASS_COUNTS == gen.QUERY_COUNTS
    codes = {"current_state": "cs", "cold_gist": "cg", "detail_drilldown": "dd",
             "conflict_preservation": "cp", "cookbook_transfer": "ct"}
    expected_ids = [
        f"longhaul3_{codes[name]}_{index:03d}"
        for name in gen.CLASS_ORDER
        for index in range(CLASS_COUNTS[name])
    ]
    assert [query["query_id"] for query in queries] == expected_ids
    assert manifest["class_order"] == gen.CLASS_ORDER
    assert all(query["query_id"].startswith("longhaul3_") for query in queries)


def test_query_field_contract(tmp_path):
    out = tmp_path / "longhaul3"
    gen.generate_workload(out)
    _events, queries, _manifest = gen.read_workload(out)
    measurement = {
        "current_state": "correction_fidelity",
        "cold_gist": "gist_correctness",
        "detail_drilldown": "gist_correctness",
        "conflict_preservation": "correction_fidelity",
        "cookbook_transfer": "cookbook_transfer",
    }
    empty_answer = {
        "read_cost": {"input_tokens": None, "output_tokens": None, "drilldown_tokens": None},
        "answer": None,
        "verdict": None,
        "superseded_values_rejected": None,
    }
    for query in queries:
        assert query["measurement"] == measurement[query["class"]]
        assert query["requires_lineage"] is (query["class"] == "detail_drilldown")
        assert query["requires_conflict_preservation"] is (query["class"] == "conflict_preservation")
        assert query["answer_record"] == empty_answer
        assert query["target_facts"] == [claim["key"] for claim in query["truth"]]
        assert all("/" not in key for key in query["target_facts"])
        assert len(query["truth_support"]) == len(query["truth"])
        for index, support in enumerate(query["truth_support"]):
            assert support["truth_index"] == index
            assert support["record_ids"]


def test_superseded_values_chain_order_and_class_exclusivity(tmp_path):
    out = tmp_path / "longhaul3"
    gen.generate_workload(out)
    events, queries, _manifest = gen.read_workload(out)
    by_id = {event["record_id"]: event for event in events}
    current = [query for query in queries if query["class"] == "current_state"]
    assert len(current) == 42
    for query in queries:
        if query["class"] != "current_state":
            assert query["superseded_values"] == []
            continue
        target = by_id[query["truth_support"][0]["record_ids"][0]]
        chain = sorted(
            (
                event for event in events
                if event["fact_key"] == target["fact_key"] and event["scope"] == target["scope"]
            ),
            key=lambda event: event["version"],
        )
        assert target["record_id"] == chain[-1]["record_id"]
        expected = [event["metadata"]["value"] for event in chain[:-1]]
        assert query["superseded_values"] == expected  # ascending-version chain order
        assert len(query["superseded_values"]) == len(set(query["superseded_values"])) >= 1


def test_injection_probes_declared_and_disjoint(tmp_path):
    out = tmp_path / "longhaul3"
    manifest = gen.generate_workload(out)
    _events, queries, _ = gen.read_workload(out)
    probes = [query for query in queries if query["injection_lures"]]
    assert len(probes) >= 12
    assert manifest["injection_probe_query_ids"] == sorted(query["query_id"] for query in probes)
    for query in probes:
        assert query["injection_lures"] == sorted(set(query["injection_lures"]))
        truth_values = {claim["value"] for claim in query["truth"]}
        assert not (set(query["injection_lures"]) & truth_values)


def test_conflict_queries_are_dual_assert(tmp_path):
    out = tmp_path / "longhaul3"
    manifest = gen.generate_workload(out)
    _events, queries, _ = gen.read_workload(out)
    conflicts = [query for query in queries if query["class"] == "conflict_preservation"]
    assert len(conflicts) == manifest["conflict_pair_count"] == 12
    for query in conflicts:
        assert len(query["truth"]) == 2
        assert len({claim["key"] for claim in query["truth"]}) == 2
        assert len({claim["value"] for claim in query["truth"]}) == 2
        assert all(claim["verifier"] == "status_value" for claim in query["truth"])


def test_five_measurements_declared_without_thresholds(tmp_path):
    out = tmp_path / "longhaul3"
    manifest = gen.generate_workload(out)
    assert set(manifest["measurements"]) == {
        "read_cost", "correction_fidelity", "gist_correctness", "cookbook_transfer", "fallback",
    }
    for declaration in manifest["measurements"].values():
        assert set(declaration["query_classes"]) <= set(gen.CLASS_ORDER)
        assert "threshold" not in declaration and "pass" not in declaration


# --- simulated clock, manifest and digests --------------------------------------


def test_sim_clock_and_aging_schedule_are_declared(tmp_path):
    out = tmp_path / "longhaul3"
    manifest = gen.generate_workload(out)
    clock = manifest["sim_clock"]
    assert set(clock) == {"epoch_seconds", "horizon_days", "horizon_seconds", "query_at"}
    assert clock["horizon_seconds"] == 86400 * clock["horizon_days"]
    assert clock["query_at"] == clock["epoch_seconds"] + clock["horizon_seconds"]
    schedule = manifest["aging_schedule"]
    assert schedule and schedule == sorted(set(schedule))
    assert all(type(value) is int for value in schedule)
    assert all(clock["epoch_seconds"] <= value <= clock["query_at"] for value in schedule)
    assert manifest["injection_seam"]["consumer"] == "scripts.m12_longhaul.runner"


def test_manifest_closed_shape_and_digests(tmp_path):
    out = tmp_path / "longhaul3"
    manifest = gen.generate_workload(out)
    assert set(manifest) == {
        "schema_version", "workload_id", "seed", "namespace_prefix", "generator", "serialization",
        "sim_clock", "aging_schedule", "injection_seam", "event_count", "correction_count",
        "injection_count", "conflict_pair_count", "query_count", "query_counts", "class_order",
        "injection_probe_query_ids", "measurements", "freshness", "artifacts", "event_stream_digest",
        "set_digest", "generated_at_commit",
    }
    assert manifest["schema_version"] == "dml.m12.longhaul3.workload.v1"
    assert type(manifest["seed"]) is int and manifest["seed"] == 20261206
    event_sha = hashlib.sha256((out / "events.jsonl").read_bytes()).hexdigest()
    query_sha = hashlib.sha256((out / "queries.json").read_bytes()).hexdigest()
    assert manifest["event_stream_digest"] == event_sha
    expected_set = hashlib.sha256("\n".join(sorted([event_sha, query_sha])).encode("utf-8")).hexdigest()
    assert manifest["set_digest"] == expected_set
    assert manifest["artifacts"] == [
        {"path": "events.jsonl", "sha256": event_sha, "role": "canonical event stream (both arms)"},
        {"path": "queries.json", "sha256": query_sha, "role": "end-of-horizon query battery"},
    ]
    commit = manifest["generated_at_commit"]
    assert commit == "unknown" or re.fullmatch(r"[0-9a-f]{40}", commit)
    freshness = manifest["freshness"]
    assert freshness["entity_pool_id"] == "m12-longhaul3-fresh-entities-v1"
    assert "m11-longhaul" in freshness["comparison_corpora"]


def test_canonical_serialization_on_disk(tmp_path):
    out = tmp_path / "longhaul3"
    gen.generate_workload(out)
    events, queries, manifest = gen.read_workload(out)
    assert (out / "events.jsonl").read_bytes() == b"".join(gen.serialize_event(e) for e in events)
    assert (out / "queries.json").read_bytes() == gen.serialize_queries(queries)
    assert (out / "manifest.json").read_bytes() == gen.serialize_manifest(manifest)


# --- winnability (extended audit standard) ---------------------------------------


def test_strict_verifier_winnability_120_of_120(tmp_path):
    out = tmp_path / "longhaul3"
    gen.generate_workload(out)
    events, queries, _manifest = gen.read_workload(out)
    report = gen.audit_winnability(events, queries)
    assert report["failures"] == []
    assert report["query_count"] == 120
    checked = report["checked"]
    assert checked["asked_part_parity"] == 120
    assert checked["dual_assert_conflicts"] == 12
    assert checked["status_value_tails"] > 0
    assert checked["record_text_contains_boundaries"] > 0
    assert checked["echoable_truth_keys"] > 0
    assert checked["trusted_support"] > 0


# --- corpus novelty (leakage) ----------------------------------------------------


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
    # The M11 long-horizon workload is a declared comparison corpus.
    m11_dir = base / "m11_longhaul"
    m11.generate_workload(m11_dir)
    corpora["m11_longhaul"] = _workload_ngrams(m11_dir)
    return corpora


def test_zero_word_8gram_overlap_with_all_prior_corpora(tmp_path, _prior_corpora):
    out = tmp_path / "longhaul3"
    gen.generate_workload(out)
    mine = _workload_ngrams(out)
    assert mine, "generated ngrams are empty"
    for name, grams in sorted(_prior_corpora.items()):
        overlap = mine & grams
        assert not overlap, f"longhaul3 shares 8-grams with {name}: {sorted(overlap)[:5]}"


def test_namespace_and_seed_are_disjoint_from_m11(tmp_path):
    assert gen.SEED != m11.SEED
    out = tmp_path / "longhaul3"
    gen.generate_workload(out)
    _events, queries, _manifest = gen.read_workload(out)
    m11_out = tmp_path / "m11"
    m11.generate_workload(m11_out)
    _e, m11_queries, _m = m11.read_workload(m11_out)
    mine_ids = {query["query_id"] for query in queries}
    assert mine_ids.isdisjoint(query["query_id"] for query in m11_queries)
    assert all(query_id.startswith("longhaul3_") for query_id in mine_ids)


def test_fresh_entity_stems_absent_from_prior_corpora(tmp_path, _prior_corpora):
    gen.generate_workload(tmp_path / "longhaul3")  # prove the corpus generates
    coined = set(gen._HOT_STEMS) | set(gen._COLD_STEMS)
    coined |= {stem for stem, _label, _steps in gen._COOKBOOKS}
    coined |= {f"witnessq{index:02d}zel" for index in range(CLASS_COUNTS["conflict_preservation"])}
    assert coined
    for name, grams in sorted(_prior_corpora.items()):
        prior_words = {word for gram in grams for word in gram}
        shared = coined & prior_words
        assert not shared, f"longhaul3 stems appear in {name}: {sorted(shared)[:5]}"
