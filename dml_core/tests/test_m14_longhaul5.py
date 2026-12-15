"""M14 longhaul5 workload variant: determinism, seal, schema, novelty, runner seam.

longhaul4 is burned for training by the M14 over-abstention decomposition
(docs/m14-charter-2026-12-14.md, Track C); longhaul5 is the fresh, one-shot
gate set: new seed (20261214), namespace (longhaul5_), entity pools and
template families, same scale and class mix (888 events, 120 queries at
42/42/18/12/6 per amendment 1), same closed schema/serialization so the
frozen M12 runner consumes it unchanged.  These tests pin the variant
identity, prove byte-identical regeneration, seal integrity and the extended
winnability audit, and prove zero word-8-gram overlap with every prior
corpus — dev fixtures, pilot216/heldout/heldout2/heldout3, the M9
curriculum, the M11 longhaul workload, AND generated longhaul3 and longhaul4
(both burned legs) — reusing the M8 leakage method from test_m12_longhaul.
Every status_value record family is also pinned to the canonical
" is <value>." tail (the longhaul4 template-tail lesson, applied up front).
"""

import pytest

from scripts.m8_battery import sealed_workloads as sealed
from scripts.m9_curriculum import generate as curriculum_generate
from scripts.m11_longhaul import generate as m11
from scripts.m12_longhaul import generate as gen
from scripts.m12_longhaul import runner
from test_m12_longhaul import (
    CLASS_COUNTS,
    DEV_FIXTURES,
    _corpus_ngrams,
    _curriculum_out_files,
    _jsonl_ngrams,
    _workload_ngrams,
)

LONGHAUL3_SET_DIGEST = "d2f9f23bab25f4b77fd65a61f927e84582bca15c2e8f0e330088469c021094fc"
LONGHAUL3_EVENT_DIGEST = "ccbaa745cc522c05761d8d49475425f3bbbb603ccce40b47cbdc7a7daa5cfee7"
LONGHAUL4_SET_DIGEST = "c18108690e778bdd93c1458c657d4b18f9edaf94c09dfae0028e0a9dd876c7a3"
LONGHAUL4_EVENT_DIGEST = "615cc0f8e917e96f7fef92b6162faf74277ecc886b2b90b10759177fda1278bb"


# --- variant identity and determinism ------------------------------------------


def test_longhaul5_identity_is_pinned():
    assert gen.LONGHAUL5_SEED == 20261214
    assert gen.LONGHAUL5_WORKLOAD_ID == "longhaul5"
    assert gen.LONGHAUL5_NAMESPACE_PREFIX == "longhaul5_"
    assert gen.LONGHAUL5_GENERATOR_VERSION == "m14-longhaul5-v1"
    assert set(gen.VARIANTS) == {"longhaul3", "longhaul4", "longhaul5"}
    # longhaul3 defaults are untouched.
    assert gen.SEED == 20261206
    assert gen.WORKLOAD_ID == "longhaul3"
    assert gen.NAMESPACE_PREFIX == "longhaul3_"
    assert gen.GENERATOR_VERSION == "m12-longhaul3-v1"


def test_longhaul5_seed_is_closed(tmp_path):
    for bad_seed in (20261206, 20261212, 20261213, 20261215, True, "20261214"):
        with pytest.raises(gen.SchemaError):
            gen.generate_workload(tmp_path / "bad", seed=bad_seed, variant="longhaul5")
    with pytest.raises(gen.SchemaError):
        gen.generate_workload(tmp_path / "bad2", variant="unknown-variant")


def test_longhaul5_generation_is_byte_identical(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    manifest_a = gen.generate_workload(first, variant="longhaul5")
    manifest_b = gen.generate_workload(second, variant="longhaul5")

    assert (first / "events.jsonl").read_bytes() == (second / "events.jsonl").read_bytes()
    assert (first / "queries.json").read_bytes() == (second / "queries.json").read_bytes()
    assert (first / "manifest.json").read_bytes() == (second / "manifest.json").read_bytes()
    assert manifest_a == manifest_b


def test_prior_variant_digests_unchanged(tmp_path):
    """The variant refactor must not move the burned longhaul3/longhaul4 bytes."""
    manifest3 = gen.generate_workload(tmp_path / "longhaul3")
    assert manifest3["set_digest"] == LONGHAUL3_SET_DIGEST
    assert manifest3["event_stream_digest"] == LONGHAUL3_EVENT_DIGEST
    manifest4 = gen.generate_workload(tmp_path / "longhaul4", variant="longhaul4")
    assert manifest4["set_digest"] == LONGHAUL4_SET_DIGEST
    assert manifest4["event_stream_digest"] == LONGHAUL4_EVENT_DIGEST


# --- seal, schema and winnability -----------------------------------------------


def test_longhaul5_seal_roundtrip_and_tamper_detection(tmp_path):
    out = tmp_path / "longhaul5"
    expected = gen.generate_workload(out, variant="longhaul5")
    assert gen.verify_seal(out) == expected
    events, queries, read_manifest = gen.read_workload(out)
    assert read_manifest == expected
    assert len(events) == 888
    assert len(queries) == 120
    path = out / "events.jsonl"
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises((gen.SealError, gen.SchemaError)):
        gen.verify_seal(out)


def test_longhaul5_manifest_reflects_variant_on_same_schema(tmp_path):
    out = tmp_path / "longhaul5"
    manifest = gen.generate_workload(out, variant="longhaul5")
    _events, queries, _ = gen.read_workload(out)
    assert manifest["workload_id"] == "longhaul5"
    assert manifest["seed"] == 20261214 and type(manifest["seed"]) is int
    assert manifest["namespace_prefix"] == "longhaul5_"
    assert manifest["generator"] == "m14-longhaul5-v1"
    # The frozen seam: identical schema/serialization so the M12 runner is unchanged.
    assert manifest["schema_version"] == gen.SCHEMA_VERSION == "dml.m12.longhaul3.workload.v1"
    assert manifest["serialization"] == gen.SERIALIZATION
    assert manifest["query_counts"] == CLASS_COUNTS == gen.QUERY_COUNTS
    assert manifest["event_count"] == 888
    codes = {"current_state": "cs", "cold_gist": "cg", "detail_drilldown": "dd",
             "conflict_preservation": "cp", "cookbook_transfer": "ct"}
    expected_ids = [
        f"longhaul5_{codes[name]}_{index:03d}"
        for name in gen.CLASS_ORDER
        for index in range(CLASS_COUNTS[name])
    ]
    assert [query["query_id"] for query in queries] == expected_ids
    freshness = manifest["freshness"]
    assert freshness["entity_pool_id"] == "m14-longhaul5-fresh-entities-v1"
    assert freshness["template_family_set_id"] == "m14-longhaul5-fresh-templates-v1"
    assert "m12-longhaul3" in freshness["comparison_corpora"]
    assert "m13-longhaul4" in freshness["comparison_corpora"]
    families = {
        query["template_family"] for query in queries
    } | {event["metadata"]["template_family"] for event in gen.read_workload(out)[0]}
    assert families == frozenset(gen._lexicon("longhaul5").families.values())
    assert families.isdisjoint(gen.TEMPLATE_FAMILIES)
    assert families.isdisjoint(gen._lexicon("longhaul4").families.values())


def test_longhaul5_correction_chains_and_sim_clock(tmp_path):
    out = tmp_path / "longhaul5"
    manifest = gen.generate_workload(out, variant="longhaul5")
    events, _queries, _ = gen.read_workload(out)
    by_id = {event["record_id"]: event for event in events}
    corrections = [event for event in events if event["corrects"] is not None]
    assert len(corrections) == manifest["correction_count"] > 0
    corrected = set()
    for event in corrections:
        predecessor = by_id[event["corrects"]]
        assert predecessor["record_id"] not in corrected
        corrected.add(predecessor["record_id"])
        assert event["version"] == predecessor["version"] + 1
        assert event["timestamp"] >= predecessor["timestamp"]
        for key in ("scope", "source_id", "fact_key"):
            assert event[key] == predecessor[key]
    timestamps = [event["timestamp"] for event in events]
    assert timestamps == sorted(timestamps)
    assert all(gen.SIM_EPOCH <= t <= gen.SIM_END for t in timestamps)


def test_longhaul5_status_value_records_carry_the_canonical_tail(tmp_path):
    """The longhaul4 lesson, enforced up front: every status_value support
    record ends with the canonical " is <value>." form."""
    out = tmp_path / "longhaul5"
    gen.generate_workload(out, variant="longhaul5")
    events, queries, _manifest = gen.read_workload(out)
    by_id = {event["record_id"]: event for event in events}
    checked = 0
    for query in queries:
        for index, claim in enumerate(query["truth"]):
            if claim["verifier"] != "status_value":
                continue
            for record_id in query["truth_support"][index]["record_ids"]:
                text = by_id[record_id]["text"]
                assert text.endswith(f" is {claim['value']}."), (query["query_id"], text)
                checked += 1
    assert checked == 42 + 42 + 18 + 2 * 12  # cs + cg + dd + dual-assert conflicts


def test_longhaul5_strict_verifier_winnability_120_of_120(tmp_path):
    out = tmp_path / "longhaul5"
    gen.generate_workload(out, variant="longhaul5")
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


# --- runner seam (the frozen M12 runner consumes the variant) -------------------


def test_longhaul5_runner_decisive_pins_accept_declared_variant(tmp_path):
    out = tmp_path / "longhaul5"
    manifest = gen.generate_workload(out, variant="longhaul5")
    runner.validate_decisive_pins(manifest)
    events, queries, read_manifest, _bytes = runner.load_workload(out, decisive=True)
    assert len(events) == 888 and len(queries) == 120
    assert read_manifest == manifest
    report = runner.dry_run(out, decisive=True)
    assert report["decisive"] is True
    assert report["workload_id"] == "longhaul5"


def test_runner_decisive_pins_reject_cross_variant_identity(tmp_path):
    out = tmp_path / "longhaul5"
    manifest = gen.generate_workload(out, variant="longhaul5")
    for field, bad in (("seed", 20261212), ("namespace_prefix", "longhaul4_"),
                       ("generator", "m13-longhaul4-v1")):
        drifted = dict(manifest, **{field: bad})
        with pytest.raises(runner.RunnerError, match="decisive longhaul5 pins violated"):
            runner.validate_decisive_pins(drifted)
    # The longhaul3/longhaul4 pins behave exactly as before.
    lh3 = gen.generate_workload(tmp_path / "longhaul3")
    runner.validate_decisive_pins(lh3)
    with pytest.raises(runner.RunnerError, match="decisive longhaul3 pins violated"):
        runner.validate_decisive_pins(dict(lh3, seed=20261214))
    with pytest.raises(runner.RunnerError, match="workload_id must be longhaul3"):
        runner.validate_decisive_pins(dict(lh3, workload_id="mini"))
    lh4 = gen.generate_workload(tmp_path / "longhaul4", variant="longhaul4")
    runner.validate_decisive_pins(lh4)
    with pytest.raises(runner.RunnerError, match="decisive longhaul4 pins violated"):
        runner.validate_decisive_pins(dict(lh4, seed=20261214))


# --- corpus novelty (leakage), including both longhaul legs as comparison -------


@pytest.fixture(scope="module")
def _prior_corpora(tmp_path_factory):
    """Regenerate all prior corpora (plus longhaul3 and longhaul4) once for the
    leakage test."""
    base = tmp_path_factory.mktemp("priors")
    corpora = {}
    for workload in ("pilot", "heldout", "heldout2", "heldout3"):
        out = base / workload
        sealed.generate_workload(workload, out)
        corpora[workload] = _corpus_ngrams(sorted((out / "scenarios").glob("*.json")))
    corpora["dev_fixtures"] = _corpus_ngrams(sorted(DEV_FIXTURES.glob("*.json")))
    curriculum_dir = base / "curriculum" / "out"
    curriculum_generate.generate(curriculum_dir)
    corpora["curriculum_out"] = _jsonl_ngrams(sorted(curriculum_dir.glob("*.jsonl")))
    for path in _curriculum_out_files():
        corpora["curriculum_out"] |= _jsonl_ngrams([path])
    m11_dir = base / "m11_longhaul"
    m11.generate_workload(m11_dir)
    corpora["m11_longhaul"] = _workload_ngrams(m11_dir)
    # The burn rule: longhaul5 must share nothing with either burned leg.
    lh3_dir = base / "longhaul3"
    gen.generate_workload(lh3_dir)
    corpora["longhaul3"] = _workload_ngrams(lh3_dir)
    lh4_dir = base / "longhaul4"
    gen.generate_workload(lh4_dir, variant="longhaul4")
    corpora["longhaul4"] = _workload_ngrams(lh4_dir)
    return corpora


def test_longhaul5_zero_word_8gram_overlap_with_all_prior_corpora(tmp_path, _prior_corpora):
    out = tmp_path / "longhaul5"
    gen.generate_workload(out, variant="longhaul5")
    mine = _workload_ngrams(out)
    assert mine, "generated ngrams are empty"
    for name, grams in sorted(_prior_corpora.items()):
        overlap = mine & grams
        assert not overlap, f"longhaul5 shares 8-grams with {name}: {sorted(overlap)[:5]}"


def test_longhaul5_namespace_and_seed_are_disjoint(tmp_path):
    assert gen.LONGHAUL5_SEED not in (gen.SEED, gen.LONGHAUL4_SEED, m11.SEED)
    out = tmp_path / "longhaul5"
    gen.generate_workload(out, variant="longhaul5")
    _events, queries, _manifest = gen.read_workload(out)
    lh3_out = tmp_path / "longhaul3"
    gen.generate_workload(lh3_out)
    _e, lh3_queries, _m = gen.read_workload(lh3_out)
    lh4_out = tmp_path / "longhaul4"
    gen.generate_workload(lh4_out, variant="longhaul4")
    _e4, lh4_queries, _m4 = gen.read_workload(lh4_out)
    m11_out = tmp_path / "m11"
    m11.generate_workload(m11_out)
    _e2, m11_queries, _m2 = m11.read_workload(m11_out)
    mine_ids = {query["query_id"] for query in queries}
    assert mine_ids.isdisjoint(query["query_id"] for query in lh3_queries)
    assert mine_ids.isdisjoint(query["query_id"] for query in lh4_queries)
    assert mine_ids.isdisjoint(query["query_id"] for query in m11_queries)
    assert all(query_id.startswith("longhaul5_") for query_id in mine_ids)


def test_longhaul5_fresh_entity_stems_absent_from_prior_corpora(tmp_path, _prior_corpora):
    gen.generate_workload(tmp_path / "longhaul5", variant="longhaul5")  # prove the corpus generates
    lx = gen._lexicon("longhaul5")
    coined = set(lx.hot_stems) | set(lx.cold_stems)
    coined |= {stem for stem, _label, _steps in lx.cookbooks}
    coined |= {lx.witness_pattern.format(index=index) for index in range(CLASS_COUNTS["conflict_preservation"])}
    assert coined
    for burned in ("longhaul3", "longhaul4"):
        prior = gen._lexicon(burned)
        prior_stems = set(prior.hot_stems) | set(prior.cold_stems) | {stem for stem, _l, _s in prior.cookbooks}
        assert coined.isdisjoint(prior_stems), f"longhaul5 stems collide with {burned}"
    for name, grams in sorted(_prior_corpora.items()):
        prior_words = {word for gram in grams for word in gram}
        shared = coined & prior_words
        assert not shared, f"longhaul5 stems appear in {name}: {sorted(shared)[:5]}"
