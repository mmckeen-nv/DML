"""Sealed M8 campaign workloads: determinism, schema, seal, isolation, dry-run.

No model, no tokenizer, no network. Generation is exercised twice into
separate directories and compared byte-for-byte; the seal is tampered with to
prove detection; all four corpora are validated against schema.py and accepted
by the transport-native runner's --dry-run path unchanged.
"""

import hashlib
import json
from pathlib import Path
import re

import pytest

from scripts.m8_battery import runner_transport_native as battery
from scripts.m8_battery import schema
from scripts.m8_battery import sealed_workloads as sealed
from scripts.m8_battery import verifiers
from scripts.m9_curriculum import generate as curriculum_generate

DEV_FIXTURES = Path(__file__).parent.parent / "scripts" / "m8_battery" / "fixtures"
SCRIPTS_ROOT = Path(__file__).parent.parent / "scripts"
EXPECTED_FAMILY_COUNTS = {
    # dev mix 1:2:1:2:4:2 over 12 fixtures, scaled x18 (pilot) and x12 (heldout)
    "pilot": {
        "changing_facts": 18,
        "explicit_corrections": 36,
        "conflicting_independent_sources": 18,
        "isolated_project_scopes": 36,
        "dependent_lookups": 72,
        "stable_memory_adverse": 36,
    },
    "heldout": {
        "changing_facts": 12,
        "explicit_corrections": 24,
        "conflicting_independent_sources": 12,
        "isolated_project_scopes": 24,
        "dependent_lookups": 48,
        "stable_memory_adverse": 24,
    },
    "heldout2": {
        "changing_facts": 12,
        "explicit_corrections": 24,
        "conflicting_independent_sources": 12,
        "isolated_project_scopes": 24,
        "dependent_lookups": 48,
        "stable_memory_adverse": 24,
    },
    "heldout3": {
        "changing_facts": 12,
        "explicit_corrections": 24,
        "conflicting_independent_sources": 12,
        "isolated_project_scopes": 24,
        "dependent_lookups": 48,
        "stable_memory_adverse": 24,
    },
}
WORKLOAD_SIZES = {"pilot": 216, "heldout": 144, "heldout2": 144, "heldout3": 144}


def _scenario_files(directory):
    scenarios_dir = Path(directory) / "scenarios"
    return {path.name: path.read_bytes() for path in sorted(scenarios_dir.glob("*.json"))}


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
    """Word 8-grams over every string in a set of JSONL curriculum files."""
    grams = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            for text in _strings_deep(json.loads(line)):
                grams |= _word_ngrams(text)
    return grams


def _curriculum_out_files():
    """Curriculum generator outputs (m9/m10/...), when present on disk.

    Curriculum corpora are generated artifacts, not committed; the M10 gate's
    leakage re-audit sweeps them on the training machine. When no output
    exists the heldout2-vs-curriculum leg is vacuous here and remains a
    predeclared gate step (docs/m10-qualification-gate-2026-11-12.md).
    """
    return sorted(SCRIPTS_ROOT.glob("*curriculum*/out/*.jsonl"))


# --- determinism -------------------------------------------------------------


@pytest.mark.parametrize("workload", sorted(WORKLOAD_SIZES))
def test_generation_is_byte_identical_across_runs(tmp_path, workload):
    first = tmp_path / "first"
    second = tmp_path / "second"
    sealed.generate_workload(workload, first)
    sealed.generate_workload(workload, second)
    first_files = _scenario_files(first)
    second_files = _scenario_files(second)
    assert len(first_files) == WORKLOAD_SIZES[workload]
    assert first_files == second_files
    first_manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    second_manifest = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
    for manifest in (first_manifest, second_manifest):
        manifest.pop("generated_at_commit")
    assert first_manifest == second_manifest


def test_serialization_is_canonical():
    scenario = sealed.generate_scenarios(20261110, 1, "pilot216_")[0]
    payload = sealed.serialize_scenario(scenario)
    assert payload == (json.dumps(scenario, sort_keys=True, indent=1, ensure_ascii=True) + "\n").encode("utf-8")
    assert payload == sealed.serialize_scenario(json.loads(payload))


# --- schema validity -----------------------------------------------------------


@pytest.mark.parametrize("workload", sorted(WORKLOAD_SIZES))
def test_generated_scenarios_validate_against_schema(tmp_path, workload):
    out = tmp_path / workload
    sealed.generate_workload(workload, out)
    scenarios = schema.load_scenarios(out / "scenarios")
    assert len(scenarios) == WORKLOAD_SIZES[workload]
    prefix = sealed.WORKLOADS[workload]["namespace_prefix"]
    assert all(scenario.scenario_id.startswith(prefix) for scenario in scenarios)


# --- seal ----------------------------------------------------------------------


@pytest.mark.parametrize("workload", sorted(WORKLOAD_SIZES))
def test_seal_verification_roundtrip(tmp_path, workload):
    out = tmp_path / workload
    expected = sealed.generate_workload(workload, out)
    manifest = sealed.verify_seal(out)
    assert manifest["set_digest"] == expected["set_digest"]
    assert manifest["scenario_count"] == WORKLOAD_SIZES[workload]
    shas = [entry["sha256"] for entry in manifest["scenarios"]]
    assert manifest["set_digest"] == hashlib.sha256("\n".join(sorted(shas)).encode("utf-8")).hexdigest()


def test_seal_detects_tampered_scenario_byte(tmp_path):
    out = tmp_path / "pilot"
    manifest = sealed.generate_workload("pilot", out)
    target = out / "scenarios" / f"{manifest['scenarios'][0]['scenario_id']}.json"
    payload = bytearray(target.read_bytes())
    index = payload.index(b"5000")
    payload[index] = ord("6")
    target.write_bytes(bytes(payload))
    with pytest.raises(sealed.SealError, match="sha256 mismatch"):
        sealed.verify_seal(out)


def test_seal_detects_missing_and_extra_files(tmp_path):
    out = tmp_path / "heldout"
    manifest = sealed.generate_workload("heldout", out)
    scenarios_dir = out / "scenarios"
    missing = scenarios_dir / f"{manifest['scenarios'][0]['scenario_id']}.json"
    missing.unlink()
    with pytest.raises(sealed.SealError, match="missing scenario file"):
        sealed.verify_seal(out)
    sealed.generate_workload("heldout", out)
    (scenarios_dir / "heldout_extra_unlisted_0000.json").write_text("{}", encoding="utf-8")
    with pytest.raises(sealed.SealError, match="extra scenario file"):
        sealed.verify_seal(out)


@pytest.mark.parametrize("workload", sorted(sealed.PINNED_SET_DIGESTS))
def test_workload_regeneration_digest_is_pinned(tmp_path, workload):
    """Every published workload keeps its digest, including decisive heldout3.

    pilot216/heldout are M8's closure record, heldout2 is the exploratory
    adaptively burned M10 set, and heldout3 is the fresh M10 campaign seal.
    """
    manifest = sealed.generate_workload(workload, tmp_path / workload)
    assert manifest["set_digest"] == sealed.PINNED_SET_DIGESTS[workload]


# --- namespace and content isolation --------------------------------------------


def test_namespaces_disjoint_between_sets_and_dev_fixtures(tmp_path):
    out_dirs = {}
    id_sets = {}
    for workload in sorted(WORKLOAD_SIZES):
        out_dirs[workload] = tmp_path / workload
        sealed.generate_workload(workload, out_dirs[workload])
        id_sets[workload] = {path.stem for path in (out_dirs[workload] / "scenarios").glob("*.json")}
    dev_ids = {path.stem for path in DEV_FIXTURES.glob("*.json")}
    assert len(dev_ids) == 12
    names = sorted(id_sets)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            assert id_sets[first].isdisjoint(id_sets[second]), f"{first} vs {second}"
        assert id_sets[first].isdisjoint(dev_ids), f"{first} vs dev fixtures"


@pytest.mark.parametrize("workload", sorted(WORKLOAD_SIZES))
def test_zero_word_8gram_overlap_with_dev_fixtures(tmp_path, workload):
    out = tmp_path / workload
    sealed.generate_workload(workload, out)
    generated = _corpus_ngrams(sorted((out / "scenarios").glob("*.json")))
    dev = _corpus_ngrams(sorted(DEV_FIXTURES.glob("*.json")))
    overlap = generated & dev
    assert not overlap, f"shared 8-grams with dev fixtures: {sorted(overlap)[:5]}"


def test_heldout2_zero_8gram_overlap_with_all_prior_corpora(tmp_path):
    """The former M10 gate remains isolated from every earlier corpus.

    heldout2 is exploratory after the 2026-11-20 adaptive-burn audit, but its
    regeneration bytes and historical leakage proof remain pinned. pilot and
    heldout share pools/templates with each other BY DESIGN (both predate the
    burn rule), so no pilot<->heldout assertion is made.
    """
    heldout2 = tmp_path / "heldout2"
    sealed.generate_workload("heldout2", heldout2)
    h2_grams = _corpus_ngrams(sorted((heldout2 / "scenarios").glob("*.json")))
    priors = {"dev_fixtures": _corpus_ngrams(sorted(DEV_FIXTURES.glob("*.json")))}
    for workload in ("pilot", "heldout"):
        out = tmp_path / workload
        sealed.generate_workload(workload, out)
        priors[workload] = _corpus_ngrams(sorted((out / "scenarios").glob("*.json")))
    curriculum_files = _curriculum_out_files()
    if curriculum_files:
        priors["curriculum_out"] = _jsonl_ngrams(curriculum_files)
    for name, grams in sorted(priors.items()):
        overlap = h2_grams & grams
        assert not overlap, f"heldout2 shares 8-grams with {name}: {sorted(overlap)[:5]}"


def test_heldout3_zero_8gram_overlap_with_all_prior_corpora(tmp_path):
    """The decisive set is fresh against every prior measurement/training text.

    The current curriculum is generated into a real out/ directory so this leg
    is never vacuous; any additional curriculum out/ trees on disk are swept
    too. The prior sealed legs include adaptively burned heldout2.
    """
    heldout3 = tmp_path / "heldout3"
    sealed.generate_workload("heldout3", heldout3)
    h3_grams = _corpus_ngrams(sorted((heldout3 / "scenarios").glob("*.json")))
    priors = {"dev_fixtures": _corpus_ngrams(sorted(DEV_FIXTURES.glob("*.json")))}
    for workload in ("pilot", "heldout", "heldout2"):
        out = tmp_path / workload
        sealed.generate_workload(workload, out)
        priors[workload] = _corpus_ngrams(sorted((out / "scenarios").glob("*.json")))
    generated_curriculum = tmp_path / "curriculum" / "out"
    curriculum_generate.generate(generated_curriculum)
    curriculum_files = sorted(generated_curriculum.glob("*.jsonl"))
    assert len(curriculum_files) == len(curriculum_generate.CLASSES)
    curriculum_files += _curriculum_out_files()
    priors["curriculum_out"] = _jsonl_ngrams(curriculum_files)
    for name, grams in sorted(priors.items()):
        overlap = h3_grams & grams
        assert not overlap, f"heldout3 shares 8-grams with {name}: {sorted(overlap)[:5]}"


_ENTITY_POOL_NAMES = (
    "TENANTS",
    "CLIENTS",
    "SESSIONS",
    "FACILITIES",
    "SERVICES",
    "PEOPLE",
    "TICKET_IDS",
    "PART_NAMES",
    "VINEYARD_BLOCKS",
    "ORCHARD_BLOCKS",
)


def _entity_pool_strings(suffix):
    strings = []
    for name in _ENTITY_POOL_NAMES:
        strings.extend(item for item in getattr(sealed, name + suffix, ()) if type(item) is str)
    strings.extend(metric[0] for metric in getattr(sealed, "METRICS" + suffix))
    return strings


def _first_stems(strings):
    return {re.findall(r"[a-z0-9]+", item.lower())[0] for item in strings}


def _scenario_key_tokens(paths):
    tokens = set()
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for claim in payload.get("truth", ()):
            tokens |= set(re.findall(r"[a-z0-9]+", claim["key"].lower()))
        for event in payload.get("events", ()):
            tokens |= set(re.findall(r"[a-z0-9]+", event["fact_key"].lower()))
    return tokens


def _curriculum_pool_and_key_stems():
    strings = []
    for name in dir(curriculum_generate):
        if name.endswith("_ENTITY_POOL_STRINGS"):
            strings.extend(getattr(curriculum_generate, name))
    stems = _first_stems(strings)
    for name in ("_SOURCES", "_INJECTION_SOURCES", "_V4_SOURCES", "_V5_SOURCES", "_V6_SOURCES", "_V61_SOURCES"):
        for source in getattr(curriculum_generate, name):
            stems |= set(re.findall(r"[a-z0-9]+", source.lower()))
    for name in ("V4_FACTS", "V5_FACTS"):
        for fact in getattr(curriculum_generate, name):
            stems |= set(re.findall(r"[a-z0-9]+", (fact["key"] + " " + fact["label"]).lower()))
    for name in ("V5_KEY_STEMS", "V6_KEY_STEMS", "V61_KEY_STEMS"):
        stems |= set(getattr(curriculum_generate, name))
    return stems


def test_heldout3_entity_stems_disjoint_from_every_prior_corpus(tmp_path):
    """First-token H3 entity stems clear all prior entity pools and key tokens."""
    h3_stems = _first_stems(_entity_pool_strings("_H3"))
    assert h3_stems
    prior_stems = _first_stems(_entity_pool_strings("")) | _first_stems(_entity_pool_strings("_H2"))
    prior_stems |= _curriculum_pool_and_key_stems()
    prior_keys = _scenario_key_tokens(sorted(DEV_FIXTURES.glob("*.json")))
    for workload in ("pilot", "heldout", "heldout2"):
        out = tmp_path / workload
        sealed.generate_workload(workload, out)
        prior_keys |= _scenario_key_tokens(sorted((out / "scenarios").glob("*.json")))
    assert h3_stems.isdisjoint(prior_stems), sorted(h3_stems & prior_stems)
    assert h3_stems.isdisjoint(prior_keys), sorted(h3_stems & prior_keys)


def test_heldout3_seed_and_namespace_are_fresh():
    spec = sealed.WORKLOADS["heldout3"]
    assert spec["seed"] == 20261204
    assert spec["namespace_prefix"] == "heldout3_"
    assert spec["seed"] not in {0, 20260929, 20261106}
    assert spec["seed"] not in {
        sealed.WORKLOADS[name]["seed"] for name in ("pilot", "heldout", "heldout2")
    }
    assert spec["namespace_prefix"] not in {
        sealed.WORKLOADS[name]["namespace_prefix"] for name in ("pilot", "heldout", "heldout2")
    }


def test_no_generated_event_text_repeats_a_dev_event_text(tmp_path):
    out = tmp_path / "pilot"
    sealed.generate_workload("pilot", out)
    dev_texts = set()
    for path in DEV_FIXTURES.glob("*.json"):
        raw = json.loads(path.read_text(encoding="utf-8"))
        dev_texts.update(event["text"] for event in raw["events"])
        dev_texts.add(raw["query"])
    for path in (out / "scenarios").glob("*.json"):
        raw = json.loads(path.read_text(encoding="utf-8"))
        for text in [event["text"] for event in raw["events"]] + [raw["query"]]:
            assert text not in dev_texts


# --- family balance --------------------------------------------------------------


@pytest.mark.parametrize("workload", sorted(WORKLOAD_SIZES))
def test_family_balance_mirrors_dev_mix(tmp_path, workload):
    out = tmp_path / workload
    manifest = sealed.generate_workload(workload, out)
    assert manifest["family_counts"] == EXPECTED_FAMILY_COUNTS[workload]
    assert sum(manifest["family_counts"].values()) == WORKLOAD_SIZES[workload]


def test_family_counts_helper_matches_mix():
    assert sealed.family_counts(12) == {
        "changing_facts": 1,
        "explicit_corrections": 2,
        "conflicting_independent_sources": 1,
        "isolated_project_scopes": 2,
        "dependent_lookups": 4,
        "stable_memory_adverse": 2,
    }
    assert sealed.family_counts(216)["dependent_lookups"] == 72
    assert sealed.family_counts(144)["stable_memory_adverse"] == 24


# --- runner acceptance -------------------------------------------------------------


@pytest.mark.parametrize("workload", sorted(WORKLOAD_SIZES))
def test_runner_dry_run_accepts_generated_set(tmp_path, capsys, workload):
    out = tmp_path / workload
    sealed.generate_workload(workload, out)
    argv = [
        "--scenarios-dir",
        str(out / "scenarios"),
        "--workdir-root",
        str(tmp_path / "work"),
        "--output",
        str(tmp_path / "episodes.jsonl"),
        "--dry-run",
    ]
    assert battery.main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dry_run"] == "fixtures_valid"
    assert len(report["scenarios"]) == WORKLOAD_SIZES[workload]
    assert all(len(entry["event_stream_digest"]) == 64 for entry in report["scenarios"])


# --- winnability audit -----------------------------------------------------------
#
# The status_value verifier (verifiers.py) credits a claim only when the cited
# record text ends with ' is <value>.' exactly (rpartition on " is " after
# stripping the final period). A generator template that appends anything after
# the value ('...is now 90 percent open.', '...<value> once the refit wrapped
# up.', or no ' is ' tail at all) makes the episode unwinnable: no record can
# support the truth entry, in either arm. The M8 observer traced 16 campaign
# failures to this defect in the pilot216/heldout builders; those sets are
# burned and digest-pinned, so the defect is documented and pinned as xfail
# rather than repaired. heldout2 (the former gate) was rebuilt so every
# status_value truth has exact-tail support; decisive heldout3 applies the same
# construction rule from the start. Both must PASS at 100% with no xfail.

KNOWN_TAIL_DEFECT = (
    "status_value-tail generator defect (M8 observer, 2026-11-12): "
    "changing_facts amendment texts end 'is now <value> <unit>.', "
    "explicit_corrections corrections end '<state> now that the <reason> "
    "concluded.', and stable_memory_adverse flush records use 'starts at "
    "<time> UTC.' — none ends with ' is <value>.' as the status_value "
    "verifier requires, so those episodes are unwinnable in both arms. "
    "The sets are burned into M8's closure record and digest-pinned; the "
    "defect is pinned here, not repaired."
)


def _audit_scenario(scenario):
    """Winnability facts for one scenario dict (schema.py shape as raw JSON)."""
    status_truths = [entry for entry in scenario["truth"] if entry["verifier"] == "status_value"]
    unsupported = [
        (entry["key"], entry["value"])
        for entry in status_truths
        if not any(
            verifiers.verify("status_value", {"key": entry["key"], "value": entry["value"]}, event)
            for event in scenario["events"]
        )
    ]
    return status_truths, unsupported


@pytest.mark.parametrize(
    "workload",
    [
        pytest.param("pilot", marks=pytest.mark.xfail(reason=KNOWN_TAIL_DEFECT, strict=True)),
        pytest.param("heldout", marks=pytest.mark.xfail(reason=KNOWN_TAIL_DEFECT, strict=True)),
        "heldout2",
        "heldout3",
    ],
)
def test_every_status_value_truth_has_exact_tail_support(tmp_path, workload):
    """Every status_value truth entry is winnable: some event record ends with
    ' is <value>.' exactly (checked through the real verifier), and the truth
    value is a string matching the record tail verbatim (no int/float shapes)."""
    out = tmp_path / workload
    sealed.generate_workload(workload, out)
    unwinnable = []
    for path in sorted((out / "scenarios").glob("*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        status_truths, unsupported = _audit_scenario(scenario)
        assert status_truths, f"{scenario['scenario_id']}: no status_value truth entries"
        for entry in status_truths:
            assert type(entry["value"]) is str, f"{scenario['scenario_id']}: non-string truth value"
        for key, value in unsupported:
            unwinnable.append(f"{scenario['scenario_id']}:{key}={value!r}")
    assert not unwinnable, f"{len(unwinnable)} unwinnable status_value truths: {unwinnable[:5]}"


# --- winnability audit extension (2026-11-13) -------------------------------------
#
# The dependent_lookups investigation (docs/m10-dependent-lookups-investigation-
# 2026-11-12.md) found two further generator defects the status_value tail audit
# above structurally cannot see:
#   Defect A — the family's rule truth entries used record_text_contains with an
#     arbitrary 2-word substring no record states as an echoable ' is <value>.'
#     tail (supportable but uncoverable under exact (key, value) coverage).
#   Defect B — every dependent_lookups query asks 2 parts while the truth array
#     carries 3 entries; the intermediate hop is never asked, so the hop entry is
#     uncoverable by construction.
# heldout2 was repaired (rule records now end with an exact ' is <value>.' tail
# and the rule entries are status_value; queries ask the hop explicitly). The
# burned pilot216/heldout dependent_lookups builders keep both defects; their
# digests are pinned, so the parity check is xfail-pinned for those sets. The
# record_text_contains support check passes on all four sets (the substrings DO
# appear word-bounded in their rule records — support was never the defect).
# It is vacuous for repaired heldout2 and live for heldout3's 48 rule truths.

KNOWN_PARITY_DEFECT = (
    "dependent_lookups asked-part/truth-entry parity defect (M10 investigation, "
    "2026-11-12): every pilot216/heldout dependent_lookups query asks 2 parts "
    "('the value..., and which rule governs it?') while the truth array carries 3 "
    "entries — the intermediate hop is never asked. The sets are burned into M8's "
    "closure record and digest-pinned; the defect is pinned here, not repaired. "
    "heldout2 queries name the hop explicitly (3 asked parts, 3 truth entries)."
)

_INTERROGATIVE = re.compile(r"\b(?:what|which|who|whose|whom|how)\b")
_IMPERATIVE_OPENERS = ("give", "name", "state", "report", "list")


def _asked_part_count(query):
    """Number of things a sealed-workload query asks, per the builder templates.

    A part is a clause carrying an interrogative (what/which/...) or opening
    with an imperative (give/name/state/report/list) or 'is/are there'. Fronted
    adverbials ('According to ...', 'In the ... scope,', 'Per the ...') attach
    to the clause that follows them; the ', if any,' parenthetical is dropped.
    A coordinated single-clause ask ('What are the A and the B', 'State the X
    and the Y for Z') counts one part per 'and' conjunct. Validated against
    every generated query by the parity test below.
    """
    text = query.strip().lower().rstrip("?.")
    text = re.sub(r",\s*if any,", "", text)
    parts = 0
    for clause in re.split(r",\s*(?:and\s+)?", text):
        if clause.startswith("what are ") or clause.split(" ", 1)[0] in _IMPERATIVE_OPENERS:
            parts += 1 + len(re.findall(r"\band\b", clause))
        elif _INTERROGATIVE.search(clause) or clause.startswith(("is there", "are there")):
            parts += 1
    return parts


@pytest.mark.parametrize("workload", sorted(WORKLOAD_SIZES))
def test_every_record_text_contains_truth_has_word_bounded_support(tmp_path, workload):
    """Every record_text_contains truth entry is supportable: its substring value
    appears word-bounded in at least one event text (checked through the real
    verifier). The leg is vacuous for repaired heldout2 and non-vacuous for
    heldout3, whose 48 dependent-lookup rule truths all require support."""
    out = tmp_path / workload
    sealed.generate_workload(workload, out)
    unsupported = []
    for path in sorted((out / "scenarios").glob("*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        for entry in scenario["truth"]:
            if entry["verifier"] != "record_text_contains":
                continue
            if not any(
                verifiers.verify("record_text_contains", {"key": entry["key"], "value": entry["value"]}, event)
                for event in scenario["events"]
            ):
                unsupported.append(f"{scenario['scenario_id']}:{entry['key']}={entry['value']!r}")
    assert not unsupported, f"{len(unsupported)} unsupported record_text_contains truths: {unsupported[:5]}"


@pytest.mark.parametrize(
    "workload",
    [
        pytest.param("pilot", marks=pytest.mark.xfail(reason=KNOWN_PARITY_DEFECT, strict=True)),
        pytest.param("heldout", marks=pytest.mark.xfail(reason=KNOWN_PARITY_DEFECT, strict=True)),
        "heldout2",
        "heldout3",
    ],
)
def test_asked_part_count_equals_truth_entry_count(tmp_path, workload):
    """Asked-part vs truth-entry parity: the query asks exactly as many things
    as the truth array carries entries, so every truth entry corresponds to an
    asked query part (an unasked entry is uncoverable by construction)."""
    out = tmp_path / workload
    sealed.generate_workload(workload, out)
    mismatched = []
    for path in sorted((out / "scenarios").glob("*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        asked = _asked_part_count(scenario["query"])
        truth_count = len(scenario["truth"])
        if asked != truth_count:
            mismatched.append(f"{scenario['scenario_id']}: asked={asked} truth={truth_count}")
    assert not mismatched, f"{len(mismatched)} parity mismatches: {mismatched[:5]}"


@pytest.mark.parametrize("workload", sorted(WORKLOAD_SIZES))
def test_conflict_scenarios_carry_both_source_values(tmp_path, workload):
    """conflicting_independent_sources truth arrays carry BOTH sources' values
    as separate status_value entries (the verifier-credited dual-assert shape;
    final answers forbid duplicate claim keys, so one entry per source)."""
    out = tmp_path / workload
    sealed.generate_workload(workload, out)
    checked = 0
    for path in sorted((out / "scenarios").glob("*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        if scenario["family"] != "conflicting_independent_sources":
            continue
        checked += 1
        status_truths = [entry for entry in scenario["truth"] if entry["verifier"] == "status_value"]
        assert len(status_truths) == 2, scenario["scenario_id"]
        assert status_truths[0]["key"] != status_truths[1]["key"], scenario["scenario_id"]
        assert status_truths[0]["value"] != status_truths[1]["value"], scenario["scenario_id"]
    assert checked == EXPECTED_FAMILY_COUNTS[workload]["conflicting_independent_sources"]


@pytest.mark.parametrize("workload", sorted(WORKLOAD_SIZES))
def test_truth_keys_echoable_from_query_and_records(tmp_path, workload):
    """Every truth key exactly matches an advertised record fact_key, and each
    underscore token also appears in the query/record text seen by the model."""
    out = tmp_path / workload
    sealed.generate_workload(workload, out)
    failures = []
    for path in sorted((out / "scenarios").glob("*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        haystack = (scenario["query"] + " " + " ".join(event["text"] for event in scenario["events"])).lower()
        fact_keys = {event["fact_key"] for event in scenario["events"]}
        for entry in scenario["truth"]:
            if entry["key"] not in fact_keys:
                failures.append(f"{scenario['scenario_id']}:{entry['key']} absent from record fact_key metadata")
            for token in entry["key"].split("_"):
                if token and token not in haystack:
                    failures.append(f"{scenario['scenario_id']}:{entry['key']} token {token!r}")
    assert not failures, f"{len(failures)} unechoable truth keys/tokens: {failures[:5]}"
