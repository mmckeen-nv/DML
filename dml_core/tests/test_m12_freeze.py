"""M12 freeze lane: leakage/winnability reports, fail-closed verdicts.

No model, no tokenizer, no network.  The A-built sealed workload must produce
PASS/PASS reports against the declared corpora (m8 dev fixtures, the four
sealed M8 workloads, a fresh curriculum out/, and M11 longhaul) at the pinned
digest; a tampered corpus must FAIL with the offending n-gram quoted; a missing
corpus root must ERROR; reports must be byte-identical across runs.
"""

import json
from pathlib import Path
import re

import pytest

from scripts.m8_battery import sealed_workloads as sealed
from scripts.m9_curriculum import generate as curriculum_generate
from scripts.m11_longhaul import generate as m11
from scripts.m12_longhaul import freeze
from scripts.m12_longhaul import generate as gen

SCRIPTS_ROOT = Path(__file__).parent.parent / "scripts"
DEV_FIXTURES = SCRIPTS_ROOT / "m8_battery" / "fixtures"
PINNED_SET_DIGEST = "d2f9f23bab25f4b77fd65a61f927e84582bca15c2e8f0e330088469c021094fc"


def _tiny_scenario(root: Path, sentence: str, name: str = "toy.json") -> Path:
    """Write one minimal M8-shaped scenario file carrying ``sentence``."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    path.write_text(
        json.dumps(
            {
                "events": [{"text": sentence}],
                "query": "What is the toy ledger state?",
                "truth": [{"key": "toy_ledger_state", "value": "amber", "verifier": "status_value"}],
            }
        ),
        encoding="utf-8",
    )
    return path


def _read_reports(out: Path) -> tuple[dict, dict]:
    leakage = json.loads((out / "leakage-report.json").read_text(encoding="utf-8"))
    winnability = json.loads((out / "winnability-report.json").read_text(encoding="utf-8"))
    return leakage, winnability


@pytest.fixture(scope="module")
def workload(tmp_path_factory):
    out = tmp_path_factory.mktemp("workload") / "longhaul3"
    gen.generate_workload(out)
    return out


@pytest.fixture(scope="module")
def declared_corpora(tmp_path_factory):
    """Every declared comparison corpus, generated fresh for this module."""
    base = tmp_path_factory.mktemp("corpora")
    roots = [("m8-dev-fixtures", DEV_FIXTURES)]
    for name in ("pilot", "heldout", "heldout2", "heldout3"):
        out = base / name
        sealed.generate_workload(name, out)
        roots.append((f"{name}216" if name == "pilot" else name, out))
    curriculum_out = base / "curriculum" / "out"
    curriculum_generate.generate(curriculum_out)
    roots.append(("curriculum-out", curriculum_out))
    m11_out = base / "m11"
    m11.generate_workload(m11_out)
    roots.append(("m11-longhaul", m11_out))
    return roots


# --- the decisive PASS path -------------------------------------------------------


def test_reports_pass_on_sealed_workload_at_pinned_digest(tmp_path, workload, declared_corpora):
    out = tmp_path / "freeze"
    argv = (
        ["--workload", str(workload)]
        + ["--corpus-roots"]
        + [f"{name}={root}" for name, root in declared_corpora]
        + ["--out", str(out)]
    )
    assert freeze.main(argv) == 0

    leakage, winnability = _read_reports(out)
    assert leakage["verdict"] == "PASS"
    assert winnability["verdict"] == "PASS"
    assert leakage["workload"]["set_digest"] == PINNED_SET_DIGEST
    assert leakage["pinned"]["set_digest"] == PINNED_SET_DIGEST
    assert leakage["pinned"]["set_digest_match"] is True
    assert leakage["pinned"]["event_stream_digest_match"] is True
    assert winnability["workload"]["set_digest"] == PINNED_SET_DIGEST

    # Every declared corpus is swept at n=8/6/5 in both directions, with each
    # corpus file pinned by sha256.
    assert {corpus["name"] for corpus in leakage["corpora"]} == {
        name for name, _root in declared_corpora
    }
    for corpus in leakage["corpora"]:
        assert corpus["file_count"] == len(corpus["files"]) > 0
        assert re.fullmatch(r"[0-9a-f]{64}", corpus["corpus_digest"])
        for entry in corpus["files"]:
            assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
            assert entry["bytes"] > 0
        for n in ("8", "6", "5"):
            sweep = corpus["overlap"][n]
            assert sweep["workload_to_corpus"] == 0
            assert sweep["corpus_to_workload"] == 0
            assert sweep["examples"] == []
    assert leakage["collision_count"] == 0 and leakage["collisions"] == []
    assert leakage["errors"] == []

    # 132 truth entries (120 queries, 12 dual-assert conflicts), every leg pass.
    assert winnability["query_count"] == 120
    assert winnability["truth_entry_count"] == len(winnability["truth_entries"]) == 132
    assert winnability["failures"] == []
    assert all(entry["pass"] for entry in winnability["truth_entries"])
    assert all(query["pass"] for query in winnability["queries"])
    checked = winnability["checked"]
    assert checked["status_value_tails"] == 126
    assert checked["record_text_contains_boundaries"] == 6
    assert checked["dual_assert_conflicts"] == 12
    assert checked["asked_part_parity"] == 120


# --- fail-closed legs ---------------------------------------------------------------


def test_tampered_corpus_fails_with_offending_ngram_quoted(tmp_path, workload):
    events, _queries, _manifest = gen.read_workload(workload)
    leaked_sentence = events[17]["text"]
    corpus = tmp_path / "tampered-corpus"
    _tiny_scenario(corpus, leaked_sentence)
    clean = tmp_path / "clean-corpus"
    _tiny_scenario(clean, "The quilion harvest ledger is amber.", "clean.json")

    out = tmp_path / "freeze"
    argv = [
        "--workload", str(workload),
        "--corpus-roots", f"tampered={corpus}", f"clean={clean}",
        "--out", str(out),
    ]
    assert freeze.main(argv) == 1
    leakage, winnability = _read_reports(out)
    assert leakage["verdict"] == "FAIL"
    assert winnability["verdict"] == "PASS"  # the workload itself is untouched

    collisions = leakage["collisions"]
    assert leakage["collision_count"] >= len(collisions) > 0
    assert {entry["corpus"] for entry in collisions} == {"tampered"}
    assert {entry["n"] for entry in collisions} == {8, 6, 5}
    leaked_tokens = " ".join(re.findall(r"[a-z0-9]+", leaked_sentence.lower()))
    for entry in collisions:
        assert entry["ngram"] in leaked_tokens
        assert entry["corpus_origin"].startswith("toy.json")
        assert entry["corpus_text"] == leaked_sentence
        workload_tokens = " ".join(re.findall(r"[a-z0-9]+", entry["workload_text"].lower()))
        assert entry["ngram"] in workload_tokens
    by_name = {corpus["name"]: corpus for corpus in leakage["corpora"]}
    assert by_name["tampered"]["overlap"]["8"]["workload_to_corpus"] > 0
    assert by_name["tampered"]["overlap"]["8"]["examples"], "offending item must be quoted"
    assert by_name["clean"]["overlap"]["8"]["workload_to_corpus"] == 0


def test_missing_corpus_root_is_error_never_pass(tmp_path, workload):
    missing = tmp_path / "does-not-exist"
    out = tmp_path / "freeze"
    argv = [
        "--workload", str(workload),
        "--corpus-roots", f"ghost={missing}",
        "--out", str(out),
    ]
    assert freeze.main(argv) == 2
    leakage, winnability = _read_reports(out)
    assert leakage["verdict"] == "ERROR"
    assert winnability["verdict"] == "PASS"
    assert any("ghost" in error and str(missing) in error for error in leakage["errors"])
    assert leakage["corpora"][0]["error"]


def test_unsealed_workload_is_error_and_writes_no_reports(tmp_path, workload):
    tampered = tmp_path / "tampered-workload"
    tampered.mkdir()
    for name in ("events.jsonl", "queries.json", "manifest.json"):
        (tampered / name).write_bytes((workload / name).read_bytes())
    path = tampered / "events.jsonl"
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))

    out = tmp_path / "freeze"
    corpus = tmp_path / "clean-corpus"
    _tiny_scenario(corpus, "The quilion harvest ledger is amber.")
    argv = [
        "--workload", str(tampered),
        "--corpus-roots", f"clean={corpus}",
        "--out", str(out),
    ]
    assert freeze.main(argv) == 2
    assert not (out / "leakage-report.json").exists()
    assert not (out / "winnability-report.json").exists()


def test_pinned_digest_drift_fails_closed(tmp_path, workload, monkeypatch):
    monkeypatch.setattr(freeze, "PINNED_SET_DIGEST", "0" * 64)
    corpus = tmp_path / "clean-corpus"
    _tiny_scenario(corpus, "The quilion harvest ledger is amber.")
    out = tmp_path / "freeze"
    argv = [
        "--workload", str(workload),
        "--corpus-roots", f"clean={corpus}",
        "--out", str(out),
    ]
    assert freeze.main(argv) == 1
    leakage, _winnability = _read_reports(out)
    assert leakage["verdict"] == "FAIL"
    assert leakage["pinned"]["set_digest_match"] is False
    assert any("pinned digest drift" in (entry["workload_text"] or "") for entry in leakage["collisions"])


def test_unwinnable_truth_entry_fails_with_offender_quoted(workload):
    events, queries, _manifest = gen.read_workload(workload)
    target = queries[0]
    target["truth"][0]["value"] = "nonexistent-stage-value"
    report = freeze.winnability_report(events, queries)
    assert report["verdict"] == "FAIL"
    assert any(
        target["query_id"] in failure and "no strict support" in failure
        for failure in report["failures"]
    )
    entry = report["truth_entries"][0]
    assert entry["query_id"] == target["query_id"] and entry["pass"] is False
    assert entry["legs"]["status_value_exact_tail"] is False
    assert sum(1 for row in report["truth_entries"] if row["pass"]) == 131


def test_reports_are_byte_deterministic(tmp_path, workload):
    corpus = tmp_path / "clean-corpus"
    _tiny_scenario(corpus, "The quilion harvest ledger is amber.")
    argv = ["--workload", str(workload), "--corpus-roots", f"clean={corpus}"]
    first = tmp_path / "first"
    second = tmp_path / "second"
    assert freeze.main(argv + ["--out", str(first)]) == 0
    assert freeze.main(argv + ["--out", str(second)]) == 0
    for name in ("leakage-report.json", "winnability-report.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_existing_reports_are_never_overwritten(tmp_path, workload):
    corpus = tmp_path / "clean-corpus"
    _tiny_scenario(corpus, "The quilion harvest ledger is amber.")
    out = tmp_path / "freeze"
    argv = [
        "--workload", str(workload),
        "--corpus-roots", f"clean={corpus}",
        "--out", str(out),
    ]
    assert freeze.main(argv) == 0
    before = (out / "leakage-report.json").read_bytes()
    assert freeze.main(argv) == 2
    assert (out / "leakage-report.json").read_bytes() == before
