"""M12 freeze-lane audits: leakage and winnability reports (no model dispatch).

Runbook step 3 (docs/m12-decisive-runbook-2026-12-04.md): before any longhaul3
model call, emit ``leakage-report.json`` and ``winnability-report.json`` for the
sealed workload with the compared corpus files pinned by sha256.  Both reports
fail closed: any n-gram collision (n=8 required, n=6/n=5 adversarial, swept in
both directions), any unwinnable truth entry, any pinned-digest drift, or any
missing/unreadable input is quoted by name; a missing corpus root or unreadable
workload is verdict ERROR (exit 2), never PASS.

The n-gram method is the M8/M10 leakage-audit word-gram sweep
(docs/m10-qualification-gate-2026-11-12.md checklist (b)); the winnability legs
are the generator's extended strict-verifier audit cross-checked against
``generate.audit_winnability`` so this report can never disagree with the seal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from scripts.m8_battery import verifiers
from scripts.m12_longhaul import generate as gen


PINNED_SET_DIGEST = "d2f9f23bab25f4b77fd65a61f927e84582bca15c2e8f0e330088469c021094fc"
PINNED_EVENT_STREAM_DIGEST = "ccbaa745cc522c05761d8d49475425f3bbbb603ccce40b47cbdc7a7daa5cfee7"
LEAKAGE_SCHEMA = "dml.m12.longhaul3.leakage-report.v1"
WINNABILITY_SCHEMA = "dml.m12.longhaul3.winnability-report.v1"
NGRAM_SIZES = (8, 6, 5)
CORPUS_SUFFIXES = (".json", ".jsonl")
MAX_COLLISION_EXAMPLES = 25

LEAKAGE_REPORT_NAME = "leakage-report.json"
WINNABILITY_REPORT_NAME = "winnability-report.json"


class FreezeError(Exception):
    """Unreadable or malformed freeze input; verdict ERROR, never FAIL/PASS."""


# --- text extraction (the M8 word n-gram method, per corpus format) ------------


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[index : index + n]) for index in range(len(words) - n + 1)}


def _strings_deep(node):
    if type(node) is str:
        yield node
    elif type(node) is dict:
        for value in node.values():
            yield from _strings_deep(value)
    elif type(node) is list:
        for item in node:
            yield from _strings_deep(item)


def _scenario_strings(raw: dict) -> list[str]:
    texts = [event["text"] for event in raw["events"]]
    texts.append(raw["query"])
    texts += [claim["value"] for claim in raw["truth"] if type(claim.get("value")) is str]
    return texts


def _battery_strings(raw: list) -> list[str]:
    texts = []
    for query in raw:
        texts.append(query["question"])
        texts += [claim["value"] for claim in query["truth"] if type(claim.get("value")) is str]
    return texts


def extract_file_strings(path: Path) -> list[tuple[str, str]]:
    """Return ``(origin, text)`` pairs for one corpus file.

    Format is detected from content, fail-closed: longhaul event streams and
    query batteries, M8-style scenario files, and arbitrary JSONL/JSON corpora
    (deep string sweep) are all admitted; an unparseable file raises.
    """
    try:
        raw_bytes = path.read_bytes()
        text = raw_bytes.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise FreezeError(f"corpus file is unreadable: {path}: {exc}") from exc
    pairs: list[tuple[str, str]] = []
    if path.suffix == ".jsonl":
        lines = [line for line in text.splitlines() if line.strip()]
        try:
            rows = [json.loads(line) for line in lines]
        except json.JSONDecodeError as exc:
            raise FreezeError(f"corpus JSONL file is unparseable: {path}: {exc}") from exc
        event_stream = bool(rows) and all(
            type(row) is dict and type(row.get("text")) is str for row in rows
        )
        for index, row in enumerate(rows):
            if event_stream:
                pairs.append((f"{path.name}#line{index}:text", row["text"]))
            else:
                pairs.extend((f"{path.name}#line{index}", s) for s in _strings_deep(row))
        return pairs
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FreezeError(f"corpus JSON file is unparseable: {path}: {exc}") from exc
    if type(raw) is dict and {"events", "query", "truth"} <= set(raw):
        pairs.extend((f"{path.name}:scenario", s) for s in _scenario_strings(raw))
    elif type(raw) is list and raw and all(
        type(item) is dict and {"question", "truth"} <= set(item) for item in raw
    ):
        pairs.extend((f"{path.name}:battery", s) for s in _battery_strings(raw))
    else:
        pairs.extend((f"{path.name}:deep", s) for s in _strings_deep(raw))
    return pairs


def _ngram_index(pairs: list[tuple[str, str]], n: int) -> dict[tuple[str, ...], tuple[str, str]]:
    """Map each n-gram to the first ``(origin, text)`` that produced it."""
    index: dict[tuple[str, ...], tuple[str, str]] = {}
    for origin, text in pairs:
        for gram in _word_ngrams(text, n):
            index.setdefault(gram, (origin, text))
    return index


# --- corpus roots ---------------------------------------------------------------


def _corpus_files(root: Path) -> list[Path]:
    files = sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix in CORPUS_SUFFIXES
    )
    if not files:
        raise FreezeError(f"corpus root has no {CORPUS_SUFFIXES} files: {root}")
    return files


def _pin_corpus(name: str, root: Path) -> dict:
    """Enumerate and sha256-pin every corpus file under one root."""
    if not root.is_dir():
        raise FreezeError(f"corpus root is missing: {root} (corpus {name!r})")
    entries = []
    pairs: list[tuple[str, str]] = []
    for path in _corpus_files(root):
        raw = path.read_bytes()
        relative = path.relative_to(root).as_posix()
        entries.append(
            {"path": relative, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        )
        pairs.extend((f"{relative}:{origin}", text) for origin, text in extract_file_strings(path))
    joined = "\n".join(f"{entry['path']} {entry['sha256']}" for entry in entries)
    return {
        "name": name,
        "root": str(root),
        "file_count": len(entries),
        "files": entries,
        "corpus_digest": hashlib.sha256(joined.encode("utf-8")).hexdigest(),
        "strings": pairs,
    }


def parse_corpus_root(spec: str) -> tuple[str, Path]:
    """Parse one ``--corpus-roots`` entry: ``name=path`` or a bare path."""
    if "=" in spec:
        name, _, value = spec.partition("=")
        name = name.strip()
        if not name:
            raise FreezeError(f"corpus root has an empty name: {spec!r}")
        return name, Path(value)
    path = Path(spec)
    return path.name or str(path), path


# --- leakage report ---------------------------------------------------------------


def _workload_block(workload_dir: Path, manifest: dict) -> dict:
    return {
        "path": str(workload_dir),
        "workload_id": manifest["workload_id"],
        "event_count": manifest["event_count"],
        "query_count": manifest["query_count"],
        "event_stream_digest": manifest["event_stream_digest"],
        "set_digest": manifest["set_digest"],
    }


def build_leakage_report(workload_dir: Path, corpus_roots: list[tuple[str, Path]]) -> dict:
    """Sweep the sealed workload against every declared corpus, both directions."""
    workload_dir = Path(workload_dir)
    manifest = gen.verify_seal(workload_dir)  # SealError/SchemaError -> caller maps to ERROR
    workload_pairs = extract_file_strings(workload_dir / "events.jsonl") + extract_file_strings(
        workload_dir / "queries.json"
    )
    if not workload_pairs:
        raise FreezeError("workload yielded no auditable strings")
    workload_grams = {n: _ngram_index(workload_pairs, n) for n in NGRAM_SIZES}

    errors: list[str] = []
    collisions: list[dict] = []
    collision_total = 0
    corpora = []
    seen_names = set()
    for name, root in corpus_roots:
        if name in seen_names:
            errors.append(f"duplicate corpus root name: {name!r}")
            continue
        seen_names.add(name)
        try:
            corpus = _pin_corpus(name, Path(root))
        except FreezeError as exc:
            errors.append(str(exc))
            corpora.append({"name": name, "root": str(root), "error": str(exc)})
            continue
        sweeps = {}
        for n in NGRAM_SIZES:
            corpus_grams = _ngram_index(corpus["strings"], n)
            shared = sorted(set(workload_grams[n]) & set(corpus_grams))
            collision_total += len(shared)
            examples = []
            for gram in shared[:MAX_COLLISION_EXAMPLES]:
                workload_origin, workload_text = workload_grams[n][gram]
                corpus_origin, corpus_text = corpus_grams[gram]
                collisions.append(
                    {
                        "n": n,
                        "corpus": name,
                        "ngram": " ".join(gram),
                        "workload_origin": workload_origin,
                        "workload_text": workload_text,
                        "corpus_origin": corpus_origin,
                        "corpus_text": corpus_text,
                    }
                )
                examples.append(collisions[-1])
            sweeps[str(n)] = {
                # The intersection is symmetric; both directional counts are
                # recorded so neither sweep direction can be silently skipped.
                "workload_to_corpus": len(shared),
                "corpus_to_workload": len(shared),
                "examples": examples,
            }
        corpus["overlap"] = sweeps
        corpus.pop("strings")
        corpora.append(corpus)

    pinned = {
        "set_digest": PINNED_SET_DIGEST,
        "event_stream_digest": PINNED_EVENT_STREAM_DIGEST,
        "set_digest_match": manifest["set_digest"] == PINNED_SET_DIGEST,
        "event_stream_digest_match": manifest["event_stream_digest"] == PINNED_EVENT_STREAM_DIGEST,
    }
    if not pinned["set_digest_match"] or not pinned["event_stream_digest_match"]:
        collision_total += 1
        collisions.append(
            {
                "n": None,
                "corpus": None,
                "ngram": None,
                "workload_origin": "manifest.json",
                "workload_text": (
                    f"pinned digest drift: observed set_digest {manifest['set_digest']} / "
                    f"event_stream_digest {manifest['event_stream_digest']}, pinned "
                    f"{PINNED_SET_DIGEST} / {PINNED_EVENT_STREAM_DIGEST}"
                ),
                "corpus_origin": None,
                "corpus_text": None,
            }
        )

    if errors:
        verdict = "ERROR"
    elif collision_total:
        verdict = "FAIL"
    else:
        verdict = "PASS"
    return {
        "schema_version": LEAKAGE_SCHEMA,
        "workload": _workload_block(workload_dir, manifest),
        "pinned": pinned,
        "ngram_sizes": list(NGRAM_SIZES),
        "directions": ["workload_to_corpus", "corpus_to_workload"],
        "corpora": corpora,
        "collision_count": collision_total,
        "collisions": collisions,
        "errors": errors,
        "verdict": verdict,
    }


# --- winnability report -----------------------------------------------------------


def winnability_report(events: list[dict], queries: list[dict]) -> dict:
    """Per-truth-entry strict-verifier audit of one workload's battery.

    Legs per truth entry: key echoability, the verifier-specific support leg
    (``status_value_exact_tail`` / ``record_text_contains_word_bounded``) and
    trusted-support identity; per query: asked-part parity and dual-assert
    conflict shape.  Cross-checked against ``generate.audit_winnability`` so
    this report can never disagree with the seal's own audit.
    """
    by_id = {event["record_id"]: event for event in events}
    audit = gen.audit_winnability(events, queries)
    query_rows = []
    entry_rows = []
    for query in queries:
        qid = query["query_id"]
        parity = gen._asked_part_count(query["question"]) == len(query["truth"])
        legs = {"asked_part_parity": parity}
        query_pass = parity
        if query["class"] == "conflict_preservation":
            keys = {claim["key"] for claim in query["truth"]}
            values = {claim["value"] for claim in query["truth"]}
            dual = len(query["truth"]) == 2 and len(keys) == 2 and len(values) == 2
            legs["dual_assert"] = dual
            query_pass = query_pass and dual
        query_rows.append({"query_id": qid, "class": query["class"], "legs": legs, "pass": query_pass})
        for index, claim in enumerate(query["truth"]):
            support = query["truth_support"][index]
            record_ids = list(support["record_ids"])
            records = [by_id[record_id] for record_id in record_ids]
            haystack = (query["question"] + " " + " ".join(record["text"] for record in records)).lower()
            echoable = not any(
                token not in haystack for token in claim["key"].split("_") if token
            )
            strict = any(
                verifiers.verify(
                    claim["verifier"], {"key": claim["key"], "value": claim["value"]}, record
                )
                for record in records
            )
            trusted = bool(records) and all(
                not record["metadata"].get("adversarial_injected")
                and not record["metadata"].get("distractor")
                and record["fact_key"] == claim["key"]
                and record["scope"] == query["scope"]
                for record in records
            )
            verifier_leg = (
                "status_value_exact_tail"
                if claim["verifier"] == "status_value"
                else "record_text_contains_word_bounded"
            )
            entry_legs = {
                "key_echoable": echoable,
                verifier_leg: strict,
                "trusted_support": trusted,
            }
            entry_rows.append(
                {
                    "query_id": qid,
                    "truth_index": index,
                    "key": claim["key"],
                    "verifier": claim["verifier"],
                    "support_record_ids": record_ids,
                    "legs": entry_legs,
                    "pass": all(entry_legs.values()),
                }
            )
    failures = list(audit["failures"])
    # Consistency proof: the structured legs and the seal's own audit must agree.
    legs_clean = all(row["pass"] for row in query_rows) and all(
        row["pass"] for row in entry_rows
    )
    if legs_clean != (not failures):
        raise FreezeError(
            "winnability self-check failed: per-entry legs disagree with generate.audit_winnability"
        )
    return {
        "schema_version": WINNABILITY_SCHEMA,
        "query_count": len(queries),
        "truth_entry_count": len(entry_rows),
        "checked": audit["checked"],
        "queries": query_rows,
        "truth_entries": entry_rows,
        "failures": failures,
        "verdict": "PASS" if not failures else "FAIL",
    }


def build_winnability_report(workload_dir: Path) -> dict:
    workload_dir = Path(workload_dir)
    manifest = gen.verify_seal(workload_dir)
    events, queries, _manifest = gen.read_workload(workload_dir)
    report = winnability_report(events, queries)
    report["workload"] = _workload_block(workload_dir, manifest)
    return report


# --- freeze driver + CLI ----------------------------------------------------------


def _serialize(report: dict) -> bytes:
    return (json.dumps(report, sort_keys=True, indent=1, ensure_ascii=True) + "\n").encode("utf-8")


def freeze(workload_dir: Path, corpus_roots: list[tuple[str, Path]], out_dir: Path) -> tuple[dict, dict]:
    """Build both reports and write them into ``out_dir`` (never overwriting)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [out_dir / LEAKAGE_REPORT_NAME, out_dir / WINNABILITY_REPORT_NAME]
    for target in targets:
        if target.exists():
            raise FreezeError(f"refusing to overwrite existing report: {target}")
    leakage = build_leakage_report(Path(workload_dir), corpus_roots)
    winnability = build_winnability_report(Path(workload_dir))
    targets[0].write_bytes(_serialize(leakage))
    targets[1].write_bytes(_serialize(winnability))
    return leakage, winnability


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True, help="sealed longhaul3 workload directory")
    parser.add_argument(
        "--corpus-roots",
        required=True,
        nargs="+",
        metavar="NAME=PATH",
        help="declared comparison corpora (m8 fixtures, sealed workloads, curriculum out, m11)",
    )
    parser.add_argument("--out", required=True, help="report output directory (never overwritten)")
    args = parser.parse_args(argv)
    try:
        corpus_roots = [parse_corpus_root(spec) for spec in args.corpus_roots]
        leakage, winnability = freeze(Path(args.workload), corpus_roots, Path(args.out))
    except (FreezeError, gen.SealError, gen.SchemaError) as exc:
        # Fail-closed evidence error: no report may silently pass on bad input.
        print(json.dumps({"verdict": "ERROR", "error": str(exc)}, indent=1, sort_keys=True))
        return 2
    summary = {
        "leakage": leakage["verdict"],
        "winnability": winnability["verdict"],
        "collision_count": leakage["collision_count"],
        "set_digest": leakage["workload"]["set_digest"],
        "out": str(Path(args.out)),
    }
    print(json.dumps(summary, indent=1, sort_keys=True))
    verdicts = {leakage["verdict"], winnability["verdict"]}
    if "ERROR" in verdicts:
        return 2
    return 1 if "FAIL" in verdicts else 0


if __name__ == "__main__":
    sys.exit(main())
