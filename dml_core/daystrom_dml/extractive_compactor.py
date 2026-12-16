"""M15 Track A: the deterministic extractive compaction tier (fail-closed).

Charter (docs/m15-charter-2026-12-16.md) + measured root cause
(docs/m14-compaction-volume-rootcause-2026-12-16.md): 0/888 gate records
needed model abstraction — every record is a single-sentence canonical fact
statement (or a single short non-canonical fact sentence), and ~95% of every
model compaction call is prompt template on a ~20-token payload. This module
is the extractive tier: a record compacts with ZERO model calls when
deterministic extraction preserves everything the compaction contract
requires; anything the extractor cannot prove admissible escalates to the
model tier (the v3 station template).

The contract the extraction must satisfy is exactly the canonical-
admissibility check set the v3 station probe gates on
(scripts/m12_longhaul/probe_summarizer_station_v3.py), made deterministic:

1. **verbatim** — every canonical fact statement in the source (the four
   enumerated v3 forms ``X is <value>.`` / ``X remains <value>.`` /
   ``X stands as <value>.`` / ``X stands at <value>.``, list-valued forms
   included) survives character-for-character in the gist.
2. **terminal** — the source's last canonical fact statement is the gist's
   final sentence: no sentence may follow it (the frozen status_value
   verifier partitions the whole served text at its final verb form).
3. **no-new-facts** — the gist introduces nothing: it is a verbatim prefix
   of the source (strongest form: every gist character is the source's own,
   in the source's order, with nothing inserted, reworded, or reordered).
4. **single paragraph** — the gist carries no line breaks.

Extraction itself is deliberately narrow, mirroring the v3 template's
structure rule deterministically:

* A single-sentence source compacts to itself, verbatim — nothing is
  dropped, so every fact (canonical or not) and every stale/supersession
  marker survives by construction.
* A multi-sentence source compacts only when it carries at least one
  canonical fact statement; the gist is the verbatim source prefix ending at
  the LAST canonical statement (record label and any earlier sentences kept
  verbatim). The dropped suffix — prose the v3 contract's rule 3 deletes —
  must carry no stale/supersession marker vocabulary; any marker in the
  dropped span declines the extraction.
* Anything else — multi-sentence without a canonical anchor, line-broken,
  over-length, unparseable sentence boundaries — declines.

Validation is fail-closed and independent of extraction: ``extract_gist``
re-validates its own candidate against all four checks and returns ``None``
(decline) on any violation, so a bug in the extractor can never ship an
inadmissible gist — it can only cost a model call.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

#: Compactor tier attribution values (M15): every compaction receipt and the
#: metered split attribute the compaction to exactly one tier.
COMPACTOR_EXTRACTIVE = "extractive"
COMPACTOR_MODEL = "model"
COMPACTOR_TIERS = (COMPACTOR_EXTRACTIVE, COMPACTOR_MODEL)

#: Identity of this deterministic extractor (recorded in the compactor
#: identity block the runner exposes).
EXTRACTOR_IDENTITY = "dml-extractive-canonical-v1"

#: The declared extractive-first tier name (launch/evidence identity).
COMPACTOR_TIER = "extractive-first-v1"

#: usage_source recorded for an extractive compaction: a true zero (no model
#: dispatch occurred), never a consumer report and never an estimate.
USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE = "deterministic-extractive"

#: The four enumerated canonical verb forms of the v3 contract (rule 1).
#: Each is matched with surrounding whitespace so ``is`` never matches inside
#: a word; order is irrelevant, all four are checked.
CANONICAL_VERB_FORMS = (" is ", " remains ", " stands as ", " stands at ")

#: Sentence boundary: terminal punctuation followed by whitespace. Periods
#: inside a token (``3.1.0``) are not boundaries (no trailing whitespace).
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")

_TERMINAL_PUNCTUATION = (".", "!", "?")

#: Abbreviation-like terminal token (``Dr.``, ``Mr.``, ``St.``): a sentence
#: "boundary" after one is a mis-split that can fabricate a truncated
#: canonical statement (``... is Dr.``), so the whole parse declines.
_ABBREVIATION_TOKEN = re.compile(r"[A-Z][a-z]{0,2}\Z")

#: Stale/supersession marker vocabulary. A DROPPED sentence carrying one of
#: these is a marker the contract requires preserved; extraction declines and
#: the model tier handles the record. (Kept sentences are verbatim copies, so
#: markers in them survive by construction and need no guard.)
_MARKER_RE = re.compile(
    r"\b(?:supersed\w*|stale|retir\w*|replac\w*|disregard\w*|obsolet\w*"
    r"|correct\w*|no longer)\b",
    re.IGNORECASE,
)


def _sentence_spans(text: str) -> Optional[List[Tuple[int, int]]]:
    """Conservative sentence segmentation; ``None`` when untrustworthy.

    Returns (start, end) character spans covering ``text`` exactly. Every
    segment must end with terminal punctuation: a trailing fragment means the
    boundary guess is unreliable, so the parse declines (fail-closed). A
    NON-FINAL segment ending in an abbreviation-like token (``Dr.``) means
    the boundary was a mis-split — the parse declines rather than trust a
    fabricated sentence.
    """
    if not text:
        return None
    spans: List[Tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BOUNDARY.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    for index, (start, end) in enumerate(spans):
        segment = text[start:end].strip()
        if not segment or not segment.endswith(_TERMINAL_PUNCTUATION):
            return None
        if index < len(spans) - 1 and _ABBREVIATION_TOKEN.search(segment[:-1].rstrip() or " "):
            return None
    return spans


def _canonical_statement_spans(text: str, spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """The spans whose sentence states a canonical fact (v3 rule 1 forms).

    A canonical fact statement is one sentence containing one of the four
    enumerated verb forms and ending with a period — list-valued forms
    included (the value is whatever the source wrote, copied verbatim, never
    decomposed).
    """
    canonical = []
    for start, end in spans:
        sentence = text[start:end].strip()
        if sentence.endswith(".") and any(form in sentence for form in CANONICAL_VERB_FORMS):
            canonical.append((start, end))
    return canonical


def validate_extractive_gist(source: str, gist: str, *, max_len: int) -> bool:
    """The v3 probe's canonical-admissibility checks, deterministic.

    ``source`` is the stripped record text, ``gist`` the candidate extraction.
    All four checks must hold; any violation is inadmissible (the caller
    escalates to the model tier — fail-closed).
    """
    if not isinstance(source, str) or not isinstance(gist, str):
        return False
    if not gist.strip():
        return False
    # The gist honors the same length contract the template states (words).
    if max_len < 1 or len(gist.split()) > max_len:
        return False
    # (4) single paragraph.
    if "\n" in gist or "\r" in gist:
        return False
    # (3) no-new-facts, strongest form: the gist is a verbatim prefix of the
    # source — nothing inserted, reworded, reordered, or recapitalized.
    if not source.startswith(gist):
        return False
    spans = _sentence_spans(source)
    if spans is None:
        return False
    canonical = _canonical_statement_spans(source, spans)
    if canonical:
        # (1) verbatim: every canonical fact statement survives character for
        # character. Statements beyond the gist's prefix would fail here —
        # extraction never produces that shape, but validation does not trust
        # extraction.
        for start, end in canonical:
            if source[start:end].strip() not in gist:
                return False
        # (2) terminal: the source's LAST canonical statement is the gist's
        # final sentence, so no sentence follows it and the frozen verifier's
        # final-verb-form partition reads it.
        last_start, last_end = canonical[-1]
        if not gist.endswith(source[last_start:last_end].strip()):
            return False
    return True


def extract_gist(text: str, max_len: int = 128) -> Optional[str]:
    """One deterministic extractive compaction; ``None`` = decline to model.

    The candidate gist is re-validated against the full admissibility check
    set before it is returned, so an extraction defect can only escalate,
    never ship an inadmissible gist.
    """
    if not isinstance(text, str):
        return None
    source = text.strip()
    if not source:
        return None
    # Single paragraph only: a line-broken record declines.
    if "\n" in source or "\r" in source:
        return None
    spans = _sentence_spans(source)
    if spans is None:
        return None
    canonical = _canonical_statement_spans(source, spans)
    if len(spans) == 1:
        # Single-sentence record: the gist is the whole record verbatim.
        # Nothing is dropped, so every fact and marker survives by
        # construction (the measured 100% of the gate workloads).
        gist = source
    else:
        if not canonical:
            # No canonical anchor: terminality is unprovable, decline.
            return None
        # The verbatim prefix ending at the last canonical statement: the
        # record label and every earlier sentence are kept verbatim; the
        # suffix after the last fact statement is the prose the v3 contract
        # (rule 3) deletes.
        last_start, last_end = canonical[-1]
        gist = source[:last_end].rstrip()
        dropped = source[last_end:]
        # Fail-closed on the dropped suffix: a stale/supersession marker, or
        # any canonical verb form the detection did not admit (e.g. one not
        # ending in a period), is content the extraction must not drop.
        if _MARKER_RE.search(dropped):
            return None
        if any(form in dropped for form in CANONICAL_VERB_FORMS):
            return None
    if not validate_extractive_gist(source, gist, max_len=max_len):
        return None
    return gist
