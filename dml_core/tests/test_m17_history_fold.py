"""M17 proofs: the history gist-folding engine (charter 2026-12-17).

Unit-level proofs pin the seven charter requirements on
``daystrom_dml.history_fold.HistoryFolder``:

1. cadence fires BOTH ways — every K turns (``turn_interval``) and on depth
   over T tokens (``depth_tokens``), whichever first — and never on segments
   inside the protected tail;
2. gist blocks are canonical-preserving per the v3 contract on realistic
   tool-result shapes (single-paragraph records, multi-line tool results,
   and the v3 list-valued form): facts verbatim + terminal — and per
   amendment 1 the ABSENCE of canonical facts never blocks a fold: ragged
   tool output folds on the lossy ``compressed``/``truncated`` tiers and
   stays restorable;
3. every fold is receipted in the ledger (source turn range, source sha,
   gist sha, cadence reason) and the hash-chained ledger fails its audit on
   any gap or mutation;
4. the emitted gist prefix is byte-stable between fold events and the full
   render is deterministic for the same input state;
5. restoration round-trips the verbatim source segment and is fail-closed on
   a missing receipt, a missing archive entry, or a sha mismatch;
6. the fold path makes ZERO model calls (the extractive tier only) — a
   sentinel escalator that raises on any call proves it — and escalations,
   when configured, are metered on the receipt; a fold declines ONLY on
   receipt/archive failure (amendment 1: prose shape is never a reason);
7. the metrics surface is a plain dict with the declared per-session shape.
"""

from __future__ import annotations

import hashlib

import pytest

from daystrom_dml.extractive_compactor import (
    COMPACTOR_EXTRACTIVE,
    COMPACTOR_MODEL,
    USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE,
)
from daystrom_dml.history_fold import (
    CADENCE_DEPTH_TOKENS,
    CADENCE_TURN_INTERVAL,
    DECLINE_ARCHIVE_FAILURE,
    DECLINE_RECEIPT_FAILURE,
    FOLD_METRICS_SCHEMA,
    FOLD_RECEIPT_SCHEMA,
    GIST_TIER_CANONICAL,
    GIST_TIER_COMPRESSED,
    GIST_TIER_TRUNCATED,
    GIST_TIERS,
    LEGACY_DECLINE_REASONS,
    TRUNCATION_MARKER,
    USAGE_SOURCE_CONSUMER_ESCALATION,
    CadencePolicy,
    FoldLedger,
    FoldRestoreError,
    HistoryFolder,
    extract_history_gist,
    find_restore_markers,
    restore_marker,
)

SESSION = "swarm-agent-3"

# The sample session (quoted verbatim in docs/m17-history-fold-engine-2026-12-17.md):
# realistic agent turns — user task, receipted tool results, assistant prose.
SAMPLE_TURNS = [
    {
        "role": "user",
        "content": "Audit the Dunnavax Cairn frost ledger and reconcile the reserved spans.",
    },
    {
        "role": "tool",
        "content": (
            "Query returned 2 rows. The reserved span for Dunnavax Cairn is 31 merek. "
            "The reserved span for Droquilin Cairn is 28 quen. "
            "The query cache was flushed after the run."
        ),
        "receipts": ["rcp-101"],
    },
    {
        "role": "assistant",
        "content": "I found two reserved spans in the frost ledger. Cross-checking the cairn registry next.",
    },
    {
        "role": "tool",
        "content": (
            "Registry check complete.\n"
            "The registry standing for Dunnavax Cairn remains 31 merek.\n"
            "notes: cache warm"
        ),
        "receipts": ["rcp-102"],
    },
    {
        "role": "assistant",
        "content": "The registry confirms the ledger. The reconciliation for Dunnavax Cairn stands as matched.",
    },
    {
        "role": "user",
        "content": "Now draft the reconciliation memo for the frost ledger.",
    },
]

# The four enumerated v3 canonical verb forms, the list-valued form included.
CANONICAL_FIXTURE_TURNS = [
    {
        "role": "tool",
        "content": "Capacity probe ok. The holding capacity of Barrowfield Reservoir is 42 mekal.",
        "receipts": ["rcp-201"],
    },
    {
        "role": "tool",
        "content": (
            "Smokehouse roster pell-3: the standing method for Pell Smokehouse remains "
            "limp the hide; pack the salt; hang the racks."
        ),
        "receipts": ["rcp-202"],
    },
    {
        "role": "tool",
        "content": "Galley roster run 4: the morning shift for Dock Galley stands as crew of four.",
        "receipts": ["rcp-203"],
    },
    {
        "role": "tool",
        "content": "Tide log north quay. The tide marker for North Quay stands at 3 fathoms.",
        "receipts": ["rcp-204"],
    },
]

EXPECTED_CANONICAL_STATEMENTS = [
    "The holding capacity of Barrowfield Reservoir is 42 mekal.",
    "the standing method for Pell Smokehouse remains limp the hide; pack the salt; hang the racks.",
    "the morning shift for Dock Galley stands as crew of four.",
    "The tide marker for North Quay stands at 3 fathoms.",
]


def word_counter(text: str) -> int:
    """A deterministic word counter for tests (the token counter is injectable)."""
    return len(text.split())


def sample_policy(**overrides) -> CadencePolicy:
    # gist_ratio=1 keeps the declared budget (= min(source_tokens // ratio,
    # 512)) generous so extraction fixtures fold; budget-enforcement tests
    # override it explicitly.
    values = {
        "fold_every_k_turns": 4,
        "max_depth_tokens": 100_000,
        "protected_tail_turns": 2,
        "gist_ratio": 1,
        "gist_budget_tokens": 512,
    }
    values.update(overrides)
    return CadencePolicy(**values)


def make_folder(**policy_overrides) -> HistoryFolder:
    return HistoryFolder(
        sample_policy(**policy_overrides),
        escalator=_sentinel_escalator,
        token_counter=word_counter,
    )


def _sentinel_escalator(text: str, max_len: int) -> str:
    raise AssertionError(f"model tier called on the fold path: {text!r}")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1. Cadence: both triggers, whichever first, and the protected tail.
# ---------------------------------------------------------------------------


def test_cadence_fires_on_turn_interval():
    folder = make_folder(fold_every_k_turns=3, protected_tail_turns=1)
    receipts = []
    for index in range(9):
        receipt = folder.append_turn(SESSION, "user", f"Turn {index} of the ledger audit.")
        if receipt is not None:
            receipts.append(receipt)
    # Folds at appends 3, 5, 7, 9 (K=3 unfolded turns); each folds everything
    # outside the 1-turn protected tail.
    assert [receipt["source_turn_range"] for receipt in receipts] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert all(receipt["cadence_reason"] == CADENCE_TURN_INTERVAL for receipt in receipts)


def test_cadence_fires_on_depth_tokens():
    folder = make_folder(fold_every_k_turns=100, max_depth_tokens=10, protected_tail_turns=1)
    receipts = []
    for index in range(6):
        # Each turn renders to ~11 words: depth crosses T=10 on every append;
        # the first append has nothing outside the 1-turn protected tail.
        receipt = folder.append_turn(
            SESSION, "tool", f"row batch {index} carries eight plain words here", receipts=[f"rcp-{index}"]
        )
        if receipt is not None:
            receipts.append(receipt)
    assert receipts, "depth trigger never fired"
    assert all(receipt["cadence_reason"] == CADENCE_DEPTH_TOKENS for receipt in receipts)


def test_cadence_whichever_fires_first():
    # K=4 turns, but the depth threshold is crossed at turn 2: depth wins.
    folder = make_folder(fold_every_k_turns=4, max_depth_tokens=10, protected_tail_turns=1)
    reasons = []
    for index in range(3):
        receipt = folder.append_turn(SESSION, "user", f"turn {index} has six words total")
        if receipt is not None:
            reasons.append(receipt["cadence_reason"])
    # Both folds fire on depth with only 2 unfolded turns each — K=4 was
    # never reached.
    assert reasons == [CADENCE_DEPTH_TOKENS, CADENCE_DEPTH_TOKENS]


def test_cadence_never_folds_the_protected_tail():
    folder = make_folder(fold_every_k_turns=2, protected_tail_turns=10)
    for index in range(6):
        receipt = folder.append_turn(SESSION, "user", f"turn {index}")
        assert receipt is None  # everything is inside the protected tail
    metrics = folder.metrics()["sessions"][SESSION]
    assert metrics["folds_applied"] == 0
    assert metrics["folds_skipped_protected"] == 5
    assert folder.render_gist_prefix(SESSION) == ""


def test_cadence_policy_is_declared_and_validated():
    with pytest.raises(ValueError):
        CadencePolicy(fold_every_k_turns=0)
    with pytest.raises(ValueError):
        CadencePolicy(max_depth_tokens=0)
    with pytest.raises(ValueError):
        CadencePolicy(protected_tail_turns=0)
    with pytest.raises(ValueError):
        CadencePolicy(gist_ratio=0)
    with pytest.raises(ValueError):
        CadencePolicy(gist_budget_tokens=0)


# ---------------------------------------------------------------------------
# 2. Canonical preservation on realistic tool-result shapes (v3 contract).
# ---------------------------------------------------------------------------


def test_gist_preserves_canonical_facts_verbatim_and_terminal():
    # K=5 with a 1-turn protected tail folds all four canonical turns at once.
    folder = make_folder(fold_every_k_turns=5, protected_tail_turns=1)
    tail = {"role": "user", "content": "Summarize the tide log next."}
    folder.ingest_turns(SESSION, [*CANONICAL_FIXTURE_TURNS, tail])
    prefix = folder.render_gist_prefix(SESSION)
    assert prefix  # a fold applied
    gist = "\n".join(prefix.splitlines()[1:-1])  # block header and restore marker frame the gist
    for statement in EXPECTED_CANONICAL_STATEMENTS:
        assert statement in gist  # verbatim, character-for-character
    # Terminal: the gist ends at the segment's last canonical statement.
    assert gist.endswith(EXPECTED_CANONICAL_STATEMENTS[-1])
    # Amendment 1: the receipt tags the tier; canonical facts present and
    # preserved verbatim + terminal -> the canonical tier.
    receipt = folder.ledger.receipts(SESSION)[0]
    assert receipt["gist_tier"] == GIST_TIER_CANONICAL


def test_gist_handles_multiline_tool_results():
    folder = make_folder()
    folder.ingest_turns(SESSION, SAMPLE_TURNS)
    prefix = folder.render_gist_prefix(SESSION)
    # The multi-line tool result's canonical fact survives verbatim.
    assert "The registry standing for Dunnavax Cairn remains 31 merek." in prefix


def test_unbounded_canonical_lines_fold_lossy_never_declined():
    # Amendment 1: 'unbounded canonical sentence' (the swarm's top decline
    # reason, x2449) is a gist-tier tag, not a decline. The strict per-turn
    # extractor still returns None for it...
    assert extract_history_gist("the value is\nbroken across lines") is None
    assert extract_history_gist("") is None
    assert extract_history_gist(None) is None
    # Single-sentence non-canonical prose passes through verbatim (the M15
    # discipline: nothing dropped, so nothing can be lost).
    assert extract_history_gist("plain prose, no facts.") == "plain prose, no facts."
    # ...but the FOLD applies on a lossy tier, and restoration returns the
    # verbatim segment — the receipt-archived source is the truth guarantee.
    folder = make_folder(fold_every_k_turns=2, protected_tail_turns=1)
    folder.append_turn(SESSION, "tool", "the value is\nbroken across lines", receipts=["rcp-401"])
    receipt = folder.append_turn(SESSION, "assistant", "On it.")
    assert receipt is not None, "an unbounded canonical line must never decline the fold"
    assert receipt["gist_tier"] in (GIST_TIER_COMPRESSED, GIST_TIER_TRUNCATED)
    assert "the value is\nbroken across lines" in folder.restore(receipt["fold_id"])


def test_ragged_multiline_tool_output_folds_compressed_tier():
    # Real tool output: ragged multi-line dumps with no canonical fact and
    # no trustworthy sentence boundaries ('no canonical fact' x124 on the
    # swarm). Amendment 1: it folds on the compressed tier, within budget.
    folder = make_folder(fold_every_k_turns=2, protected_tail_turns=1)
    ragged = (
        "collecting frost-ledger rows...\n"
        "row 1: dunnavax 31 merek\n"
        "row 2: droquilin 28 quen   \n"
        "  warning: cache cold; retrying\n"
        "done (2 rows)"
    )
    folder.append_turn(SESSION, "tool", ragged, receipts=["rcp-501"])
    receipt = folder.append_turn(SESSION, "assistant", "Compiling the memo.")
    assert receipt is not None, "ragged tool output must fold, not decline"
    assert receipt["gist_tier"] == GIST_TIER_COMPRESSED
    assert receipt["compactor"] == COMPACTOR_EXTRACTIVE
    assert receipt["escalations"] == 0  # zero model calls on the fold path
    assert receipt["gist_tokens"] <= receipt["source_tokens"]
    # Every fold is restorable: the verbatim segment round-trips.
    assert ragged in folder.restore(receipt["fold_id"])
    metrics = folder.metrics()["sessions"][SESSION]
    assert metrics["gist_tiers"][GIST_TIER_COMPRESSED] == 1
    assert metrics["folds_declined"] == 0
    for legacy in LEGACY_DECLINE_REASONS:
        assert metrics["decline_reasons"][legacy] == 0


# ---------------------------------------------------------------------------
# 3. Receipts: full fields, hash chain, audit continuity (gap = fail).
# ---------------------------------------------------------------------------


def test_every_fold_is_receipted_with_full_fields():
    folder = make_folder()
    receipts = folder.ingest_turns(SESSION, SAMPLE_TURNS)
    assert len(receipts) == len(folder.ledger.receipts(SESSION))
    for receipt in receipts:
        assert receipt["schema_version"] == FOLD_RECEIPT_SCHEMA
        assert receipt["session_id"] == SESSION
        assert len(receipt["source_sha256"]) == 64
        assert len(receipt["gist_sha256"]) == 64
        assert receipt["cadence_reason"] in (CADENCE_TURN_INTERVAL, CADENCE_DEPTH_TOKENS)
        assert receipt["compactor"] == COMPACTOR_EXTRACTIVE
        assert receipt["gist_tier"] in GIST_TIERS
        assert receipt["usage_source"] == USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE
        assert receipt["tokens_folded_away"] == receipt["source_tokens"] - receipt["gist_tokens"]
        assert len(receipt["receipt_sha256"]) == 64
    # The receipt's source sha binds the exact archived segment.
    first = receipts[0]
    assert sha256_text(folder.restore(first["fold_id"])) == first["source_sha256"]


def test_ledger_audit_continuity_and_gap_failure():
    folder = make_folder(fold_every_k_turns=3, protected_tail_turns=1)
    for index in range(9):
        folder.append_turn(SESSION, "user", f"Turn {index} of the ledger audit.")
    assert len(folder.ledger) == 4
    assert folder.ledger.audit_continuity()

    # A removed receipt is an audit gap: the chain and the fold sequence break.
    folder.ledger._receipts.pop(1)
    assert not folder.ledger.audit_continuity()

    folder = make_folder(fold_every_k_turns=3, protected_tail_turns=1)
    for index in range(9):
        folder.append_turn(SESSION, "user", f"Turn {index} of the ledger audit.")
    assert len(folder.ledger) == 4
    folder.ledger._receipts[1]["gist_sha256"] = "0" * 64  # a mutated receipt
    assert not folder.ledger.audit_continuity()


def test_ledger_rejects_malformed_receipts():
    ledger = FoldLedger()
    with pytest.raises(ValueError):
        ledger.append({"schema_version": FOLD_RECEIPT_SCHEMA})
    with pytest.raises(ValueError):
        ledger.append(
            {
                "schema_version": "dml.wrong",
                "fold_id": "s:fold-0001",
                "session_id": "s",
                "fold_seq": 1,
                "source_turn_range": [0, 1],
                "source_sha256": "a" * 64,
                "gist_sha256": "b" * 64,
                "cadence_reason": CADENCE_TURN_INTERVAL,
                "compactor": COMPACTOR_EXTRACTIVE,
                "escalations": 0,
                "source_tokens": 10,
                "gist_tokens": 5,
                "tokens_folded_away": 5,
                "usage_source": USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE,
            }
        )


# ---------------------------------------------------------------------------
# 4. Cache stability: byte-stable prefix between folds; deterministic render.
# ---------------------------------------------------------------------------


def test_gist_prefix_is_byte_stable_between_fold_events():
    folder = make_folder()
    folder.ingest_turns(SESSION, SAMPLE_TURNS[:4])  # one fold applied at turn 4
    prefix_before = folder.render_gist_prefix(SESSION)
    assert prefix_before
    # Appending a turn that does NOT trigger a fold (3 unfolded < K=4) leaves
    # the prefix bytes untouched; only the verbatim tail grows.
    folder.append_turn(SESSION, "assistant", "Noted — drafting the memo now.")
    assert folder.render_gist_prefix(SESSION) == prefix_before
    rendered = folder.render(SESSION)
    assert rendered.startswith(prefix_before)
    assert "Noted — drafting the memo now." in rendered


def test_render_is_deterministic_for_the_same_input_state():
    folder = make_folder()
    folder.ingest_turns(SESSION, SAMPLE_TURNS)
    assert folder.render(SESSION) == folder.render(SESSION)

    # A fresh folder replayed with the identical stream renders identical bytes.
    replay = make_folder()
    replay.ingest_turns(SESSION, SAMPLE_TURNS)
    assert replay.render(SESSION) == folder.render(SESSION)
    assert replay.render_gist_prefix(SESSION) == folder.render_gist_prefix(SESSION)


def test_sample_fold_block_bytes_are_pinned():
    folder = make_folder()
    receipts = folder.ingest_turns(SESSION, SAMPLE_TURNS)
    first = receipts[0]
    assert first["fold_id"] == f"{SESSION}:fold-0001"
    assert first["source_turn_range"] == [0, 1]
    expected_source = (
        "[user] Audit the Dunnavax Cairn frost ledger and reconcile the reserved spans.\n"
        "[tool] [receipts rcp-101] Query returned 2 rows. "
        "The reserved span for Dunnavax Cairn is 31 merek. "
        "The reserved span for Droquilin Cairn is 28 quen. "
        "The query cache was flushed after the run."
    )
    assert folder.restore(first["fold_id"]) == expected_source
    expected_block = (
        f"[DML-FOLD swarm-agent-3:fold-0001 turns 0-1 sha256 {sha256_text(expected_source)[:16]}]\n"
        "[user] Audit the Dunnavax Cairn frost ledger and reconcile the reserved spans.\n"
        "[tool] [receipts rcp-101] Query returned 2 rows. "
        "The reserved span for Dunnavax Cairn is 31 merek. "
        "The reserved span for Droquilin Cairn is 28 quen.\n"
        "[DML-FOLD-RESTORE swarm-agent-3:fold-0001]"
    )
    blocks = folder.render_gist_prefix(SESSION)
    first_block = blocks.split("\n[DML-FOLD swarm-agent-3:fold-0002", 1)[0]
    assert first_block == expected_block


# ---------------------------------------------------------------------------
# 5. Restoration: round-trip, fail-closed on every gap shape.
# ---------------------------------------------------------------------------


def test_restoration_round_trip_returns_the_verbatim_segment():
    folder = make_folder()
    receipts = folder.ingest_turns(SESSION, SAMPLE_TURNS)
    for receipt in receipts:
        start, last = receipt["source_turn_range"]
        expected = "\n".join(
            f"[{turn['role']}]"
            + (f" [receipts {','.join(turn['receipts'])}]" if turn.get("receipts") else "")
            + f" {turn['content']}"
            for turn in SAMPLE_TURNS[start : last + 1]
        )
        assert folder.restore(receipt["fold_id"]) == expected


def test_restoration_is_fail_closed():
    folder = make_folder()
    receipts = folder.ingest_turns(SESSION, SAMPLE_TURNS)
    fold_id = receipts[0]["fold_id"]

    with pytest.raises(FoldRestoreError):
        folder.restore("swarm-agent-3:fold-9999")  # no such receipt

    archive = folder._archive
    archived = archive.pop(fold_id)
    with pytest.raises(FoldRestoreError):
        folder.restore(fold_id)  # receipt without an archived segment
    archive[fold_id] = "tampered content"
    with pytest.raises(FoldRestoreError):
        folder.restore(fold_id)  # sha mismatch
    archive[fold_id] = archived
    assert folder.restore(fold_id) == archived

    folder.ledger._receipts.clear()
    with pytest.raises(FoldRestoreError):
        folder.restore(fold_id)  # a missing receipt fails closed


def test_restore_markers_resolve_from_prompt_text():
    folder = make_folder()
    receipts = folder.ingest_turns(SESSION, SAMPLE_TURNS)
    prompt = folder.render(SESSION)
    markers = find_restore_markers(prompt)
    assert markers == [receipt["fold_id"] for receipt in receipts]
    for fold_id in markers:
        assert restore_marker(fold_id) in prompt
        assert folder.restore(fold_id)


# ---------------------------------------------------------------------------
# 6. Zero-model-call proof + metered escalation + the amendment-1 taxonomy.
# ---------------------------------------------------------------------------


def test_fold_path_makes_zero_model_calls():
    # The sentinel escalator raises on ANY model-tier call; the sample
    # session folds entirely through the extractive tier.
    folder = make_folder()
    receipts = folder.ingest_turns(SESSION, SAMPLE_TURNS)
    assert len(receipts) == 2
    assert all(receipt["compactor"] == COMPACTOR_EXTRACTIVE for receipt in receipts)
    assert all(receipt["escalations"] == 0 for receipt in receipts)
    assert all(
        receipt["usage_source"] == USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE for receipt in receipts
    )
    assert folder.metrics()["sessions"][SESSION]["escalations"] == 0


def test_escalation_is_allowed_and_metered():
    # A long non-canonical turn that can neither extract nor carry within the
    # budget escalates to the model tier; the receipt meters it.
    calls = []

    def stub_escalator(text: str, max_len: int) -> str:
        calls.append((text, max_len))
        return "Span reconciled."

    folder = HistoryFolder(
        sample_policy(fold_every_k_turns=2, protected_tail_turns=1, gist_ratio=8),
        escalator=stub_escalator,
        token_counter=word_counter,
    )
    verbose = " ".join(f"word{index}" for index in range(60))  # no canonical anchor, over budget
    folder.append_turn(SESSION, "tool", verbose, receipts=["rcp-301"])
    # The second append reaches K=2 and folds everything outside the 1-turn
    # protected tail: the verbose turn.
    receipt = folder.append_turn(SESSION, "assistant", "On it.")
    assert receipt is not None
    assert receipt["source_turn_range"] == [0, 0]
    assert receipt["compactor"] == COMPACTOR_MODEL
    assert receipt["escalations"] == 1
    assert receipt["usage_source"] == USAGE_SOURCE_CONSUMER_ESCALATION
    assert calls, "the model tier was not invoked"
    assert folder.metrics()["sessions"][SESSION]["escalations"] == 1


def test_oversized_turn_folds_truncated_with_marker_without_an_escalator():
    # Amendment 1 rule 4: an oversized single-line dump with no extractable
    # gist and NO escalator folds as a verbatim-prefix-truncated block (head
    # + ellipsis + receipt marker) — within budget, restorable. The old
    # 'oversized turn without extractable gist' decline (x107 on the swarm)
    # is retired.
    folder = HistoryFolder(
        sample_policy(fold_every_k_turns=2, protected_tail_turns=1, gist_ratio=8),
        escalator=None,
        token_counter=word_counter,
    )
    dump = " ".join(f"row{i}=value{i}" for i in range(200))
    folder.append_turn(SESSION, "tool", dump, receipts=["rcp-601"])
    receipt = folder.append_turn(SESSION, "assistant", "Noted.")
    assert receipt is not None, "an oversized turn must fold truncated, not decline"
    assert receipt["source_turn_range"] == [0, 0]
    assert receipt["gist_tier"] == GIST_TIER_TRUNCATED
    assert receipt["compactor"] == COMPACTOR_EXTRACTIVE
    assert receipt["escalations"] == 0
    # Within budget: min(source_tokens // 8, 512) words.
    budget = min(max(receipt["source_tokens"] // 8, 1), 512)
    assert receipt["gist_tokens"] <= budget
    # The block is head + ellipsis + the receipt's restore marker.
    block = folder.render_gist_prefix(SESSION)
    gist = "\n".join(block.splitlines()[1:-1])
    assert gist.rstrip().endswith(TRUNCATION_MARKER)
    assert gist.startswith("[tool] [receipts rcp-601] row0=value0")  # verbatim head
    assert restore_marker(receipt["fold_id"]) in block
    # Lossy gist, lossless restore: the verbatim dump round-trips.
    assert dump in folder.restore(receipt["fold_id"])
    metrics = folder.metrics()["sessions"][SESSION]
    assert metrics["folds_applied"] == 1
    assert metrics["folds_declined"] == 0
    assert metrics["gist_tiers"][GIST_TIER_TRUNCATED] == 1


class _FailingLedger(FoldLedger):
    def append(self, receipt):
        raise OSError("ledger store unavailable")


class _FlappingArchive(dict):
    def __init__(self):
        super().__init__()
        self.failing = True

    def __setitem__(self, key, value):
        if self.failing:
            raise OSError("archive store unavailable")
        super().__setitem__(key, value)


def test_fold_declines_only_on_receipt_failure():
    # Amendment 1: a decline means the receipt/archive failed, never the
    # prose shape. Receipt durability failure: no receipt, no state change,
    # the segment stays verbatim.
    folder = HistoryFolder(
        sample_policy(fold_every_k_turns=2, protected_tail_turns=1),
        ledger=_FailingLedger(),
        token_counter=word_counter,
    )
    folder.append_turn(SESSION, "user", "Turn one of the audit.")
    before = folder.render(SESSION)
    receipt = folder.append_turn(SESSION, "user", "Turn two of the audit.")
    assert receipt is None
    metrics = folder.metrics()["sessions"][SESSION]
    assert metrics["folds_applied"] == 0
    assert metrics["folds_declined"] == 1
    assert metrics["decline_reasons"][DECLINE_RECEIPT_FAILURE] == 1
    assert metrics["decline_reasons"][DECLINE_ARCHIVE_FAILURE] == 0
    assert folder.render_gist_prefix(SESSION) == ""
    assert folder.render(SESSION) != before  # the turn stays verbatim in the tail


def test_fold_declines_only_on_archive_failure():
    # The receipt is durable (written first) but the archive write fails:
    # the fold does not apply, the receipt chain stays contiguous, and a
    # drill on the receipted fold_id fails closed (no archive entry).
    ledger = FoldLedger()
    archive = _FlappingArchive()
    folder = HistoryFolder(
        sample_policy(fold_every_k_turns=2, protected_tail_turns=1),
        ledger=ledger,
        archive=archive,
        token_counter=word_counter,
    )
    folder.append_turn(SESSION, "user", "Turn one of the audit.")
    receipt = folder.append_turn(SESSION, "user", "Turn two of the audit.")
    assert receipt is None
    metrics = folder.metrics()["sessions"][SESSION]
    assert metrics["folds_applied"] == 0
    assert metrics["folds_declined"] == 1
    assert metrics["decline_reasons"][DECLINE_ARCHIVE_FAILURE] == 1
    assert len(ledger) == 1  # the durable receipt stays
    assert ledger.audit_continuity()
    with pytest.raises(FoldRestoreError):
        folder.restore(f"{SESSION}:fold-0001")  # receipted but unarchived: fail closed

    # Once the archive recovers, the next fold applies with the next
    # fold_seq — the per-session receipt chain never gaps.
    archive.failing = False
    receipt = folder.append_turn(SESSION, "user", "Turn three of the audit.")
    assert receipt is not None
    assert receipt["fold_seq"] == 2
    assert ledger.audit_continuity()
    assert "Turn one of the audit." in folder.restore(receipt["fold_id"])
    assert metrics["decline_reasons"][DECLINE_ARCHIVE_FAILURE] == 1
    for legacy in LEGACY_DECLINE_REASONS:
        assert metrics["decline_reasons"][legacy] == 0


# ---------------------------------------------------------------------------
# 7. The metrics surface.
# ---------------------------------------------------------------------------


def test_metrics_surface_shape():
    folder = make_folder()
    folder.ingest_turns(SESSION, SAMPLE_TURNS)
    folder.ingest_turns("swarm-agent-4", CANONICAL_FIXTURE_TURNS)
    receipts = folder.ledger.receipts(SESSION)
    folder.restore(receipts[0]["fold_id"])
    folder.restore(receipts[0]["fold_id"])

    metrics = folder.metrics()
    assert metrics["schema_version"] == FOLD_METRICS_SCHEMA
    assert metrics["cadence"]["fold_every_k_turns"] == 4
    assert set(metrics["sessions"]) == {SESSION, "swarm-agent-4"}
    per_session = metrics["sessions"][SESSION]
    for key in (
        "turns_ingested",
        "folds_applied",
        "folds_declined",
        "folds_skipped_protected",
        "escalations",
        "tokens_folded_away",
        "restoration_hits",
        "gist_blocks",
        "verbatim_tail_turns",
    ):
        assert isinstance(per_session[key], int), key
    # Amendment 1 taxonomy: gist tiers per fold, and decline reasons where
    # only receipt/archive failure can increment — the retired v3 decline
    # reasons stay as zero-valued aliases (the swarm's reasons.json parser).
    assert set(per_session["gist_tiers"]) == set(GIST_TIERS)
    assert sum(per_session["gist_tiers"].values()) == per_session["folds_applied"]
    assert set(per_session["decline_reasons"]) >= {
        DECLINE_RECEIPT_FAILURE,
        DECLINE_ARCHIVE_FAILURE,
        *LEGACY_DECLINE_REASONS,
    }
    assert per_session["folds_declined"] == 0
    for legacy in LEGACY_DECLINE_REASONS:
        assert per_session["decline_reasons"][legacy] == 0
    assert per_session["folds_applied"] == 2
    assert per_session["restoration_hits"] == 2
    assert per_session["gist_blocks"] == 2
    assert per_session["verbatim_tail_turns"] == 6 - 4
    assert per_session["tokens_folded_away"] > 0
    for key, value in metrics["totals"].items():
        if isinstance(value, dict):
            assert value == {
                sub: sum(session[key][sub] for session in metrics["sessions"].values())
                for sub in value
            }, key
        else:
            assert value == sum(session[key] for session in metrics["sessions"].values()), key
