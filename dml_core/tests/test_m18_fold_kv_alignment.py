"""M18 Track A proofs: fold/KV-block alignment (charter 2026-12-17).

Unit-level proofs pin the Track A contract on
``daystrom_dml.history_fold.HistoryFolder``:

1. alignment is opt-in — ``kv_block_tokens=None`` (the default) keeps the
   M17 text behavior byte-preserved, and receipts carry the null kv fields;
2. fold boundaries snap to block multiples from the prompt head: the fold
   segment rounds to the LARGEST complete-block boundary inside the cadence
   window, for block sizes including the swarm's 8,960;
3. cache stability: across a fold event every KV block before the fold
   point is byte-identical — proven by chunking the rendered prompt into
   blocks and comparing per-block sha256 digests before/after the fold;
4. the gist block pads so ``head + gist prefix`` ends exactly on a block
   boundary (the verbatim tail therefore starts on one), the pad is the
   declared inert marker line, and padding never alters canonical
   extraction or the restore contract;
5. a window with no complete block defers the fold (metered
   ``folds_deferred_kv_blocks``) — never fold a partial block;
6. the receipt records the padding (``kv_block_tokens`` / ``kv_pad_tokens``
   / ``kv_pad_sha256``) and the ledger validates the record.

The alignment tests inject a byte-exact token counter, so a "KV block" is a
literal byte chunk of the emitted prompt and block digests are computable
directly — the same arithmetic the deployment runs with the serving
tokenizer's counter and its measured block size.
"""

from __future__ import annotations

import hashlib

import pytest

from daystrom_dml.extractive_compactor import (
    CANONICAL_VERB_FORMS,
    COMPACTOR_EXTRACTIVE,
    USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE,
)
from daystrom_dml.history_fold import (
    CADENCE_TURN_INTERVAL,
    FOLD_RECEIPT_SCHEMA,
    KV_PAD_LINE_RE,
    CadencePolicy,
    FoldLedger,
    FoldRestoreError,
    HistoryFolder,
    _canonical_statements,
    find_restore_markers,
)

SESSION = "swarm-agent-3"
BLOCK = 64  # the test KV block size, in byte-counter tokens
HEAD_TOKENS = 2 * BLOCK  # the integrator-measured stable head (block-aligned)
HEAD_TEXT = "h" * HEAD_TOKENS


def byte_counter(text: str) -> int:
    """A byte-exact counter: one token per utf-8 byte, so blocks chunk literally."""
    return len(text.encode("utf-8"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def block_digests(prompt: str, block: int = BLOCK) -> list[str]:
    """Per-block sha256 digests of the prompt's byte stream (the KV plane's view)."""
    data = prompt.encode("utf-8")
    return [
        sha256_bytes(data[offset : offset + block])
        for offset in range(0, len(data), block)
    ]


def sized_content(render_bytes: int) -> str:
    """Turn content whose render is exactly ``render_bytes`` bytes ("[user] " is 7)."""
    return "x" * (render_bytes - len("[user] "))


def aligned_policy(**overrides) -> CadencePolicy:
    values = {
        "fold_every_k_turns": 2,
        "max_depth_tokens": 10**9,
        "protected_tail_turns": 1,
        "gist_ratio": 1,
        "gist_budget_tokens": 512,
        "kv_block_tokens": BLOCK,
        "kv_head_tokens": HEAD_TOKENS,
    }
    values.update(overrides)
    return CadencePolicy(**values)


def make_aligned_folder(**overrides) -> HistoryFolder:
    return HistoryFolder(
        aligned_policy(**overrides), escalator=None, token_counter=byte_counter
    )


def _sentinel_escalator(text: str, max_len: int) -> str:
    raise AssertionError(f"model tier called on the fold path: {text!r}")


# ---------------------------------------------------------------------------
# 1. Alignment is opt-in; the default stays byte-preserved.
# ---------------------------------------------------------------------------


def test_alignment_off_by_default_receipt_and_render_shape():
    folder = HistoryFolder(
        CadencePolicy(
            fold_every_k_turns=2,
            max_depth_tokens=10**9,
            protected_tail_turns=1,
            gist_ratio=1,
        ),
        escalator=None,
        token_counter=byte_counter,
    )
    folder.append_turn(SESSION, "user", sized_content(63))
    receipt = folder.append_turn(SESSION, "user", sized_content(64))
    assert receipt is not None
    # The receipt declares the null kv fields; no pad marker is emitted.
    assert receipt["kv_block_tokens"] is None
    assert receipt["kv_pad_tokens"] == 0
    assert receipt["kv_pad_sha256"] is None
    assert KV_PAD_LINE_RE.search(folder.render_gist_prefix(SESSION)) is None
    metrics = folder.metrics()
    assert metrics["cadence"]["kv_block_tokens"] is None
    assert metrics["sessions"][SESSION]["folds_deferred_kv_blocks"] == 0


def test_kv_alignment_config_is_declared_and_validated():
    with pytest.raises(ValueError):
        CadencePolicy(kv_block_tokens=0)
    with pytest.raises(ValueError):
        CadencePolicy(kv_block_tokens=-16)
    with pytest.raises(ValueError):
        CadencePolicy(kv_block_tokens=BLOCK, kv_head_tokens=-1)
    # The stable head must itself be block-aligned, else no history fold
    # point can land on a block multiple from the prompt head.
    with pytest.raises(ValueError):
        CadencePolicy(kv_block_tokens=BLOCK, kv_head_tokens=BLOCK + 1)
    policy = CadencePolicy(kv_block_tokens=BLOCK, kv_head_tokens=HEAD_TOKENS)
    assert policy.kv_block_tokens == BLOCK
    assert policy.kv_head_tokens == HEAD_TOKENS


def test_block_size_one_is_a_noop_byte_identical_to_unaligned():
    # Every length is a multiple of 1: snapping never rounds, padding never
    # pads — the aligned engine renders byte-identically to the unaligned one.
    stream = [
        {"role": "user", "content": f"Turn {index} of the ledger audit."}
        for index in range(9)
    ]
    aligned = HistoryFolder(
        aligned_policy(kv_block_tokens=1, kv_head_tokens=0, fold_every_k_turns=3),
        escalator=None,
        token_counter=byte_counter,
    )
    unaligned = HistoryFolder(
        CadencePolicy(
            fold_every_k_turns=3,
            max_depth_tokens=10**9,
            protected_tail_turns=1,
            gist_ratio=1,
        ),
        escalator=None,
        token_counter=byte_counter,
    )
    aligned_receipts = aligned.ingest_turns(SESSION, stream)
    unaligned_receipts = unaligned.ingest_turns(SESSION, stream)
    assert [r["source_turn_range"] for r in aligned_receipts] == [
        r["source_turn_range"] for r in unaligned_receipts
    ]
    assert aligned.render(SESSION) == unaligned.render(SESSION)
    assert all(r["kv_pad_tokens"] == 0 for r in aligned_receipts)
    assert all(r["kv_pad_sha256"] is None for r in aligned_receipts)
    assert KV_PAD_LINE_RE.search(aligned.render_gist_prefix(SESSION)) is None


# ---------------------------------------------------------------------------
# 2. Alignment arithmetic: boundaries snap to block multiples (16/32/8960).
# ---------------------------------------------------------------------------


def test_fold_boundaries_snap_to_the_largest_complete_block_in_the_window():
    # Render sizes 63/64/127/50 bytes: cumulative spans 63, 128, 256, 307 —
    # block multiples at turn boundaries 2 and 3, never at 1 or 4. The fold
    # must take the LARGEST complete-block boundary in the window: [0, 2].
    folder = make_aligned_folder(fold_every_k_turns=5, kv_head_tokens=0)
    for render_bytes in (63, 64, 127, 50):
        receipt = folder.append_turn(SESSION, "user", sized_content(render_bytes))
        assert receipt is None  # cadence (K=5) has not fired yet
    receipt = folder.append_turn(SESSION, "user", "tail turn stays verbatim")
    assert receipt is not None
    assert receipt["cadence_reason"] == CADENCE_TURN_INTERVAL
    assert receipt["source_turn_range"] == [0, 2]  # not [0, 3]: turn 3 is a partial block
    assert receipt["source_tokens"] == 256 == 4 * BLOCK
    assert receipt["kv_block_tokens"] == BLOCK


def test_block_size_8960_snapping_and_deferral():
    # The swarm's measured block size. Render sizes 8959/8960: the span hits
    # 2 * 8960 = 17920 only at the second turn boundary.
    folder = make_aligned_folder(kv_block_tokens=8960, kv_head_tokens=0)
    folder.append_turn(SESSION, "user", sized_content(8959))
    # The cadence fires (K=2 unfolded) but the 8,959-byte span covers no
    # complete 8,960 block: the fold defers.
    receipt = folder.append_turn(SESSION, "user", sized_content(8960))
    assert receipt is None
    assert folder.render_gist_prefix(SESSION) == ""
    metrics = folder.metrics()["sessions"][SESSION]
    assert metrics["folds_applied"] == 0
    assert metrics["folds_deferred_kv_blocks"] == 1
    # The next window completes the second block: the fold lands on [0, 1].
    receipt = folder.append_turn(SESSION, "user", "tail turn stays verbatim")
    assert receipt is not None
    assert receipt["source_turn_range"] == [0, 1]
    assert receipt["source_tokens"] == 2 * 8960
    assert receipt["kv_block_tokens"] == 8960
    prefix = folder.render_gist_prefix(SESSION)
    assert byte_counter(prefix) % 8960 == 0


def test_small_block_sizes_snap_too():
    for block in (16, 32):
        folder = make_aligned_folder(
            kv_block_tokens=block, kv_head_tokens=0, fold_every_k_turns=3
        )
        # Render sizes 20/11/40: spans 20, 32, 73 — a block multiple at turn
        # boundary 2 only (32 % 16 == 0 and 32 % 32 == 0).
        folder.append_turn(SESSION, "user", sized_content(20))
        folder.append_turn(SESSION, "user", sized_content(11))
        receipt = folder.append_turn(SESSION, "user", sized_content(40))
        assert receipt is not None, block
        assert receipt["source_turn_range"] == [0, 1]
        assert receipt["source_tokens"] == 32
        assert receipt["source_tokens"] % block == 0


# ---------------------------------------------------------------------------
# 3. Cache stability: pre-fold-point block digests are identical across a fold.
# ---------------------------------------------------------------------------


def test_pre_fold_point_blocks_are_byte_identical_across_a_fold():
    """THE Track A proof. Scenario (B=64, byte counter, K=2, protected=1):

    - appends t0(63B)/t1(64B): cadence fires, span 63B covers no complete
      block -> deferred;
    - append t2(100B): span 63+1+64=128B = 2 blocks -> fold 1 lands on
      [0,1]; the gist block pads so head+prefix ends on a 64B boundary;
    - append t3(26B): span 1+100=101B -> deferred;
    - append t4(50B): span 1+100+1+26=128B -> fold 2 lands on [2,3].

    The proof: chunk head+render into 64-byte blocks before and after fold 2
    — every block before the fold point is digest-identical.
    """
    folder = make_aligned_folder()
    folder.append_turn(SESSION, "user", sized_content(63))
    assert folder.append_turn(SESSION, "user", sized_content(64)) is None  # deferred
    receipt1 = folder.append_turn(SESSION, "user", sized_content(100))
    assert receipt1 is not None and receipt1["source_turn_range"] == [0, 1]

    prompt1 = HEAD_TEXT + folder.render(SESSION)
    prefix1 = folder.render_gist_prefix(SESSION)
    prefix1_tokens = HEAD_TOKENS + byte_counter(prefix1)
    assert prefix1_tokens % BLOCK == 0  # the pad invariant (rule b/c)
    digests1 = block_digests(prompt1)

    assert folder.append_turn(SESSION, "user", sized_content(26)) is None  # deferred
    receipt2 = folder.append_turn(SESSION, "user", sized_content(50))
    assert receipt2 is not None and receipt2["source_turn_range"] == [2, 3]

    prompt2 = HEAD_TEXT + folder.render(SESSION)
    prefix2 = folder.render_gist_prefix(SESSION)
    assert (HEAD_TOKENS + byte_counter(prefix2)) % BLOCK == 0
    # Fold 1's block bytes (pad included) are computed once and never mutated.
    assert prefix2.startswith(prefix1)
    digests2 = block_digests(prompt2)

    # THE CLAIM: every block before the fold point is byte-identical across
    # the fold event — the fold invalidated only blocks from the fold point
    # forward (the folded segment's own blocks).
    stable_blocks = prefix1_tokens // BLOCK
    assert stable_blocks >= 2  # the head alone covers 2
    assert digests2[:stable_blocks] == digests1[:stable_blocks]
    # And something actually changed at/after the fold point (a real fold).
    assert digests2[stable_blocks:] != digests1[stable_blocks:]

    # The verbatim tail starts at a block boundary in both renders (rule c):
    # the byte right after head+prefix is the tail stream's first byte.
    assert prompt1[prefix1_tokens] == "\n"
    assert prompt2[HEAD_TOKENS + byte_counter(prefix2)] == "\n"


def test_multi_fold_prefix_blocks_stay_stable_across_every_fold():
    # K=1, protected=1: every append fires with a one-turn window. The first
    # fold needs the 63+1+64=128-byte pair; once a gist prefix exists the
    # separator joins the tail stream, so each later fold is a single
    # 63-byte turn (span "\n"+63 = 64 = one block).
    folder = make_aligned_folder(kv_head_tokens=0, fold_every_k_turns=1)
    seen_prefixes = []
    for render_bytes in (63, 64, 63, 63, 63, 63):
        receipt = folder.append_turn(SESSION, "user", sized_content(render_bytes))
        if receipt is not None:
            prefix = folder.render_gist_prefix(SESSION)
            assert byte_counter(prefix) % BLOCK == 0
            # Every earlier prefix survives byte-identically inside the new one.
            for earlier in seen_prefixes:
                assert prefix.startswith(earlier + "\n")
            seen_prefixes.append(prefix)
    assert len(seen_prefixes) == 4


# ---------------------------------------------------------------------------
# 4. Padding: declared inert marker, outside the gist's fact text.
# ---------------------------------------------------------------------------

CANONICAL_TURNS = [
    {"role": "tool", "content": "Capacity probe ok. The holding capacity of Barrowfield Reservoir is 42 mekal.", "receipts": ["rcp-201"]},
    {"role": "tool", "content": "Tide log north quay. The tide marker for North Quay stands at 3 fathoms.", "receipts": ["rcp-204"]},
]
EXPECTED_CANONICALS = [
    "The holding capacity of Barrowfield Reservoir is 42 mekal.",
    "The tide marker for North Quay stands at 3 fathoms.",
]


def _rendered_size(role: str, content: str, receipts: tuple = ()) -> int:
    head = f"[{role}]"
    if receipts:
        head += f" [receipts {','.join(receipts)}]"
    return byte_counter(f"{head} {content}")


def _fold_canonical_stream(folder: HistoryFolder):
    """Fold the two canonical turns plus an inert filler turn sized so the
    segment span lands exactly on a block multiple. The folder's cadence
    must be K=4 with a one-turn protected tail: the fold fires on the tail
    append with all three fixture turns inside the window. The filler is
    non-canonical and trails the last canonical statement, so the terminal
    gist rule drops it from the gist while the archive keeps it verbatim.
    """
    sizes = [
        _rendered_size(turn["role"], turn["content"], tuple(turn["receipts"]))
        for turn in CANONICAL_TURNS
    ]
    span_without_filler = sizes[0] + 1 + sizes[1] + 1  # filler joins with "\n"
    filler_render = (-span_without_filler) % BLOCK
    if filler_render < len("[user] x"):
        filler_render += BLOCK
    for turn in CANONICAL_TURNS:
        folder.append_turn(SESSION, turn["role"], turn["content"], turn["receipts"])
    folder.append_turn(SESSION, "user", sized_content(filler_render))
    return folder.append_turn(SESSION, "user", "Summarize next.")


def test_padding_is_a_declared_inert_marker_outside_the_gist():
    aligned = make_aligned_folder(fold_every_k_turns=4, kv_head_tokens=0)
    receipt = _fold_canonical_stream(aligned)
    assert receipt is not None
    block = aligned.render_gist_prefix(SESSION)

    # The pad is the declared marker line, appended AFTER the restore marker.
    pad_match = KV_PAD_LINE_RE.search(block)
    assert pad_match is not None
    assert block.splitlines()[-1] == pad_match.group(0)
    pad_line = pad_match.group(0)
    # Inert: dots only, no canonical verb forms, no fact text.
    assert set(pad_match.group("fill")) <= {"."}
    assert not any(form in pad_line for form in CANONICAL_VERB_FORMS)
    # The receipt binds the exact pad line.
    assert receipt["kv_pad_tokens"] > 0
    assert receipt["kv_pad_sha256"] == hashlib.sha256(pad_line.encode("utf-8")).hexdigest()

    # Padding never alters canonical extraction: the padded block yields the
    # same canonical statements as the block with the pad line stripped.
    unpadded_block = block[: pad_match.start()].rstrip("\n")
    assert _canonical_statements(block) == _canonical_statements(unpadded_block)
    for statement in EXPECTED_CANONICALS:
        assert statement in block

    # The gist itself is untouched: the same stream folded UNALIGNED yields
    # the identical gist sha and source sha (the pad is outside the gist).
    unaligned = HistoryFolder(
        CadencePolicy(
            fold_every_k_turns=4,
            max_depth_tokens=10**9,
            protected_tail_turns=1,
            gist_ratio=1,
        ),
        escalator=None,
        token_counter=byte_counter,
    )
    plain_receipt = _fold_canonical_stream(unaligned)
    assert receipt["gist_sha256"] == plain_receipt["gist_sha256"]
    assert receipt["source_sha256"] == plain_receipt["source_sha256"]
    assert KV_PAD_LINE_RE.search(unaligned.render_gist_prefix(SESSION)) is None

    # The restore marker still resolves from the padded prompt text.
    prompt = aligned.render(SESSION)
    assert find_restore_markers(prompt) == [receipt["fold_id"]]


def test_naturally_aligned_block_records_zero_padding():
    # kv_block_tokens=1: every prefix is naturally aligned — pad 0, sha null.
    folder = make_aligned_folder(kv_block_tokens=1, kv_head_tokens=0)
    folder.append_turn(SESSION, "user", "Turn one of the audit.")
    receipt = folder.append_turn(SESSION, "user", "Turn two of the audit.")
    assert receipt is not None
    assert receipt["kv_pad_tokens"] == 0
    assert receipt["kv_pad_sha256"] is None


# ---------------------------------------------------------------------------
# 5. Partial-block deferral: declared, metered, eventually folds.
# ---------------------------------------------------------------------------


def test_partial_block_deferral_is_metered_and_eventually_folds():
    folder = make_aligned_folder(
        kv_block_tokens=512, kv_head_tokens=0, fold_every_k_turns=1
    )
    folder.append_turn(SESSION, "user", sized_content(200))  # cadence fires; protected
    # 200 bytes < one 512 block: the cadence fires but the fold defers.
    assert folder.append_turn(SESSION, "user", sized_content(311)) is None
    metrics = folder.metrics()["sessions"][SESSION]
    assert metrics["folds_applied"] == 0
    assert metrics["folds_deferred_kv_blocks"] == 1
    assert folder.render_gist_prefix(SESSION) == ""  # the segment stays verbatim
    # The next window completes the block: 200+1+311 = 512 -> the fold lands.
    receipt = folder.append_turn(SESSION, "user", "tail turn stays verbatim")
    assert receipt is not None
    assert receipt["source_turn_range"] == [0, 1]
    assert receipt["source_tokens"] == 512
    metrics = folder.metrics()["sessions"][SESSION]
    assert metrics["folds_applied"] == 1
    assert metrics["folds_deferred_kv_blocks"] == 1
    # Totals aggregate the new counter.
    assert folder.metrics()["totals"]["folds_deferred_kv_blocks"] == 1


# ---------------------------------------------------------------------------
# 6. The receipt records the padding; the ledger validates the record.
# ---------------------------------------------------------------------------


def _two_turn_aligned_fold(folder: HistoryFolder) -> dict:
    """Fold turns [0,1] (63-byte + 64-byte renders = a 128-byte span) with a
    one-turn protected tail: the second append fires the cadence but defers
    (63 bytes is a partial block); the third append's window completes two
    blocks and the fold lands.
    """
    folder.append_turn(SESSION, "user", sized_content(63))
    assert folder.append_turn(SESSION, "user", sized_content(64)) is None  # deferred
    receipt = folder.append_turn(SESSION, "user", "tail turn stays verbatim")
    assert receipt is not None and receipt["source_turn_range"] == [0, 1]
    return receipt


def _valid_receipt(ledger: FoldLedger) -> dict:
    folder = make_aligned_folder(kv_head_tokens=0)
    folder._ledger = ledger  # receipt lands in the ledger under test
    return _two_turn_aligned_fold(folder)


def test_receipt_records_the_padding():
    folder = make_aligned_folder(kv_head_tokens=0)
    receipt = _two_turn_aligned_fold(folder)
    assert receipt is not None
    assert receipt["kv_block_tokens"] == BLOCK
    assert receipt["kv_pad_tokens"] > 0
    block = folder.render_gist_prefix(SESSION)
    pad_match = KV_PAD_LINE_RE.search(block)
    assert pad_match is not None
    pad_line = pad_match.group(0)
    # pad_tokens = the exact tokens the pad appended to the prefix (the
    # separator newline plus the pad line, under the byte counter).
    assert receipt["kv_pad_tokens"] == byte_counter("\n" + pad_line)
    assert receipt["kv_pad_sha256"] == hashlib.sha256(pad_line.encode("utf-8")).hexdigest()
    # The fold applied on the extractive tier as usual: zero model calls.
    assert receipt["compactor"] == COMPACTOR_EXTRACTIVE
    assert receipt["escalations"] == 0
    assert receipt["usage_source"] == USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE
    assert folder.ledger.audit_continuity()


def test_ledger_validates_the_padding_record():
    ledger = FoldLedger()
    receipt = _valid_receipt(ledger)
    assert receipt["kv_pad_tokens"] > 0
    base = {key: value for key, value in receipt.items() if not key.endswith("receipt_sha256")}

    for key in ("kv_block_tokens", "kv_pad_tokens", "kv_pad_sha256"):
        bad = dict(base)
        del bad[key]
        with pytest.raises(ValueError):
            FoldLedger().append(bad)
    bad = dict(base, kv_block_tokens=0)
    with pytest.raises(ValueError):
        FoldLedger().append(bad)
    bad = dict(base, kv_pad_tokens=-1)
    with pytest.raises(ValueError):
        FoldLedger().append(bad)
    bad = dict(base, kv_pad_sha256="z" * 64)
    with pytest.raises(ValueError):
        FoldLedger().append(bad)
    # The sha is recorded iff padding was applied.
    bad = dict(base, kv_pad_tokens=0)
    with pytest.raises(ValueError):
        FoldLedger().append(bad)
    bad = dict(base, kv_pad_sha256=None)
    with pytest.raises(ValueError):
        FoldLedger().append(bad)
    # Padding requires alignment configured.
    bad = dict(base, kv_block_tokens=None)
    with pytest.raises(ValueError):
        FoldLedger().append(bad)
    # The schema identity is unchanged (additive fields).
    assert receipt["schema_version"] == FOLD_RECEIPT_SCHEMA


# ---------------------------------------------------------------------------
# Restoration and the zero-model-call path are unaffected by alignment.
# ---------------------------------------------------------------------------


def test_restoration_is_unaffected_by_block_geometry():
    folder = make_aligned_folder(kv_head_tokens=0)
    receipt = _two_turn_aligned_fold(folder)
    verbatim = folder.restore(receipt["fold_id"])
    assert sized_content(63) in verbatim and sized_content(64) in verbatim
    assert byte_counter(verbatim) == receipt["source_tokens"] == 128

    archive = folder._archive
    archived = archive.pop(receipt["fold_id"])
    with pytest.raises(FoldRestoreError):
        folder.restore(receipt["fold_id"])
    archive[receipt["fold_id"]] = archived + " tampered"
    with pytest.raises(FoldRestoreError):
        folder.restore(receipt["fold_id"])


def test_aligned_fold_path_makes_zero_model_calls():
    folder = HistoryFolder(
        aligned_policy(kv_head_tokens=0, fold_every_k_turns=4),
        escalator=_sentinel_escalator,
        token_counter=byte_counter,
    )
    receipt = _fold_canonical_stream(folder)
    assert receipt is not None
    assert receipt["compactor"] == COMPACTOR_EXTRACTIVE
    assert receipt["escalations"] == 0
    assert folder.metrics()["sessions"][SESSION]["escalations"] == 0
