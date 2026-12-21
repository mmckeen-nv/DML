"""M18 Track B proofs: freeze-and-hoist on fold (charter 2026-12-17, Track B).

Offline against the stubbed bridge — no live-engine claims (amendment 1).
Unit-level proofs pin the Track B contract on
``daystrom_dml.history_fold.HistoryFolder`` plus the gateway-facing seam in
``daystrom_dml.context.vllm_bridge.freeze``:

1. a fold with KV alignment on AND a connector session present freezes: the
   receipt records ``kv_checkpoint`` — a serialized
   ``NativeContextCheckpointBinding`` with the three identities SEPARATE
   (runtime checkpoint digest / durable record digest / model-runtime-packet
   identity binding digest), and the connector's policy record binds the
   checkpoint digest to the exact ordered observed block hashes;
2. a fold without a connector session stays text-only
   (``kv_checkpoint=None``, declared, never a failure), and alignment-off
   folds never touch the seam;
3. the freeze honors the connector's authorization model: the seam authors
   the ``kv_transfer_params.daystrom`` envelope from the policy side (HMAC
   over the canonical fields, TTL capped at the session's declared max,
   cardinality policy-enforced); credentials are never invented — the hook
   holds only the caller-configured secret FILE path; a wrong-secret or
   over-limit envelope fails closed;
4. alignment interplay: the connector's observed block hashes must cover
   EXACTLY the blocks the fold replaces — count or content mismatch fails
   closed BEFORE any authorization record is created (no binding, the fold
   proceeds text-only, metered ``fold_freeze_block_mismatch``), and a hook
   returning a binding that does not name the aligned segment is rejected
   fold-side;
5. purge shares one lifecycle across the verbatim archive and the KV
   checkpoint: ``purge_fold`` drops the archive only when the signed
   selective purge completes (or no binding exists); shared-ownership is
   respected — blocks another session's checkpoint still owns are never
   purged (partitioned, retained, reported as ``shared_blocks``);
6. receipt/ledger integration and metrics: the binding rides the hash
   chain, the ledger rejects malformed bindings, and the metrics surface
   carries the freeze/purge counters.

The seam tests use the bridge's existing offline pattern: a real
``DaystromKVPolicy`` over a tmp-file secret (the stubbed connector's
authorization side) with an injectable engine observer standing in for the
runtime's ``request.block_hashes``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from daystrom_dml.api_contracts import ContractError
from daystrom_dml.context.checkpoints import ExecutionCheckpointRecord
from daystrom_dml.context.native_transition import NativeContextCheckpointBinding
from daystrom_dml.context.vllm_bridge.freeze import (
    FREEZE_BOUND,
    PURGE_COMPLETE,
    FoldFreezeIdentity,
    FoldFreezeOutcome,
    FoldFreezeRequest,
    FoldPurgeOutcome,
    KvFreezeSession,
    PolicyBackedFreezeHook,
    author_freeze_envelope,
    compute_fold_checkpoint_digest,
    default_kv_block_hasher,
)
from daystrom_dml.context.vllm_bridge.policy import (
    DAYSTROM_KV_SCHEMA_VERSION,
    DaystromKVPolicy,
    compute_block_hash_digest,
)
from daystrom_dml.history_fold import (
    FOLD_RECEIPT_SCHEMA,
    CadencePolicy,
    FoldLedger,
    FoldRestoreError,
    HistoryFolder,
)

SESSION = "swarm-agent-3"
BLOCK = 64  # the test KV block size, in byte-counter tokens
HEAD_TOKENS = 2 * BLOCK  # the integrator-measured stable head (block-aligned)
FIXED_TIME = 1_000_000.0


def byte_counter(text: str) -> int:
    """A byte-exact counter: one token per utf-8 byte, so blocks chunk literally."""
    return len(text.encode("utf-8"))


def sized_content(render_bytes: int) -> str:
    """Turn content whose render is exactly ``render_bytes`` bytes ("[user] " is 7)."""
    return "x" * (render_bytes - len("[user] "))


def _digest(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode("utf-8")).hexdigest()


@pytest.fixture()
def secret_file(tmp_path: Path) -> Path:
    path = tmp_path / "secret.key"
    path.write_text("track-b-freeze-test-secret\n", encoding="utf-8")
    path.chmod(0o600)
    return path


@pytest.fixture()
def other_secret_file(tmp_path: Path) -> Path:
    path = tmp_path / "other-secret.key"
    path.write_text("a-different-secret-entirely\n", encoding="utf-8")
    path.chmod(0o600)
    return path


def make_identity() -> FoldFreezeIdentity:
    """The declared, integration-attested serving identity (offline values)."""
    return FoldFreezeIdentity(
        model_id="glm-4.6-test",
        model_digest=_digest("model"),
        tokenizer_digest=_digest("tokenizer"),
        positional_config_digest=_digest("positional"),
        runtime_id="vllm-stub",
        runtime_version="0.20.0",
        adapter_id="daystrom-vllm-connector",
        runtime_endpoint_digest=_digest("endpoint"),
    )


def make_session(secret_file: Path, **overrides) -> KvFreezeSession:
    values = {
        "secret_path": secret_file,
        "max_ttl_seconds": 900,
        "max_records": 16,
        "identity": make_identity(),
        "time_fn": lambda: FIXED_TIME,
    }
    values.update(overrides)
    return KvFreezeSession(**values)


def make_hook(secret_file: Path, **kwargs) -> PolicyBackedFreezeHook:
    return PolicyBackedFreezeHook(make_session(secret_file), **kwargs)


def make_policy(**overrides) -> CadencePolicy:
    values = {
        "fold_every_k_turns": 2,
        "max_depth_tokens": 1_000_000,
        "protected_tail_turns": 1,
        "gist_ratio": 1,
        "kv_block_tokens": BLOCK,
        "kv_head_tokens": HEAD_TOKENS,
    }
    values.update(overrides)
    return CadencePolicy(**values)


def make_folder(secret_file: Path, *, hook=None, **policy_overrides) -> HistoryFolder:
    if hook is None and policy_overrides.pop("with_hook", True):
        hook = make_hook(secret_file)
    return HistoryFolder(
        make_policy(**policy_overrides),
        token_counter=byte_counter,
        kv_freeze_hook=hook,
    )


def fold_once(folder: HistoryFolder, session_id: str = SESSION):
    """Drive the two-append scenario that lands exactly one aligned fold."""
    assert folder.append_turn(session_id, "user", sized_content(BLOCK)) is None
    receipt = folder.append_turn(session_id, "user", sized_content(BLOCK))
    assert receipt is not None, "the aligned fold did not apply"
    return receipt


def fold_twice(folder: HistoryFolder, session_id: str = SESSION):
    """Two aligned folds: fold 1 covers turn 0 (one block, no separator);
    fold 2 covers turn 1 — its aligned segment includes the leading "\\n"
    separator after the gist prefix, so a 63-byte render lands one block."""
    assert folder.append_turn(session_id, "user", sized_content(BLOCK)) is None
    first = folder.append_turn(session_id, "user", sized_content(BLOCK - 1))
    assert first is not None, "the first aligned fold did not apply"
    second = folder.append_turn(session_id, "user", sized_content(BLOCK))
    assert second is not None, "the second aligned fold did not apply"
    return first, second


def expected_segment_hashes(folder: HistoryFolder, receipt) -> tuple[bytes, ...]:
    """Fold-side expected hashes, recomputed independently from the archive."""
    from daystrom_dml.context.vllm_bridge.freeze import default_kv_block_hasher as h

    source = folder.restore(receipt["fold_id"])
    parent = b""
    return (h(parent, source),)  # the one-block scenario: segment == source


# ---------------------------------------------------------------------------
# 1. Freeze-on-fold binds the checkpoint (three identities separate).
# ---------------------------------------------------------------------------


def test_freeze_on_fold_binds_checkpoint(secret_file: Path):
    hook = make_hook(secret_file)
    folder = make_folder(secret_file, hook=hook)
    receipt = fold_once(folder)

    binding = receipt["kv_checkpoint"]
    assert binding is not None
    parsed = NativeContextCheckpointBinding.from_dict(binding)  # integrity-checked

    # The three identities are separate and well-formed per the
    # native-transition contract.
    runtime_digest = parsed.runtime_checkpoint_digest
    record_digest = parsed.record.record_digest
    identity_digest = parsed.record.identity.binding_digest
    for value in (runtime_digest, record_digest, identity_digest):
        assert value.startswith("sha256:") and len(value) == 71
    assert len({runtime_digest, record_digest, identity_digest}) == 3

    # The controller identity digest is the declared fold digest, and the
    # connector's policy record binds it to the exact ordered block hashes.
    expected = expected_segment_hashes(folder, receipt)
    assert runtime_digest == compute_fold_checkpoint_digest(
        fold_id=receipt["fold_id"],
        session_id=SESSION,
        source_sha256=receipt["source_sha256"],
        block_hashes=expected,
    )
    record = hook.policy.record_for(runtime_digest)
    assert record is not None
    assert record.block_hashes == expected
    assert len(record.block_hashes) == 1  # block_count: exactly the aligned segment

    # The binding names exactly what the fold replaced: the block sequence by
    # digest, the aligned token count, and the receipted segment text.
    assert parsed.record.identity.manifest_digest == compute_block_hash_digest(expected)
    assert parsed.record.tokens_saved == BLOCK
    assert parsed.record.identity.packet_digest == "sha256:" + receipt["source_sha256"]
    assert parsed.record.tokens_saved % receipt["kv_block_tokens"] == 0

    assert folder.ledger.audit_continuity()
    counters = folder.metrics()["sessions"][SESSION]
    assert counters["folds_kv_frozen"] == 1
    assert counters["fold_freeze_failed"] == 0


def test_multiple_folds_bind_distinct_checkpoints(secret_file: Path):
    hook = make_hook(secret_file)
    folder = make_folder(secret_file, hook=hook)
    first, second = fold_twice(folder)

    first_digest = first["kv_checkpoint"]["runtime_checkpoint_digest"]
    second_digest = second["kv_checkpoint"]["runtime_checkpoint_digest"]
    assert first_digest != second_digest
    assert len(hook.policy) == 2
    counters = folder.metrics()["sessions"][SESSION]
    assert counters["folds_kv_frozen"] == 2
    assert folder.ledger.audit_continuity()


# ---------------------------------------------------------------------------
# 2. No connector -> text-only; alignment off -> the seam never fires.
# ---------------------------------------------------------------------------


def test_no_connector_fold_stays_text_only(secret_file: Path):
    folder = make_folder(secret_file, hook=None, with_hook=False)
    receipt = fold_once(folder)
    assert receipt["kv_checkpoint"] is None  # declared, not a failure
    counters = folder.metrics()["sessions"][SESSION]
    assert counters["folds_applied"] == 1
    assert counters["folds_kv_frozen"] == 0
    assert counters["fold_freeze_failed"] == 0  # never attempted
    # The text restore path is untouched.
    assert folder.restore(receipt["fold_id"]).startswith("[user] ")


def test_alignment_off_never_touches_the_seam(secret_file: Path):
    calls = []

    class SpyHook:
        def freeze(self, request):
            calls.append(request)
            raise AssertionError("freeze fired without kv alignment")

        def purge(self, binding):  # pragma: no cover - never reached
            raise AssertionError("purge fired without kv alignment")

    folder = HistoryFolder(
        make_policy(kv_block_tokens=None, kv_head_tokens=0),
        token_counter=byte_counter,
        kv_freeze_hook=SpyHook(),
    )
    receipt = fold_once(folder)
    assert receipt["kv_checkpoint"] is None
    assert receipt["kv_block_tokens"] is None
    assert calls == []


# ---------------------------------------------------------------------------
# 3. Authorization model: envelope shape, TTL cap, cardinality, fail-closed.
# ---------------------------------------------------------------------------


def test_freeze_envelope_shape_and_hmac(secret_file: Path):
    session = make_session(secret_file)
    checkpoint = compute_fold_checkpoint_digest(
        fold_id="f", session_id="s", source_sha256=_digest("src")[7:], block_hashes=[b"x" * 32]
    )
    envelope = author_freeze_envelope(
        session, operation="save", checkpoint_digest=checkpoint, nonce="n-1", now=FIXED_TIME
    )
    assert set(envelope) == {"daystrom"}
    daystrom = envelope["daystrom"]
    assert set(daystrom) == {
        "schema_version",
        "operation",
        "checkpoint_digest",
        "expires_at",
        "nonce",
        "authorization",
    }
    assert daystrom["schema_version"] == DAYSTROM_KV_SCHEMA_VERSION
    assert daystrom["operation"] == "save"
    assert daystrom["checkpoint_digest"] == checkpoint
    # TTL capped at the session's declared max; the policy re-verifies.
    assert daystrom["expires_at"] - FIXED_TIME == session.max_ttl_seconds
    policy = DaystromKVPolicy(
        secret_file, max_ttl_seconds=900, max_records=16, time_fn=lambda: FIXED_TIME
    )
    decision = policy.evaluate(envelope, [b"x" * 32], tokens=64)
    assert decision.authorized and decision.reason_code == "save_authorized"


def test_freeze_declines_when_ttl_exceeds_policy_cap(secret_file: Path):
    session = make_session(secret_file)  # max_ttl 900
    strict_policy = DaystromKVPolicy(
        secret_file, max_ttl_seconds=30, max_records=16, time_fn=lambda: FIXED_TIME
    )
    hook = PolicyBackedFreezeHook(session, policy=strict_policy)
    folder = make_folder(secret_file, hook=hook)
    receipt = fold_once(folder)
    assert receipt["kv_checkpoint"] is None
    counters = folder.metrics()["sessions"][SESSION]
    assert counters["fold_freeze_failed"] == 1
    assert counters["folds_applied"] == 1  # the fold still applied, text-only


def test_freeze_declines_on_cardinality_cap(secret_file: Path):
    session = make_session(secret_file)
    tight_policy = DaystromKVPolicy(
        secret_file, max_ttl_seconds=900, max_records=1, time_fn=lambda: FIXED_TIME
    )
    hook = PolicyBackedFreezeHook(session, policy=tight_policy)
    folder = make_folder(secret_file, hook=hook)
    first, second = fold_twice(folder)
    assert first["kv_checkpoint"] is not None
    assert second["kv_checkpoint"] is None  # cardinality_exceeded, fail closed
    counters = folder.metrics()["sessions"][SESSION]
    assert counters["folds_kv_frozen"] == 1
    assert counters["fold_freeze_failed"] == 1
    assert counters["folds_applied"] == 2


def test_freeze_fails_closed_on_wrong_secret(secret_file: Path, other_secret_file: Path):
    session = make_session(secret_file)  # envelope signed with secret_file
    wrong_policy = DaystromKVPolicy(
        other_secret_file, max_ttl_seconds=900, max_records=16, time_fn=lambda: FIXED_TIME
    )
    hook = PolicyBackedFreezeHook(session, policy=wrong_policy)
    folder = make_folder(secret_file, hook=hook)
    receipt = fold_once(folder)
    assert receipt["kv_checkpoint"] is None
    assert len(wrong_policy) == 0  # no authorization record was created
    counters = folder.metrics()["sessions"][SESSION]
    assert counters["fold_freeze_failed"] == 1
    assert counters["folds_applied"] == 1


# ---------------------------------------------------------------------------
# 4. Alignment interplay: exact block coverage or fail closed.
# ---------------------------------------------------------------------------


def test_block_hash_mismatch_fails_closed(secret_file: Path):
    def corrupting_observer(request):
        observed = list(request.expected_block_hashes)
        observed[-1] = hashlib.sha256(b"not-the-segment").digest()
        return observed

    hook = make_hook(secret_file, observer=corrupting_observer)
    folder = make_folder(secret_file, hook=hook)
    receipt = fold_once(folder)
    assert receipt["kv_checkpoint"] is None
    assert len(hook.policy) == 0  # mismatch precedes authorization entirely
    counters = folder.metrics()["sessions"][SESSION]
    assert counters["folds_applied"] == 1
    assert counters["fold_freeze_failed"] == 1
    assert counters["fold_freeze_block_mismatch"] == 1


def test_block_count_mismatch_fails_closed(secret_file: Path):
    def extending_observer(request):
        return list(request.expected_block_hashes) + [hashlib.sha256(b"extra").digest()]

    hook = make_hook(secret_file, observer=extending_observer)
    folder = make_folder(secret_file, hook=hook)
    receipt = fold_once(folder)
    assert receipt["kv_checkpoint"] is None
    assert len(hook.policy) == 0
    counters = folder.metrics()["sessions"][SESSION]
    assert counters["fold_freeze_block_mismatch"] == 1


def test_confused_hook_binding_is_rejected_fold_side(secret_file: Path):
    """A hook returning a binding that does not name the aligned segment is
    rejected by the fold's own fail-closed cross-check (metered mismatch)."""

    class ConfusedHook:
        def __init__(self, real: PolicyBackedFreezeHook):
            self._real = real

        def freeze(self, request):
            outcome = self._real.freeze(request)
            assert outcome.binding is not None
            record = outcome.binding.record
            tampered = ExecutionCheckpointRecord(
                checkpoint_id=record.checkpoint_id,
                checkpoint_name=record.checkpoint_name,
                identity=record.identity,
                tokens_saved=record.tokens_saved + BLOCK,  # not the aligned span
                bytes_saved=record.bytes_saved,
                created_at=record.created_at,
                expires_at=record.expires_at,
            )
            binding = NativeContextCheckpointBinding(
                record=tampered,
                runtime_checkpoint_digest=outcome.checkpoint_digest,
            )
            return FoldFreezeOutcome(binding, FREEZE_BOUND, outcome.checkpoint_digest)

        def purge(self, binding):
            return self._real.purge(binding)

    hook = ConfusedHook(make_hook(secret_file))
    folder = make_folder(secret_file, hook=hook)
    receipt = fold_once(folder)
    assert receipt["kv_checkpoint"] is None
    counters = folder.metrics()["sessions"][SESSION]
    assert counters["fold_freeze_failed"] == 1
    assert counters["fold_freeze_block_mismatch"] == 1


def test_hook_error_keeps_the_fold_text_only(secret_file: Path):
    class ExplodingHook:
        def freeze(self, request):
            raise RuntimeError("connector blew up")

        def purge(self, binding):
            raise RuntimeError("connector blew up")

    folder = make_folder(secret_file, hook=ExplodingHook())
    receipt = fold_once(folder)
    assert receipt["kv_checkpoint"] is None
    counters = folder.metrics()["sessions"][SESSION]
    assert counters["folds_applied"] == 1
    assert counters["fold_freeze_failed"] == 1
    assert folder.restore(receipt["fold_id"])  # text restore unaffected


# ---------------------------------------------------------------------------
# 5. Purge: one lifecycle for the archive and the checkpoint.
# ---------------------------------------------------------------------------


def test_purge_fold_purges_archive_and_checkpoint(secret_file: Path):
    hook = make_hook(secret_file)
    folder = make_folder(secret_file, hook=hook)
    receipt = fold_once(folder)
    fold_id = receipt["fold_id"]
    checkpoint = receipt["kv_checkpoint"]["runtime_checkpoint_digest"]
    assert hook.policy.record_for(checkpoint) is not None

    outcome = folder.purge_fold(fold_id)
    assert outcome["purged"] is True
    assert outcome["reason_code"] == PURGE_COMPLETE
    assert outcome["kv_purged_blocks"] == 1
    assert outcome["kv_shared_blocks"] == 0
    assert hook.policy.record_for(checkpoint) is None
    with pytest.raises(FoldRestoreError, match="no archived segment"):
        folder.restore(fold_id)
    # The receipt stays: the audit trail is immutable.
    assert folder.ledger.get(fold_id) is not None
    assert folder.ledger.audit_continuity()
    assert folder.metrics()["sessions"][SESSION]["folds_purged"] == 1


def test_purge_text_only_fold_drops_archive(secret_file: Path):
    folder = make_folder(secret_file, hook=None, with_hook=False)
    receipt = fold_once(folder)
    outcome = folder.purge_fold(receipt["fold_id"])
    assert outcome == {
        "fold_id": receipt["fold_id"],
        "purged": True,
        "reason_code": "archive_only",
    }
    with pytest.raises(FoldRestoreError):
        folder.restore(receipt["fold_id"])


def test_purge_unknown_fold_raises(secret_file: Path):
    folder = make_folder(secret_file)
    with pytest.raises(FoldRestoreError):
        folder.purge_fold("nope:fold-0001")


def test_purge_deferred_without_connector_keeps_archive(secret_file: Path):
    hook = make_hook(secret_file)
    folder = make_folder(secret_file, hook=hook)
    receipt = fold_once(folder)
    # A second engine over the same ledger/archive WITHOUT the connector
    # session: the bound fold's lifecycle cannot half-purge.
    hookless = HistoryFolder(
        make_policy(),
        ledger=folder.ledger,
        archive=folder._archive,
        token_counter=byte_counter,
    )
    outcome = hookless.purge_fold(receipt["fold_id"])
    assert outcome["purged"] is False
    assert outcome["reason_code"] == "purge_no_connector"
    assert folder.restore(receipt["fold_id"])  # archive retained


def test_purge_incomplete_keeps_archive(secret_file: Path):
    class PendingPurgeHook:
        def __init__(self, real: PolicyBackedFreezeHook):
            self._real = real

        def freeze(self, request):
            return self._real.freeze(request)

        def purge(self, binding):
            return FoldPurgeOutcome(False, "purge_pending")

    hook = PendingPurgeHook(make_hook(secret_file))
    folder = make_folder(secret_file, hook=hook)
    receipt = fold_once(folder)
    assert receipt["kv_checkpoint"] is not None
    outcome = folder.purge_fold(receipt["fold_id"])
    assert outcome["purged"] is False
    assert outcome["reason_code"] == "purge_pending"
    assert folder.restore(receipt["fold_id"])  # archive retained
    counters = folder.metrics()["sessions"][SESSION]
    assert counters["fold_purge_deferred"] == 1
    assert counters["folds_purged"] == 0


def test_shared_ownership_purge_protection(secret_file: Path):
    """Two sessions fold identical segments -> identical block hashes owned
    by two checkpoints. Purging the first zeroes NOTHING (all blocks shared,
    retained for the second owner); purging the second reaps them."""
    hook = make_hook(secret_file)
    folder = make_folder(secret_file, hook=hook)
    receipt_a = fold_once(folder, session_id="session-a")
    receipt_b = fold_once(folder, session_id="session-b")
    digest_a = receipt_a["kv_checkpoint"]["runtime_checkpoint_digest"]
    digest_b = receipt_b["kv_checkpoint"]["runtime_checkpoint_digest"]
    assert digest_a != digest_b
    assert (
        hook.policy.record_for(digest_a).block_hashes
        == hook.policy.record_for(digest_b).block_hashes
    )

    outcome_a = folder.purge_fold(receipt_a["fold_id"])
    assert outcome_a["purged"] is True
    assert outcome_a["kv_purged_blocks"] == 0  # nothing unshared to zero
    assert outcome_a["kv_shared_blocks"] == 1  # retained: owned by session-b
    # The surviving owner's checkpoint is intact and restorable-by-policy.
    assert hook.policy.record_for(digest_b) is not None
    assert hook.policy.record_for(digest_a) is None

    outcome_b = folder.purge_fold(receipt_b["fold_id"])
    assert outcome_b["purged"] is True
    assert outcome_b["kv_purged_blocks"] == 1  # now unowned: reaped
    assert outcome_b["kv_shared_blocks"] == 0
    assert len(hook.policy) == 0


# ---------------------------------------------------------------------------
# 6. Receipt/ledger integration, seam request validation, metrics surface.
# ---------------------------------------------------------------------------


def _valid_receipt(**overrides):
    receipt = {
        "schema_version": FOLD_RECEIPT_SCHEMA,
        "fold_id": "s:fold-0001",
        "session_id": "s",
        "fold_seq": 1,
        "source_turn_range": [0, 0],
        "source_sha256": hashlib.sha256(b"src").hexdigest(),
        "gist_sha256": hashlib.sha256(b"gist").hexdigest(),
        "cadence_reason": "turn_interval",
        "compactor": "extractive",
        "gist_tier": "compressed",
        "escalations": 0,
        "source_tokens": 10,
        "gist_tokens": 5,
        "tokens_folded_away": 5,
        "usage_source": "deterministic-extractive",
        "kv_block_tokens": BLOCK,
        "kv_pad_tokens": 0,
        "kv_pad_sha256": None,
        "kv_checkpoint": None,
    }
    receipt.update(overrides)
    return receipt


def test_ledger_accepts_and_chains_the_binding(secret_file: Path):
    hook = make_hook(secret_file)
    folder = make_folder(secret_file, hook=hook)
    receipt = fold_once(folder)
    stored = folder.ledger.get(receipt["fold_id"])
    assert stored["kv_checkpoint"] == receipt["kv_checkpoint"]
    assert folder.ledger.audit_continuity()


def test_ledger_rejects_malformed_binding():
    ledger = FoldLedger()
    with pytest.raises(ValueError, match="kv_checkpoint binding is malformed"):
        ledger.append(_valid_receipt(kv_checkpoint={"bogus": True}))


def test_ledger_rejects_binding_without_alignment(secret_file: Path):
    hook = make_hook(secret_file)
    folder = make_folder(secret_file, hook=hook)
    receipt = fold_once(folder)
    ledger = FoldLedger()
    with pytest.raises(ValueError, match="requires kv_block_tokens alignment"):
        ledger.append(
            _valid_receipt(
                kv_block_tokens=None, kv_checkpoint=receipt["kv_checkpoint"]
            )
        )


def test_freeze_request_requires_exact_block_coverage():
    checkpoint_hashes = (b"a" * 32, b"b" * 32)
    with pytest.raises(ContractError):
        FoldFreezeRequest(
            fold_id="f",
            session_id="s",
            receipt={},
            kv_block_tokens=BLOCK,
            segment_text="x" * (2 * BLOCK),
            block_spans=((0, BLOCK), (BLOCK, BLOCK + 10)),  # does not cover
            expected_block_hashes=checkpoint_hashes,
            parent_block_seed=b"",
            segment_tokens=2 * BLOCK,
        )
    with pytest.raises(ContractError):
        FoldFreezeRequest(
            fold_id="f",
            session_id="s",
            receipt={},
            kv_block_tokens=BLOCK,
            segment_text="x" * (2 * BLOCK),
            block_spans=((0, BLOCK), (BLOCK, 2 * BLOCK)),
            expected_block_hashes=checkpoint_hashes[:1],  # count mismatch
            parent_block_seed=b"",
            segment_tokens=2 * BLOCK,
        )


def test_default_observer_recomputes_the_chained_hashes(secret_file: Path):
    """The stubbed engine's observation equals the fold-side arithmetic:
    sha256(parent || block bytes) chained from the declared seed."""
    text = "x" * (2 * BLOCK)
    expected = []
    parent = b""
    for offset in (0, BLOCK):
        parent = default_kv_block_hasher(parent, text[offset : offset + BLOCK])
        expected.append(parent)
    hook = make_hook(secret_file)
    request = FoldFreezeRequest(
        fold_id="f",
        session_id="s",
        receipt={},
        kv_block_tokens=BLOCK,
        segment_text=text,
        block_spans=((0, BLOCK), (BLOCK, 2 * BLOCK)),
        expected_block_hashes=tuple(expected),
        parent_block_seed=b"",
        segment_tokens=2 * BLOCK,
    )
    assert hook._observe_blocks(request) == tuple(expected)


def test_metrics_surface_carries_freeze_and_purge_counters(secret_file: Path):
    hook = make_hook(secret_file)
    folder = make_folder(secret_file, hook=hook)
    receipt = fold_once(folder)
    folder.purge_fold(receipt["fold_id"])
    metrics = folder.metrics()
    totals = metrics["totals"]
    for key in (
        "folds_kv_frozen",
        "fold_freeze_failed",
        "fold_freeze_block_mismatch",
        "folds_purged",
        "fold_purge_deferred",
    ):
        assert key in totals and key in metrics["sessions"][SESSION]
    assert totals["folds_kv_frozen"] == 1
    assert totals["folds_purged"] == 1
    assert totals["fold_freeze_failed"] == 0
