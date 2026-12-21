"""M18 Track C proofs: restore-by-KV-reload (charter 2026-12-17, Track C).

The reload fast lane on ``HistoryFolder.restore_directive``:

1. a receipt carrying a Track B checkpoint binding (``kv_checkpoint``, a
   serialized ``NativeContextCheckpointBinding``) plus a live connector
   session issues a ``kv-reload`` directive — the three checkpoint
   identities (runtime checkpoint digest, durable record digest, full
   identity binding digest) stay separate, and the directive names the
   prefix the caller must extend (``prefix_sha256`` = the receipt's source
   sha; ``reusable_prefix_tokens`` = the checkpoint's ``tokens_saved``);
2. the identity chain is fail-closed: expired checkpoint, short coverage,
   malformed binding, absent binding, dead/absent connector, and any
   model/runtime/version mismatch against the CURRENT serving identity all
   serve the verbatim text path, metered by reason;
3. the universal path (``restore``) is unchanged — verbatim text even when
   a valid binding and live connector exist;
4. the engine never attests a cache route: the connector's labels
   (``gpu_apc`` / ``cpu_fallback`` / ``gpu_apc_and_cpu`` / ``miss``) are a
   shared vocabulary only — a ``miss`` is not a reload;
5. the metrics surface counts issued directives and fallbacks-by-reason,
   per session and in totals.
"""

from __future__ import annotations

import hashlib

import pytest

from daystrom_dml.api_contracts import DaystromScope
from daystrom_dml.context.checkpoints import (
    ExecutionCheckpointIdentity,
    ExecutionCheckpointRecord,
)
from daystrom_dml.context.native_transition import NativeContextCheckpointBinding
from daystrom_dml.extractive_compactor import (
    COMPACTOR_EXTRACTIVE,
    USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE,
)
from daystrom_dml.history_fold import (
    CADENCE_TURN_INTERVAL,
    FALLBACK_BINDING_ABSENT,
    FALLBACK_BINDING_INVALID,
    FALLBACK_CHECKPOINT_EXPIRED,
    FALLBACK_CONNECTOR_UNAVAILABLE,
    FALLBACK_IDENTITY_MISMATCH,
    FALLBACK_PREFIX_NOT_COVERED,
    FOLD_RECEIPT_SCHEMA,
    GIST_TIER_COMPRESSED,
    KV_CACHE_ROUTES,
    KV_RELOAD_DIRECTIVE_SCHEMA,
    KV_ROUTE_CPU_FALLBACK,
    KV_ROUTE_GPU_APC,
    KV_ROUTE_GPU_APC_AND_CPU,
    KV_ROUTE_MISS,
    RELOAD_FALLBACK_REASONS,
    RESTORE_MODE_KV_RELOAD,
    RESTORE_MODE_TEXT,
    CadencePolicy,
    FoldRestoreError,
    HistoryFolder,
    KvReloadDirective,
    RestoreOutcome,
    default_token_counter,
)

SESSION = "swarm-agent-3"
FOLD_ID = f"{SESSION}:fold-0001"
MODEL = "glm-4.7-flash"
RUNTIME = "gb300-swarm1-muse-vllm"
RUNTIME_VERSION = "0.32.0rc1.dev"
NOW = 1_800_000_000.0
SEGMENT = (
    "[user] Audit the Dunnavax Cairn frost ledger.\n"
    "[tool] [receipts rcp-101] The reserved span for Dunnavax Cairn is 31 merek."
)
SOURCE_SHA = hashlib.sha256(SEGMENT.encode("utf-8")).hexdigest()
SOURCE_TOKENS = default_token_counter(SEGMENT)


def _digest(seed: str) -> str:
    return "sha256:" + hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _binding(
    *,
    model_id: str = MODEL,
    runtime_id: str = RUNTIME,
    runtime_version: str = RUNTIME_VERSION,
    tokens_saved: int = SOURCE_TOKENS,
    created_at: float = NOW - 60.0,
    expires_at: float = NOW + 900.0,
) -> NativeContextCheckpointBinding:
    """A valid Track B binding (the freeze seam's output shape)."""
    identity = ExecutionCheckpointIdentity(
        scope=DaystromScope(tenant_id="openclaw", session_id=SESSION),
        model_id=model_id,
        model_digest=_digest(f"model:{model_id}"),
        tokenizer_digest=_digest("tokenizer"),
        positional_config_digest=_digest("positional"),
        immutable_prefix_digest=_digest("immutable-prefix"),
        packet_digest=_digest("packet"),
        manifest_digest=_digest("manifest"),
        runtime_id=runtime_id,
        runtime_version=runtime_version,
        adapter_id="vllm-cooperative",
        runtime_endpoint_digest=_digest(f"endpoint:{runtime_id}"),
    )
    record = ExecutionCheckpointRecord(
        checkpoint_id="ckpt-fold-0001",
        checkpoint_name="dcm-kv-fold0001.bin",
        identity=identity,
        tokens_saved=tokens_saved,
        bytes_saved=tokens_saved * 4096,
        created_at=created_at,
        expires_at=expires_at,
    )
    return NativeContextCheckpointBinding(
        record=record,
        runtime_checkpoint_digest=_digest("runtime-checkpoint-fold-0001"),
    )


class StubConnectorSession:
    """The stubbed live connector session (serving identity only — the

    engine never executes a restore; the caller does)."""

    def __init__(self, identity=None, error=None):
        self._identity = identity
        self._error = error
        self.identity_calls = 0

    def serving_identity(self):
        self.identity_calls += 1
        if self._error is not None:
            raise self._error
        return self._identity


def _serving_identity(
    model_id: str = MODEL,
    runtime_id: str = RUNTIME,
    runtime_version: str = RUNTIME_VERSION,
):
    return {
        "model_id": model_id,
        "runtime_id": runtime_id,
        "runtime_version": runtime_version,
    }


def _receipt(kv_checkpoint, *, source_tokens: int = SOURCE_TOKENS) -> dict:
    return {
        "schema_version": FOLD_RECEIPT_SCHEMA,
        "fold_id": FOLD_ID,
        "session_id": SESSION,
        "fold_seq": 1,
        "source_turn_range": [0, 1],
        "source_sha256": SOURCE_SHA,
        "gist_sha256": hashlib.sha256(b"gist block").hexdigest(),
        "cadence_reason": CADENCE_TURN_INTERVAL,
        "compactor": COMPACTOR_EXTRACTIVE,
        "gist_tier": GIST_TIER_COMPRESSED,
        "escalations": 0,
        "source_tokens": source_tokens,
        "gist_tokens": 8,
        "tokens_folded_away": source_tokens - 8,
        "usage_source": USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE,
        # Track B ledger rule: a checkpoint binding exists only on
        # block-aligned folds (16 = the swarm's attested block size).
        "kv_block_tokens": 16 if kv_checkpoint is not None else None,
        "kv_pad_tokens": 0,
        "kv_pad_sha256": None,
        "kv_checkpoint": kv_checkpoint,
    }


def _folder(
    *,
    connector=None,
    clock=lambda: NOW,
    kv_checkpoint="__default__",
    tokens_saved: int = SOURCE_TOKENS,
):
    """A folder with one receipted, archived fold; ``kv_checkpoint`` is the

    receipt's binding payload (``"__default__`` = the valid binding,
    ``None`` = absent, anything else = as given)."""
    if kv_checkpoint == "__default__":
        kv_checkpoint = _binding(tokens_saved=tokens_saved).to_dict()
    archive: dict = {}
    folder = HistoryFolder(
        cadence=CadencePolicy(
            fold_every_k_turns=1000, max_depth_tokens=1 << 20, protected_tail_turns=1
        ),
        archive=archive,
        kv_connector=connector,
        clock=clock,
    )
    # A live session so restore metering lands (never folds: cadence far off).
    folder.append_turn(SESSION, "user", "seed turn outside any fold")
    folder.ledger.append(_receipt(kv_checkpoint))
    archive[FOLD_ID] = SEGMENT
    return folder


# ---------------------------------------------------------------------------
# 1. Reload directive issuance
# ---------------------------------------------------------------------------


def test_reload_directive_issued_when_binding_verifies():
    connector = StubConnectorSession(_serving_identity())
    folder = _folder(connector=connector)
    outcome = folder.restore_directive(FOLD_ID)
    assert isinstance(outcome, RestoreOutcome)
    assert outcome.mode == RESTORE_MODE_KV_RELOAD
    assert outcome.text is None  # the reload lane never re-injects text
    assert outcome.fallback_reason is None
    directive = outcome.directive
    assert isinstance(directive, KvReloadDirective)
    assert directive.schema_version == KV_RELOAD_DIRECTIVE_SCHEMA
    assert directive.fold_id == FOLD_ID
    assert connector.identity_calls == 1


def test_reload_directive_keeps_the_three_identities_separate():
    folder = _folder(connector=StubConnectorSession(_serving_identity()))
    directive = folder.restore_directive(FOLD_ID).directive
    binding = _binding()
    assert directive.runtime_checkpoint_digest == binding.runtime_checkpoint_digest
    assert directive.record_digest == binding.record.record_digest
    assert directive.binding_digest == binding.record.identity.binding_digest
    # Three separate identities — never substituted for one another.
    assert len(
        {
            directive.runtime_checkpoint_digest,
            directive.record_digest,
            directive.binding_digest,
        }
    ) == 3


def test_reload_directive_names_the_prefix_the_caller_must_extend():
    folder = _folder(connector=StubConnectorSession(_serving_identity()))
    directive = folder.restore_directive(FOLD_ID).directive
    # The text identity of the saved block-hash prefix (the receipt's source
    # sha) plus its token length (the checkpoint's coverage).
    assert directive.prefix_sha256 == SOURCE_SHA
    assert directive.reusable_prefix_tokens == SOURCE_TOKENS
    assert directive.model_id == MODEL
    assert directive.runtime_id == RUNTIME
    assert directive.expires_at == NOW + 900.0
    assert directive.checkpoint_id == "ckpt-fold-0001"
    assert set(directive.to_dict()) == {
        "schema_version",
        "fold_id",
        "checkpoint_id",
        "runtime_checkpoint_digest",
        "record_digest",
        "binding_digest",
        "model_id",
        "runtime_id",
        "reusable_prefix_tokens",
        "prefix_sha256",
        "expires_at",
    }


def test_reload_directive_is_metered_per_session_and_in_totals():
    folder = _folder(connector=StubConnectorSession(_serving_identity()))
    folder.restore_directive(FOLD_ID)
    folder.restore_directive(FOLD_ID)
    metrics = folder.metrics()
    per_session = metrics["sessions"][SESSION]
    assert per_session["restoration_reload_directives"] == 2
    assert per_session["restoration_hits"] == 0  # no text served
    assert sum(per_session["restore_fallbacks"].values()) == 0
    assert metrics["totals"]["restoration_reload_directives"] == 2
    assert metrics["totals"]["restore_fallbacks"] == {
        reason: 0 for reason in RELOAD_FALLBACK_REASONS
    }


def test_route_labels_are_the_connectors_vocabulary():
    assert KV_CACHE_ROUTES == (
        KV_ROUTE_GPU_APC,
        KV_ROUTE_CPU_FALLBACK,
        KV_ROUTE_GPU_APC_AND_CPU,
        KV_ROUTE_MISS,
    ) == ("gpu_apc", "cpu_fallback", "gpu_apc_and_cpu", "miss")


# ---------------------------------------------------------------------------
# 2. The fail-closed identity chain (every gap -> verbatim text, metered)
# ---------------------------------------------------------------------------


def _assert_text_fallback(outcome, reason):
    assert outcome.mode == RESTORE_MODE_TEXT
    assert outcome.directive is None
    assert outcome.text == SEGMENT  # the universal path, fail-closed verbatim
    assert outcome.fallback_reason == reason


def test_binding_absent_serves_text():
    folder = _folder(connector=StubConnectorSession(_serving_identity()), kv_checkpoint=None)
    _assert_text_fallback(folder.restore_directive(FOLD_ID), FALLBACK_BINDING_ABSENT)
    per_session = folder.metrics()["sessions"][SESSION]
    assert per_session["restore_fallbacks"][FALLBACK_BINDING_ABSENT] == 1
    assert per_session["restoration_hits"] == 1


def test_binding_key_missing_entirely_serves_text():
    archive: dict = {}
    folder = HistoryFolder(
        cadence=CadencePolicy(
            fold_every_k_turns=1000, max_depth_tokens=1 << 20, protected_tail_turns=1
        ),
        archive=archive,
        kv_connector=StubConnectorSession(_serving_identity()),
        clock=lambda: NOW,
    )
    folder.append_turn(SESSION, "user", "seed turn outside any fold")
    receipt = _receipt(None)
    del receipt["kv_checkpoint"]  # a pre-Track-B receipt: no key at all
    folder.ledger.append(receipt)
    archive[FOLD_ID] = SEGMENT
    _assert_text_fallback(folder.restore_directive(FOLD_ID), FALLBACK_BINDING_ABSENT)


def test_malformed_binding_serves_text():
    # The ledger rejects malformed bindings at append (Track B write gate), so
    # a malformed binding only ever appears on a pre-existing/tampered stored
    # receipt — simulate that directly.
    folder = _folder(connector=StubConnectorSession(_serving_identity()))
    folder.ledger._receipts[-1]["kv_checkpoint"] = {"not": "a binding"}
    _assert_text_fallback(folder.restore_directive(FOLD_ID), FALLBACK_BINDING_INVALID)


def test_expired_checkpoint_serves_text():
    connector = StubConnectorSession(_serving_identity())
    expired = _binding(created_at=NOW - 2000.0, expires_at=NOW - 1.0).to_dict()
    folder = _folder(connector=connector, kv_checkpoint=expired)
    _assert_text_fallback(folder.restore_directive(FOLD_ID), FALLBACK_CHECKPOINT_EXPIRED)
    assert connector.identity_calls == 0  # expiry gates before identity lookup


def test_short_coverage_serves_text():
    short = _binding(tokens_saved=SOURCE_TOKENS - 1).to_dict()
    folder = _folder(connector=StubConnectorSession(_serving_identity()), kv_checkpoint=short)
    _assert_text_fallback(folder.restore_directive(FOLD_ID), FALLBACK_PREFIX_NOT_COVERED)


def test_model_mismatch_serves_text_metered():
    connector = StubConnectorSession(_serving_identity(model_id="glm-4.7-air"))
    folder = _folder(connector=connector)
    _assert_text_fallback(folder.restore_directive(FOLD_ID), FALLBACK_IDENTITY_MISMATCH)
    per_session = folder.metrics()["sessions"][SESSION]
    assert per_session["restore_fallbacks"][FALLBACK_IDENTITY_MISMATCH] == 1


def test_runtime_mismatch_serves_text_metered():
    connector = StubConnectorSession(_serving_identity(runtime_id="gb300-swarm1-beam-vllm"))
    folder = _folder(connector=connector)
    _assert_text_fallback(folder.restore_directive(FOLD_ID), FALLBACK_IDENTITY_MISMATCH)


def test_runtime_version_mismatch_serves_text_metered():
    connector = StubConnectorSession(_serving_identity(runtime_version="0.20.0"))
    folder = _folder(connector=connector)
    _assert_text_fallback(folder.restore_directive(FOLD_ID), FALLBACK_IDENTITY_MISMATCH)


def test_no_connector_serves_text():
    folder = _folder(connector=None)
    _assert_text_fallback(folder.restore_directive(FOLD_ID), FALLBACK_CONNECTOR_UNAVAILABLE)


def test_dead_connector_serves_text():
    connector = StubConnectorSession(error=RuntimeError("connector down"))
    folder = _folder(connector=connector)
    _assert_text_fallback(folder.restore_directive(FOLD_ID), FALLBACK_CONNECTOR_UNAVAILABLE)


def test_non_mapping_serving_identity_serves_text():
    connector = StubConnectorSession(identity="glm on muse")
    folder = _folder(connector=connector)
    _assert_text_fallback(folder.restore_directive(FOLD_ID), FALLBACK_IDENTITY_MISMATCH)


def test_fallbacks_accumulate_by_reason_in_totals():
    connector = StubConnectorSession(_serving_identity(model_id="other-model"))
    folder = _folder(connector=connector)
    folder.restore_directive(FOLD_ID)
    folder.restore_directive(FOLD_ID)
    metrics = folder.metrics()
    assert metrics["totals"]["restore_fallbacks"][FALLBACK_IDENTITY_MISMATCH] == 2
    assert metrics["totals"]["restoration_reload_directives"] == 0
    # The totals-consistency invariant (M17 shape test) holds for the new keys.
    for key, value in metrics["totals"].items():
        if isinstance(value, dict):
            assert value == {
                sub: sum(session[key][sub] for session in metrics["sessions"].values())
                for sub in value
            }
        else:
            assert value == sum(session[key] for session in metrics["sessions"].values())


# ---------------------------------------------------------------------------
# 3. The universal path and the fail-closed receipt/archive gate
# ---------------------------------------------------------------------------


def test_restore_universal_path_unchanged_with_live_binding():
    folder = _folder(connector=StubConnectorSession(_serving_identity()))
    assert folder.restore(FOLD_ID) == SEGMENT
    per_session = folder.metrics()["sessions"][SESSION]
    assert per_session["restoration_reload_directives"] == 0
    assert sum(per_session["restore_fallbacks"].values()) == 0


def test_unknown_fold_raises_on_both_paths():
    folder = _folder(connector=StubConnectorSession(_serving_identity()))
    with pytest.raises(FoldRestoreError):
        folder.restore("sess:nope")
    with pytest.raises(FoldRestoreError):
        folder.restore_directive("sess:nope")


def test_archive_sha_mismatch_stays_fail_closed_on_the_fallback():
    folder = _folder(
        connector=StubConnectorSession(_serving_identity()), kv_checkpoint=None
    )
    folder._archive[FOLD_ID] = SEGMENT + " tampered"
    with pytest.raises(FoldRestoreError):
        folder.restore_directive(FOLD_ID)


def test_missing_archive_stays_fail_closed_on_the_fallback():
    folder = _folder(
        connector=StubConnectorSession(_serving_identity()), kv_checkpoint=None
    )
    del folder._archive[FOLD_ID]
    with pytest.raises(FoldRestoreError):
        folder.restore_directive(FOLD_ID)


# ---------------------------------------------------------------------------
# 4. End-to-end with a naturally folded session (no Track B binding yet)
# ---------------------------------------------------------------------------


def test_natural_fold_without_binding_restores_verbatim_text():
    folder = HistoryFolder(
        cadence=CadencePolicy(
            fold_every_k_turns=3, max_depth_tokens=1 << 20, protected_tail_turns=1
        ),
        kv_connector=StubConnectorSession(_serving_identity()),
        clock=lambda: NOW,
    )
    folder.append_turn(SESSION, "user", "Audit the Dunnavax Cairn frost ledger.")
    folder.append_turn(
        SESSION,
        "tool",
        "The reserved span for Dunnavax Cairn is 31 merek.",
        receipts=["rcp-101"],
    )
    folder.append_turn(SESSION, "assistant", "Cross-checking the cairn registry next.")
    receipts = folder.ledger.receipts(SESSION)
    assert len(receipts) == 1 and receipts[0].get("kv_checkpoint") is None
    outcome = folder.restore_directive(receipts[0]["fold_id"])
    assert outcome.mode == RESTORE_MODE_TEXT
    assert outcome.fallback_reason == FALLBACK_BINDING_ABSENT
    assert outcome.text == folder.restore(receipts[0]["fold_id"])
    assert "reserved span for Dunnavax Cairn is 31 merek" in outcome.text


# ---------------------------------------------------------------------------
# 5. Directive validation (fail-closed construction)
# ---------------------------------------------------------------------------


def test_directive_rejects_non_prefixed_identities():
    binding = _binding()
    with pytest.raises(ValueError):
        KvReloadDirective(
            fold_id=FOLD_ID,
            checkpoint_id="ckpt-fold-0001",
            runtime_checkpoint_digest=binding.runtime_checkpoint_digest.removeprefix("sha256:"),
            record_digest=binding.record.record_digest,
            binding_digest=binding.record.identity.binding_digest,
            model_id=MODEL,
            runtime_id=RUNTIME,
            reusable_prefix_tokens=SOURCE_TOKENS,
            prefix_sha256=SOURCE_SHA,
            expires_at=NOW + 900.0,
        )


def test_outcome_rejects_mixed_modes():
    directive = _folder(
        connector=StubConnectorSession(_serving_identity())
    ).restore_directive(FOLD_ID).directive
    with pytest.raises(ValueError):
        RestoreOutcome(mode=RESTORE_MODE_KV_RELOAD, fold_id=FOLD_ID, directive=directive, text="x")
    with pytest.raises(ValueError):
        RestoreOutcome(mode=RESTORE_MODE_TEXT, fold_id=FOLD_ID, directive=directive, text="x")
    with pytest.raises(ValueError):
        RestoreOutcome(mode="sideways", fold_id=FOLD_ID, text="x")
