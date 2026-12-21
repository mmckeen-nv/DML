"""M18 Track B: freeze-and-hoist on fold — the gateway-facing KV freeze seam.

Charter: ``docs/m18-charter-2026-12-17.md`` (Track B, amendment 1). When an
M17/M18-aligned fold fires with KV alignment on AND a connector session is
present, the folded segment's KV blocks checkpoint via the cooperative
connector seam instead of being evicted, and the fold receipt gains the
checkpoint binding (``kv_checkpoint``). This module is the seam; it is
**pure** (standard library plus the runtime-neutral bridge policy and the
context-plane identity types), so it imports and runs without vLLM/torch —
Tracks B/C build offline against the stubbed bridge and assert no
live-engine claims.

The contract
------------
* :class:`KvFreezeHook` is the gateway-facing protocol the gateway/connector
  implements. It receives ``freeze(fold_receipt)`` (as a
  :class:`FoldFreezeRequest` carrying the draft receipt) and returns a
  :class:`FoldFreezeOutcome`; on success the outcome carries the checkpoint
  binding as a :class:`NativeContextCheckpointBinding` — the three
  identities stay **separate** per the native-transition contract: the
  runtime checkpoint digest (``binding.runtime_checkpoint_digest``), the
  durable record digest (``binding.record.record_digest``), and the
  model/runtime/packet identity binding digest
  (``binding.record.identity.binding_digest``).
* Authorization is the connector's: :func:`author_freeze_envelope` authors
  the ``kv_transfer_params.daystrom`` envelope shape (schema, HMAC, TTL,
  cardinality) from the policy side via
  :func:`daystrom_dml.context.vllm_bridge.policy.build_kv_transfer_params`.
  Credentials are NEVER invented here: the HMAC secret lives only in the
  caller-configured file on the :class:`KvFreezeSession` the hook receives
  from the caller, loaded per call by the policy helper.
* Alignment interplay: the fold computes the aligned segment's expected
  block hashes; the hook compares them against the connector's observed
  ``request.block_hashes`` for the save. Count or content mismatch fails
  closed BEFORE any envelope is evaluated: no binding, no authorization
  record, the fold proceeds text-only, metered (``freeze_block_mismatch``).
  The binding records the block sequence by identity: the identity's
  ``manifest_digest`` IS ``sha256`` of the exact ordered block hashes, and
  ``record.tokens_saved`` / ``kv_block_tokens`` recovers the block count;
  the exact ordered hashes live in the connector's durable policy record.
* Purge lifecycle: a fold's verbatim segment archive and its KV checkpoint
  share one lifecycle — purge one, purge both.
  :meth:`PolicyBackedFreezeHook.purge` drives the connector's signed
  selective purge, which partitions shared prefix blocks: blocks another
  session's checkpoint still owns are NEVER purged (``shared_blocks`` are
  retained and reported).
* :class:`PolicyBackedFreezeHook` is the reference implementation over the
  stubbed bridge: a real :class:`DaystromKVPolicy` (offline, file secret)
  plus an injectable engine observer standing in for the runtime's
  ``request.block_hashes``. The default observer recomputes the hashes from
  the exact emitted segment spans, chained from the declared seed — the
  same deterministic arithmetic a live integration attests against the
  engine's native block hasher.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence, Tuple

from daystrom_dml.api_contracts import ContractError, DaystromScope
from daystrom_dml.context.checkpoints import (
    ExecutionCheckpointIdentity,
    ExecutionCheckpointRecord,
)
from daystrom_dml.context.native_transition import NativeContextCheckpointBinding
from daystrom_dml.context.vllm_bridge.policy import (
    DaystromKVPolicy,
    build_kv_transfer_params,
    compute_block_hash_digest,
)

#: Identity domain of the fold checkpoint's controller digest.
FOLD_KV_CHECKPOINT_V1 = "dml.m18.fold-kv-checkpoint.v1"

#: Freeze outcome reason codes (policy authorization reason codes pass
#: through unchanged; these are the seam-local codes).
FREEZE_BOUND = "freeze_bound"
FREEZE_BLOCK_MISMATCH = "freeze_block_mismatch"

#: Purge outcome reason codes local to the seam.
PURGE_COMPLETE = "purge_complete"
PURGE_KV_RECORD_ABSENT = "kv_record_absent"

_DIGEST_PREFIX = "sha256:"
_HEX64 = "0123456789abcdef"


def _json_digest(payload: Any, *, prefixed: bool = True) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    digest = hashlib.sha256(encoded).hexdigest()
    return _DIGEST_PREFIX + digest if prefixed else digest


def _is_prefixed_sha256(value: Any) -> bool:
    if not isinstance(value, str) or not value.startswith(_DIGEST_PREFIX):
        return False
    candidate = value[len(_DIGEST_PREFIX):]
    return len(candidate) == 64 and all(c in _HEX64 for c in candidate)


def default_kv_block_hasher(parent: bytes, block_text: str) -> bytes:
    """The declared offline block-hash stand-in: sha256(parent || block bytes).

    vLLM chains each block hash over the parent hash and the block's token
    content; the fold cannot know the engine's upstream chain offline, so the
    chain is seeded from a declared seed (freeze requests carry it). A live
    integration attests the engine's native hasher instead (Track D).
    """

    return hashlib.sha256(bytes(parent) + block_text.encode("utf-8")).digest()


def compute_fold_checkpoint_digest(
    *,
    fold_id: str,
    session_id: str,
    source_sha256: str,
    block_hashes: Sequence[bytes],
) -> str:
    """The connector-facing controller identity digest for a fold's checkpoint.

    An independent controller identity, per the connector's authorization
    model: it is NOT required to equal SHA256(block_hashes); the policy binds
    it to the exact ordered observed block hashes on authorized save.
    """

    return _json_digest(
        {
            "checkpoint_version": FOLD_KV_CHECKPOINT_V1,
            "fold_id": fold_id,
            "session_id": session_id,
            "source_sha256": source_sha256,
            "block_hash_digest": compute_block_hash_digest(block_hashes),
        }
    )


@dataclass(frozen=True)
class FoldFreezeIdentity:
    """The static, integration-attested serving identity the session carries.

    Every digest is the caller-declared attestation of the CURRENT serving
    stack (Track D measures it live); the seam never derives them. Per-fold
    identity fields (packet/manifest/immutable-prefix digests, scope session)
    are bound at freeze time from the receipt and the emitted geometry.
    """

    model_id: str
    model_digest: str
    tokenizer_digest: str
    positional_config_digest: str
    runtime_id: str
    runtime_version: str
    adapter_id: str
    runtime_endpoint_digest: str

    def __post_init__(self) -> None:
        for name in ("model_id", "runtime_id", "runtime_version", "adapter_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ContractError(f"freeze identity {name} must be non-empty")
        if self.runtime_version.casefold() == "unknown":
            raise ContractError("freeze identity runtime_version must be exact")
        for name in (
            "model_digest",
            "tokenizer_digest",
            "positional_config_digest",
            "runtime_endpoint_digest",
        ):
            if not _is_prefixed_sha256(getattr(self, name)):
                raise ContractError(f"freeze identity {name} must be a sha256: digest")


@dataclass(frozen=True)
class FoldFreezeRequest:
    """What the fold hands the seam: the draft receipt plus the aligned segment.

    ``segment_text`` is the exact emitted substring the fold replaces (the
    Track A aligned segment, leading ``"\\n"`` separator included when a gist
    prefix exists). ``block_spans`` are character offsets partitioning
    ``segment_text`` into whole KV blocks; ``expected_block_hashes`` chains
    the fold-side hasher over those spans from ``parent_block_seed``.
    ``gist_prefix_text`` is the gist prefix upstream of the segment (the
    fold's immutable-prefix identity input).
    """

    fold_id: str
    session_id: str
    receipt: Mapping[str, Any]
    kv_block_tokens: int
    segment_text: str
    block_spans: Tuple[Tuple[int, int], ...]
    expected_block_hashes: Tuple[bytes, ...]
    parent_block_seed: bytes
    segment_tokens: int
    gist_prefix_text: str = ""

    def __post_init__(self) -> None:
        for name in ("fold_id", "session_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ContractError(f"freeze request {name} must be non-empty")
        if not isinstance(self.receipt, Mapping):
            raise ContractError("freeze request receipt must be a mapping")
        if isinstance(self.kv_block_tokens, bool) or not isinstance(
            self.kv_block_tokens, int
        ) or self.kv_block_tokens < 1:
            raise ContractError("freeze request kv_block_tokens must be an int >= 1")
        if not isinstance(self.segment_text, str) or not isinstance(
            self.gist_prefix_text, str
        ):
            raise ContractError("freeze request segment/gist prefix must be strings")
        spans = tuple(tuple(span) for span in self.block_spans)
        hashes = tuple(bytes(value) for value in self.expected_block_hashes)
        if not spans or len(spans) != len(hashes):
            raise ContractError("freeze request needs one hash per block span")
        position = 0
        for span in spans:
            if (
                len(span) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in span)
                or span[0] != position
                or span[1] <= span[0]
            ):
                raise ContractError("block spans must contiguously partition the segment")
            position = span[1]
        if position != len(self.segment_text):
            raise ContractError("block spans must cover the segment exactly")
        if isinstance(self.segment_tokens, bool) or not isinstance(
            self.segment_tokens, int
        ) or self.segment_tokens < 1:
            raise ContractError("segment_tokens must be an int >= 1")
        if self.segment_tokens != len(spans) * self.kv_block_tokens:
            raise ContractError("segment_tokens must cover whole KV blocks")
        object.__setattr__(self, "block_spans", spans)
        object.__setattr__(self, "expected_block_hashes", hashes)
        object.__setattr__(self, "parent_block_seed", bytes(self.parent_block_seed))


@dataclass(frozen=True)
class FoldFreezeOutcome:
    """The seam's freeze answer: the binding on success, else a reason code.

    ``block_count``/``block_hashes`` (hex) are the seam's payload-free
    alignment evidence: the exact ordered engine block digests the checkpoint
    covers. They duplicate nothing secret — the identity's manifest digest
    already binds their sha256.
    """

    binding: Optional[NativeContextCheckpointBinding]
    reason_code: str
    checkpoint_digest: str = ""
    block_count: int = 0
    block_hashes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class FoldPurgeOutcome:
    """The seam's purge answer; ``completed=False`` retains the fold archive."""

    completed: bool
    reason_code: str
    purged_blocks: int = 0
    purged_bytes: int = 0
    shared_blocks: int = 0


class KvFreezeHook(Protocol):
    """The gateway-facing freeze seam the gateway/connector implements.

    The hook receives an authorized session from the caller at construction
    (this module never invents credentials). ``freeze`` binds the fold's
    aligned segment to a connector checkpoint; ``purge`` drives the
    connector's signed selective purge, never zeroing blocks another live
    checkpoint still owns.
    """

    def freeze(self, request: FoldFreezeRequest) -> FoldFreezeOutcome: ...

    def purge(self, binding: NativeContextCheckpointBinding) -> FoldPurgeOutcome: ...


@dataclass(frozen=True)
class KvFreezeSession:
    """The caller-authorized session handed to the hook.

    The HMAC secret is NEVER stored here — only the absolute file path the
    policy helper loads per envelope. ``max_ttl_seconds``/``max_records``
    declare the authorization limits the envelope author caps at and the
    policy re-enforces. ``identity`` is the integration-attested serving
    identity entering every checkpoint binding; ``scope`` is the scope
    template (its ``session_id`` is bound per fold from the request).
    """

    secret_path: Path
    max_ttl_seconds: int
    max_records: int
    identity: FoldFreezeIdentity
    scope: DaystromScope = field(default_factory=DaystromScope)
    time_fn: Callable[[], float] = time.time

    def __post_init__(self) -> None:
        path = Path(self.secret_path)
        if not path.is_absolute():
            raise ContractError("session secret_path must be absolute")
        object.__setattr__(self, "secret_path", path)
        for name in ("max_ttl_seconds", "max_records"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ContractError(f"session {name} must be an int >= 1")
        if not isinstance(self.identity, FoldFreezeIdentity):
            raise ContractError("session identity must be a FoldFreezeIdentity")
        scope = self.scope
        if isinstance(scope, dict):
            scope = DaystromScope.from_dict(scope)
        if not isinstance(scope, DaystromScope):
            raise ContractError("session scope must be a DaystromScope")
        object.__setattr__(self, "scope", scope)


def author_freeze_envelope(
    session: KvFreezeSession,
    *,
    operation: str,
    checkpoint_digest: str,
    nonce: str,
    now: Optional[float] = None,
) -> dict[str, Any]:
    """Author the ``kv_transfer_params.daystrom`` envelope from the policy side.

    TTL is capped at the session's declared ``max_ttl_seconds``; cardinality
    is the session's declared ``max_records`` (enforced by the policy on
    evaluation). The HMAC secret is loaded from the session's configured
    file by the policy helper — never from args, env, or this process.
    """

    if operation not in {"save", "purge", "status"}:
        raise ValueError("freeze envelopes author save/purge/status operations")
    moment = float(session.time_fn()) if now is None else float(now)
    expires_at = moment + session.max_ttl_seconds
    return build_kv_transfer_params(
        operation=operation,
        checkpoint_digest=checkpoint_digest,
        expires_at=expires_at,
        nonce=nonce,
        secret_path=session.secret_path,
    )


class PolicyBackedFreezeHook:
    """Reference :class:`KvFreezeHook` over the stubbed bridge (offline).

    A real :class:`DaystromKVPolicy` (file secret, TTL/cardinality/HMAC
    enforced) authorizes every freeze/purge; an injectable ``observer``
    stands in for the engine's ``request.block_hashes`` at save time. The
    default observer recomputes the chained hashes from the exact emitted
    segment spans and the declared seed — a mismatch against the fold's
    expected hashes fails closed with ``freeze_block_mismatch`` BEFORE any
    envelope is evaluated, so no authorization record is ever created for a
    divergent segment.
    """

    def __init__(
        self,
        session: KvFreezeSession,
        *,
        policy: Optional[DaystromKVPolicy] = None,
        observer: Optional[Callable[[FoldFreezeRequest], Sequence[bytes]]] = None,
        block_hasher: Callable[[bytes, str], bytes] = default_kv_block_hasher,
    ) -> None:
        self._session = session
        # NB: an explicit ``is not None`` — a fresh policy is empty and
        # DaystromKVPolicy.__len__ would make ``policy or ...`` discard it.
        self._policy = (
            policy
            if policy is not None
            else DaystromKVPolicy(
                session.secret_path,
                max_ttl_seconds=session.max_ttl_seconds,
                max_records=session.max_records,
                time_fn=session.time_fn,
            )
        )
        self._observer = observer
        self._block_hasher = block_hasher
        self._purge_event_counter = 0

    @property
    def session(self) -> KvFreezeSession:
        return self._session

    @property
    def policy(self) -> DaystromKVPolicy:
        return self._policy

    def _observe_blocks(self, request: FoldFreezeRequest) -> Tuple[bytes, ...]:
        """The stubbed engine's observed block hashes for the save."""

        hashes = []
        parent = request.parent_block_seed
        for start, end in request.block_spans:
            parent = self._block_hasher(parent, request.segment_text[start:end])
            hashes.append(parent)
        return tuple(hashes)

    def _build_binding(
        self,
        request: FoldFreezeRequest,
        observed: Tuple[bytes, ...],
        checkpoint_digest: str,
        *,
        now: float,
    ) -> NativeContextCheckpointBinding:
        """Assemble the three-identities-separate checkpoint binding."""

        static = self._session.identity
        scope_payload = dict(self._session.scope.to_dict())
        scope_payload["session_id"] = request.session_id
        identity = ExecutionCheckpointIdentity(
            scope=DaystromScope.from_dict(scope_payload),
            model_id=static.model_id,
            model_digest=static.model_digest,
            tokenizer_digest=static.tokenizer_digest,
            positional_config_digest=static.positional_config_digest,
            immutable_prefix_digest=_json_digest(request.gist_prefix_text),
            # The receipted verbatim segment is the packet the checkpoint
            # covers; the manifest digest IS the sha256 of the exact ordered
            # observed block hashes (the aligned segment's block identity).
            packet_digest="sha256:" + str(request.receipt.get("source_sha256", "")),
            manifest_digest=compute_block_hash_digest(observed),
            runtime_id=static.runtime_id,
            runtime_version=static.runtime_version,
            adapter_id=static.adapter_id,
            runtime_endpoint_digest=static.runtime_endpoint_digest,
        )
        checkpoint_id = f"fold-{checkpoint_digest[len(_DIGEST_PREFIX):][:48]}"
        name_material = f"{checkpoint_id}:{identity.binding_digest}".encode("utf-8")
        checkpoint_name = f"dcm-fold-{hashlib.sha256(name_material).hexdigest()[:32]}.bin"
        record = ExecutionCheckpointRecord(
            checkpoint_id=checkpoint_id,
            checkpoint_name=checkpoint_name,
            identity=identity,
            tokens_saved=request.segment_tokens,
            bytes_saved=len(request.segment_text.encode("utf-8")),
            created_at=now,
            expires_at=now + self._session.max_ttl_seconds,
        )
        return NativeContextCheckpointBinding(
            record=record,
            runtime_checkpoint_digest=checkpoint_digest,
        )

    def freeze(self, request: FoldFreezeRequest) -> FoldFreezeOutcome:
        observed = (
            tuple(bytes(value) for value in self._observer(request))
            if self._observer is not None
            else self._observe_blocks(request)
        )
        expected = request.expected_block_hashes
        if len(observed) != len(expected) or any(
            not hmac.compare_digest(bytes(a), bytes(b))
            for a, b in zip(observed, expected)
        ):
            # Fail closed BEFORE authorization: the connector's observed blocks
            # must cover exactly the aligned segment the fold replaces.
            return FoldFreezeOutcome(None, FREEZE_BLOCK_MISMATCH)
        checkpoint_digest = compute_fold_checkpoint_digest(
            fold_id=request.fold_id,
            session_id=request.session_id,
            source_sha256=str(request.receipt.get("source_sha256", "")),
            block_hashes=observed,
        )
        now = float(self._session.time_fn())
        envelope = author_freeze_envelope(
            self._session,
            operation="save",
            checkpoint_digest=checkpoint_digest,
            nonce=f"fold-freeze:{request.fold_id}"[:128],
            now=now,
        )
        decision = self._policy.evaluate(
            envelope, observed, tokens=request.segment_tokens
        )
        if not decision.authorized:
            return FoldFreezeOutcome(None, decision.reason_code, checkpoint_digest)
        binding = self._build_binding(request, observed, checkpoint_digest, now=now)
        return FoldFreezeOutcome(
            binding,
            FREEZE_BOUND,
            checkpoint_digest,
            block_count=len(observed),
            block_hashes=tuple(value.hex() for value in observed),
        )

    def purge(self, binding: NativeContextCheckpointBinding) -> FoldPurgeOutcome:
        checkpoint = binding.runtime_checkpoint_digest
        envelope = author_freeze_envelope(
            self._session,
            operation="purge",
            checkpoint_digest=checkpoint,
            nonce=f"fold-purge:{binding.record.checkpoint_id}"[:128],
        )
        decision = self._policy.evaluate(envelope, None)
        if not decision.authorized:
            if decision.reason_code in {"record_not_found", "record_expired"}:
                # The checkpoint is already logically gone: nothing remains to
                # protect, so the shared archive lifecycle may complete.
                return FoldPurgeOutcome(True, PURGE_KV_RECORD_ABSENT)
            return FoldPurgeOutcome(False, decision.reason_code)
        if decision.reason_code == "purge_complete":
            return FoldPurgeOutcome(
                True,
                PURGE_COMPLETE,
                purged_blocks=decision.purged_blocks,
                purged_bytes=decision.purged_bytes,
                shared_blocks=decision.shared_blocks,
            )
        if decision.reason_code != "purge_authorized":
            return FoldPurgeOutcome(False, decision.reason_code)
        try:
            unique, shared = self._policy.partition_purge_hashes(checkpoint)
            event = self._purge_event_counter
            self._purge_event_counter += 1
            self._policy.begin_purge(
                checkpoint,
                purge_event=event,
                blocks_scheduled=len(unique),
                shared_blocks=len(shared),
                shared_hashes=shared,
            )
            if not self._policy.purge_shared_owners_valid(checkpoint):
                # Ownership changed mid-purge: stay nonterminal, retain the
                # archive (fail closed, mirroring the connector's contract).
                return FoldPurgeOutcome(False, "purge_shared_ownership_changed")
            # Offline: one declared row per unique hash; no physical bytes are
            # zeroed here (the live connector reports real byte counters).
            completed = self._policy.complete_purge(
                event, blocks_zeroed=len(unique), bytes_zeroed=0
            )
        except Exception as exc:  # policy authorization errors fail closed
            reason = getattr(exc, "reason_code", "purge_schedule_failed")
            return FoldPurgeOutcome(False, str(reason))
        return FoldPurgeOutcome(
            True,
            PURGE_COMPLETE,
            purged_blocks=completed.purged_blocks,
            purged_bytes=completed.purged_bytes,
            shared_blocks=completed.shared_blocks,
        )
