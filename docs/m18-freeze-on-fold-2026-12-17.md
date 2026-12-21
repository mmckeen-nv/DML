# M18 Track B — freeze-and-hoist on fold (2026-12-17)

**Status: built and test-pinned, offline against the stubbed bridge (charter amendment 1: no live-engine claims; the swarm engines run 16-token blocks and are not the 0.20.x slice target). Seam: `dml_core/daystrom_dml/context/vllm_bridge/freeze.py`. Engine wiring: `dml_core/daystrom_dml/history_fold.py`. Proofs: `dml_core/tests/test_m18_freeze_on_fold.py` (24 tests; the 90 bridge tests, 24 M17 engine tests, and 15 Track A tests stay green — the freeze is opt-in). Artifact: `docs/artifacts/m18-freeze-on-fold-2026-12-17.json`. Charter: `docs/m18-charter-2026-12-17.md` (Track B).**

## The gap this closes

Track A aligned fold boundaries to KV block geometry, so a fold invalidates
only blocks from the fold point forward. But the folded segment's KV blocks
were still *evicted*: the verbatim segment survives in the receipt archive
(text), while its KV — the expensive prefill — vanished. Track B hoists it:
**when a fold fires with KV alignment on and a connector session is present,
the aligned segment's blocks checkpoint via the cooperative connector seam,
and the fold receipt records the checkpoint binding.**

## The seam

`KvFreezeHook` (a Protocol in `context/vllm_bridge/freeze.py`) is the
gateway-facing seam the gateway/connector implements. The fold engine holds
only the hook — it never sees credentials. The hook receives an authorized
`KvFreezeSession` from the caller: the HMAC secret stays in the
caller-configured **file** (loaded per envelope by the policy helper), the
TTL/cardinality limits are declared on the session, and the serving identity
(`FoldFreezeIdentity`: model/runtime/adapter digests, endpoint digest) is
the integration-attested static identity every binding carries.

`PolicyBackedFreezeHook` is the reference implementation over the stubbed
bridge: a real `DaystromKVPolicy` (offline, file secret) plus an injectable
engine observer standing in for the runtime's `request.block_hashes`. The
default observer recomputes the chained block hashes from the exact emitted
segment spans and the declared seed — the same deterministic arithmetic a
live integration attests against the engine's native hasher (Track D).

## The contract

1. **Freeze on fold.** `_apply_fold` offers the aligned segment to
   `freeze(fold_receipt)` *before* the receipt lands, so the receipt records
   the outcome. On success the receipt's `kv_checkpoint` is a serialized
   `NativeContextCheckpointBinding` — the three identities stay **separate**
   per the native-transition contract:
   * `runtime_checkpoint_digest` — the connector-facing controller identity
     digest (`compute_fold_checkpoint_digest`: fold id, session, source sha,
     and the block-hash digest; independent of `SHA256(block_hashes)`, per
     the connector's authorization model);
   * `record.record_digest` — the durable record digest;
   * `record.identity.binding_digest` — the full model/runtime/packet
     identity binding.

   The binding names exactly what the fold replaced: `packet_digest` is the
   receipted segment's text identity (`sha256:` + `source_sha256`), and
   `manifest_digest` IS `sha256` of the exact ordered observed block hashes
   (`record.tokens_saved // kv_block_tokens` recovers the block count; the
   ordered hashes live in the connector's durable policy record).
2. **Authorization is the connector's.** `author_freeze_envelope` authors
   the `kv_transfer_params.daystrom` envelope shape from the policy side:
   schema `daystrom-vllm-kv-v1`, HMAC-SHA256 over the canonical fields, TTL
   capped at the session's declared `max_ttl_seconds`, cardinality at
   `max_records` (policy-enforced on evaluation). Wrong secret, over-cap
   TTL, or exceeded cardinality fail closed: no binding, the fold proceeds
   text-only, metered `fold_freeze_failed`.
3. **Alignment interplay, fail closed.** The fold computes the aligned
   segment's expected block hashes (chained from the declared
   `kv_block_seed` over the exact emitted substring — the Track A span,
   leading `\n` separator included when a gist prefix exists; boundaries
   solved with the injected token counter under the declared monotone
   near-unit-step contract, misconfiguration raises like the pad solver).
   The hook compares them against the connector's observed blocks: count or
   content mismatch fails closed **before any envelope is evaluated** — no
   binding, no authorization record, the fold proceeds text-only, metered
   `fold_freeze_block_mismatch`. A hook returning a binding that does not
   name the aligned segment is rejected by the fold's own cross-check
   (manifest digest, token count, packet digest), also metered as mismatch.
4. **Purge: one lifecycle.** `HistoryFolder.purge_fold(fold_id)` drops the
   archived verbatim segment only when there is no binding (text-only fold)
   or the seam's signed selective purge completes (a logically absent
   checkpoint record counts as complete). Anything else — no connector
   session, hook error, pending/incomplete purge — keeps the archive,
   metered `fold_purge_deferred`. The purge partitions shared prefix blocks
   through the policy: **blocks another session's checkpoint still owns are
   never purged** — they are retained and reported as `shared_blocks`.
   Receipts stay in the ledger (the audit trail is immutable); a later
   `restore` fails closed on the missing archive entry.
5. **Never blocks a fold.** Text is the universal fallback (M17 amendment
   1): every freeze failure degrades to a text-only fold with
   `kv_checkpoint=None`, declared on the receipt.

## The binding (verbatim, from the test-pinned scenario)

Byte-exact counter, 64-byte blocks, 128-byte aligned head, K=2, protected
tail 1 — fold 1 covers turn 0 (one block):

```json
{
 "record": {
  "checkpoint_id": "fold-7a1dc015bac90db27750f7184a5091f431a13a470db4de3f",
  "checkpoint_name": "dcm-fold-40d5a1bcb2f859ac8bf6155eee1cc1c5.bin",
  "identity": {
   "scope": {"tenant_id": "openclaw", "session_id": "swarm-agent-3", ...},
   "model_id": "glm-4.6-test",
   "packet_digest": "sha256:572932a127d3b9e497dce74865a2204158a53ec08f71d79ab83b5972fd671255",
   "manifest_digest": "sha256:dfadb18cf91715312d60846d0a9feca0ab071ad5fa8411926b3ff011f86573ed",
   "runtime_id": "vllm-stub",
   "runtime_version": "0.20.0",
   "binding_digest": "sha256:e4dfe625df7b4c5eaa3f5aea8b4d65a190298dd4753b22a4c935825f0a9a2dbf"
  },
  "tokens_saved": 64,
  "bytes_saved": 64,
  "record_digest": "sha256:12fd30d7e7e35e95b0d4af08c7907108dd54440c2ac29d7f39c3db8d7ff98158"
 },
 "runtime_checkpoint_digest": "sha256:7a1dc015bac90db27750f7184a5091f431a13a470db4de3f733ccb4c0bd25019",
 "binding_version": "daystrom-native-context-checkpoint-binding-v1",
 "binding_digest": "3679992d58dd4c9e8e978287906c07dde8c6e324ec81f77532b27ff990dfb287"
}
```

Shared-ownership purge evidence (two sessions fold identical segments → two
checkpoints own the same block hash): purging the first zeroes **0** blocks
(`shared_blocks: 1`, retained for the surviving owner); purging the second
reaps it (`purged_blocks: 1`). Full receipt, envelope shape, and counters:
`docs/artifacts/m18-freeze-on-fold-2026-12-17.json`.

## Metrics surface additions

Per-session and totals: `folds_kv_frozen` (bindings recorded),
`fold_freeze_failed` (freeze attempted, no binding — the fold still
applied), `fold_freeze_block_mismatch` (the fail-closed alignment guard),
`folds_purged`, `fold_purge_deferred` (the shared archive+checkpoint
lifecycle). Receipts carry `kv_checkpoint` (additive-optional; the ledger
integrity-parses it when present and requires `kv_block_tokens` alignment).

## What this does not claim

No vLLM integration is asserted. The block hasher is the declared offline
stand-in (`sha256(parent || block bytes)` chained from a declared seed); the
engine's native hasher, block geometry, and endpoint identity are Track D's
attestation. The connector side exercised here is the pure policy plus a
stubbed observer; the live connector smoke on the swarm is the chartered
precondition for any runtime KV claim. Track C's reload fast lane consumes
`kv_checkpoint`; text restore is untouched as the universal path.
