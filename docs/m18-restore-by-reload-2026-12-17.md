# M18 Track C — restore-by-KV-reload (2026-12-17)

**Status: built and test-pinned. Engine: `dml_core/daystrom_dml/history_fold.py` (`restore_directive`, the fail-closed reload gate). Drill surface: `integrations/hermes/plugins/daystrom_dml/__init__.py` (`dml_history_restore` gains `mode`). Proofs: `dml_core/tests/test_m18_restore_by_reload.py` (24 tests) and `integrations/hermes/tests/test_daystrom_dml_history_reload.py` (16 tests); the M17 engine tests (24), the Track A alignment tests (15), and the M17 integration tests (23) stay green. Charter: `docs/m18-charter-2026-12-17.md` (Track C).**

## The gap this closes

M17's drill restore re-injects the folded segment as *text*: correct
everywhere, but the serving engine recomputes the segment's KV from scratch
— the prefill savings the fold plane banked are spent again on restore.
Track B (`vllm_bridge/freeze.py`, the `KvFreezeHook`) hoists a fold's KV
blocks through the cooperative connector at fold time and binds the
checkpoint to the fold receipt (`kv_checkpoint`). Track C is the serve-side
counterpart: **a drill against a bound fold offers the reload fast lane — a
connector restore of the exact saved block-hash prefix — instead of
re-injecting text.** Text restore stays the universal fallback; reload is
the fast path, only where the identity chain verifies.

## The contract

`HistoryFolder.restore_directive(fold_id) -> RestoreOutcome` (the universal
`restore(fold_id) -> str` is unchanged, byte-for-byte):

1. **Same fail-closed receipt gate.** A missing receipt raises
   `FoldRestoreError`, exactly like `restore`.
2. **The reload gate is fail-closed, in a declared order.** The directive
   is issued only when ALL hold:
   - the receipt carries a binding (`kv_checkpoint`, Track B's serialized
     `NativeContextCheckpointBinding`) — absent ⇒ `binding_absent`;
   - a live connector session is injected (`kv_connector`) — absent/dead ⇒
     `connector_unavailable`;
   - the binding parses through `NativeContextCheckpointBinding.from_dict`
     (integrity-checked) — malformed ⇒ `binding_invalid`;
   - the checkpoint is unexpired (`record.expires_at > clock`) — else
     `checkpoint_expired`;
   - it covers the fold's complete reusable prefix
     (`record.tokens_saved >= receipt.source_tokens` — the receipted segment
     length; with Track A alignment the hoisted blocks cover the aligned
     segment) — else `prefix_not_covered`;
   - the binding's `model_id` / `runtime_id` / `runtime_version` match the
     CURRENT serving identity (`connector.serving_identity()`) exactly — a
     different model or runtime ⇒ `identity_mismatch`.
3. **Every gap serves the verbatim text** (the receipt-archived segment,
   sha-verified, unchanged), metered by reason on the session's
   `restore_fallbacks` and in `metrics()` totals.
4. **The engine never executes and never attests.** A `kv-reload` outcome
   carries the directive only; the caller (the gateway — the drill tool in
   the provider seam) executes the connector restore and labels the route
   from the connector's evidence: `gpu_apc` / `cpu_fallback` /
   `gpu_apc_and_cpu` / `miss`. A `miss` is NOT a reload.

### The reload directive (verbatim shape)

```json
{
  "schema_version": "dml.m18.kv-reload-directive.v1",
  "fold_id": "swarm-agent-3:fold-0001",
  "checkpoint_id": "ckpt-fold-0001",
  "runtime_checkpoint_digest": "sha256:<runtime checkpoint identity>",
  "record_digest": "sha256:<durable record identity>",
  "binding_digest": "sha256:<full model/runtime/packet identity binding>",
  "model_id": "glm-4.7-flash",
  "runtime_id": "gb300-swarm1-muse-vllm",
  "reusable_prefix_tokens": 64,
  "prefix_sha256": "<receipt source_sha256>",
  "expires_at": 1800000900.0
}
```

The three identities stay separate per the chartered contract — the runtime
checkpoint digest (which names the saved ordered block-hash sequence the
connector bound at save), the durable record digest, and the full identity
binding digest are never substituted for one another (test-pinned distinct).
`prefix_sha256` + `reusable_prefix_tokens` name the prefix the caller must
extend: the new request's leading blocks must reproduce the saved sequence
(the connector admits the restore only when it is an exact prefix of the new
request) and the caller re-serves from `reusable_prefix_tokens` forward
WITHOUT re-injecting text. The directive is payload-free: no prompt text,
no block hashes, no keys.

## The drill surface (provider)

`dml_history_restore` results gain `mode`:

- `"kv-reload"`: `{"ok", "fold_id", "mode", "verbatim": false, "directive",
  "evidence": {"route", "gpu_apc_matched_tokens",
  "cpu_offload_matched_tokens"}}` — no `text` key. The provider executes the
  injected connector session's `restore_checkpoint(directive)` and validates
  the attestation fail-closed: an unknown route label, a checkpoint-digest
  mismatch against the directive, a `miss` route, a dead session, or an
  execution error all fall back to the verbatim text restore (reasons:
  `attestation_invalid`, `attestation_mismatch`, `reload_miss`,
  `reload_failed`, `connector_unavailable`).
- `"text"`: the M17 payload plus `"mode": "text"` and, when the fast lane
  was declined, `"fallback_reason"`.

The lane is config-gated: `history_fold.kv_reload` (default `false`), env
override `DAYSTROM_HISTORY_FOLD_KV_RELOAD`. Off ⇒ the M17 drill behavior
(byte-identical apart from the added `mode` field); a pre-Track-C engine
without `restore_directive` likewise takes the text path.

Metrics (`history_fold_metrics()` + engine `metrics()`): provider counters
`restoration_reloads` vs `restoration_text`, `restoration_fallbacks` by
reason (engine gate reasons + execution reasons), and `reload_routes`
(counting only connector-attested non-miss routes); engine per-session
`restoration_reload_directives` and `restore_fallbacks` by gate reason, with
totals consistent under the M17 totals-sum invariant.

## Scope and limits

- All reload-path tests run against a **stubbed connector session**. Per
  charter amendment 1, neither swarm engine is the vLLM 0.20.x the connector
  slice targets, so no live KV-reload claim is made on any engine: the gate,
  the directive, the fallback taxonomy, and the evidence labels are pinned
  by unit/integration proof only.
- The receipt seam is Track B's landed contract: `kv_checkpoint` (a
  serialized `NativeContextCheckpointBinding` or `None`); the ledger's write
  gate already requires block-aligned geometry for a bound receipt, so the
  reload gate can trust ledger-stored bindings to be alignment-backed.
- `restore()` — the universal path — is untouched: verbatim text even when
  a valid binding and live connector exist (test-pinned).
