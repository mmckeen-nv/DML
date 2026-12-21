# M17 integration contract — history gist-folding (2026-12-17)

**Audience: Codex's gateway (prompt-mutation side) and the soak's status/report tooling.**
**Engine: `dml_core/daystrom_dml/history_fold.py` (`HistoryFolder`) — landed; this contract matches its shipped surface.**
**Provider seam: `integrations/hermes/plugins/daystrom_dml/__init__.py` (capture, rendering, drill tool, metrics passthrough).**
Charter: `docs/m17-charter-2026-12-17.md`. Baseline: the 2026-12-17 swarm soak (4.76% saved, 239 folds, p95 9.7ms, 0 audit gaps; cache-hit baselines beam 72.4%, muse 93.5%).

Token estimates everywhere use the repo convention **est = ceil(chars/4)** (the engine's `default_token_counter`; mirrors `scripts/m16_battery/scorer.py`).

## 0. The engine surface (what the gateway codes against)

```python
from daystrom_dml.history_fold import CadencePolicy, FoldRestoreError, HistoryFolder

folder = HistoryFolder(
    cadence=CadencePolicy(
        fold_every_k_turns=K,      # the K knob (§5)
        max_depth_tokens=T,        # the T knob (est tokens)
        gist_budget_tokens=B,      # per-fold gist budget (est tokens)
        protected_tail_turns=4,    # the in-flight task's evidence stays verbatim
    ),
    archive=...,                   # verbatim-segment store (the lattice seam); in-memory dict by default
    escalator=None,                # optional metered model tier: escalator(text, max_len) -> gist
)

receipts = folder.ingest_turns(session_id, new_turns)   # push model, stateful: feed DELTAS only
block    = folder.render_gist_prefix(session_id)        # [gist blocks in order], byte-stable between fold events
section  = folder.render(session_id)                    # [gist blocks][verbatim recent tail] — the whole history span
segment  = folder.restore(fold_id)                      # VERBATIM segment; raises FoldRestoreError on any miss
metrics  = folder.metrics()                             # dml.m17.history-fold-metrics.v1 dict
```

- **`ingest_turns`** returns the receipts (`dml.m17.history-fold-receipt.v1`) of any folds that ingestion applied — `[]` when the cadence didn't fire, the tail is protected, or the fold declined fail-closed. The engine appends; callers feed **only new turns** (the provider seam delta-tracks per session; a gateway with its own session store does the same).
- **Receipts** are hash-chained in the `FoldLedger` (source turn range, source/gist sha256, cadence reason, compactor tier, escalation count, `tokens_folded_away`, usage source). The verbatim segment lands in the archive only after its receipt is durable — an un-receipted fold never applies.
- **`restore` is fail-closed**: missing receipt, missing archive entry, or sha mismatch raises `FoldRestoreError`. A drill never serves un-receipted or unverifiable content.
- **Folds are extractive-first**: zero model tokens on the fold path; escalations only via the injected escalator, metered on the receipt (`consumer-escalation`) and in metrics.
- **Fold decline is normal operation** (fail-closed gist assembly): an unprovable extraction leaves the segment verbatim. `folds_declined` in metrics tracks this.

## 1. Per-turn flow (gateway side)

Per agent session, per turn, at prompt-assembly time:

1. **Capture.** The gateway holds the session's turn stream. Feed the engine only the turns it hasn't seen: `receipts = folder.ingest_turns(session_id, new_turns)`. On the Hermes hosting path, the provider sees the full turn stream at `on_pre_compress(messages)` (and completed turns at `sync_turn(...)`); `prefetch(query)` sees only the current query string and is **not** a capture seam. The provider delta-tracks and ingests for you (§6).
2. **Assemble.** The prompt shape becomes:

   ```
   [stable head: system + tools]        <- NEVER mutated (byte-stable across the session)
   [folder.render_gist_prefix(session)] <- gist blocks; inserted AT the history boundary
   [verbatim recent tail]               <- engine-rendered (folder.render()), or messages[tail_start:]
   ```

   Equivalently: replace the whole history span with `folder.render(session_id)` — it is exactly `[gist blocks][verbatim tail]`. When assembling from the raw message list instead, the provider seam's `fold_history()` returns `tail_start` (the fold boundary): send `messages[tail_start:]` verbatim after the gist block. Mutation happens **only at/after the history boundary** — the stable head is untouched and each fold's block bytes are computed once at fold time and never mutated, so prefix-cache reuse survives between fold events (the KV-cache rule).
3. **Serve.** Send the assembled prompt. Log the fold receipts against the session.
4. **Never mid-turn, never the current task's evidence.** The engine enforces this: folds land only at turn boundaries, only on segments older than the cadence window, and the most recent `protected_tail_turns` turns are never folded. Honor the fold boundary exactly — do not fold deeper, do not refold the tail.

## 2. Fold markers and the restore drill

### Marker format in prompt text

Each fold renders as a bounded block (engine-emitted, byte-stable):

```
[DML-FOLD sess:fold-0001 turns 0-5 sha256 3f9a1c2d77aa02be]
<gist: canonical facts verbatim + terminal; bounded to min(source/8, gist_budget_tokens)>
[DML-FOLD-RESTORE sess:fold-0001]
```

`fold_id` format: `{session_id}:fold-{seq:04d}`. The `[DML-FOLD-RESTORE <fold_id>]` marker is the drill handle. On the Hermes hosting path the provider wraps the gist prefix in a menu-consistent envelope (bounded, tail-positioned, hard-fit to the fold budget):

```
=== Daystrom DML History Folds ===
[DML-FOLD sess:fold-0001 turns 0-5 sha256 3f9a1c2d77aa02be]
...
[DML-FOLD-RESTORE sess:fold-0001]
Drill into a fold with the dml_history_restore tool (by fold id, from the [DML-FOLD ...] / [DML-FOLD-RESTORE ...] markers); the raw segment returns verbatim. Folds are gists — drill before citing specifics.
```

### Restore-drill resolution path (dml_cookbook_recipe-style)

1. The agent calls the provider tool **`dml_history_restore`** with `{"fold_id": "sess:fold-0001"}` — same drill posture as `dml_cookbook_recipe`: the block is a gist, the drill returns the body.
2. The gateway/provider resolves `fold_id` via `folder.restore(fold_id)` — a receipt-checked, sha-verified archive read, zero model tokens.
3. The **verbatim segment** is returned as the tool result: `{"ok": true, "fold_id": ..., "verbatim": true, "text": "<raw segment>"}`.
4. **Fail-closed restoration:** an unknown, malformed, expired, or sha-mismatched `fold_id` returns `{"ok": false, "error": ...}` — the drill never synthesizes or regenerates a segment. A failed drill is a miss, not a guess.

## 3. Metrics — what the soak's `status.py`/`report.py` should gain

The engine's `metrics()` (schema `dml.m17.history-fold-metrics.v1`) already carries per-session and total counters; surface them alongside the existing fold/excerpt metrics:

| metric | type | source | meaning |
|---|---|---|---|
| `history_folds_applied_total` | counter | `metrics()["totals"]["folds_applied"]` | gist-fold events applied |
| `history_tokens_folded_total` | counter | `totals["tokens_folded_away"]` | prefill tokens replaced by gists |
| `history_folds_declined_total` | counter | `totals["folds_declined"]` | fail-closed declines (extraction unprovable — segments stayed verbatim) |
| `history_escalations_total` | counter | `totals["escalations"]` | metered model-tier gists (the economics watch: ≈0 extractive) |
| `history_restoration_hits_total` | counter | `totals["restoration_hits"]` + drill handler | successful `dml_history_restore` drills |
| `history_restoration_misses_total` | counter | drill handler | fail-closed drill misses (~0; a rising miss rate means fold_id churn) |
| `history_fold_block_est_tokens` | gauge | last rendered block | budget watch, ≤ `fold_budget_tokens` |
| `history_fold_errors_total` | counter | fail-open path (§4) | folder errors swallowed to keep serving |
| `saved_pct_sessions_over_50_turns` | derived | usage logs | the charter bar: **≥15%** where history dominates |

**Cache-hit watch (the KV-cache guard):** report the model servers' prefix-cache hit% next to the fold counters, against the soak baselines (**beam 72.4%, muse 93.5%**). The fold is only legal while cache-hit% does not fall: block byte-stability (§1.2) is what protects it, so a cache-hit regression is a fold-shape bug, not a serving artifact. `report.py` should fail the soak's M17 leg if cache-hit drops while `history_folds_applied_total` rises.

Latency: p95 menu/fold serve must stay **<10ms** (folding is deterministic string assembly over an index read — no model calls on the fold path; escalations are metered and reported separately per the charter's ledger rule).

## 4. Failure modes — fail-open for serving, fail-closed for restoration

The fold is an optimization, **never a blocker**:

- **Folder error** (exception, timeout, missing store): the gateway passes the prompt through **UNCHANGED** — full verbatim history, exactly as if M17 did not exist. Count `history_fold_errors_total` and continue. Never retry inline, never block the turn.
- **Fold decline** is not an error: the segment stays verbatim, `folds_declined` increments, serving continues.
- **Boundary unreadable**: if a gist prefix exists but the fold boundary can't be determined, serve unchanged rather than risk double content.
- **Restore miss**: fail-closed (§2.4). The agent gets an error payload, never a synthesized segment.
- **Config off** (`history_fold.enabled: false`, the default): zero behavior change; no markers rendered, no drill tool advertised, folder never constructed.
- **Engine absent** (import/construct failure on the provider seam): identical to config-off. The provider logs at debug and serves normally.

## 5. Rollout config knobs and safe defaults

```yaml
history_fold:
  enabled: false            # rollout flag — flip per-agent after the soak leg passes
  k_turns: 12               # fold cadence: oldest segment folds every K turns
  t_tokens: 4096            # ...or when the aged tail exceeds T est tokens, whichever first
  fold_budget_tokens: 1024  # per-fold gist budget AND rendered-block hard-fit cap (est)
```

Default rationale, from the soak's shapes:

- **`k_turns: 12`** — the charter's bar is sessions *beyond 50 turns*; K=12 puts the first fold well before the history tail dominates, while the engine's protected tail (4 turns) keeps the in-flight task's evidence verbatim (charter rule 4). Matches the engine's `CadencePolicy` default.
- **`t_tokens: 4096`** — the soak's menus cost 394 bytes while history ran to megabytes; a 4k-est-token depth trigger starts folding long before the tail floods. Matches the engine's default.
- **`fold_budget_tokens: 1024`** — the menu's proven bound (M16 amendment 2/3: bounded gist blocks with drill-down bodies transfer without flooding). Passed to the engine as the per-fold gist budget (engine default 512; the knob overrides it) and applied by the provider as the rendered block's hard-fit cap.
- **`enabled: false`** — M17 ships dark. The soak flips it per agent; the §3 metrics decide promotion.

Env overrides for rollout without config edits: `DAYSTROM_HISTORY_FOLD_ENABLED`, `DAYSTROM_HISTORY_FOLD_K_TURNS`, `DAYSTROM_HISTORY_FOLD_T_TOKENS`, `DAYSTROM_HISTORY_FOLD_BUDGET_TOKENS`.

## 6. The provider seam (Hermes hosting path)

`integrations/hermes/plugins/daystrom_dml/__init__.py`:

- **Turn-stream capture:** `on_pre_compress(messages)` is the only provider hook that sees the full turn stream pre-serve; it feeds the engine the new-turns delta (tracked per session in `_fold_ingested` — the engine is stateful, so deltas only; a shrunken post-compaction stream renders from existing state without re-ingesting). `prefetch()` is untouched — it never sees the stream.
- **The gateway-facing fold call:** `fold_history(messages, session_id=...)` returns `{prompt_block, tail_start, receipts, metrics}` — assemble `[stable head][prompt_block][messages[tail_start:]]`. Fail-open: any error returns `tail_start: 0` with an empty block (prompt unchanged).
- **Rendering:** `_history_fold_block()` wraps the engine's byte-stable gist prefix with the sentinel header and drill footer — bounded, tail-positioned, hard-fit to `fold_budget_tokens`, byte-stable between fold events.
- **Drill tool:** `dml_history_restore` in `get_tool_schemas()`/`handle_tool_call()` (advertised only when folding is enabled), fail-closed per §2.4, counting hits/misses.
- **Metrics passthrough:** `history_fold_metrics()` returns the §3 provider-side counters plus the engine's full `metrics()` dict; fold and restore events also land in `dcn_observations()` (`history_fold.fold` / `history_fold.restore` / `history_fold.error`) so existing status surfaces pick them up without a new channel.
- **Fail-open everywhere on the serve path** (§4); restoration is the only fail-closed surface.
