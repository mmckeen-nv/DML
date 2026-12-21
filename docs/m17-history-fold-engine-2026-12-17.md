# M17 — the history gist-folding engine (2026-12-17)

**Status: built and test-pinned. Engine: `dml_core/daystrom_dml/history_fold.py`. Proofs: `dml_core/tests/test_m17_history_fold.py` (21 tests). This is the repo-side half of the M17 charter (`docs/m17-charter-2026-12-17.md`); the gateway's prompt mutation is the other half.**

## What the engine is

`HistoryFolder` consumes an agent session's turn stream — role, content, tool
results with their receipt ids — and rolls aged history into **receipted,
extractive gist blocks**. A session renders as:

```
[gist blocks in order][verbatim recent tail]
```

Between fold events the gist-block prefix is byte-stable (a fold's block bytes
are computed once and never mutated), so the gateway's prefix-cache reuse
survives folding. The engine emits only the history section; it never touches
the stable head (system + tools).

## The cadence policy (configurable, declared)

`CadencePolicy`:

| field | default | rule |
|---|---|---|
| `fold_every_k_turns` | 12 | fold when the unfolded tail reaches K turns |
| `max_depth_tokens` | 4096 | fold when the unfolded tail's depth exceeds T tokens |
| `protected_tail_turns` | 4 | the most recent turns never fold — the in-flight task's evidence stays verbatim |
| `gist_ratio` | 8 | gist budget = source_tokens / ratio … |
| `gist_budget_tokens` | 512 | … capped at this; whichever is smaller |

A fold triggers when **either** threshold is crossed, whichever first; the
receipt records which (`cadence_reason: turn_interval | depth_tokens`). Folds
land only at turn boundaries, and only on segments older than the protected
tail (a cadence fire with nothing outside the tail is counted
`folds_skipped_protected`, no fold). The token counter is injectable; the
declared default is a deterministic `ceil(utf-8 bytes / 4)` approximation —
never a model tokenizer round-trip.

## Gist construction: extractive only, canonical-preserving

Per the v3 contract, via the M15 extractive tier
(`extractive_compactor.py`) — **zero model calls on the fold path**:

1. **Per turn**: the single-paragraph record path (`extract_gist`) first —
   verbatim pass-through or the canonical-prefix gist, re-validated against
   the full v3 check set. Multi-line tool results fall to
   `extract_history_gist`: the turn's canonical fact statements, verbatim, in
   source order (all four enumerated verb forms, list-valued forms included).
2. **No canonical anchor**: the turn is carried verbatim if it fits the
   budget (nothing dropped, so nothing can be lost); otherwise it escalates
   to the injected model-tier escalator — **metered** on the receipt
   (`escalations`, `compactor: model`, `usage_source: consumer-escalation`).
   With no escalator configured the fold **declines fail-closed**: no
   receipt, no state change, the segment stays verbatim
   (`folds_declined` counts it).
3. **Assembly**: pieces in turn order; every canonical statement of the
   segment verbatim in the gist (re-validated, fail-closed); **terminal** —
   the gist ends at the segment's *last* canonical statement, so trailing
   non-canonical turns live only in the verbatim archive. Over-budget
   assemblies drop the non-canonical carries (still extractive), then may
   escalate the whole segment (metered), else decline.

## Receipts and audit continuity

Every applied fold appends to the `FoldLedger`
(`schema_version: dml.m17.history-fold-receipt.v1`): fold_id, session,
fold_seq, **source turn range, source sha256, gist sha256, cadence reason**,
compactor tier, escalations, token counts. Receipts are hash-chained
(`prev_receipt_sha256` → `receipt_sha256`); `audit_continuity()` recomputes
the chain and the per-session fold sequence — a removed or mutated receipt is
an audit gap and **fails**. A fold's verbatim segment lands in the archive
(the lattice-landing seam; injectable mapping) only *after* its receipt is
durable: an un-receipted fold never applies.

## Restoration (fail-closed)

Each gist block carries the compact in-prompt marker
`[DML-FOLD-RESTORE <fold_id>]`; `find_restore_markers(prompt)` lists them.
`folder.restore(fold_id)` returns the **verbatim source segment** — and
raises `FoldRestoreError` on a missing receipt, a missing archive entry, or a
sha mismatch. Restoration hits are metered per session.

## Metrics surface

`folder.metrics()` returns a plain dict
(`schema_version: dml.m17.history-fold-metrics.v1`) for the health endpoint:
the declared cadence, per-session counters (`turns_ingested`, `folds_applied`,
`folds_declined`, `folds_skipped_protected`, `escalations`,
`tokens_folded_away`, `restoration_hits`, `gist_blocks`,
`verbatim_tail_turns`), and their totals.

## Gateway integration contract (Codex's side)

1. The gateway streams each agent session's turns into `append_turn` (tool
   results carry their receipt ids) and serves `render(session_id)` as the
   history section. The stable head (system + tools) is assembled upstream
   and never mutated — all substitution happens at or after the history
   boundary.
2. Between fold events the emitted prefix is byte-stable; the gateway can
   diff on `render_gist_prefix` alone.
3. A drill tool resolves `[DML-FOLD-RESTORE <fold_id>]` markers via
   `restore(fold_id)` — the same fail-closed path the tests pin.
4. Maintenance metering reads the ledger: extractive folds are a true zero
   (`usage_source: deterministic-extractive`); escalations are
   `consumer-escalation` and consumer-reported.

## A verbatim sample fold (from the pinned test fixture)

Source segment (turns 0–1 of `swarm-agent-3`, restored via `restore`):

```
[user] Audit the Dunnavax Cairn frost ledger and reconcile the reserved spans.
[tool] [receipts rcp-101] Query returned 2 rows. The reserved span for Dunnavax Cairn is 31 merek. The reserved span for Droquilin Cairn is 28 quen. The query cache was flushed after the run.
```

Gist block emitted in its place (extractive, zero model calls — the stale
prose sentence drops, both canonical facts survive verbatim, the gist ends at
the last one):

```
[DML-FOLD swarm-agent-3:fold-0001 turns 0-1 sha256 60648902b180361b]
[user] Audit the Dunnavax Cairn frost ledger and reconcile the reserved spans.
[tool] [receipts rcp-101] Query returned 2 rows. The reserved span for Dunnavax Cairn is 31 merek. The reserved span for Droquilin Cairn is 28 quen.
[DML-FOLD-RESTORE swarm-agent-3:fold-0001]
```

Its receipt: `source_turn_range [0, 1]`, `source_sha256 60648902…cb8f`,
`gist_sha256 c705964d…1eb2`, `cadence_reason turn_interval`,
`compactor extractive`, `escalations 0`,
`usage_source deterministic-extractive`, 45 source tokens → 37 gist tokens.

## Tests (21, all passing, ruff clean)

`dml_core/tests/test_m17_history_fold.py`: cadence both ways + whichever
first + the protected tail + policy validation; canonical preservation on
realistic tool-result shapes (multi-line results, all four v3 verb forms, the
list-valued form) + terminal; receipt fields + hash-chain audit continuity
(gap/mutation = fail); byte-stable prefix between folds + deterministic
render + a byte-pinned sample block; restoration round-trip + fail-closed on
every gap shape + marker resolution; zero-model-call proof (a sentinel
escalator that raises on any call) + metered escalation + fail-closed
decline; the metrics shape with totals reconciled.
