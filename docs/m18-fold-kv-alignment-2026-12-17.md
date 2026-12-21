# M18 Track A — fold/KV-block alignment (2026-12-17)

**Status: built and test-pinned. Engine: `dml_core/daystrom_dml/history_fold.py`. Proofs: `dml_core/tests/test_m18_fold_kv_alignment.py` (15 tests; the 24 M17 engine tests and the 23 integration tests stay green — alignment is off by default). Artifact: `docs/artifacts/m18-fold-kv-alignment-2026-12-17.json`. Charter: `docs/m18-charter-2026-12-17.md` (Track A).**

## The gap this closes

M17's folds shrink the prompt's *text*, but the swarm's vLLM serves
8,960-token KV blocks: a fold anywhere inside a block rewrites that block's
bytes, so warm prefill recomputed nearly everything (14,367 → 14,318 on the
measured baseline). Track A makes the fold geometry block-aware: **a fold
event only rewrites blocks from the fold point forward; every block before
the fold point stays byte-identical**, so the KV plane can actually reuse
what the text plane saved.

## The contract

New declared config on `CadencePolicy`:

| field | default | rule |
|---|---|---|
| `kv_block_tokens` | `None` | the deployment's KV block size, measured at integration (16 / 32 / 8960 in tests). `None` = M17 text behavior, byte-preserved |
| `kv_head_tokens` | 0 | integrator-measured token length of the stable head (system + tools) upstream of the history section; must be a multiple of `kv_block_tokens` (the integrator aligns the head) |

When set:

1. **Fold boundaries snap to block multiples from the prompt head.** The
   cadence still fires on K turns / T tokens, but the fold *segment* rounds
   to the largest turn boundary inside the window whose rendered span —
   measured on the exact emitted substring with the injected token counter —
   is a whole number of blocks. Never fold a partial block: a window with
   no complete block **defers** to the next window (declared, metered as
   `folds_deferred_kv_blocks`).
2. **`head + gist prefix` ends exactly on a block boundary.** Each gist
   block is padded at fold time so the assembled prefix lands on a block
   multiple; the verbatim tail therefore starts on a boundary (the `\n`
   separator after the prefix is the tail stream's first byte, and the
   segment-span measurement accounts for it).
3. **The pad is a declared inert marker** — `[DML-FOLD-PAD ……]` (dots only,
   no canonical verb forms), appended *after* the restore marker, outside
   the gist's fact text. The receipt records it (`kv_block_tokens`,
   `kv_pad_tokens`, `kv_pad_sha256` — the sha binds the exact pad line);
   `gist_sha256` stays over the unpadded gist, canonical extraction over a
   padded block is unchanged, and restoration serves the receipt-archived
   verbatim segment regardless of block geometry.

### Declared arithmetic

Alignment arithmetic uses the injected token counter on exact emitted
substrings: the pad solver measures the assembled prefix directly (exact
under any counter; binary-searched fill, bumps one block if the counter
steps over the target); the segment snap measures the segment substring.
The stable head enters as the declared `kv_head_tokens`; the single newline
seams (head/history, prefix/tail) are the additivity assumption an
integration validates against the serving tokenizer. The pad solver requires
a counter monotone with near-unit steps under pad-glyph appends (the default
`ceil(bytes/4)` counter and byte-exact counters qualify); a counter that
steps over every boundary raises — a misconfiguration, never a silent
decline. A pad-solver or receipt failure still fails closed per amendment 1.

## The cache-stability proof (test-pinned, artifact-recorded)

`test_pre_fold_point_blocks_are_byte_identical_across_a_fold` runs a
two-fold scenario with a byte-exact counter (1 token = 1 byte, so blocks are
literal 64-byte chunks and digests are computable directly), a 128-byte
stable head, K=2, protected tail 1:

```
append t1(64B): cadence fires, span 63 tokens < 1 block   -> DEFERRED
append t2:      span 63+1+64 = 128 = 2 blocks             -> fold 1 [0,1]
append t3:      span 1+100 = 101 tokens                   -> DEFERRED
append t4:      span 1+100+1+26 = 128 = 2 blocks          -> fold 2 [2,3]
```

Block digests (sha256 per 64-byte block of `head + render`) before vs after
fold 2 — the 6 blocks before the fold point (2 head + 4 gist-prefix) are
identical; only blocks from the fold point forward changed:

```
before: 52f9b948… 52f9b948… 45eef476… acff84b9… 5e7968d9… e38b3e74… | (fold point) | …
after:  52f9b948… 52f9b948… 45eef476… acff84b9… 5e7968d9… e38b3e74… | (changed)    | …
```

Full digest vectors, both fold receipts, and the deferral counts:
`docs/artifacts/m18-fold-kv-alignment-2026-12-17.json`.

## Metrics surface additions

Per-session and totals: `folds_deferred_kv_blocks`. The `cadence` dict
carries `kv_block_tokens` / `kv_head_tokens`. Receipts carry the three kv
fields (additive; schema identity `dml.m17.history-fold-receipt.v1`
unchanged, ledger validation enforces the padding record: sha present iff
padding applied, padding requires alignment configured).

## What this does not claim

No vLLM integration is asserted here — Track D attests engine versions and
block sizes before any integration claim. The engine-side guarantee is the
byte-level one the tests pin: given a block size and an aligned head in the
injected counter's units, fold events never mutate pre-fold-point blocks.
Tracks B (freeze-and-hoist) and C (restore-by-reload) build on this
geometry.
