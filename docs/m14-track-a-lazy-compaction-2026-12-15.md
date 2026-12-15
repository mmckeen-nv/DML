# M14 Track A build note — the lazy compaction policy (2026-12-15)

Charter: `docs/m14-charter-2026-12-14.md` (Track A, targets clause 5). Owner
direction: "compaction as a maintenance routine when the lattice is idle."

## What was built

The lattice store (`daystrom_dml/memory_store.py`) declares a
`compaction_policy` — `eager` (default, the historical behavior,
byte-unchanged) or `lazy` — and the M12 runner plumbs it through
`--compaction-policy {eager,lazy}` into `run_policy_matrix`:

- **Lazy ingestion** stores verbatim event texts as fact-dense level-0
  records. No write-path summarizer call fires: `_cache_summary` and merge
  compaction are gated by the policy. (The receipted append path already
  makes zero summarizer calls; the gate makes the store-level contract
  explicit for every write path.) A never-compacted hot node serves its
  verbatim text via the `cached_summary` text fallback.
- **Threshold compaction**: the aging loop compacts a node exactly once, at
  the pass that first witnesses its decayed fidelity crossing below
  `tau_s` (the existing crossing into the abstraction tier). An
  already-compacted gist (`meta.abstracted_from` set) is never re-compacted
  by later passes — eager's per-pass ladder climbing does not happen under
  lazy. One summarizer call per crossing, maintenance-metered.
- **The idle-batch window**: `idle_batch_window(adapter, now=query_at)` —
  the runner's entry point between the aging replay and the query phase —
  holds the adapter's maintenance-metering flag open and calls
  `store.compact_idle_batch(now)`, which decays the lattice to `now` and
  compacts the remaining currently-cold uncompacted set in one batch.

## The ordering invariant

**After the idle-batch window and before the first query, every active cold
node below the abstraction ceiling (`fidelity < tau_s` and `level < K`) is a
compacted gist.** Cold arcs therefore have gists available when their queries
run; gist-first serving and the gist_answer shapes stay reachable, and
supersession (latest-wins, receipted) never consults summaries — unchanged.

The invariant is probed (`_cold_gist_ordering`) after the window and recorded
in the attempt evidence (`lifecycle/compaction.json` → `ordering_invariant`,
with offending ids named on violation; evidence, never repaired). The probe
runs under both policies: under eager there is no idle window, so crossings
the aging schedule never witnessed stay verbatim at query time — the coverage
gap the lazy window closes.

## Metering and attribution

Every summarizer call the store issues is logged with its trigger —
`ingest` | `aging_threshold` | `idle_batch` — plus consumer-reported usage
when present (`usage_known: False` otherwise; never estimated). The runner
cross-checks the log against the metered lifecycle ledger
(`attribution_complete`: log calls == write+maintenance `summarizer_calls`).
The query-phase no-maintenance check binds `idle-batch -> final-pre-close`
under lazy, so compaction never leaks into the query phase. The policy is
recorded in `launch.json` (`compaction_policy`) and the dry-run report.

## Proofs (`dml_core/tests/test_m14_lazy_compaction.py`)

Lazy ingest makes zero summarizer calls and serves verbatim; the eager
default is byte-unchanged (full M12/M13/M11 suites green); threshold
compaction fires per crossing only (lazy 1 call vs eager's per-pass ladder);
the idle batch compacts exactly the cold uncompacted set and is idempotent;
the ordering invariant holds after the window (mini workload, trimmed
schedule: 31 threshold crossings + 40 idle-batch compactions, 71 cold nodes,
0 without gists); every ledger-receipted call is trigger-attributed with
0 unknown-usage; the CLI flag is closed (`eager`|`lazy`).
