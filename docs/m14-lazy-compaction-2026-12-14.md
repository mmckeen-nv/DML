# M14 Track A — lazy compaction: measured mini-matrix delta (2026-12-14)

Charter: `docs/m14-charter-2026-12-14.md` (Track A, targets clause 5).
Owner direction: "compaction as a maintenance routine when the lattice is
idle." Build note: `docs/m14-track-a-lazy-compaction-2026-12-15.md`.
Proofs: `dml_core/tests/test_m14_lazy_compaction.py` (15 tests).

## The declared policy

`compaction_policy` ∈ {`eager`, `lazy`} on the lattice store
(`daystrom_dml/memory_store.py`), plumbed through the M12 runner's closed
flag `--compaction-policy {eager,lazy}` (default `eager` — the sealed
M11/M12/M13 evidence reproduces byte-identically). Fail-closed on any
undeclared value (store setter, `run_policy_matrix`, CLI).

- **eager** (default, byte-unchanged): per-pass ladder compaction.
- **lazy**: verbatim level-0 ingestion with zero write-path summarizer
  calls; compaction fires (a) once per node at its coldness-threshold
  crossing in the aging replay (`aging_threshold`), and (b) in the explicit
  idle-maintenance window (`idle_batch`) the runner invokes between the
  aging replay and the query phase. A compacted gist is never re-compacted.

Every summarizer call is ledger-receipted and attributed to its trigger
(`ingest` | `aging_threshold` | `idle_batch`) with consumer-reported usage
(`usage_known: False` otherwise, never estimated), cross-checked against
the metered lifecycle ledger (`attribution_complete`). The window is
receipted as a lifecycle snapshot (`lifecycle/idle-batch.json`) and the
ordering invariant — every active cold node below the abstraction ceiling
holds a gist before the first query — is probed and recorded in
`lifecycle/compaction.json`; the policy is declared in `launch.json`
(`compaction_policy`). SHA256SUMS covers the new evidence.

## Measured lazy-vs-eager delta on the mini matrix

Lossless echo double (ScriptedSummarizer: 5 input + 2 output tokens per
call, consumer-reported). "Maintenance" = the metered maintenance bucket.

| Workload shape | Policy | Calls (trigger split) | Maintenance tokens | Cold nodes without gists at query time |
|---|---|---|---|---|
| sealed (2 aging passes) | eager | 71 (71 threshold) | 497 (355 in + 142 out) | 0 |
| sealed (2 aging passes) | lazy | 71 (71 threshold, 0 idle) | 497 | 0 |
| trimmed (first pass only) | eager | 31 | 217 | 40 (coverage gap) |
| trimmed (first pass only) | lazy | 71 (31 threshold + 40 idle batch) | 497 | 0 |

**Call-count/token delta, sealed shape: 0 — parity (declared factor 1.0).**
Two structural reasons, both pinned by tests:

1. The matrix's receipted append path makes zero write-path summarizer
   calls under EITHER policy, so lazy's write-path elimination (proven at
   the store level: 0 vs 1 call per ingested event) does not express on
   the matrix's ingest path.
2. The production decay geometry (tau_s=0.1, K=4) decays nodes fast
   enough that every crossing is witnessed with the node one rung below
   the abstraction ceiling: the gist lands at level K (= 4; witness:
   `aging[-1]` = 71 gists, max_level 4) and eager's per-pass ladder
   re-compaction never fires within the horizon. Each node compacts
   exactly once under both policies.

Lazy's declared reductions bind where the geometry expresses them (both
store-level proofs in the suite): the **write path** (0 vs 1 summarizer
call per event) and the **multi-rung ladder** (1 vs 3 calls per node over
three passes at tau_s=0.5 — a declared 3x per-node factor; eager re-compacts
the gist up the ladder, lazy compacts once at the crossing). Whether the
longhaul5 gate-scale geometry expresses the ladder is the gate's
measurement, not tuned here.

**Served evidence: identical.** On the sealed shape, lazy and eager serve
byte-identical evidence per query: all 60 dispatches carry equal
`served_payload_sha256` (consumer-tokenizer metered), and verdicts,
answers, `served_gist` flags, served item ids (serve order), and
supersession rejection are equal per row. The only drift is the
decayed-fidelity floats in the serving-level report — lazy's idle window
decays the lattice to `query_at`; the served ids, levels, and texts are
unchanged. Cold arcs serve gists under both policies (all lattice rows
`valid_cited_final`; every `cold_gist` row `served_gist`), so the M11
gist-correctness instrument shape holds under lazy, and
supersession/conflict behavior (latest-wins, receipted, never consults
summaries) is byte-identical.

**Trimmed shape:** when the aging schedule never witnesses later
crossings, eager leaves 40 cold nodes verbatim at query time (the
coverage gap); lazy's idle-batch window compacts exactly those 40
(31 + 40 = 71 calls, idempotent, none in the query phase —
`idle-batch -> final-pre-close` delta is zero on both buckets). This is
the charter's trade stated plainly: lazy pays compaction in the declared
idle window rather than per event, and never serves a cold arc without a
gist.

## Reproduce

```
python -m pytest dml_core/tests/test_m14_lazy_compaction.py -q   # 15 tests
```

Regression suites (eager byte-preserved): the M12 suites, the M11 suites,
and the m8 transport-native battery all run under the default `eager`
policy unchanged.

## The M11 deterministic instrument under both policies (2026-12-16)

The M11 runner (`scripts/m11_longhaul/runner.py`) now declares
`--compaction-policy {eager,lazy}` (default `eager`; `run(...,
compaction_policy=...)` fails closed on any undeclared value). Under lazy
the runner invokes the idle-batch window (`idle_batch_window`) between the
aging replay and the query phase on both lattice arms, probes the ordering
invariant, and records the compaction evidence block in `summary.json`
(policy, window, invariant, per-trigger attribution cross-checked against
the metered ledger — a divergence fails the run closed). Artifact:
`docs/artifacts/m14-lazy-compaction-m11-instrument-2026-12-16.json`. Proofs:
`dml_core/tests/test_m14_lazy_m11_instrument.py` (8 tests).

**The regression standard holds.** On the full sealed M11 workload (296
events, 40 queries, the same 7-pass aging schedule, deterministic
estimator double): lazy gist correctness **19/20** (14/14 cold gists served
from gists), correction fidelity **18/18** with **18/18** superseded values
rejected, gated verdicts PASS/PASS — identical to eager, with per-row
verdict/answer/supersession identity across all 88 rows. The idle window
compacted the 2 crossings the final pre-query pass never witnessed
(`aging_threshold` 294 + `idle_batch` 2 = 296; ordering invariant holds:
296 cold nodes, 0 without gists); the query phase made zero summarizer
calls.

**Maintenance tokens, measured on the M11 workload:**

| Drive path | Geometry | Eager | Lazy | Factor |
|---|---|---|---|---|
| Instrument (receipted ingest; write bucket an architectural zero under both policies) | production (tau_s=0.1, K=4) | 294 calls / 9,436 est. tokens | 296 / 9,500 (+2 closing the coverage gap) | parity (1.0×) |
| Store-level, write path active (the gate geometry: eager summarizes every event at ingest) | production (tau_s=0.1, K=4) | 590 / 18,936 (296 ingest + 294 aging) | 296 / 9,500 (294 aging + 2 idle) | **1.993×** |
| Store-level, write path active | ladder-expressing (tau_s=0.5, K=4) | 606 / 19,508 | 296 / 9,500 | **2.047×** |

The charter's ≥3.4× target is declared **at gate scale** (longhaul5: 3,406
maintenance tokens/episode eager against the ≤1,000 clause-5 bar). The M11
horizon — 7 aging passes over 42 days — expresses the write-path
elimination in full and the ladder's first rung only; the gate horizon's
many maintenance rounds per node are where the remaining factor binds.
Whether the longhaul5 geometry expresses ≥3.4× is the gate's measurement
(the live-station comparison runs in the integration step), never tuned
here.
