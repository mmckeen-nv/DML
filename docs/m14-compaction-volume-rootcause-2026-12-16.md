# M14 clause-5 root cause — compaction volume is event-driven and template-dominated (2026-12-16)

Offline analysis; no gate runs. Evidence: longhaul5 gate attempt-1
(`/home/test/dml-debug/m14-gate-longhaul5-20261215/attempt-1/`, lazy policy,
summarizer v3) vs longhaul4 gate attempt-1
(`/home/test/dml-debug/m13-gate-longhaul4-20261214/attempt-1/`, eager policy,
summarizer v2), both pulled from 133. Repo HEAD `fc9dcfe`.

**Headline:** the lazy policy did not fail clause 5 — the measurement was
confounded. Both policies issued exactly **888 summarizer calls** (one per
node, 100% attributed to `aging_threshold`; idle-batch 0, ingest 0,
access-merge nonexistent). The entire 7,554 vs 3,406 tok/episode delta is the
summarizer **template v2→v3 swap** (+2,322 prompt chars ≈ +559 input
tokens/call × 888 calls ≈ +498k tokens = the observed +497,773). Compaction
volume is proportional to *events × per-call prompt overhead*, and at this
workload ~59% of the compacted nodes are never read. Neither policy lever
(aging vs idle window) moved volume because compaction fires on decay
crossings, not on access.

## 1. Per-trigger decomposition (Q1)

From `lifecycle/compaction.json` (lh5 trigger attribution) and the
`lifecycle/economics.json` per-stage maintenance deltas (both legs):

| Stage | LH5 lazy calls | LH5 in/out tok | LH4 eager calls | LH4 in/out tok |
|---|---|---|---|---|
| ingest (write path) | 0 | 0 / 0 | 0 | 0 / 0 |
| aging-000→001 | 242 | 240,076 / 6,788 | 252 | 108,920 / 6,356 |
| aging-001→002 | 208 | 206,118 / 5,599 | 203 | 87,910 / 5,289 |
| aging-002→003 | 72 | 71,450 / 2,007 | 64 | 27,767 / 1,719 |
| aging-003→004 | 72 | 71,466 / 2,052 | 70 | 30,428 / 1,932 |
| aging-004→005 | 68 | 67,648 / 2,083 | 83 | 36,221 / 2,398 |
| aging-005→006 | 62 | 61,677 / 1,903 | 56 | 24,390 / 1,590 |
| aging-006→007 | 73 | 72,633 / 2,224 | 56 | 24,387 / 1,606 |
| aging-007→008 | 52 | 51,665 / 1,483 | 68 | 29,588 / 1,922 |
| aging-008→009 | 39 | 38,606 / 1,010 | 36 | 15,472 / 820 |
| idle_batch | 0 | 0 / 0 | — (no window) | — |
| **Total** | **888** | **881,339 / 25,149** | **888** | **385,083 / 23,632** |

- **Which nodes:** all 888, exactly once each. Per-step gist increments equal
  per-step call counts in both legs (e.g. lh4: 252→455→519→…→888), so no gist
  is ever re-compacted even under eager. Mechanism: `_apply_decay` derives
  `level = min(K, int((1−fidelity)·K))`, so a node is already level ≥3 when it
  crosses `tau_s`; its gist is born at level 4 = K and is exempt from
  `_abstract_low_fidelity` (`level >= K`). Eager's ladder re-compaction never
  engages at this gate geometry.
- **No access-triggered merges exist:** the trigger enum is
  `ingest | aging_threshold | idle_batch` (`memory_store.py`), and the
  workload carries `no_merge: true` on every record, so the merge path
  (`_try_merge`, the only access-adjacent compaction) never fires. The
  charter's trigger (a) "access-driven promotion/merge" has no instrumented
  existence in this gate.
- **Per-call cost:** lh5 992.5 in / 28.3 out; lh4 433.7 in / 26.6 out.
  Record text averages 81.7 chars ≈ 20 tokens. Implied template overhead:
  **v3 ≈ 973 tok/call, v2 ≈ 414 tok/call** — i.e. ~95% of every lazy
  compaction call is prompt template on a ~20-token payload.
- The lazy design wins (zero write-path calls, no re-compaction, idle batch)
  all fired but were worth zero here: eager also made zero write-path calls
  (records ingest with short verbatim texts), re-compaction never engaged for
  either policy, and the aging replay witnessed every crossing so the idle
  batch had an empty cold set (`idle_batch_window.compacted: 0`).

## 2. Never-read fraction (Q2)

Access = a level-0 node served in any lattice-arm dispatch, as a verbatim
record, a served gist's lineage source (`serving.items[].source_ids`,
episode- and retrieval-level), or a co-served lineage source.

| Leg | Accessed | Never read |
|---|---|---|
| LH5 lazy | 365 / 888 (41.1%) | **523 (58.9%)** |
| LH4 eager | 391 / 888 (44.0%) | 497 (56.0%) |

Per-family access rate (lh5): tender-swell 100%, staff-swell 100%,
loose-note 100%, harbor-flame 61%, granary-margin 47%, granary-allotment 28%,
harbor-margin 29%, smokehouse-roster 25%, harbor-watch 17%.

**Access-gated compaction projection** (compact only accessed nodes /
lineage-sources of served gists, v3 template, per-call 1,020.8 tok):
365 calls → 372,592 tok → **3,105 tok/ep (FAIL vs 1,000)**, break-even
9,373 ep (FAIL vs 1,200). Access-gating alone removes 59% of volume but
cannot pass clause 5 while each call costs ~1,021 tokens — the per-call
template overhead is the binding term, not the call count.

## 3. Correctness constraint — verbatim-until-accessed (Q3)

Cold_gist serves today are answered from gists; if cold nodes are never
compacted until accessed, those serves return the verbatim level-0 records.
The verbatim record is the canonical source itself (every one of the 888
records is a single sentence, ≤169 chars, 0 multi-sentence), so citation
checking and supersession semantics are unaffected — verbatim is an
information superset of its gist. The cost is served tokens:

- Served gist text: 13.2 tok/item metered (lh5 lattice, 970 items).
- Verbatim equivalent: ~19.6 tok/item (text-only calibration) to ~38.9
  tok/item (RAG record-envelope calibration; RAG serves 1,104 records at
  38.9 tok/item all-in).
- Projected lattice served: 24,528 → ~30,500–48,500 → clause-2 ratio
  29,298/lattice = **0.60–0.96 (FAIL; observed 1.19, threshold 1.25)**.
- Clause 5: zero compactions → **0 tok/ep, break-even 0 (PASS)**.

Verbatim-until-accessed trades a clause-5 pass for a deeper clause-2 failure.
A hybrid (first access serves verbatim, then compact-on-access) costs only
~365 verbatim first-serves (+~2.3k served tokens, ratio ≈ 1.09) but reinstates
maintenance for the accessed set (§2: 3,105 tok/ep at v3 cost). Clause 2 is
already failing (1.19 < 1.25) on its own axis — the Track-B serving-thrift
problem — and no compaction-side option fixes it; the options below are
evaluated on clause 5 only.

## 4. Cheaper compaction axis — what the model call buys (Q4)

Each call spends ~973 (v3) template + ~20 text tokens in, ~28 out, to produce
a gist of a **single-sentence, already-canonical record**. Workload
composition:

- 456 / 888 (51.4%) match the strict canonical fact forms
  (`is / remains / stands as / stands at <value>.`).
- 432 / 888 (48.6%) are single-sentence "X stacked N brined sacks along rack
  K." records (harbor-margin / granary-margin families) — non-canonical under
  the v3 verb inventory but still one short fact sentence; a deterministic
  pass-through or trivially extended extractor covers them.
- 264 records are `memory_state: superseded` (supersession chains) —
  mechanically derivable gists (latest-wins is receipted and never consults
  summaries).
- 0 multi-sentence records; 0 merge consolidations (no_merge). True
  abstraction — the thing a model is needed for — occurs **nowhere** in this
  gate.

The model call buys canonical-form *insurance* (v3 exists because a probe
caught v2 normalizing the smokehouse `remains` form). A deterministic
extractive compactor — copy the canonical statement (or the whole sentence
for single-sentence records), keep the record label — buys the same
correctness at zero model tokens for 100% of this workload, with model
escalation reserved for multi-sentence / non-extractable / merge-consolidated
sources (0% here).

## 5. M15 recommendation (Q5)

**Minimal scheduler change: access-gated compaction + extractive-first
compactor.** Concretely:

1. **Gate compaction on reads, not just decay.** The aging ladder stops
  issuing model compaction for nodes with no observed access; a cold
  uncompacted node serves verbatim (correctness-safe, §3) and is compacted on
  first access or when it becomes a lineage source of a served gist. The
  idle-batch window drops its whole-cold-set sweep (or runs it
  extractive-only). This removes the 59% never-read volume and is the only
  lever that makes break-even attainable (see D below).
2. **Extractive-first compactor.** Single-sentence/canonical sources compact
  deterministically (zero model call); the model is reserved for sources the
  extractor declines. Ledger keeps per-trigger attribution and gains a
  `compactor: extractive|model` field so the split stays auditable.
3. Keep the ordering invariant re-stated as "every cold arc holds a gist **or
  its verbatim record** before its queries run" — verbatim satisfies the
  serving contract already (cached_summary text fallback).

**Projected clause 5 vs chartered thresholds (maintenance ≤ 1,000 tok/ep,
break-even ≤ 1,200 ep; served savings 39.75 tok/ep observed):**

| Option | Calls × per-call | Maintenance | tok/ep | Break-even | Verdict |
|---|---|---|---|---|---|
| Observed lazy + v3 (lh5) | 888 × 1,021 | 906,488 | 7,554 | 22,805 | FAIL |
| Observed eager + v2 (lh4) | 888 × 460 | 408,715 | 3,406 | 33,478 | FAIL |
| A. Access-gate only, v3 | 365 × 1,021 | 372,592 | 3,105 | 9,373 | FAIL |
| A2. Access-gate, v2 template | 365 × 460 | 168,010 | 1,400 | 4,227 | FAIL |
| A3. Access-gate, minimal template (~90 tok) | 365 × 90 | 32,814 | 273 | 825 | **PASS** |
| B. Extractive-all (this workload), compact-all | 0 model | ~0 | ~0 | 0 | **PASS** |
| B2. Extractive canonical-only + model rest, v3 | 432 × 1,021 | 440,986 | 3,675 | 11,094 | FAIL |
| C. **Access-gate + extractive-all** (recommended) | 0 model | ~0 | ~0 | 0 | **PASS** |
| C2. Access-gate + extractive canonical-only, model rest, v3 | 178 × 1,021 | 181,702 | 1,514 | 4,571 | FAIL |
| C3. C2 with minimal template | 178 × 90 | 16,002 | 133 | 403 | **PASS** |
| D. Minimal template only, compact-all | 888 × 90 | 79,831 | 665 | 2,008 | FAIL break-even |

Structural reading: with unconditional compact-all, break-even ≤ 1,200
requires per-call cost ≤ 54 tokens (888 calls × 54 / 39.75) — impossible for
any model call at a 20-token payload, so **break-even forces access-gating**
independent of the compactor choice. Access-gating + an extractive compactor
(C) passes both thresholds with zero model maintenance at this workload and
keeps the model path for genuinely abstractive cases; C3 shows the pass
survives even if only the strict-canonical half of the records extracts and
the rest escalate to a model on a slim template. Template slimming alone (D)
cannot pass break-even; v3's 973-token template on 20-token payloads should
be treated as a defect regardless (the v3 correctness fix — enumerated
canonical verbs — does not require three worked examples in every call).

**Caveats:** projections assume the lh5 access trace and served-savings rate
(39.75 tok/ep) hold at M15 geometry; extractive gists serve at parity with
model gists (13.2 tok/item metered) since the extraction reproduces the
canonical statement the serving path already meters. Clause 2 (1.19 < 1.25)
remains a separate, serving-side failure untouched by every option above.
