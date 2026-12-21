# M15 Track B — access-gated idle-batch compaction (2026-12-16)

Charter: `docs/m15-charter-2026-12-16.md` (Track B). Root cause:
`docs/m14-compaction-volume-rootcause-2026-12-16.md` (58.9% of compacted
nodes never read; access-gating alone projected 3,105 tok/ep). Worktree
branch `m15-accessgate` off HEAD `9e88704`. No gate runs; the M11
deterministic instrument and the M12 mini-workload matrix are the
measurement surfaces.

## What was built

**The gate.** The lazy scheduler's compaction is now declarable as
access-gated (`store.access_gated_compaction = True`; fail-closed unless the
policy is `lazy`). The gate binds in `_abstract_low_fidelity` — the single
compaction path behind BOTH the aging-ladder passes (`aging_threshold`) and
the idle-batch window (`idle_batch`): a cold node's compaction requires (a)
decay-derived candidacy (`fidelity < tau_s`, `level < K`, never compacted)
AND (b) authorization by a receipted read access. A gated node stays
verbatim and is reconsidered at every later pass/window.

**The access set comes only from receipted dispatch records, never
heuristics.** The store owns an access journal
(`record_dispatch_access(item_ids, via=...)`, fail-closed on undeclared
`via`, non-integer, or unknown ids) fed at exactly three receipt points:

- `served` — the adapter's `_retrieve_context_owned` receipts the served
  set of every retrieval dispatch (the same set the F3 serving-level report
  declares), covering primary dispatches and quarantined-history drill
  passes;
- `co_served` — the M12 runner's gist-first-v2 co-serve append receipts the
  co-served lineage source it added to the dispatch;
- `lineage_drilldown` — the store's F3 `lineage_drilldown` receipts the
  drilled node itself (a drill is a read of the node's derivation).

The journal closes over lineage: every source of an accessed gist counts as
accessed (a served gist authorizes compacting the sources it stands for).
Every abstraction pass declares its outcome
(`store.compaction_gate_outcome()`: `compacted_ids` + `gated_ids`); the
runners' `idle_batch_window` report and per-aging-pass dicts declare gated
vs compacted counts when gating is on.

**Ordering invariant, restated** (root cause recommendation 3): "every cold
arc holds a gist OR its verbatim record before its queries run." The probe
(`_cold_gist_ordering(store, access_gated=True)`) declares
`cold_serving_verbatim` and counts a violation only when a cold node can
serve NEITHER gist nor verbatim text. One correction to the legacy probe
semantics the gated schedule exposed: the `level < K` exemption presumes
compaction happened ("abstraction complete"); a never-compacted node decays
PAST the ceiling verbatim, so the gated probe drops the ceiling condition
and covers every cold node at any level. Ungated probe output is
byte-unchanged.

**Fail-closed serve of pending-compaction nodes** is the existing store
behavior and unchanged: a lazy node with no `meta.summary` serves its
verbatim text through the `cached_summary` fallback. Retrieval itself never
compacts (zero query-phase summarizer calls; the ordering invariant "no
maintenance in the query phase" holds).

## The honest rule for the sealed gate workloads (the charter's open question)

The root cause left open: under access-gating, is there a gist to serve for
a cold arc that was never accessed? The tempting fix — the pre-query idle
window compacts the cold arcs the query phase WILL need — is leakage: the
runner knows the sealed query schedule's targets, and using them to
pre-compact puts query knowledge into the maintenance gate. Rejected.

The implemented rule: **decay derives candidacy; receipted reads derive
authorization; the window compacts the intersection.** At the sealed
M11/M12/longhaul geometry — ingest, aging replay, ONE idle window, then the
query phase — no retrieval dispatch has run when the window executes, so
the honest window compacts NOTHING and every cold arc serves verbatim. This
is not a bug in the gate; it is what "reads drive compaction" means for a
single-shot workload. The root cause's option-A projection (365 calls →
3,105 tok/ep) assumed the query-phase-accessed nodes eventually compact;
under the sealed geometry they never do within the measured run — compacting
on first read would violate the no-maintenance-in-query-phase invariant, and
no post-query idle window exists. That assumption holds only in a
multi-episode deployment where reads precede later idle windows.

A design note the gate exposes: candidacy keeps the store's `level >= K`
ceiling exemption, so a node never accessed before decaying to level K stays
verbatim permanently (it would never have been a compaction candidate again
even ungated). At the gate geometry nodes cross `tau_s` already at
level 3 < K, so one idle window after a first access still compacts them.

## M11 regression under the gated schedule (measured, sealed workload seed
20261205; 296 events, 40 queries, 7 aging passes; estimator-derived tokens)

| Instrument | Ungated lazy (M14 standard) | Gated lazy (this work) |
|---|---|---|
| Summarizer calls | 296 (294 aging + 2 idle) | **0** (all crossings gated) |
| Maintenance estimator tokens | 9,500 | **0** |
| Per-pass gated counts | — | 0/123/157/196/102/90/90; window: gated 84, compacted 0 |
| Ordering invariant | 296 cold, 0 without gist, holds | 296 cold, **296 verbatim-serving**, holds (restated) |
| gist_correctness | 19/20 (14/14 served from gist) | **19/20 (0/14 served from gist — no gists exist)** |
| correction_fidelity | 18/18, superseded 18/18 | 18/18, superseded 18/18 |
| read_cost (lattice vs RAG mean) | PASS, 140.775 vs 269.025 (ratio 1.911) | PASS, 121.25 vs 269.025 (ratio 2.2188) |
| lattice gist/record/drilldown tokens | 2,549 / 0 / 1,397 | 0 / 2,548 / 619 |
| Gated verdicts | PASS/PASS, overall PASS | PASS/PASS, overall PASS |

The gist-serving instrument moved exactly as the charter warned it would:
gating changes which gists exist (none), so `cold_gist_served_from_gist` is
0/14 — with ANSWER correctness unchanged (verbatim records are an
information superset of their gists; citation and supersession semantics
unaffected).

**Per-row diffs vs ungated lazy (all 88 rows):** zero verdict, answer, or
superseded-rejection diffs. 42 lattice rows (40 primary + 2 cookbook
ablation) differ only in the serving envelope (`served_gist` true→false) and
served-token accounting; RAG and degraded arms are byte-identical in serving
evidence. Served-token changes are small and MIXED in sign (e.g. cs_08
116→105, cp_01 107→122, dd_* drilldown 230→103) because the echo double
makes gist text identical to verbatim text; the drilldown total halves
(1,397→619) because no served gists means no F3 lineage-resolution reads.

## Clause-2/5 projection consequences of the honest rule

**Clause 5 (maintenance ≤ 1,000 tok/ep, break-even ≤ 1,200 ep):** at the
sealed single-window geometry the gated scheduler realizes ZERO maintenance
— the M11 measurement above, and the longhaul gate runners share the same
phase structure (ingest → aging → one idle window → queries), so the
longhaul6 gate would measure 0 maintenance tok/episode, break-even 0.
PASS — trivially, and honestly: the sealed workloads contain no reads for
the gate to authorize from. The projection caveat is the flip side: a real
deployment with interleaved reads and idle windows WOULD compact the
accessed set, and at the root cause's v3 per-call cost (≈1,021 tok) that is
the 3,105 tok/ep FAILURE — which is why Track A's extractive tier (zero
model calls) is the load-bearing half of the combined design. Under this
track alone at this geometry there are zero compaction calls for the
extractive tier to absorb.

**Clause 2 (served_read_tokens ≥ 1.25):** verbatim-cold serves break the
gate-geometry projection — stated plainly, not tuned. The M11 instrument
cannot express it: its echo-summarizer double makes gist text byte-identical
to verbatim text, so served payload tokens are unchanged and the instrument
ratio even improves (1.911→2.2188) on the drilldown fan-out saving — an
echo-double artifact. At gate geometry the served-token math is the root
cause's §3 calibration: gist-served 13.2 tok/item vs verbatim 19.6
(text-only) to 38.9 (record-envelope) tok/item; lattice served 24,528 →
~30,500–48,500 → clause-2 ratio **0.60–0.96 (FAIL)** against the 1.25 bar —
worse than the observed ungated 1.1945, itself already failing. Track B as
chartered does not fix clause 2; under the honest rule it deepens the
served-side residual at gate geometry, and the charter's combined
"access-gating + extractive passes clause 5" projection survives only
because clause 5 maintenance is zero either way. The clause-2 path runs
through Track C's serving trim (and the longhaul6 gate's actual geometry),
never through compaction policy.

## Fail-closed surface

- Store: `access_gated_compaction` setter rejects the eager policy;
  `record_dispatch_access` rejects undeclared `via`, non-integer ids, and
  ids no node carries.
- Runners: M11 `run()`/`--compaction-access-gated` and M12
  `run_policy_matrix()`/`--compaction-access-gated` reject gating without
  `lazy` (RunnerError / exit 2); the M12 dry-run policy report and launch
  record declare `compaction_access_gated`.
- Defaults unchanged: ungated eager and ungated lazy are byte-unchanged (the
  M14 instrument's eager byte-identity test and the full M14/M11/M12 suites
  pass unmodified).

## Proofs

`dml_core/tests/test_m15_access_gating.py` (16 tests): fail-closed
declaration and journal; gated aging/idle-batch compact exactly the accessed
set with declared gated-vs-compacted outcomes; lineage closure over gist
sources; drill receipts; the restated ordering probe; fail-closed verbatim
serves with zero query-phase maintenance; the M12 mini-workload matrix under
gating (0 calls, 71 gated at the window, verdict identity vs ungated lazy);
the full sealed M11 instrument under gating (every number in the table
above, pinned). One test-double update:
`test_m12_longhaul_runner.py`'s `_ThriftAdapter` store double gains the
no-op `record_dispatch_access` seam it now models.

Known boundary: the access journal is in-memory (not persisted across store
load); persistence is a follow-up if a deployment needs the journal to
survive restart.
