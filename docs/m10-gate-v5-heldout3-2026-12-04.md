# M10 DECISIVE gate — v5 adapter on heldout3 (2026-12-04)

**Verdict: M10 CLOSES AS A MEASURED BOUNDARY — quality clause PASS decisively; parity clause FAIL. Evidence retained; no re-runs; the adapter-patching loop is done.**

## Campaign (heldout3 `07bbd3ed…` — fresh pools AND templates, never trained against; 576 episodes, zero harness failures; v5 adapter `af23908a…`)

| clause | number | verdict |
|---|---|---|
| 1. dml_memory valid ≥ 60% | **108/144 = 75.0%** | **PASS** |
| 2. paired lower bound ≥ 0 (inflated rule, family-stratified) | wins 6 / losses 14 / ties 124; δ̂ = **−0.0556**, lower **−0.1155** | **FAIL** |
| 3. floors (context_inline 0 valid + 75.7% abstain; no_memory 144/144; 0 harness failures) | | PASS |
| first-query identity | 144/144 | PASS |

Per-family (dml/rag): changing_facts 12/12 · conflicts 12/12 · **dependent_lookups 22/29** · corrections 16/15 · scopes 24/24 · adverse 22/24.

## What this means

- **The quality cure is proven**: 21.5% → 75.0% valid on a never-seen, fully-winnable set. The qualified policy drives the DML surface well. (M9's "not broken" floor is far behind.)
- **dependent_lookups lifted off zero** (22/48 dml) on the fresh set — the winnability repair + v5's chain class worked — but RAG outperformed there (29/48), and that one family (1/3 of the weight) carries the entire parity gap. Everywhere else: tied or DML ahead.
- **Parity with the naive-RAG baseline is NOT established.** The fair comparison says the receipted store currently loses the dependent-lookup family to vector search. Per the 2026-12-04 architecture review, these campaigns measured the receipted current-view path — the lattice differentiators (compaction, gist, lineage) were not in the loop. The parity question reopens properly under M11's differentiator gate, where the repaired lattice actually engages.

Evidence: `/home/test/dml-debug/m10-campaign-v5-heldout3-20261204/` (sha256-pinned). Trajectory retained: v4.1 41.0% → v5 63.9% (burned set) → v6.1 51.4% (interference, root-caused) → **v5 75.0% (fresh set)**.
