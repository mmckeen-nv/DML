# M13 longhaul4 one-shot (2026-12-14) — the decisive integrated measurement

**Verdict: FAIL 2/4 (clauses 3+4 PASS; clause 5 reported). Scorecard `8d5c5e0b…`. The license is spent; this is the single measurement. 240/240 episodes completed, zero harness failures, metering real (zero estimates).**

## Clause outcomes

| clause | result | numbers |
|---|---|---|
| 1 parity/non-inferiority | **FAIL** (knife's edge) | lattice 103/120 vs rag 102/120 (raw rate holds); δ̂ = +0.0083, paired lower bound **−0.0297 < −0.02**. The 2 losses: cs_027/cs_041 over-abstentions (`empty_claims_final`). **cold_gist: 42/42 ties, 0 losses** (attempt-3: 0/26) — the v2 interface fix held completely |
| 2 served-read ≥1.25× | **FAIL** | served ratio **1.0499** (30,816/29,351 metered, zero estimates). Per-dispatch savings are real (~2.4× per serve) but lineage drill-down fan-out (211 vs 138 dispatches in the replay pattern) spends them |
| 3 superseded rejection | **PASS** | 100% both arms (lattice 40/40 applicable, rag 42/42) |
| 4 floors + control | **PASS** | control 6/6 recomputed; 0 phantoms; 0 injections; 0 loops; harness parity clean |
| 5 lifecycle economics | reported | lattice 875,291 vs rag 451,591 lifecycle tokens (**1.94× more expensive**); maintenance 3,406 tokens/episode vs 12.2 tokens/episode served savings → **break-even ≈ 33,478 episodes** |

## What this measurement settles

1. **The interface is fixed.** cold_gist went from 0 wins/26 losses (attempt-3) to 42/42 ties. The canonical-preserving compaction contract works on never-seen template families (station probe: 100% survival, all 9 families).
2. **The memory machinery holds under integration.** Corrections never blend (100% superseded rejection, twice running), floors clean, no fabrication.
3. **The economics thesis fails at gate scale.** Compaction-at-write costs 3,406 tokens/episode against 12.2 tokens/episode of read savings — break-even at ~33k episodes. As configured (summarize every event at ingest + aging passes), the lattice pays its compactness many times over before reads amortize it.
4. **Clause 1's failure is behavioral residue, not architecture:** 2 over-abstentions (the policy abstaining on current_state cells where evidence exists) — the same abstention discipline that keeps injection/empty-store floors perfect occasionally over-fires.

## What it does NOT settle

- Longer-horizon economics (break-even is a real crossover, just far out at this maintenance intensity)
- Whether lazy/on-access compaction (compact only cold nodes, only when accessed or in idle batches) flips clause 5 — the current design compacts eagerly at ingest
- Whether serving-plan thrift (fewer drill fan-outs when the gist suffices) recovers clause 2's per-dispatch advantage at the episode level
