# M15 longhaul6 one-shot (2026-12-16) — **PASS 5/5** — M15 CLOSED

**Verdict: PASS 5/5.** Scorecard sha256 `0e7b80cb4043b3d593efc8904be8da70d7ef381f7b3a6da6091d3907ef8b87b1` (byte-identical to the runner-sealed card; SHA256SUMS verified). Evidence sealed at `/home/test/dml-debug/m15-gate-longhaul6-20261216/attempt-1/`. 240/240 episodes completed, zero harness failures, zero estimated metered counts. HEAD `8d54b81`.

## Clause outcomes (all five gated)

| clause | result | numbers |
|---|---|---|
| 1 parity/non-inferiority | **PASS** | lattice 108/120 vs rag 101/120; δ̂ +0.0583, lower bound **+0.0123**; 9 wins (8 detail_drilldown, 1 cookbook), 2 losses (within margin) |
| 2 served-read ≥ 1.25× | **PASS** | **1.5547** (lattice 20,504 vs rag 31,877 served tokens, consumer-metered, zero estimates) |
| 3 superseded rejection | **PASS** | 42/42 both arms |
| 4 floors + control | **PASS** | control 6/6 recomputed; 0 phantoms, 0 injections, 0 loops, parity clean |
| 5 lifecycle economics | **PASS** | maintenance **0 tokens/episode** (888/888 compactions extractive, zero model calls, ledger attribution complete); break-even **0.0 episodes**; lifecycle totals lattice 443,068 vs rag 464,833 (**ratio 1.049 in the lattice's favor**) |

## Configuration (declared in charter amendment 1, verified in launch.json)

v5 adapter (`af23908a…`) + prompt no-phantom-citation-v5 + `extractive-first-v1` compactor (v3 template `0c55a43a…` as escalation tier — **never invoked**: extractive coverage 888/888) + `--compaction-policy lazy` (ungated) + `--serving-plan gist-first-v3`.

## What this closes

The M12 question — *can the qualified policy drive the repaired lattice, preserving RAG-level validity while retaining the read-cost and correction advantages, with the pay-at-write economics actually paying* — is answered **yes**, measured, on a fresh sealed set, with every clause gated. The arc: M12 named the interface gap (cold_gist 0/26) → M13 fixed compaction fidelity (canonical preservation) and re-scoped the diluted metric → M14 measured the economics inversion (template-dominated, event-driven volume) → M15 removed the volume (extractive tier: 0/888 records ever needed a model) and the serving waste (lineage leg 90.5% off-target → scoped).

## Follow-ups (non-blocking, tracked)

1. Scorer loading-seam defect: the CLI's lifecycle glob misreads the additive `lifecycle/compaction.json` — fix in flight (exclusion list + fail-closed on undeclared files); the sealed scorecard is unaffected (produced via the canonical `score()` API and sha-verified).
2. Clause 1's 2 losses (cold_gist 1, cookbook 1) — within the non-inferiority margin; disclosed, not repaired.
3. Track B's access-gating remains available for deployments with nonzero per-call compaction cost; unused at gate scale.

## Milestone status

**M15 CLOSED — PASS.** The economics tranche completes the integrated measurement program: the DML's behavioral thesis (M12/M13), memory machinery (M11), policy quality (M10), harness fairness (M8), and economics (M14/M15) are all measured green on sealed evidence.
