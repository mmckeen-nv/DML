# M13 — Clause-2 read-cost decomposition and served-evidence re-scope (2026-12-14)

**Status: analysis, offline. No experiments run; no gate evidence produced. Every number below is recomputed from retained evidence.**

**Evidence:**
- v5+v2summ replay: `/home/test/dml-debug/m12-analysis-v5-v2summ-20261214/analysis/` (240 episodes, `episodes.jsonl`; scorecard clause 2 ratio 1.003024, FAIL vs ≥ 1.25; clause 5 lifecycle ratio 0.5229)
- Sealed attempt-3: `/home/test/dml-debug/m12-gate-v5-20261204/attempt-3/` (scorecard clause 2 ratio 0.897065; lifecycle ratio 0.7226)
- M11 anchor: `docs/m11-differentiator-result-2026-12-04.md` — deterministic no-policy instrument, **1.92×** cheaper lattice reads (140.3 vs 269.0 mean tokens/answer; split gist 2531 / record 18 / drill-down 1379)

**Question:** why is clause 2 ~1.0 in-loop when M11 measured 1.92×? **Answer: served evidence is 6–10% of what clause 2 meters. The rest is fixed protocol overhead re-paid on every model call, identical across arms. The dilution is structural, not behavioral.**

---

## 1. Decomposition: overhead vs served evidence (replay, 120 episodes/arm)

Clause 2 meters `read_tokens = Σ(input_token_count + output_token_count)` over all model calls of an episode. Decomposing each arm's total input into (a) fixed base (system/protocol prompt + consumer-profile boilerplate + query — measured as the first-call input, mean **1,299 tokens**, min 1,296 / max 1,308, **byte-identical distribution across arms**), (b) conversation-history growth on later calls, (c) served-evidence payload tokens (`read_split.served_tokens`, = gist + record + drill-down over all of the episode's retrieval dispatch records):

| component | lattice | % of input | rag | % of input |
|---|---:|---:|---:|---:|
| fixed base (1,299 × calls) | 336,508 | 77.5% | 335,209 | 76.9% |
| history growth | 70,228 | 16.2% | 57,664 | 13.2% |
| **served evidence** | **27,370** | **6.3%** | **43,094** | **9.9%** |
| (policy output tokens) | 11,401 | — | 10,887 | — |
| **read_tokens (clause 2)** | **445,507** | | **446,854** | |

Ratios (rag/lattice):

| axis | ratio | note |
|---|---:|---|
| read_tokens, clause 2 as written | **1.0030** | reproduces scorecard exactly (1.003024) |
| **served evidence only** | **1.5745** | the counterfactual, §3 |
| overhead (base + history + output) | 0.9656 | lattice pays *more* overhead (drill-down history growth) |
| policy behavior | — | 259 vs 258 model calls; 139 vs 138 retrieve calls; 2.16 vs 2.15 calls/episode |

**Attribution of the 1.92 → 1.003 gap:** essentially 100% overhead dilution, ~0% behavior difference. Call counts, retrieve counts, and the fixed prompt are arm-identical by construction; the served-evidence term (the only term that differs architecturally) carries 6.3–9.9% of the metered total, so a 1.57× served advantage dilutes to 1.003. Lattice's extra history growth (70,228 vs 57,664, driven by `detail_drilldown` multi-retrieval episodes) costs it a further 0.04 of ratio.

**Why 1.57 in-loop vs M11's 1.92:** different instrument and different denominator. M11 measured the memory layer deterministically per answer; in-loop, per *dispatch record* the replay shows rag flood 312.3 served tokens (8.0 items, 39.0 tok/item, requested top_k 10/executed 8) vs lattice gist-first 129.7 (4.7 items, 27.7 tok/item) = **2.41× per dispatch**. But lattice issues 211 dispatch records vs rag's 138 (lineage drill-down fan-out, 72 lattice dispatches are lineage fetches with no requested top_k), netting 1.57 per episode. On the four non-drilldown classes the served ratio is **2.51×** — above M11; the drilldown class alone pulls the episode-level figure to 1.57.

## 2. Per-class breakdown

| family | n/arm | lattice read | rag read | read ratio | lattice served | rag served | served ratio | valid lat/rag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| current_state | 42 | 127,720 | 138,936 | 1.0878 | 5,144 | 12,732 | **2.475** | 37 / 37 |
| cold_gist | 42 | 128,286 | 140,166 | 1.0926 | 5,141 | 12,370 | **2.406** | 42 / 42 |
| detail_drilldown | 18 | 131,095 | 105,753 | **0.8067** | 14,419 | 10,528 | **0.730** | 14 / 0 |
| conflict_preservation | 12 | 37,748 | 41,326 | 1.0948 | 1,528 | 4,608 | **3.016** | 12 / 12 |
| cookbook_transfer | 6 | 20,658 | 20,673 | 1.0007 | 1,138 | 2,856 | **2.510** | 6 / 6 |

- The two 42-episode classes (`current_state`, `cold_gist`) dominate volume (28.7% + 28.8% of lattice read) and show the expected gist-first served advantage (2.4–2.5×) — but only ~1.09 on totals after dilution.
- `detail_drilldown` is the counterweight: lattice spends 29.4% of its entire read total here (vs rag 23.7%) and serves **more** evidence than rag (14,419 vs 10,528; 108 dispatches vs 36) because lineage drill-down fans out. Lattice converts that spend into answers (14/18 valid; rag 0/18 — rag structurally cannot answer superseded-history queries). This class alone moves the totals ratio from ~1.09 to 1.003.
- Note `drilldown_tokens` is `None` on every row of both runs: drill-down payload is not separately metered, it is carried in `served_tokens` of the follow-up dispatch records. The served-only counterfactual therefore already includes drill-down cost.

## 3. Counterfactual: clause 2 scoped to served evidence only

Counting only served-evidence tokens per episode (sum of `read_split.served_tokens` over all dispatch records attributable to the episode; verified: episode `read_split.served_tokens` == sum of retrieval-level served tokens on all 240 rows):

| run | lattice served | rag served | rag/lattice | vs threshold 1.25 |
|---|---:|---:|---:|---|
| v5+v2summ replay | 27,370 | 43,094 | **1.5745** | PASS |
| attempt-3 (sealed) | 30,936 | 43,094 | **1.3930** | PASS |
| replay, non-drilldown classes | 12,951 | 32,566 | 2.5145 | PASS |
| replay, per dispatch record | 129.7/dispatch | 312.3/dispatch | 2.4080 | — |
| M11 deterministic (anchor) | 140.3/answer | 269.0/answer | 1.9173 | — |

Rag's served total is byte-identical across both runs (43,094 — deterministic flood); lattice's varies with policy behavior (30,936 attempt-3 vs 27,370 replay).

**Metering caveat (material for the amendment):** all `read_split` served counts carry `token_counts_estimated: true` — they are harness-side tokenizer estimates, not consumer-reported usage. Clause 2 as written uses consumer-reported counts; a served-evidence clause must either meter served payload tokens with the consumer tokenizer at dispatch time or run with declared-estimate status.

## 4. Lifecycle view (clause 5 ledger) on the served-evidence axis

| ledger | lattice | rag | rag/lattice |
|---|---:|---:|---:|
| replay: policy read (clause 2) | 445,507 | 446,854 | 1.0030 |
| replay: maintenance (888 summarizer calls; 385,246 in + 23,780 out; write bucket = 0) | 409,026 | 0 (architectural) | — |
| replay: **metered lifecycle (clause 5)** | **854,533** | **446,854** | **0.5229** |
| replay: served + maintenance only | 436,396 | 43,094 | 0.0987 |
| attempt-3: maintenance | 120,266 | 0 | — |
| attempt-3: metered lifecycle | 618,395 | 446,854 | 0.7226 |
| attempt-3: served + maintenance only | 151,202 | 43,094 | 0.2850 |

Amortization arithmetic (replay): served-evidence saving is 131.0 tokens/episode; v2-summarizer maintenance is 409,026 tokens → break-even ≈ **3,122 episodes** (attempt-3's v1 summarizer: 120,266 → ≈ 918 episodes; maintenance per ingested event: 461 tokens v2 vs 135 v1). On a 120-query gate the lattice is ~1.9× *more* expensive end-to-end in metered tokens; the read-side advantage only dominates at steady-state volumes far beyond any gate size. This is exactly why the served-evidence re-scope must not become a lifecycle claim: clause 5 stays REPORTED, and the amendment below makes the cross-check explicit.

## 5. Charter amendment draft (M13 amendment — clause-2 re-scope)

> ### Amendment N (2026-12-14, pre-longhaul4): Clause 2 re-scoped to served-evidence read cost
>
> **1. What changes.** Clause 2's metered quantity is re-scoped from *total policy episode tokens* to *served-evidence tokens*. New text:
>
> > **Clause 2 — policy-in-loop served-evidence read-cost advantage.** For each arm and query, `served_read_tokens` is the sum of served-evidence payload tokens over every retrieval dispatch record attributable to that episode (`read_split.served_tokens` = gist + record + drill-down payload), including payloads served to failed and non-final attempts; any episode with unknown served tokens is `None`. The served-evidence advantage is `sum(RAG served_read_tokens over all 120 queries) / sum(lattice served_read_tokens over all 120 queries)`. PASS requires the ratio **≥ 1.25**. All 240 episode totals must be known and all 240 planned rows present; otherwise the ratio is `None` and this clause is FAIL. Policy input overhead (system/protocol prompt, consumer-profile boilerplate, conversation history), policy output tokens, and summarizer write/maintenance tokens are excluded from this clause; overhead remains visible in the secondary read-token report, and write/maintenance tokens remain under Clause 5.
>
> **2. Metering hardening.** Served payload tokens must be metered at dispatch time with the consumer's tokenizer and recorded per dispatch record as `served_token_count` with the served payload digest, replacing the M12-replay's `token_counts_estimated: true` estimates. If per-dispatch metering is not landed before freeze, declared-identity estimates are admissible only with `token_counts_estimated: true` carried through to the scorecard. No zero is inferred from a missing dispatch, missing usage field, absent episode, or harness failure (unchanged fail-closed semantics).
>
> **3. Threshold justification.** The ≥ 1.25 threshold is retained unchanged. Every measurement of the re-scoped axis clears it: replay in-loop 1.574; sealed attempt-3 1.393 (produced by a policy that failed clause 1 at 54/120 — the weakest realistic lower bound); non-drilldown classes 2.51; per-dispatch 2.41; M11's deterministic instrument 1.92. The threshold encodes the architectural claim — gist-first serving must be at least 25% cheaper in evidence tokens than flood serving — not a policy-quality claim, which remains clause 1's job.
>
> **4. Lifecycle cross-check (guard against gaming).** Clause 5 is unchanged and remains REPORTED with no threshold; it cannot rescue or overturn clauses 1–4, and clause 2's re-scope cannot rescue clause 5's economics. The gate report must state, alongside clause 5, the served-evidence saving per episode and the maintenance break-even in episodes (replay values: 131 tokens/episode saved; ≈3,122 episodes to amortize v2-summarizer maintenance). A clause-2 PASS with lifecycle ratio < 1.0 is an expected, reportable outcome at gate scale, not a contradiction.
>
> **5. What does not move.** Clauses 1, 3, 4 and the clause-5 ledger; the verifier, scorer, frozen schema, and consumer identity; the one-shot execution rule; the longhaul4 workload, seed, namespace, and freeze procedure.
>
> **6. One-shot integrity.** This amendment is drafted and must be ratified **before longhaul4's first model dispatch of either backend**. Longhaul4 has never been executed and neither the policy nor the summarizer has been exposed to it; the re-scope is justified entirely from already-retained evidence (M12 attempt-3, sealed 2026-12-12; the v5+v2summ analysis replay of longhaul3, a set already burned for training under M13 step 1; M11's deterministic instrument). Ratifying before the first dispatch preserves the one-shot discipline — the metric is fixed before any outcome it would judge exists. Ratifying it after observing a longhaul4 clause-2 result would be post-hoc and is explicitly prohibited.

## Appendix — reproduction

All figures recomputed from `episodes.jsonl` (240 rows/run) with per-episode sums of `calls[].input_token_count`/`output_token_count` and `retrievals[].read_split`; episode `read_tokens` == input + output on 240/240 rows; episode `served_tokens` == Σ retrieval served tokens on 240/240 rows; scorecard ratios reproduced to 6 decimals (1.003024, 0.897065). Clause-5 figures from `lifecycle/economics.json` of each run. Analysis workspace: `~/.hermes/cache/scratch/m13/` (copies of both episode files).
