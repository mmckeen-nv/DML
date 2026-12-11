# M11 differentiator gate — first execution (2026-12-04)

**Verdict: PASS.** The lattice, finally measured *as a lattice* (compaction on, sim-time aging, gist-first retrieval), wins the mission's own game. Runner: `scripts/m11_longhaul/runner.py` (34de72d); workload `m11_longhaul` (post-fix digest `538412c3…`); evidence retained in the runner's answers.jsonl/summary.json format; two runs byte-identical.

| measurement | lattice | RAG | verdict |
|---|---|---|---|
| read_cost (mean tokens/answer) | **140.3** (gist 2531 / record 18 / drill-down 1379 split) | 269.0 | **PASS — 1.92× cheaper reads** |
| correction_fidelity (18 queries) | 18/18 latest-correction, 18/18 superseded rejected | 18/18 | **PASS — no regression** |
| gist_correctness (20) | **19/20** (14/14 cold gists served from gists) | 14/20 | EXPLORATORY (RAG can't answer aged history structurally) |
| cookbook_transfer | **2/2 with memory vs 0/2 without** | — | EXPLORATORY (n=2) |
| fallback (6) | 5/6 via RAG drill-down | 0/6 | EXPLORATORY |

## Honest caveats (all retained)

1. **Write-side cost unmeasured**: 294 metered summarizer calls with usage unknown → recorded `None`, never zero-filled. The 1.92× read win is real; full lifecycle economics need the write side metered (the compaction-paid-at-write claim is only half-measured).
2. The generator's chain-stamping defect was found and fixed (forked all 40 correction chains); digests changed to `538412c3…` — the workload must be regenerated wherever re-executed.
3. This instrument is deterministic (retrieval + truth matching, no policy model) — it measures the MEMORY, which is the point. The qualified policy's ability to drive the repaired lattice is the M10×M11 cross gate, not yet run.
4. The three misses are retained: one cold-config top-k cut, one degraded-archive top-4 cut, RAG structurally 0/6 on superseded history.

## Addendum (2026-12-11): caveat 1 resolved — write side metered

The M11 runner (`m11-longhaul-runner-v2`) now wires the lattice arm's compaction/aging summarizer through the M12 metering machinery and re-ran the sealed workload (regenerated post-`538412c3…` fix; the five measurements reproduce exactly: read 140.325/269.025, fidelity 18/18, gist 19/20, cookbook +2/2, fallback 5/6, answers byte-identical to the pre-wiring run).

**Honest accounting, two views kept strictly separate** (M12 contract: an estimator recount is never presented as consumer usage):

- **Consumer-reported (M12 `lifecycle-cost-ledger-v1` snapshot):** write bucket — 0 calls, exact architectural zero (receipted `no_merge` ingestion does no write-time compaction; the compaction under measurement is the aging ladder). Maintenance bucket — **294 calls**, all from aging/abstraction, 0 failures; token totals remain `None` because `DummySummarizer` issues no consumer usage report. Query phase: 0 calls (no read-time summarization).
- **Estimator-derived, method declared** (`utils.estimate_tokens`, the same estimator as the read side, `token_counts_estimated: true`): maintenance **4718 input + 4718 output = 9,436 tokens** over the 294 calls (input ≈ output because the local lexical summarizer rarely truncates at 128 chars — the cost shape, not a consumer usage claim).

**Net lifecycle ledger (estimator-derived totals, this 40-query horizon):** lattice read 5,613 in + 457 out, write+maintenance 9,436 → **15,506 tokens**; RAG read 10,761 in + 473 out, write+maintenance architectural zero → **11,234 tokens**. The lattice's full lifecycle is **1.38× more expensive than RAG within this single horizon**: the one-time 9,436-token compaction is repaid at 129.1 tokens saved per read query of this mix, i.e. crossover at ≈73 read queries — the 40-query battery has not yet amortized the write side. The read win is real; the lifecycle claim is now measured, and it is a read-volume claim.
