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
