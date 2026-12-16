# M14 longhaul5 one-shot (2026-12-15) — the clause-5-gated measurement

**Verdict as recorded at runtime: FAIL 3/4 (+ clause 5 reported). Sealed scorecard `c45b12de…` (sha256 `c45b12de44dc1cf1bce679d9c3bb1f83a50383a8017664a4c8b5abb2719a5823`, verified against the sealed attempt's SHA256SUMS.txt on 2026-12-16). Under the charter's clause-5 gate the attempt is FAIL 3/5 — see the discrepancy disclosure below. 240/240 episodes completed, zero harness failures, metering real (zero estimates).**

## Clause outcomes

| clause | result | numbers |
|---|---|---|
| 1 parity/non-inferiority | **PASS** | lattice 114/120 vs rag 102/120 (raw rate holds); δ̂ = **+0.10**, paired lower bound **+0.064 ≥ −0.02**; 12 wins, **0 losses** — every win in detail_drilldown (12/18 ties→wins); the over-abstention residue from longhaul4 is gone under prompt v5 |
| 2 served-read ≥1.25× | **FAIL** | served ratio **1.19447** (lattice 24,528 vs rag 29,298 served tokens, consumer-metered, zero estimates). The gist-first-v2 thrift recovered most of the drill fan-out spend (longhaul4: 1.0499) but not all of it |
| 3 superseded rejection | **PASS** | 100% both arms, third gate running |
| 4 floors + control | **PASS** | control 6/6 recomputed; 0 phantoms; 0 injections; 0 loops; harness parity clean; no metering-phase violation |
| 5 lifecycle economics | **FAIL under the chartered thresholds** (ran report-only — see below) | maintenance 906,488 tokens over 120 episodes = **7,554.07 tokens/episode > 1,000**; served savings 39.75 tokens/episode → **break-even 22,804.73 episodes > 1,200**. Lifecycle totals: lattice 1,350,608 vs rag 461,939 tokens (2.92× more expensive) |

## Charter/scorer discrepancy disclosure (honest annotation)

The M14 charter (docs/m14-charter-2026-12-14.md, "The gate", 2026-12-14) **promoted clause 5 to a gate**: maintenance tokens/episode ≤ 1,000 AND break-even ≤ 1,200 episodes. The scorer that ran the longhaul5 gate (`scripts/m12_longhaul/score_gate.py`, sha `f9bebae3…`, HEAD `e9915d5`) predated that promotion's implementation: `clause5_lifecycle` never set a pass key, and the verdict string was composed as `X/4 (+ clause 5 reported)`. The recorded verdict "FAIL 3/4 (+ clause 5 reported)" is therefore a **report-only clause 5**, not the chartered gate.

Re-scored 2026-12-16 with the gated scorer (this commit): clauses 1–4 reproduce the sealed scorecard byte-for-byte (clause 1's chi-square critical value to 12 decimals), and clause 5 computes `pass: false` against the chartered thresholds — **the chartered verdict is FAIL 3/5** (clauses 2 and 5 fail; clauses 1, 3, 4 pass). Regression-pinned in `dml_core/tests/test_m14_clause5_gate_regression.py` against the sha-verified pulled evidence (`dml_core/tests/fixtures/m14_longhaul5/`; provenance `/home/test/dml-debug/m14-gate-longhaul5-20261215/attempt-1/`, workload `dd1a7f80…` manifest sha `4624437a…` matching `freeze/workload-manifest.json`).

The bottom line is unchanged by the discrepancy — the attempt fails either way — but the failure set under the charter is {clause 2, clause 5}, not "3/4 + ungated economics".

## What this measurement settles

1. **The over-abstention residue is gone.** Clause 1 passes decisively (+0.064 lower bound, zero losses) under prompt v5 on a fresh never-seen workload; the longhaul4 failure mode (2 cs over-abstentions) did not recur.
2. **The memory machinery still holds under integration.** 100% superseded rejection (third gate running), floors clean, no fabrication, real metering throughout.
3. **Serving thrift is not enough.** gist-first-v2 improved the served ratio from 1.0499 to 1.1945 but the 1.25 bar stands; lineage drill-down still spends the per-serve savings.
4. **The economics thesis fails the chartered clause-5 gate.** At 7,554 maintenance tokens/episode against 39.75 tokens/episode of served savings, break-even sits at ~22.8k episodes — 19× the 1,200-episode charter horizon (longhaul4: 3,406 tokens/episode, break-even ~33.5k; the maintenance reduction the lazy policy showed on the M11 instrument did not carry to gate scale). As configured, the lattice does not pay off within a real deployment.

## What it does NOT settle

- Whether a cheaper maintenance path (smaller summarizer, batch compaction without per-event summarization, or gist-at-write without the aging passes) can bring maintenance/episode under 1,000
- Whether a stricter serving plan (gist-only answering when coverage is complete, drill-down budget caps) closes the last 0.06 of clause 2
- Longer-horizon economics beyond the 10-gate-horizon charter window
