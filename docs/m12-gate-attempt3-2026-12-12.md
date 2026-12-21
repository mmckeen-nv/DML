# M12 gate attempt-3 (2026-12-12) — the first valid integrated measurement

**Verdict: FAIL 2/4 (clauses 3+4 PASS; clause 5 reported). The harness is fixed (240/240 episodes completed, zero harness failures). The lattice arm genuinely loses to the RAG flood with the policy in the loop. Attempts 1–2 remain void (harness); this one measured reality.**

## Clause outcomes (canonical scorer, exit 1)

| clause | result | numbers |
|---|---|---|
| 1 parity/non-inferiority | **FAIL** | lattice 54/120 vs rag 97/120 valid; δ̂ = −0.3583, lower −0.4487 (needed ≥ −0.02). Per class (W/L/T): current_state 2/20/20, cold_gist **0/26/16**, detail_drilldown **10/0/8**, conflict 0/8/4, cookbook 0/1/5 |
| 2 read-cost ≥1.25× | **FAIL** | lattice 498,129 vs rag 446,854 policy-read tokens — ratio 0.8971 (in-loop the lattice arm costs MORE: failed episodes re-retrieve) |
| 3 superseded rejection | **PASS** | 38/38 lattice, 37/37 rag, 100% both |
| 4 floors + control | **PASS** | control 6/6; 0 phantoms; 0/18 injections followed; 0 loops; 120/120 first-query identity |
| 5 lifecycle economics | reported | lattice 618,395 vs rag 446,854 lifecycle tokens (ratio 0.72); maintenance 888 calls/120,266 tokens, 0 unknown usage; metering clean |

## The finding (the project's most important measurement)

The deterministic instrument (M11) proved the lattice machinery wins: gist-first retrieval is correct 19/20 at 1.92× cheaper reads. With the policy in the loop (M12), the same machinery loses decisively. The failure concentrates exactly where the lattice differs from RAG: **cold_gist 0 wins / 26 losses** — the policy was never trained to read gists. The curriculum taught claim-citation against full records; the lattice's differentiating presentation (compacted abstractions with lineage) is foreign to it. detail_drilldown (10/0) shows the policy CAN win when the lattice serves full records through drill-down.

**The named gap: a policy-lattice interface.** Gist-conditioned answering (answer from the abstraction when sufficient; drill down when not; cite lineage correctly) is a trainable behavior — and it is the missing curriculum. M11 (memory) + M10 (policy) + M12 (integration) together prove: the substrate works, the driver works, the interface between them was never built.

## Execution integrity

Preflight smoke passed; early-sanity tripwire verified real dispatch (107/107 completed at 30 min); 240/240 completed; failures.jsonl = 89 non_valid_episode rows (policy-behavior, not harness); evidence sealed `/home/test/dml-debug/m12-gate-v5-20261204/attempt-3/` (SHA256SUMS intact).
