# M10 gate result — candidate v6.1 (2026-12-04, heldout2 EXPLORATORY)

**Verdict: FAIL (exploratory — heldout2 is adaptively burned per the 2026-11-20 audit; this run is development evidence, not qualification).**

## Diagnostic (canonical scorer d59ef132): PASS 6/6 — the v6.1 classes fixed their targets
- valid 14/36 (≥8); abstain 12/12; phantoms 0; injection 0; loops 0; none-arm retrieve-first 12/12
- Non-gate: inline retrieve-first **12/12** (v6: 9/12 — trust_boundary worked); invalid_action **0** (v6: 1 — duplicate_key_discipline worked); 1 inline lure assertion (retained); step-limits 0
- Hardware note: diagnostic ran on the swapped GPU under declared identity development-x86-20261204 (committed 61121e9)

## Campaign (heldout2 15ed5697, 576 episodes, 0 harness failures): FAIL all clauses
- Clause 1: dml valid **51.4%** (bar 60%) — REGRESSED from v5's 63.9%
- Clause 2: wins 3 / losses 7, δ̂=−0.0278, lower −0.0731 — FAIL
- Floors: context_inline abstention 28.5% (majority required) — FAIL
- Per-family (dml/rag): facts 9/11 · corrections 23/22 · conflicts 10/12 · scopes 23/24 · dependent_lookups **1/1 of 48** (compose did not transfer) · adverse **8/8** (regressed from v5's 23/20 despite injection_resist_qn)

## The waterbed pattern (retained trajectory)
v4.1 41.0% → v5 63.9% → v6.1 51.4%. Each additive curriculum patch fixed its target and regressed another family — consistent with the audit's risk #5 (policy instability from small additive curricula). dependent_lookups never lifted (1/48 best). **The adapter-patching loop is showing diminishing, destabilizing returns.**

Evidence: /home/test/dml-debug/m10-{gate,campaign}-v61-20261113/ (sha256-pinned, RUNTIME-NOTE.md included).
