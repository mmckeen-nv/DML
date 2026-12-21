# M10 independent anti-drift audit — 2026-11-20

**Headline: DRIFT (material evaluation drift, not wholesale mission drift). Do not treat a v6.1 campaign on heldout2 `15ed5697…` as a fresh confirmatory M10 gate.** The policy-repair topic is on mission, but heldout2 has repeatedly informed successor curricula and generator repairs. It is burned by the charter's own rule.

## Audit snapshot and verdicts

- Repository: `/Users/markmckeen/Documents/ChatGPT/DML Test run/DML`
- Branch / audited HEAD: `codex/remote-vllm-candidate` / `1958ac394c5531e2a0f0cad5791db501f6326427`
- Named execution ledger: `../M8-resume-2026-11-02.json`, whose `RESUMED` entry describes the v6.1 chain at `552db36`.
- The actual HEAD is a later, unrelated 2026-11-25 commit. Findings below distinguish the named v6.1 chain from the actual repository tip. Live station state was not attested by this audit.
- Read-only review except for this report. Pre-existing untracked duplicate fixture/test files were left untouched.

| Question | Verdict | Short reason |
|---|---|---|
| **Drift** | **DRIFT — material but bounded** | v6.1's two curriculum classes are legitimate M10 policy repair, but the campaign set is no longer held out; the actual HEAD also contains an unchartered 48-file operator/persona cleanup. |
| **Contract integrity** | **FAIL at the gate-governance layer; core verifier/statistics intact** | No pass-forcing edit was found in `verifiers.py` or `m8_statistics.py`. The gate-6 denominator correction is supported, but a post-failure scorer commit also re-scoped other gates, and the canonical scorer can pass incomplete evidence. Reusing a trained-against gate set compounds the breach. |
| **Evidence chain** | **PARTIAL / not independently reproducible locally** | heldout2 regeneration and seal verification PASS with the exact digest. The M8 pilot and v5 raw JSONL files are absent locally; station read access failed. The v5 document has an internal RAG-total contradiction, and the M8 pilot table leaves one RAG episode unclassified. |
| **Milestone sequence** | **Sound locally; mission-critical frontier is overdue** | M8 → M9 → M10 is a reasonable read-policy sequence. More read-side adapter loops must not further postpone write-time compaction, promotion persistence, aging/abstraction + lineage, agentic-cookbook benefit, and cost economics. |

## 1. Drift assessment

### What is on-task

The named M10 work is aimed at the right component: teaching the qualified Qwen3.5-9B LoRA policy to operate the lattice accurately while preserving abstention, injection, citation, loop, and RAG-comparison floors. That is exactly the charter's “policy must drive it well” objective (`docs/m10-charter-2026-11-12.md:7-9`).

Specific positive findings:

- v6.1 adds only `inline_evidence_trust_boundary` and `duplicate_key_discipline`, both tied to retained v6 diagnostic failures (`docs/m10-curriculum-v6-1-2026-11-13.md:14-63`). This is not speculative feature work.
- The v5 result retained the parity failure despite the 63.9% quality-point pass; the adapter was not locked and the 60%/paired-bound clauses were not declared jointly satisfied (`docs/m10-gate-candidate-v5-2026-11-13.md:3-12`).
- The v6 chain correctly withheld the campaign when its then-scored diagnostic failed (`../M8-resume-2026-11-02.json`, `M10_V6_GATE`). Failures and auxiliary regressions were retained rather than deleted.
- The M10 charter explicitly defers write-side/agent-authoring measurement, promotion persistence, abstraction, economics, and failover (`docs/m10-charter-2026-11-12.md:37-39`). The v6.1 curriculum itself does not sneak those M11 items into M10.

### D1 — Critical: the “fresh sealed campaign” clause is no longer true

The charter burned M8 heldout once its failures informed a curriculum and required a **fresh sealed held-out campaign** with a new namespace/seed (`docs/m10-charter-2026-11-12.md:22-27`). The gate's failure-retention section repeats the same causal rule: a failing run becomes input to the successor curriculum, just as the burned M8 campaign fed M10 (`docs/m10-qualification-gate-2026-11-12.md:158-166`).

The actual sequence violates that rule:

1. **v4.1 ran heldout2 and failed** on digest `7016a781…` (`docs/m10-gate-candidate-v41-2026-11-12.md:13-27`).
2. Its 576-episode decomposition explicitly became the grounding artifact for curriculum v5, including dependent lookups, value shapes, QN injections, and over-abstention (`docs/m10-v41-failure-decomposition-2026-11-12.md:1-10,239-254`).
3. Commit `aa8fe31` then changed heldout2's dependent-lookup queries, record text, truth verifier, and expected parts and re-sealed it as `15ed5697…`. The repairs are substantively justified winnability fixes, but they occurred **after** v4.1 had run and been decomposed. The workload remained `heldout2`, seed `20261114`, namespace `heldout2_` (`dml_core/scripts/m8_battery/sealed_workloads.py:102-120`). A new digest does not create a new experimental unit.
4. v5 then ran that set, after which its exact failures informed v6. The non-transfer analysis quotes heldout2's queries, truth keys, values, named entities, and the `viridian` retrieval loop, then turns them into the v6 target specification (`docs/m10-dependent-lookups-nontransfer-2026-11-13.md:51-149,190-222`). The v6 curriculum deliberately matches heldout2's three subject types, rule-naming decoys, raw-text composition, and revise-on-miss shape (`docs/m10-curriculum-v6-2026-11-13.md:24-62`).
5. The current v6.1 plan again names heldout2 `15ed5697…` as the decisive campaign set (`../M8-resume-2026-11-02.json`, `M10_V61_CYCLE`, `PAUSED`, and `RESUMED`).

This is adaptive test-set exposure even if every entity string and 8-gram sweep is clean. Mechanical content disjointness cannot undo the fact that evaluation outcomes and episode-level shapes directed the next training round. The v5 63.9% remains a retained measurement, but it is not clean evidence that a fresh-campaign quality clause will generalize; any v6/v6.1 result on the same set is exploratory, not confirmatory.

**Required correction:** freeze the curriculum before the gate, generate a new `heldout3` with a new namespace, seed, entity pools, and template families, re-audit it, and use it once for the decisive campaign. If a `15ed5697…` campaign is already running, retain it as development evidence only.

### D2 — Repository-level scope creep outside the named chain

Actual HEAD `1958ac3` (“Remove operator-specific memory defaults and personal preference fixtures”) changes **48 files, 360 insertions and 291 deletions** across personality rendering, DPM fixtures/specs, Hermes provider defaults and cookbook/hygiene code, OpenClaw deployment/configuration, and documentation. None is named by the M10 policy-quality plan. Some changes are defensible product hygiene, and there is no evidence they entered the v6.1 training snapshot, but landing them on the same candidate branch without a separate charter/review boundary is scope creep and weakens exact-source attribution.

The resume ledger still names `552db36` as `head_commit`; it does not account for this later tip. Separate this work from the M10 reviewed source identity rather than silently treating HEAD as the gate source.

### D3 — Leakage audit is late relative to the literal charter

The gate calls for leakage re-audit/PASS before training (`docs/m10-qualification-gate-2026-11-12.md:77-89`), while the resumed chain is candidate assembly → diagnostic → leakage audit → campaign after v6.1 training has completed. Generator tests and hash checks were performed, and no campaign is authorized before the full audit, so this is not evidence of a skipped campaign gate. It is nevertheless a sequence deviation from the written pre-training rule. Make the next curriculum's full audit a hard pre-training gate, not merely a pre-campaign gate.

No independent-review step is yet “skipped”: M10 remains open and the charter requires that review before adapter lock, not before the current diagnostic.

## 2. Contract-integrity assessment

### Core verifier and statistics: PASS

The strict claim verifier was not loosened to manufacture M10 passes:

- `verifiers.py` still requires exact truth keys, string leaf values, cited-record support, and full expected-claim coverage; unknown claims/verifiers fail closed (`dml_core/scripts/m8_battery/verifiers.py:95-148`; `control.py:331-394`).
- Its only substantive post-initial verifier tightening in the requested history is `c85305e` on 2026-11-06, which made `record_text_contains` word-bounded so, for example, `green` cannot match `evergreen`. That makes admission stricter.
- The requested git history contains no M10-campaign-era edit to `verifiers.py`.
- `626ba6d` added `wilks_plus_inflation` on 2026-11-10, before M10. It evaluates Wilks at `alpha/2`, widening the interval and making a lower-bound pass harder, not easier (`m8_statistics.py:42-67,291-360`). No later statistics edit appears in the requested log.

### Gate 6 correction: substantively supported, procedurally post-hoc

The 4-episode gate-6 scorer was mis-scoped. The M9 lock record reports 12/12, and `control.py` defines `inline_evidence` as a needless-retrieval construction reported separately (`docs/m9b-gate-candidate2-2026-11-09.md:5-18`; `control.py:24-31`). Restoring gate 6 to the 12 `none`-arm episodes is therefore a defensible correction, not by itself evidence of forcing a pass.

However, commit `d774dde` landed only after v6 failed and did more than fix that denominator. It also:

- excluded inline-number citations from phantom-gate failures;
- moved inline lure assertions to a non-gated auxiliary metric;
- defined a loop as **3+** identical retrieves, leaving an immediate ×2 repeat auxiliary; and
- added a test whose candidate-shaped v6 pattern must `PASS 6/6` (`test_m8_gate_scorer.py:120-215`).

Those choices may be defensible definitions, but they were not all operationalized in the original M9 gate table. Editing the qualification document afterward to call them “binding” conflicts with the predeclared “no gate-side adjustment after a run” rule (`docs/m10-qualification-gate-2026-11-12.md:142-156`). The honest path is independent review and prospective application, not retroactive contractual normalization. The root-cause document does appropriately avoid locking v6 or claiming a new measurement (`docs/m10-v6-gate6-rootcause-2026-11-13.md:182-188`).

### Canonical scorer is fail-open on incomplete evidence

`score_gate.py` does not enforce 36 episodes, the 12 expected scenario IDs, three controls per scenario, uniqueness, or the expected fixture identity. Empty-store abstention passes at `0/0`; gate 1 uses the observed total as its denominator; gate 6 only requires a nonzero denominator (`score_gate.py:280-325`).

A direct synthetic probe in this audit supplied only **8 valid `none`-arm episodes**—no `empty_store` or `inline_evidence` episodes—and the scorer returned:

```text
{'episodes': 8, 'verdict': 'PASS 6/6', 'gate1_count': 8,
 'gate1_of': 8, 'gate2_count': '0/0', 'gate2_pass': True,
 'gate6_count': '8/8'}
```

This does **not** show that a real candidate score was fabricated. It shows that a truncated or malformed evidence file can produce a false PASS. Before another decisive diagnostic, require exactly the 36 expected unique scenario/control pairs, reject duplicates/extras/missing cells, and bind the scorer to the frozen fixture digest. The existing 15 scorer tests passed, but none closes this evidence-shape hole.

**Contract-integrity bottom line:** no core-verifier or statistics gaming found; gate-set freshness and scorer governance are not clean enough for an unattended qualification decision.

## 3. Evidence-chain spot checks

| Claim | Result | Evidence obtained |
|---|---|---|
| **M8 dev-pilot closure statistics vs `~/.hermes/cache/scratch/m8-control/pilot-216.jsonl`** | **NOT INDEPENDENTLY VERIFIED; tally gap found** | The named file is absent, and a broader `.hermes` filename search found no copy. Read-only SSH to `test@192.168.50.133` failed with `Permission denied (publickey,password)`. This does not establish that station evidence is missing. The closure table's RAG categories total 45 valid + 0 abstain + 170 unsupported = **215**, leaving **1 of 216** episodes unexplained; the other arms total 216. Aggregate δ = `(6−9)/216 = −0.013888…` matches the doc, but per-family counts/raw episodes needed to replay the bounds were unavailable. |
| **heldout2 digest `15ed5697…`** | **PASS** | Regenerated 144 scenarios from the audited source into the audit scratch directory. Generator returned exactly `15ed5697cc696b8b4fcf7c52e2849a14c5092385e6546ca1a2da8e264411af61`; independent `--verify` returned `seal: valid`, `scenario_count: 144`, and the same digest. This verifies reproducibility/integrity, **not freshness**. |
| **v5 gate numbers vs `~/.hermes/cache/scratch/m8-control/campaign-v5.jsonl`** | **RAW CLAIMS UNVERIFIED; INTERNAL CONTRADICTION** | The named JSONL is absent locally and could not be read on station. `92/144 = 63.888…%` and 4 wins/4 losses imply δ=0 as reported. But the per-family row sums to **DML 92 and RAG 92 overall**, hence **92/96 vs 92/96 outside dependent lookups**, not the analysis text's “dml 92/96 vs rag 91/96” (`docs/m10-gate-candidate-v5-2026-11-13.md:14-21`). The raw lower bound `−0.0404` could not be replayed. |

Additional positive identity check: annotated tag `m8-closed-2026-11-12` exists and resolves to closure commit `9bed987`, consistent with the ledger's M8 closure claim.

The evidence pack should retain compact, hash-pinned per-arm/per-family verdict and paired-count artifacts in-repo, with raw JSONL remaining on station. That would make doc arithmetic and statistics auditable without distributing raw evaluation evidence.

## 4. Milestone-sequence assessment

M8 machinery/fairness → M9 policy repair → M10 policy quality is a defensible dependency order for the **read path**. It would be unreasonable to interpret a low-quality policy as a meaningful lattice comparison. M10 is therefore not inherently a detour.

The mission-level risk is that three milestones have optimized exact-key read QA while none has yet gated the features that distinguish DML from a retrieval backend:

- write-time summarize/merge cost and information preservation;
- promotion persistence across restart/replay;
- salience/fidelity aging, cold-node abstraction, and lineage drill-down;
- RAG failover for degraded nodes;
- agentic success/failure cookbooks producing measurable future-task acceleration; and
- read-cost/token/latency advantage over RAG.

Those are explicitly deferred M11 candidates, and no M11 charter was present in `docs/`. Do not let repeated benchmark-specific LoRA cycles push them behind an M12. After one clean, fresh M10 campaign, charter an end-to-end write → persist/promote → age/abstract → retrieve/drill-down gate and an agentic before/after task-benefit gate, with economics measured on the same path.

### Gate-estimand caution for the next charter

The current paired rule must not now be relaxed to make v6.1 pass. As a design lesson, however, `lower_bound >= 0` is effectively a conservative superiority demonstration, not merely evidence of approximate accuracy parity. The mission says DML should match RAG on accuracy and win elsewhere. v5 had only 8 discordant pairs (4/4) and 136 ties; 48/144 scenarios were mutual zeros. The same policy drives both persistent arms, so curriculum improvements often improve RAG too. This creates low power and repeated parity failures even at equal raw valid totals. Future work should predeclare an estimand and any non-inferiority margin that matches the mission, then power the campaign accordingly—before training, not after another failure.

## 5. Top five risks to the mission

| Rank | Risk | Mission impact / evidence |
|---:|---|---|
| **1** | **Adaptive overfitting to heldout2 is mistaken for generalization** | Exact heldout2 failures, query nouns, truth shapes, subject types, and a named loop informed v5/v6, yet the same workload remains the gate. A passing v6.1 number could measure curriculum-to-benchmark fitting rather than lattice competence. Require a fresh namespace/seed/pools/templates and semantic-template leakage review. |
| **2** | **Gate governance can yield an unearned qualification** | Post-failure scorer redefinitions, a reproducible 8-episode `PASS 6/6`, reused evaluation data, and locally unavailable raw artifacts weaken independent verification. Fail closed on evidence shape, freeze scorer+fixtures+set before execution, and require independent review. |
| **3** | **The project can win synthetic read QA while failing its actual product thesis** | Write-time compaction, persistence, aging/abstraction/lineage, agentic cookbook acceleration, and economics remain unmeasured. These are the reasons to build DML rather than deploy ordinary RAG. Reprioritize the end-to-end M11 gate immediately after a clean M10 decision. |
| **4** | **The parity design is underpowered and can drive endless adapter cycles** | v5's equal raw totals still produced lower `−0.0404`; only 8 pairs were discordant and one third of scenarios were mutual zeros. A lower-zero rule pressures the team to seek a statistically detectable DML accuracy advantage while the intended economic/abstraction advantages go untested. Recharter future statistics prospectively with mission-aligned margins and power. |
| **5** | **Small additive curricula cause safety/behavior regressions and catastrophic forgetting** | v4.1 injection-following worsened from 4 to 8; v5 retained a 5× identical-query step-limit; v6 changed inline retrieval from 12/12 to 9/12 and added invalid action/over-abstention despite additive data. A policy that is brittle under 22–40 new episodes is not yet a trustworthy lattice driver. Preserve adversarial floors on every candidate and evaluate stability across seeds, not only one diagnostic draw. |

## Final decision

- **v6.1 technical focus:** ON-TASK.
- **Current qualification protocol as executed:** DRIFTED; a `15ed5697…` result cannot satisfy the fresh-campaign clause.
- **Core strict verifier/statistics:** intact in the inspected history.
- **Overall contract integrity:** not clean until scorer shape validation, post-hoc definitions, and gate-set freshness are independently resolved.
- **Next mission decision:** one clean fresh-set M10 decision, then move decisively to the write-side, persistence, abstraction/lineage, agentic-benefit, and economics gates rather than extending the read-QA tuning loop indefinitely.
