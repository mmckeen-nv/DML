# M11 foundation merges + M10 closure — independent review (2026-12-04)

**Reviewer:** independent reviewer (deepseek-v4-pro)
**Repo / HEAD:** `/Users/markmckeen/Documents/ChatGPT/DML Test run/DML` @ `b0248f0`
**Basis:** `docs/m10-drift-audit-2026-11-20.md`, `docs/architecture-review-k31-2026-12-04.md`, the two foundation audits, `docs/m11-charter-2026-12-04.md`, the four merges under review (`7b39223`, `bdde416`, `d6ff515`, `42a0885`), and live re-probes at HEAD.
**Method:** adversarial — repairs are assumed superficial until the code and an independent probe prove otherwise. I read the merged diffs, ran the seven focused lanes, ran a 672-test regression slice of the affected suites, and wrote an independent probe script reproducing every audit case plus two hunts the repo tests skip.

## Verdict first

- **Correctness (Q1): FIXED at the surface the audits named, with two real gaps.** All eleven audit probes now pass on independently reproduced cases. But the promotion gate is applied *after* top-k ranking, and the literal retrieval path does not filter stale-derived summaries — two NEW defects the shipped tests do not cover.
- **Contract integrity (Q3): intact.** `verifiers.py`, `m8_statistics.py`, and `score_gate.py` are untouched by all four merges; the default append digest domain is preserved (F4 is a separate opt-in schema). The economics change *strengthens* the ledger (`unknown stays None`, never zero). One gap: the campaign terminal still hardcodes `maintenance_tokens=0`.
- **M10 closure (Q4): defensible as a measured boundary**, with caveats (see §Q4).
- **Readiness (Q5): NOT yet ready for the differentiator gate.** Nine tracks are implemented and unit-proved, but the long-horizon workload generator does not exist, simulated-time aging cannot be injected through the adapter's maintenance path, and two defects above would bias the gate's own measurements.

---

## Probe results (re-run at HEAD, independent script)

Environment: `~/Library/Caches/dml-m8-venv/bin/python` (3.12.13), `PYTHONPATH=dml_core`, `DML_SKIP_VENV_REEXEC=1`, `DYLD_LIBRARY_PATH=~/Library/Caches/dml-test-sqlite`, `OMP/OPENBLAS_NUM_THREADS=1`. Probe: `~/.hermes/cache/scratch/dml_m11_review_probe.py`.

| # | Audit case | Verdict | Evidence (live) |
|---|---|---|---|
| A1 | Aging drops scope/trust metadata | **FIXED** | `metadata_missing=[]` — all 13 fields (tenant/client/session/instance/thread/project/relationship/kind/phase/source_trust/source/provenance/expires_at) preserved on the gist |
| A2 | Duplicate active nodes on repeated passes | **FIXED** | active count `1 → 1 → 1` across two passes; ids unique |
| A3 | Timestamp refresh on abstraction | **FIXED** | `timestamp_refreshed=false` — gist keeps source timestamp |
| A4 | Fidelity boost on abstraction | **FIXED** | `fidelity_boosted=false` — gist fidelity == archived source fidelity |
| A5 | Level regression on reapplied decay | **FIXED** | `level_regressed=false`; level monotone→K=4; fidelity monotone↓ |
| A6 | Gist-first retrieval + lineage drill-down | **FIXED** | served levels `[3,3,3,3]`, lineage resolves source `[0]`, cross-scope lookup fails closed |
| A7 | Receipted merge (F4) | **FIXED** | sources unchanged, digests stable, new node `id > max(source)`, `summary_of=[0,1]` |
| B1 | Scratch-leak (unverified visible) | **FIXED** | default retrieval `[]`, `gated_ids=["0"]` |
| B2 | 0.01-fidelity → zero RAG calls | **FIXED** | `failover_reason="low_fidelity:0.01"`, 1 RAG call; empty-result path also fires |
| B3 | 300 requested / 370 returned budget | **FIXED** | requested 300, returned **299**, `truncated=true`, estimate ≤300 |
| B4 | Restart persistence (0/0/0 reset) | **FIXED** | post-restart `verified="verified"`, `scratch="scratch"`, verified retrievable |
| C1 | **Scratch shadowing** (not in audits) | **NEW DEFECT** | top_k=1 with 1 scratch + 1 verified matching → `returned_ids=[]`, verified hidden |
| C2 | **Stale summary via literal path** (not in audits) | **NEW DEFECT / PARTIAL** | `store.items()` still contains the stale gist after correction; semantic path filters it, literal path does not |

---

## Q1 — Correctness of the repairs

**All eleven named audit cases are fixed on direct re-probe.** The core state machine in `memory_store.py` (`_apply_decay`, `_abstract_low_fidelity`) now enforces monotone fidelity (min-clamped) and monotone level (max-clamped), replaces the abstracted source in the active projection with its gist (no duplicate active nodes), preserves source timestamps and full authority metadata, and is idempotent at the same effective time (byte-identical, zero summarizer calls). Retrieval filters `_derived_summary_stale` on the semantic paths (`retrieve`, `retrieve_filtered`, catalog), and `correct_node` transitively marks the derivation ladder stale. The receipted merge is a genuinely new opt-in schema (`dml-mergeable-append-request-v1`) — default v1/v2 appends keep `no_merge=True` and their original digest domain, and multi-source `promote_receipted` emits a new node with immutable source proofs. The wave-2 adapter wiring routes → gating → drill-down → budget → cost ledger all functioned in the probe.

Two gaps survive (details in Q2): the promotion gate runs *after* top-k selection, and the adapter's literal retrieval path never filters stale gists. These do not reopen the *original* audit findings (scratch leakage, fidelity-drill-down, budget, restart, aging) — those are closed — but they are new failure modes the repairs introduced or failed to cover.

---

## Q2 — New defects (from reading the diffs + probing what tests don't test)

1. **Scratch shadowing (confirmed, severity: high for the agentic mission).** In `_retrieve_context_owned`, items are retrieved to `final_top_k` *first*, then filtered by `PromotionPipeline.is_retrievable`. There is no re-fill. A gated scratch record that ranks in the top-k consumes a slot and is silently dropped, starving an eligible verified/durable record that ranked just below it. My probe: one scratch action + one verified action (identical query match), `top_k=1` → returned `[]`, verified never surfaced. Every `ingest_agentic` lands in scratch first, so a store that accumulates unverified runs will progressively hide its verified content. The shipped `test_scratch_leak_impossible_by_default` uses a single record and cannot see this; `test_verified_promotion_makes_record_retrievable` uses one record too. **Fix:** gate before ranking, or re-fill removed slots from eligible candidates.

2. **Stale-derived summaries survive the adapter's literal path (confirmed).** `store.retrieve` / `retrieve_filtered` filter `_derived_summary_stale`, and `cached_summary()` blanks stale items. But `_retrieve_items` passes the raw `self.store.items()` (which still contains the stale gist — probe confirmed) directly to `LiteralRetriever`, and `_filter_retrievable_items` checks only quarantine/suppression. A corrected source can therefore still have its stale gist selected via a literal match, occupying a slot (and its ID exposed), even though it renders empty. Severity is narrow (requires aging + correction + unscoped query + literal match), but for the gate's "correction fidelity over time" it is exactly the kind of stale-surface leak that must not happen. **Fix:** apply `_derived_summary_stale` to the literal candidate set, or have `items()` optionally expose only active-and-servable items.

3. **`level_weight=0.25` can make gist-first into level-first regardless of similarity.** The level term adds up to `0.25 × K = 1.0` to a score whose cosine similarity maxes at 1.0. A high-level gist with weak cosine similarity can outrank a semantically strong raw record. This is the intended direction, but there is no similarity floor gating the level bonus. It is a fairness hazard for both "gist correctness" and "correction fidelity" measurement (a wrong gist can be served and, under budget, starve the right answer). **Recommend:** bound the level bonus relative to the similarity floor, or add an explicit pre-gist similarity threshold.

4. **`similarity_threshold` is mutated without the store lock (concurrency race).** `_retrieve_context_owned` does `self.store.similarity_threshold = …` *before* entering the locked retrieval, and restores it after. `retrieve_filtered` reads it under `self._lock`, but the writer does not hold that lock during the write. For a multi-tenant server (MCP/FastAPI) two concurrent `retrieve_context` calls with different router profiles can observe each other's threshold. The comment in the code claims "cannot race" but the mutation is outside the lock. Narrow, but it is the adapter's own claim contradicted. **Fix:** set/restore the threshold inside the store's lock, or pass it through as a per-call parameter.

5. **F8 maintenance metering cannot be driven by simulated time.** `_run_aging()` calls `store.decay_step()` with `now=None` → `time.time()`, and only `_run_aging`/`maintenance_pass` set `_maintenance_active = True` (which buckets summarizer calls to "maintenance"). A long-horizon generator that injects simulated weeks via `store.decay_step(now=…)` directly would (a) misattribute aging summarization to the "write" bucket, and (b) have no reproducible wall-clock-independent clock. See Q5.

Non-issues confirmed by reading: `_MeteringSummarizer` is the summarizer the store is actually constructed with (`MemoryStore(self.summarizer, …)`), so write/maintenance call counts are genuine; `known_or_unknown` correctly returns `None` when any call's usage is unknown. The `faiss` "Failed to initialise persistent RAG store" traces are benign (caught; adapter falls back) and unrelated to the merges.

---

## Q3 — Contract integrity (verifier/scorer/ledger)

- **Not weakened.** `dml_core/scripts/m8_battery/verifiers.py`, `m8_statistics.py`, and `score_gate.py` are absent from all four merges' file sets. The strict claim verifier, inflated-Wilks statistics, and gate scorer are byte-identical to the audited baseline.
- **`control.py` change is a runtime-identity declaration only** (`61121e9`, in the diff range but not one of the four merges) — adds `development-x86-20261204`, defaulted off, same driver/capability. No scorer/verifier admission semantics change.
- **Digest/idempotency identity preserved.** Default `canonical_request` still emits `dml-append-request-v1` with `no_merge=True`; the mergeable path is a separate schema. Existing receipt digests and CAS semantics are not reinterpreted (verified via `test_receipted_merge_stays_opt_in_for_default_appends` and my probe).
- **Ledger strengthened, not weakened.** `known_or_unknown` makes unknown usage propagate as `None` instead of fabricated zero; the adapter `dml-cost-ledger-v1` reports write/maintenance summarizer calls with exact counts and `unknown_usage_calls`.
- **One residual gap:** `episode_outcomes.build_terminal` still emits `"maintenance_tokens": 0` (line 91). The charter's F8 says maintenance is "no longer hardcoded zero" — true on the *adapter* path, still false on the *campaign terminal* path. Any M11 gate that reuses the M8 battery terminal harness will report zero maintenance unless it is rewired to the adapter ledger.

---

## Q4 — M10 closure legitimacy

**Defensible as a measured boundary — not an unearned pass — with three caveats.**

What holds up:

- **Freshness is substantive and code-enforced.** `sealed_workloads.py` documents `heldout3`: seed `20261204`, namespace `heldout3_`, "new entity pools and template families", and (per the module) a test asserting zero shared word 8-grams against prior corpora. This directly answers the drift audit's D1 (burned-set) finding: the decisive run is on a new experimental unit, not heldout2.
- **The honest framing matches the evidence.** Quality PASS 75.0% (108/144) on a fresh set; parity FAIL (−5.6pt, lower −0.1155); dependent_lookups lifted off zero (22/48 DML) but RAG won that family (29/48). The doc does not claim a full M10 pass; it closes the adapter-patching loop on quality + floors and *explicitly* reopens parity under M11.
- **It follows the regression root-cause's own next move.** That doc recommended "revert to v5, measure once on a fresh sealed heldout3 under frozen gates." That is precisely what happened (v5 adapter `af23908a…` on heldout3). v5 passing quality on a fresh set is the lock condition the root-cause prescribed.

Caveats:

1. **The parity clause is being re-scoped, not satisfied.** M10's gate was quality *and* paired-parity. Closing M10 with parity FAIL means the milestone's exit criterion was changed after the run. The right justification — that parity on a receipted, non-compacting current-view store is the wrong question and reopens under M11 — is the architecture review's thesis, and it is sound. But to avoid repeating the drift audit's "post-hoc gate re-scoping" finding, the closure should carry an explicit charter amendment ("parity deferred to the M11 differentiator gate; M10 closes on quality + floors"), not just a prose note.
2. **Runtime identity is not declared in the closure doc.** The v5 heldout3 run crossed the November→December GPU-swap boundary (RTX PRO 5000 → 6000 Max-Q). The regression root-cause flagged this confound explicitly and required v5 on the *current declared* hardware; the closure doc does not state which `development-x86-…` identity the v5 run recorded. The station evidence likely records it, but the one-page closure should name it.
3. **I could not independently re-verify the heldout3 campaign bytes or freshness** (raw evidence is on station `/home/test/dml-debug/…`, not reachable from this macOS host). I verified the *generator's* freshness contract and the digest-free claims in the doc, not the run itself. The quality number should be treated as reported-in-good-faith, hash-pinned evidence, not as something this review re-derived.

Net: closing M10 as a measured boundary is defensible; the alternative (an indefinite adapter-patch loop on a burned set) is the exact failure mode both audits told them to stop. The closure is the right *scope* decision, pending the two small documentary fixes above.

---

## Q5 — Readiness for the M11 differentiator gate

**Not ready. The code is unit-proved; the gate's own measurement instrumentation and workload are not.**

Implemented and independently probed as working: F1 (gating + persistence), F2 (safe aging, with Q2-caveats), F3 (gist-first + drill-down), F4 (receipted merge), F5 (degraded → RAG failover, fail-closed without a configured backend), F7 (router route + budget + threshold), F8 (adapter cost ledger), F9 (real-store eval harness imports and runs).

What must be built or fixed first:

1. **Long-horizon workload generator (charter explicitly names it; it does not exist).** Hundreds of related writes + corrections over simulated weeks, with a *deterministic injected clock*. Today `_run_aging()` hardwires `time.time()`; there is no public adapter-level `now` injection, so a generator must either monkeypatch time or call `store.decay_step(now=…)` directly — which bypasses `_maintenance_active` and misbuckets maintenance tokens to "write" (Q2 #5).
2. **Fix scratch shadowing (Q2 #1)** before running "hundreds of related writes" — otherwise the post-gating top-k starvation will systematically hide verified content and corrupt correction-fidelity and cookbook-recall measurements.
3. **Fix the literal stale-summary gap (Q2 #2)** — otherwise "correction fidelity over time" can be understated by stale gists still occupying retrieval slots.
4. **Rewire the campaign terminal off `maintenance_tokens=0`** or run the gate through the adapter's `dml-cost-ledger-v1`. The crossover claim needs full-lifecycle cost; the current `build_terminal` still fabricates zero maintenance (Q3).

Hazards in measuring gist/abstraction fairly:

- **Summarizer leakage.** The summarizer is (or is fed by) the same model, or same model class, that later answers. A gist-correctness pass can be trivially manufactured by emitting answer-shaped summaries, or trivially failed by lossy summaries. Need a *held-out* gist QA set that was never used to tune the summarizer prompt, scored independently of the cost metric.
- **Read-cost denominator.** Output tokens are not the denominator. Per the architecture review, the crossover is `Q×D×p_in > Σ(W×p_in + S×p_out) + M`. The gate must count summarizer input/output, per-merge re-summarization, dual embedding/storage writes, aging passes, drill-down, and failed attempts — on *both* arms. The new ledger can do this on the DML side; the RAG/versioned-RAG baselines must be instrumented identically.
- **`level_weight` over-prioritization (Q2 #3).** If "gist-first wins on cost" is measured while weak-similarity gists dominate ranking, the win can be a cost-for-correctness trade hidden by the metric. Gate gist-correctness and read-cost as *separate, both-required* clauses, not one composite.
- **Idempotence clock semantics.** The `_aged_at == now` replay protection is float-equality against an injected value; it is a test-time property, not a production one (the live loop always advances `time.time()`). The generator must be built to *inject* time deterministically, or "same-time idempotence" cannot be part of the sealed-workload reproducibility contract.

Bottom line on readiness: **the foundation repairs hold to the level the audits required, but "ready to gate the mission claims" would be false.** Two defects would bias the gate's measurements, the economics denominator is only half-wired, and the one artifact the gate cannot proceed without — a deterministic long-horizon workload generator with injected time — does not yet exist.

---

## Test evidence

- Focused lanes (7): `test_memory_lattice_m11`, `test_dml_adapter_m11`, `test_promotion_persistence`, `test_agentic_write_contracts`, `test_multi_rag_drilldown`, `test_policy_router_route`, `test_eval_harness` → **70 passed, 0 failed**.
- Regression slice of the affected suites (16 files: test_dml, test_agentic, test_maintenance, test_summary_cache, test_memory_curation, test_promotion_integration/adversarial/recovery, test_receipt_ingestion/promotion/supersession/update/conflict_boundary, test_episode_outcomes, test_m8_gate_scorer) → **672 passed, 0 failed**.
- Independent probe (`~/.hermes/cache/scratch/dml_m11_review_probe.py`) reproduced all eleven audit cases plus the two new-defect hunts.

Nothing in this review touched source or committed files; the only artifact is this document (uncommitted).
