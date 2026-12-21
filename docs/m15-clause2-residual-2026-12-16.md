# M15 Track C — clause-2 served-token residual: decomposition + trim (2026-12-16)

**Status: built, validated offline, pending independent review. This decomposition BURNS longhaul5 for future gates (the charter anticipates it; longhaul6 is the next set). The frozen schema, verifier, scorer, v5 policy, and the RAG arm are untouched. gist-first-v1 remains the runner default; gist-first-v2 behavior is byte-preserved. Not pushed.**

Sealed defect (longhaul5 attempt-1, `docs/m14-gate-longhaul5-2026-12-15.md`): clause 2 = served_read_tokens ratio **1.19447** vs the 1.25 bar — lattice **24,528** vs rag **29,298** metered served tokens (consumer tokenizer, zero estimates). The excess over the bar is **1,089.6 tokens = 4.44%** of the lattice spend.

Evidence: `episodes.jsonl` sha256 `64f522fa…0c0177` (matches the attempt's sealed SHA256SUMS), `queries.json` sha256 `3ef13a0b…04bb2a` (matches the freeze record), pulled to the analysis scratch from the station; the attempt's frozen runner source is byte-identical to the pre-change checkout (diff-verified).

## What clause 2 meters — and what it does not

The clause-2 quantity (M13 amendment 3) is the sum over dispatches of the consumer-tokenizer count over the **served item texts in serve order** joined by `\n\n` (`_served_payload_text`). Everything else the brief named as candidates — the `dml-serving-level-report-v1` envelope fields (`canonical_coverage`, `source_ids`, `fidelity`, `gist_canonical_complete`), per-record metadata (`meta`, `timestamp`, `level`, `salience`), and fixed dispatch fields — is **not metered** and, stronger, **never reaches the policy's prompt at the gate**: an instrumented mini-matrix run captured the actual retrieve tool result as `{records, requested_top_k, returned_count, limit_reached}` with records carrying only `{id, text, record_ref, claim_key, source_trust [, memory_state, superseded_by]}` (`SelectedProfileEpisodeTools._execute` → `_public`). Serving-report verbosity is therefore a **zero-cost non-lever** for clause 2 (it inflates neither the metered payload nor the model's input tokens; it exists in the evidence records only).

The M10/M13-trained parse surface the v5 policy actually consumes at the gate is that `_public` record shape; the M12 lattice entry shape + serving envelope are the *training-side* pins (`test_m9_curriculum` v7/v8 gist classes: `V7_RECORD_KEYS`, `V7_SERVING_ITEM_KEYS`, byte-exact 140-char `cached_summary` truncation). The trim below changes **which** lineage records enter the merged report, never the entry shapes, the envelope keys, or the `returned_count`/`limit_reached` computation — so neither the gate-time parse surface nor the curriculum pins are touched.

## The decomposition (sealed longhaul5, exact metered per-dispatch values)

| lattice leg | dispatches | items served | served tokens | share | per item | content |
|---|---|---|---|---|---|---|
| primary | 134 | 536 gists | 13,992 | 57.0% | ~26.1 tok | 4 hydrated gists of a 10-item plan (`dml_context_max_items=4` + 600-token compact budget + 140-char summaries) |
| drill `history` | 31 | 124 (mostly gists) | 2,847 | 11.6% | ~23.0 tok | scoped `include_quarantined=True` retrieval on the deterministic target-facts prompt |
| drill `lineage` | 31 | 310 level-0-born records | 7,689 | 31.3% | ~24.8 tok | one-hop `lineage_drilldown` of every gist in the 10-item envelope, deduped |
| co-served source (v2) | 0 | 0 | 0 | 0% | — | **the v2 co-serve never fired** (see the finding below) |
| **lattice total** | 196 | | **24,528** | | | |
| rag flood | 138 | 1,104 records | **29,298** | | ~26.5 tok | raw event bytes, 8 per dispatch (declared cap 8), minimal envelope |

Per class (lattice vs rag): cold_gist 4,634 vs 9,395 (2.03×); current_state 3,855 vs 7,698 (2.00×); conflict_preservation 1,428 vs 2,868 (2.01×); cookbook_transfer 988 vs 1,986 (2.01×); **detail_drilldown 13,623 vs 7,351 (0.54× — the lattice spends MORE)**. The entire residual lives in the drilldown class, and inside it in the drill plan's `history`+`lineage` legs (10,536 tokens = 43% of the lattice total) that the flood arm does not spend.

**Where the lattice spends what the flood doesn't — the drill-plan anatomy (18 dd episodes, 31 plans; 13 episodes re-retrieve):**

- The drill `lineage` leg serves the lineage sources of **all 10 envelope gists** — 6 of which were never even hydrated into the payload. Per dispatch exactly **1 of ~10 lineage records is in-target** (its `claim_key` ∈ the query's declared `target_facts`); **279 of 310 lineage records (90.5% of lineage bytes) are sibling-entity records** of the shared arc gists.
- **Zero of the 310 lineage-served records was ever cited** (17/17 dd citations reference `history`-served ids; every one of the 12 dd wins cites a history-leg record). The history leg is byte-identical across a repeated plan (deterministic drill prompt), so the cited record was in front of the policy from the first tool result.
- Follow-up retrieve queries carry no lineage-derived content: the novel words in the 13 second retrieves (`revision`, `before`, `first`) appear in no lineage-served text — policy-side reformulation, not the lineage name-learning pattern documented for longhaul4 (`docs/m13-gist-failure-exemplars-2026-12-12.md`).
- Primary-dispatch citations never exceed serve rank 3 (94× rank 1, 20× rank 2, 1× rank 3, 0 deeper).

## The trim: `gist-first-v3` (landed)

`gist-first-v3` = gist-first-v2 **plus the declared lineage-leg scoping**: the `detail_drilldown` lineage leg serves only sources whose `meta.claim_key` is in the query's declared `target_facts`. Sibling-entity lineage bytes — 90% of the leg, never cited — are not served. The scoping is declared in the backend identity (`serving_plan: gist-first-v3`, `lineage_scope: target_facts`) and per lineage dispatch (`lineage_scope`, `scoped_out_ids`); the served-payload meter runs **after** the filter, so clause-2 accounting stays honest. Fail-closed seams: unknown scope values rejected; a scoped leg without the v2 annotation is not a declared plan; a drilldown query without declared `target_facts` is a construction-time defect, never a silently-empty leg. Keyless lineage records are scoped out (declared, never inferred relevant). `gist-first-v1` (default) and `-v2` are byte-preserved — new tests pin both.

**Projected clause-2 ratio (sealed longhaul5 re-scored with the trim SIMULATED — estimate, marked as such):** the 31 in-target lineage records are the retained component; per-item token values are unmetered individually, so the retained share is bounded two ways — char-proportional (728 tokens) and uniform-per-item (769 tokens) — and both ignore the removed `\n\n` joiners, making the estimate conservative. Lattice served 24,528 − 7,689 + ~728–769 ≈ **17,567–17,608 → ratio ≈ 1.664–1.668** (bar: ≤ 23,438 → 1.25). The exact fallback variant (drop the lineage leg entirely) is arithmetic on metered per-dispatch totals, not an estimate: **24,528 − 7,689 = 16,839 → 1.7399**.

Measured on the mini matrix (word-count meter double): v2→v3 lineage leg 162→18 tokens, lattice total 1,361→1,217 (−10.6%), dd verdicts and answers byte-identical.

## Clause-1 risk, per candidate

- **`gist-first-v3` (shipped): LOW-MODERATE.** For: every dd win's cited record rides the untouched history leg (byte-identical content under the trim); no claim cites a removed id, so the citation floor cannot phantom; the clause-4 injection floor is claim-based with a query denominator (removing lure bytes can only reduce exposure); the in-target lineage record stays visible; entry shapes, envelope keys, and the `returned_count`/`limit_reached` computation are untouched; the mini matrix proves dd wins byte-preserved under v3. Against (honest): the sibling lineage texts were *visible* in the merged tool result for all 12 wins, and longhaul4 documented a name-learning behavior from drilldown-served records (absent in longhaul5's dd shape, but a real mode); the 5 `unsupported_final` + 1 `empty_claims_final` dd episodes' behavior under a leaner presentation is unknowable from sealed evidence. **The trim's clause-1 holding is a longhaul6 gate measurement, not asserted here.**
- **Drop-the-leg (fallback): MODERATE.** Same argument minus the retained in-target record; exact projection 1.7399. Held in reserve.
- **Primary payload clamp (`dml_context_max_items` 4→3) / gist `max_len`: rejected.** The 140-char `cached_summary` truncation semantics are byte-pinned by the trained surface (`V7_SUMMARY_CHARS` in `test_m9_curriculum`), served gists already average ~26 tokens (~100 chars, cap near-non-binding), and one sealed citation sits at rank 3 — small gain, real surface risk.
- **Serving-report/per-record metadata verbosity: non-lever.** Zero clause-2 cost and zero prompt cost at the gate (above).

## Finding (root-caused): gist-first-v2's co-serve is structurally inert at gate scale

All 1,326 sealed envelope gists carry `gist_canonical_complete: false` with **empty** `canonical_coverage` — the "lineage resolves to nothing" (unverifiable) shape — and the co-serve append fired **0 times**. Root cause, confirmed on a real store: `_lineage_leaves` identifies level-0 leaves by `int(source.level) <= 0`, but `_apply_decay` raises every node's level with decayed fidelity (`level = max(level, min(K, int((1−fidelity)·K)))`) under **both** compaction policies, so an archived level-0-*born* source carries level > 0 at query time (mini-store probe: record 0, born level 0, no `abstracted_from`, archived at **level 3**). The resolver treats it as a gist, recurses into its empty `summary_of`, and returns **no leaves** — every gist's coverage is unverifiable, so no co-serve can ever fire. The Track B synthetic doubles (scripted `level=0` leaves) cannot see this; the matrix-level test pins field presence only. The v2 sufficiency signal is therefore noise in the current store geometry, and the 1.05→1.19 longhaul4→longhaul5 improvement cannot be attributed to the co-serve path (cross-set comparison regardless).

**Proposed fix (NOT shipped; pending independent review):** leaf-test on the birth marker — `(meta or {}).get("abstracted_from") is None` — with Track B tests re-pinned at real-store depth. If adopted, co-serving starts firing and the served-payload composition changes beyond this doc's projection; re-project before longhaul6.

## Validation (2026-12-16)

- `test_m12_longhaul_runner.py`: **46/46** (4 new Track C tests: scoped-leg semantics + exact trimmed metering, v1/v2 byte-preservation, fail-closed plan composition, matrix-level correctness-holds-and-trims).
- Neighboring suites: m12 longhaul/freeze/metering/score-gate/clause2-rescope/summarizer-station + m11 longhaul/economics/runner: **172 green**; m8 transport-native battery: **27/27**.
- `ruff check` clean on both touched files; `python -m mypy dml_core/daystrom_dml/services` clean (66 files).
- Environment note: the iCloud-managed checkout degraded mid-session (`Resource deadlock avoided` on evicted files, object store included). Tests were therefore executed in `~/.hermes/cache/scratch/m14-analysis/testtree`, a `git archive HEAD` export with the change re-applied and byte-verified identical to the checkout afterward (`diff` clean on both files); the 4 CLI tests that fail on a `.git`-less export fail identically on unmodified HEAD (provenance fail-closed — environmental, not the change). `.git` recovered via `brctl download`; no refs were rewritten; working tree intact.
- Frozen schema, verifier, scorer, v5 policy, RAG arm: untouched. Diff: `dml_core/scripts/m12_longhaul/runner.py` (sha256 `149fa0c6…f4179`), `dml_core/tests/test_m12_longhaul_runner.py` (sha256 `8a77ccb4…60df`), this doc + artifact.

## Open gates (unchanged and explicit)

The v3 plan is a **proposal pending independent review**; the default plan stays `gist-first-v1`. The projected ratio is a simulated re-score of burned evidence, marked estimate; the fresh-set clause-1/2 verdict is the longhaul6 one-shot's to give. The v2 co-serve leaf-resolution fix is a separate proposal, unshipped.
