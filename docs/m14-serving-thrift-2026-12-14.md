# M14 Track B — serving-plan thrift (2026-12-14)

**Status: built, validated, merged (`a1711ee` → `c5c677f`); plan-versioning follow-up (`--serving-plan`, `canonical_coverage`, budgeted co-serving, v1 default) on branch `m14-thrift`. Targets the M14 charter's defect 2 (drill-down fan-out spends the served-evidence advantage). Frozen tool schema, verifier, scorer, and the RAG arm are untouched; the change is a declared property of the m12 runner's lattice serving backend.**

## The defect (sealed, `docs/m13-gate-longhaul4-2026-12-14.md`)

Per dispatch, the lattice serves ~2.4× cheaper than the flood; at episode level clause 2 netted **1.0499** against the 1.25 bar because lineage drill-down round-trips raised dispatch counts (replay pattern: **211 lattice vs 138 rag**). The gist is usually sufficient after the v2 compaction fix (cold_gist 42/42 ties with zero drill-down need), so the fan-out was largely unforced.

## The build (`dml_core/scripts/m12_longhaul/runner.py`, `LatticeRetrieveBackend`)

1. **Co-serve on incomplete canonical coverage.** When a serving plan's TOP item is a gist (level > 0), the backend assesses the gist's served text for canonical-form coverage of the served fact set: the current tip (max `claim_version` per `claim_key`) of each level-0 lineage leaf whose `claim_key` is in the query's declared `target_facts`. Coverage means the frozen `status_value` terminal form ` is <value>.` appears in the gist text (mid-sentence mentions do not count — `test_canonical_form_helpers`). If coverage is incomplete, the missing tip's **highest-relevance level-0 lineage source is appended to the SAME dispatch** as a `co_served_source` presentation entry (`co_served_for` = the gist id), capped at one per dispatch — one dispatch instead of a drill round-trip. Relevance is cosine similarity under the adapter's own embedder (the same ranking fixture the retrieval path uses); lineage order breaks ties. Gist-complete plans stay gist-only; record-topped plans never co-serve.
   - The fact set is derived from the gist's own lineage handles and the query's declared target facts only — **the answer key is never consulted**.
   - Multilevel lineage (a gist whose one-hop source is itself a gist) resolves recursively to level 0, scope-checked at every hop; cycles fail closed by visitation.
   - Served-payload metering runs **after** the append, so co-served bytes are metered with the consumer tokenizer automatically — clause-2 accounting stays honest: co-serving slightly raises per-dispatch served bytes while removing whole drill dispatches.
   - Honest edge cases: a lineage with no canonical-form fact owes nothing (`gist_canonical_complete: True`); an envelope naming a gist whose lineage resolves to nothing is declared **incomplete/unverifiable** (`False`) with nothing to co-serve — declared, never inferred.
2. **Sufficiency metadata.** Every served gist entry of the backend-owned `dml-serving-level-report-v1` envelope gains `gist_canonical_complete: bool` plus the declared `canonical_coverage: {covered: [...], missing: [...]}` field — which of the gist's served-fact tips (by claim-key label) survived in canonical form and which did not. Each primary dispatch record gains `co_served: {gist_id, source_id, reason: "incomplete_canonical_coverage", dropped_ids: [...]} | None`. All additive only — no existing field changed; record entries are never annotated (matrix-level test proves it), so old consumers of the report still validate.
3. **Declared plan versioning (`gist-first-v1` / `gist-first-v2`).** The thrift behavior is the declared `gist-first-v2` serving plan; `gist-first-v1` (the pre-Track-B plan) is the **runner default** so M11/M12/M13 sealed-evidence behavior is byte-preserved — under v1 there is no envelope annotation, no `co_served` dispatch field, and no co-serve append. The runner takes `--serving-plan` (closed value set, fail-closed), the plan rides `run_policy_matrix`'s `serving_plan` parameter and the matrix output, and the active version is declared in the backend identity (`serving_plan`) and `launch.json`, so every dispatch is attributable to its plan. The backend constructor's `co_serve: bool = False` seam remains for backend-level before/after tests.
4. **Budgeted co-serving.** The co-serve append is budgeted within the presented `top_k` maximum: a plan already at the cap drops its lowest-relevance tail items (the presentation is relevance-ordered; the top gist is never dropped) before the append, the envelope's composition fields (`items`/`count`/`max_level`/`served_gist`) are updated to match, and the composition change is recorded as `co_served.dropped_ids`. The single uncovered edge — a lone top gist against `top_k == 1` — co-serves anyway (one item over the cap), declared in the same record.

## Tests (12 in the Track B block, `dml_core/tests/test_m12_longhaul_runner.py`)

- Complete coverage stays gist-only; no co-serve append; `canonical_coverage.covered` names the covered tip labels.
- Incomplete coverage co-serves the right tip: relevance-ranked pick among multiple missing tips; multilevel lineage resolved to level 0; `canonical_coverage.missing` names the uncovered labels.
- Cap one co-served source per dispatch; record-topped plans never co-serve.
- **Budgeting**: a plan at the `top_k` cap drops its lowest-relevance tail (never the top gist) before the co-serve append; `co_served.dropped_ids` records the composition change and the envelope's composition fields follow.
- `gist-first-v1` (`co_serve=False`, the default) disables the annotation, the `co_served` dispatch field, and the append — the pre-Track-B byte shape — with the plan declared in the backend identity (`serving_plan`).
- Metering includes co-served bytes in the same dispatch's served-payload accounting.
- Vacuous lineage vs unverifiable lineage declared honestly (see edge cases above); both carry `canonical_coverage`.
- Canonical-form helper semantics (terminal ` is <value>.` only).
- **Dispatch-count AND served-token reduction, drill-shaped scenario**: a policy that retrieves and drills iff the served payload lacks the fact's canonical terminal statement goes **2 dispatches → 1** with co-serving on, and the metered served-payload token total drops against the drill round-trip on equivalent content (the drill pattern re-serves the plan bytes in the second dispatch; the thrift pattern appends one tip record).
- **Matrix-level envelope proof (v2)**: every lattice row's served gist entry declares `gist_canonical_complete` (bool) and `canonical_coverage`, record entries are never annotated, and any co-served source rides the same dispatch record (items + metered payload), never a new dispatch.
- **Matrix-level v1 byte-preservation**: the default matrix plan is `gist-first-v1` — lattice rows carry no annotation, no `co_served` field, no append; the plan name is a closed value set (fail-closed on `gist-first-v9`).

## Validation (2026-12-15, this worktree)

- `test_m12_longhaul_runner.py`: 42/42 green (12-test Track B block: co-serve semantics, coverage field, budgeting, v1 byte-preservation, drill-shaped dispatch+token reduction).
- Targeted suites (m12 runner/longhaul/freeze/metering/score-gate/clause2-rescope/summarizer-station; m11 longhaul + economics + runner + adapter; m8 transport-native 27/27): green (same venv/env pattern: `~/Library/Caches/dml-m8-venv`, `PYTHONPATH=dml_core`, `DML_SKIP_VENV_REEXEC=1`, `DYLD_LIBRARY_PATH=~/Library/Caches/dml-test-sqlite`).
- `ruff check` clean; `python -m mypy dml_core/daystrom_dml/services` clean (66 files).
- Frozen schema, verifier, scorer, v5 policy, and the RAG arm untouched (diff: `runner.py`, the runner test file, this doc only).

## Expected effect at gate scale

- **Dispatch count**: the synthetic drill-shaped scenario demonstrates 2 → 1. At the longhaul4 replay pattern, the 73-dispatch surplus (211 vs 138) was the unforced drill fan-out; co-serving plus the `gist_canonical_complete` trust signal removes drill round-trips on both gist-sufficient queries (no drill reflex justified) and gist-insufficient ones (fact arrives in the first dispatch). Expected lattice dispatch count converges toward the rag baseline's ~138 on the same pattern.
- **Served ratio (clause 2)**: with the fan-out removed, the episode-level served_read_tokens ratio should recover from 1.0499 toward the measured ~2.4× per-dispatch ceiling, modulo forced drills and the small per-dispatch cost of the co-served record. Whether it clears the 1.25 bar is a **longhaul5 gate measurement**, not asserted here.
- **Clause-2 accounting stays honest**: co-served bytes are metered in the same dispatch by the same consumer-tokenizer metering landed in `3902c59`.

## Out of scope (unchanged)

Track A's lazy-compaction work owns `memory_store.py`'s ingest/lifecycle/summarization code; this track touched the retrieval serving path only. No verifier/scorer/schema/policy changes; the presentation envelope extension is a backend property per the charter.
