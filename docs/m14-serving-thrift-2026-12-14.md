# M14 Track B — serving-plan thrift (2026-12-14)

**Status: built, validated, merged (`a1711ee` → `c5c677f`). Targets the M14 charter's defect 2 (drill-down fan-out spends the served-evidence advantage). Frozen tool schema, verifier, scorer, and the RAG arm are untouched; the change is a declared property of the m12 runner's lattice serving backend.**

## The defect (sealed, `docs/m13-gate-longhaul4-2026-12-14.md`)

Per dispatch, the lattice serves ~2.4× cheaper than the flood; at episode level clause 2 netted **1.0499** against the 1.25 bar because lineage drill-down round-trips raised dispatch counts (replay pattern: **211 lattice vs 138 rag**). The gist is usually sufficient after the v2 compaction fix (cold_gist 42/42 ties with zero drill-down need), so the fan-out was largely unforced.

## The build (`dml_core/scripts/m12_longhaul/runner.py`, `LatticeRetrieveBackend`)

1. **Co-serve on incomplete canonical coverage.** When a serving plan's TOP item is a gist (level > 0), the backend assesses the gist's served text for canonical-form coverage of the served fact set: the current tip (max `claim_version` per `claim_key`) of each level-0 lineage leaf whose `claim_key` is in the query's declared `target_facts`. Coverage means the frozen `status_value` terminal form ` is <value>.` appears in the gist text (mid-sentence mentions do not count — `test_canonical_form_helpers`). If coverage is incomplete, the missing tip's **highest-relevance level-0 lineage source is appended to the SAME dispatch** as a `co_served_source` presentation entry (`co_served_for` = the gist id), capped at one per dispatch — one dispatch instead of a drill round-trip. Relevance is cosine similarity under the adapter's own embedder (the same ranking fixture the retrieval path uses); lineage order breaks ties. Gist-complete plans stay gist-only; record-topped plans never co-serve.
   - The fact set is derived from the gist's own lineage handles and the query's declared target facts only — **the answer key is never consulted**.
   - Multilevel lineage (a gist whose one-hop source is itself a gist) resolves recursively to level 0, scope-checked at every hop; cycles fail closed by visitation.
   - Served-payload metering runs **after** the append, so co-served bytes are metered with the consumer tokenizer automatically — clause-2 accounting stays honest: co-serving slightly raises per-dispatch served bytes while removing whole drill dispatches.
   - Honest edge cases: a lineage with no canonical-form fact owes nothing (`gist_canonical_complete: True`); an envelope naming a gist whose lineage resolves to nothing is declared **incomplete/unverifiable** (`False`) with nothing to co-serve — declared, never inferred.
2. **Sufficiency metadata.** Every served gist entry of the backend-owned `dml-serving-level-report-v1` envelope gains `gist_canonical_complete: bool`; each dispatch record gains `co_served: {gist_id, source_id, reason: "incomplete_canonical_coverage"} | None`. Both are **additive only** — no existing field changed; record entries are never annotated (matrix-level test proves it), so old consumers of the report still validate.
3. **Declared configuration.** Thrift is the declared default: `co_serve: bool = True` in the backend constructor, and the gate path (`runner.py:1440`) constructs the backend with the default. The pre-Track-B plan stays selectable via `co_serve=False` for regression comparison; the behavior is declared in the backend identity as `co_serving: "lineage_source_on_incomplete_canonical_coverage" | "off"`.

## Tests (10 new, `dml_core/tests/test_m12_longhaul_runner.py`)

- Complete coverage stays gist-only; no co-serve append.
- Incomplete coverage co-serves the right tip: relevance-ranked pick among multiple missing tips; multilevel lineage resolved to level 0.
- Cap one co-served source per dispatch; record-topped plans never co-serve.
- `co_serve=False` disables both the annotation and the append (the before/after seam).
- Metering includes co-served bytes in the same dispatch's served-payload accounting.
- Vacuous lineage vs unverifiable lineage declared honestly (see edge cases above).
- Canonical-form helper semantics (terminal ` is <value>.` only).
- **Dispatch-count reduction, drill-shaped scenario**: a policy that retrieves and drills iff the served payload lacks the fact's canonical terminal statement goes **2 dispatches → 1** with co-serving on, and the single dispatch carries the canonical fact.
- **Matrix-level envelope proof**: every lattice row's served gist entry declares `gist_canonical_complete` (bool), record entries are never annotated, and any co-served source rides the same dispatch record (items + metered payload), never a new dispatch.

## Validation (2026-12-15, this worktree)

- `test_m12_longhaul_runner.py`: 40/40 green.
- Targeted suites (m12 runner/longhaul/freeze/metering/score-gate/clause2-rescope/summarizer-station, m11 longhaul + economics + runner + adapter): green (same venv/env pattern: `~/Library/Caches/dml-m8-venv`, `PYTHONPATH=dml_core`, `DML_SKIP_VENV_REEXEC=1`, `DYLD_LIBRARY_PATH=~/Library/Caches/dml-test-sqlite`).
- Full `dml_core` suite: pass/fail set identical to base `98beabb` (the 884 shared failures are pre-existing environment gaps — missing fastapi/httpx/vllm deps; the 19-error delta is the sparse checkout lacking `.github/scripts`, not this change).
- `ruff check` clean on both touched files.
- Frozen schema, verifier, scorer, v5 policy, and the RAG arm untouched (diff: `runner.py` +209, test file +344 only).

## Expected effect at gate scale

- **Dispatch count**: the synthetic drill-shaped scenario demonstrates 2 → 1. At the longhaul4 replay pattern, the 73-dispatch surplus (211 vs 138) was the unforced drill fan-out; co-serving plus the `gist_canonical_complete` trust signal removes drill round-trips on both gist-sufficient queries (no drill reflex justified) and gist-insufficient ones (fact arrives in the first dispatch). Expected lattice dispatch count converges toward the rag baseline's ~138 on the same pattern.
- **Served ratio (clause 2)**: with the fan-out removed, the episode-level served_read_tokens ratio should recover from 1.0499 toward the measured ~2.4× per-dispatch ceiling, modulo forced drills and the small per-dispatch cost of the co-served record. Whether it clears the 1.25 bar is a **longhaul5 gate measurement**, not asserted here.
- **Clause-2 accounting stays honest**: co-served bytes are metered in the same dispatch by the same consumer-tokenizer metering landed in `3902c59`.

## Out of scope (unchanged)

Track A's lazy-compaction work owns `memory_store.py`'s ingest/lifecycle/summarization code; this track touched the retrieval serving path only. No verifier/scorer/schema/policy changes; the presentation envelope extension is a backend property per the charter.
