# DML lattice-core foundation audit — 2026-12-04

**Scope:** current working tree at `3ec256f` plus the uncommitted architecture review. This is a code-and-local-probe audit, not a station campaign rerun. No source behavior was changed.

**Status vocabulary:** **EXISTS** = implementation is present; **WIRED** = reachable from a real legacy or receipted path; **DEAD** = present but not called by the path that needs it; **MISSING** = required mechanism is absent; **BROKEN** = reachable behavior violates a mission invariant. A component can be wired in the legacy path and dead or missing in the receipted path.

## Five most critical gaps

1. **Aging/abstraction is not a safe state transition.** It drops scope/trust, duplicates active nodes on repeated passes, refreshes timestamps, can raise fidelity, and lets a later decay pass regress gist level. Enabling it in the receipted store would create correctness and tenant-isolation failures, not compaction.
2. **Receipted automatic merge/compaction is absent.** Legacy merging works, but receipt append bypasses it. Merely removing `no_merge=True` changes the canonical request/digest without calling `_try_merge`; wiring the legacy mutation into the journal would also invalidate receipt and full-record-digest semantics.
3. **The read path is not gist-first and does not traverse lineage.** `level` has no ranking role. Main retrieval returns a flat scored top-k and compacts whatever it selected; `summary_of` is used by maintenance, not read-side drill-down.
4. **Degraded-node → RAG failover is dead.** A live probe returned a 0.01-fidelity item with zero calls to `MultiRAGStore.report_all`. `MultiRAGStore` is backend fanout/comparison machinery, not a scoped lineage archive failover.
5. **Full write/read economics cannot be measured today.** Reader-dispatch accounting exists, but summarizer/merge/abstraction token usage is not returned or recorded, lattice paths do not call `m8_accounting`, and campaign maintenance is hardcoded to zero.

## Status summary

| Area | Status | Code-verified finding | Live check |
|---|---|---|---|
| 1. Merge / compaction | **EXISTS; WIRED (legacy); DEAD (receipted); BROKEN as durable automatic compaction** | `_try_merge` merges unpinned legacy writes; receipt append directly appends a new record and never invokes it. Explicit receipted promotion is durable but caller-directed and not automatic. | Merge probe: two unpinned writes → one active item, two lineage items, three summarizer calls. |
| 2. Aging / decay | **EXISTS; BROKEN; DEAD in receipt/MCP/server paths** | The sigmoid formula is bounded and age-monotonic in isolation. The combined decay+abstraction state machine is not monotonic and is not idempotent. Receipt journals never start aging. | Formula probe passed monotonic/bounds assertions. Combined probe: gist level 4→1, source fidelity 0.0644→0.1288 on the next decay application, and the next public step added another node. |
| 3. Abstraction ladder / lineage | **EXISTS; BROKEN; lineage lookup WIRED only to maintenance** | Abstraction adds an active node and retains the source. Its constructor drops scope, trust, kind, expiry, and provenance. `lineage_items` can resolve registered sources, including after export/import, but retrieval does not call it. | Probe: active count 1→2→3; strict-scope result contained only the original; lineage resolved source ID 0 before and after restore. |
| 4. Retrieval traversal | **EXISTS/WIRED as flat weighted vector retrieval; MISSING gist-first/traversal** | Salience and fidelity affect score; `level` does not. `lattice_neighbors` exists, but main retrieval never follows it. An auxiliary page catalog uses neighbor IDs only for a causal-overlap score. | Equal-vector, salience/fidelity/recency-controlled probe selected level-0 ID 0 over level-4 ID 1 at `top_k=1`. |
| 5. RAG drill-down | **EXISTS; DEAD** | `retrieve_context` selects, suppresses, and compacts DML items without inspecting degraded mode, lineage, or RAG. `primary_report` just returns the first backend report. | Spy probe: returned fidelity 0.01; `report_all` calls `[]`. |
| 6. Economics instrumentation | **EXISTS as partial helpers; MISSING end-to-end; WIRED only around campaign reader calls** | `Summarizer` returns only text. `GPTRunner.last_usage` is not propagated. Accounting/metering classes have no lattice call sites. Context token counts are estimates, and terminal maintenance tokens are zero by construction. | Existing accounting tests passed, but repository reference inspection found only accounting tests and the development integration, not merge/aging/retrieval instrumentation. |

## 1. Merge and compaction

### What exists and who calls it

- `MemoryStore.ingest` calls `_try_merge` unless `_merge_disabled(meta)` is true (`dml_core/daystrom_dml/memory_store.py:170-210`).
- Candidate matching requires the four scope fields plus thread/project/relationship, kind/phase, trust, lifecycle, claim key, and expiry; an incoming claim key also requires equal claim values (`memory_store.py:23-35,775-803`).
- A merge concatenates text, summarizes the combined text, pairwise-averages embeddings, refreshes the surviving item's timestamp, and archives the incoming item only in lineage (`memory_store.py:805-852`). It is not a bounded, order-independent compaction algorithm and can flatten conflicting claims into one summary.
- **Legacy callers with merging enabled:** `DMLAdapter.ingest` (`dml_adapter.py:595-630`) and `ingest_agentic` (`dml_adapter.py:687-727`). Both pass caller metadata without forcing `no_merge`. `MemoryStore.add` also delegates to `ingest` (`memory_store.py:416-436`).
- Every ordinary new legacy item is summarized at ingest; a merge summarizes again, and the archived incoming child is summarized too (`memory_store.py:193-204,822-846,966-979`). The probe observed **three summarizer calls for two writes and one merge**.

### Why receipts do not merge

- `canonical_request` rejects metadata that conflicts with `no_merge=True` and then writes that flag into the canonical request (`services/receipt_ingestion.py:112-141`). Supplying `no_merge=False` is therefore rejected, not honored.
- More importantly, `append_receipted` constructs a `MemoryItem` dictionary itself and appends it to `payload["items"]` (`receipt_ingestion.py:217-240`). It never calls `MemoryStore.ingest`, `_best_match`, or `_try_merge`. **Deleting the pin alone would enable no merge.**
- `DMLAdapter.ingest_memory_receipted` explicitly describes a journal-only, no-merge/no-promotion operation and calls `append_receipted` (`dml_adapter.py:2130-2160`).
- A separate explicit derivation path exists: `promote_receipted` binds exact source IDs and full-record digests, preserves sources, embeds caller-supplied derived text, and appends a new level-1 record with source proofs (`services/receipt_promotion.py:47-72,91-176,211-316`). Normal receipt records permit singleton promotion but refuse multi-source merge while `no_merge` is true (`receipt_promotion.py:91-125`). This is durable manual promotion, not ingest-time semantic merging.

### What breaks if the receipt pin is simply removed

1. **No behavior is enabled:** the direct append path still bypasses `_try_merge`.
2. **Idempotency identity changes:** `no_merge` is part of canonical JSON and its SHA-256 request digest (`receipt_ingestion.py:131-141`). Reusing a key with the old and new policy is a different request and must conflict rather than replay the old receipt.
3. **Historical receipts cease to describe current mutable records:** legacy merge mutates an existing item's text, embedding, timestamp, metadata, and `summary_of` while returning the old ID (`memory_store.py:816-852`). An append receipt's acknowledged `result.memory` would become stale.
4. **CAS preconditions break:** update, promotion, supersession, and retirement bind full-record digests. A later semantic merge changes those digests without the corresponding caller decision or a receipted mutation (`receipt_update.py:100-113,224-247`; `receipt_promotion.py:135-145`).
5. **The M8 bridge's ownership invariant breaks:** it expects exact acknowledged records by ID and compares retrieved source identity/metadata to those records (`services/m8_dml_memory.py:96-109,228-254`). Silent mutation or collapsed IDs invalidates that projection.

### Minimal repair spec

Keep the existing append API immutable. Add a **versioned, explicit, receipted compaction operation** built on the promotion pattern:

- Similarity may nominate candidates, but compaction binds exact source IDs and full-record digests, exact scope/lifecycle/trust/claim compatibility, derived text, model identity, and an idempotency key.
- Prepare summary and its embedding outside the writer lock; commit one new derived ID with immutable source proofs in one CAS transaction. Never mutate an append receipt's source record. Re-embed derived text once; do not pairwise-average source vectors.
- If ingest-time automatic compaction is required, make it a new opt-in request schema/policy that invokes this operation. Do not reinterpret existing `dml-append-request-v1/v2` requests.
- Preserve conflicts as separate claims or explicit conflict links; a single generated summary must not adjudicate contradictory values.

**Proof tests:** two compatible sources produce one new derived ID while source bytes and historical receipts remain unchanged; exact retry returns the same receipt without model work; changed source digest, cross-scope source, conflicting claim value, expired/untrusted source, and competing writer all fail closed; restart/replay preserves lineage; a contradiction fixture retains both values and attribution.

## 2. Aging and decay

### Runtime wiring

- `MemoryStore` defaults `start_aging_loop=True`, but `DMLAdapter` always constructs it with `False`, then starts it only when the adapter caller requested aging **and** the journal is not a receipt schema (`memory_store.py:96-160`; `dml_adapter.py:426-445,505-511`). Thus a direct legacy adapter can run aging by default; receipt-journal adapters never do.
- The legacy callback runs `decay_step` and persists DML state (`dml_adapter.py:2020-2023`). MCP explicitly constructs the adapter with aging off (`dml_mcp/dml_mcp_server.py:33-44`), as does the FastAPI server (`daystrom_dml/server.py:169`). The selected-profile test asserts no mutating background workers (`dml_core/tests/test_production_profile_integration.py:392-403`).
- The background loop runs every five seconds and catches/logs all exceptions (`memory_store.py:889-900`); a repeatedly failing aging pass can therefore remain silent at the API health level.

### Formula versus full-state behavior

- `_apply_decay` computes `sigmoid(beta_r * recency - beta_a * age)`, clamps fidelity to `[0,1]`, and derives level in `[0,K]` (`memory_store.py:902-909`). With a fixed timestamp, nonnegative decay parameters, and no other mutation, increasing age makes both fidelity nonincreasing and level nondecreasing. The probe verified this over 0–100,000 hours.
- With test parameters `beta_a=.08`, `beta_r=.2`, `K=4`, even age zero maps a fresh item to fidelity **0.549834**, level **1**; this is not an identity/no-op first pass.
- The combined pipeline is not monotonic: abstraction sets a fresh timestamp, raises fidelity by up to 0.5, increments level, and halves source fidelity (`memory_store.py:919-935`). The next decay pass recomputes level from age/fidelity. The probe observed gist level **4→1** and source fidelity **0.064378→0.128756** when decay was reapplied at the same effective clock.
- The public step is not idempotent. It marks the source `abstracted` but never checks that marker before abstracting again (`memory_store.py:911-939`). The probe observed active counts **1→2→3** over two public steps.

### Summary correctness after decay/correction

- Ordinary decay does not change item text, so an existing cached summary does not become stale merely because fidelity fell.
- Receipted content update is specially guarded: it retains the old summary but records `content_update_decision`; `cached_summary` then ignores the stale summary and falls back to corrected text (`memory_store.py:58-75`; `receipt_update.py:240-243`). The probe confirmed both the stale behavior without that marker and corrected-text behavior with it.
- **Derived summaries are not protected.** Neither abstraction nor promotion stores a runtime check comparing the source's current digest before serving a derived summary. Source correction/supersession does not cascade to derived records; the promotion contract explicitly treats derivations as independent snapshots. A cold gist can therefore survive after its source is corrected.

### Minimal repair spec

First fix the pure legacy state machine, then add durable receipted maintenance:

- Preserve original/source timestamps; never refresh recency as a side effect of abstraction.
- Make fidelity nonincreasing and level nondecreasing across the entire public `decay_step`, cap level at `K`, and do not give a gist a fidelity boost.
- Track the last decay/abstraction transition and skip an already-abstracted source. Repeating the same effective-time pass must change no records and make no model calls.
- Store source digest(s) on derived records. A correction/supersession must invalidate, supersede, or regenerate affected derivations before they can be served.
- For receipt journals, add an explicit idempotent `age/abstract` receipt operation with source digests and CAS, or an offline owned maintenance job that emits those receipts. Do not start the current mutating thread against the receipt authority.

**Proof tests:** property-based nondecreasing-time sequences assert bounded monotone fidelity/level and no duplicate summaries; a same-time second pass is byte-identical with zero summarizer calls; correction after abstraction prevents stale gist retrieval; two maintenance workers produce one receipted transition; restart/replay yields the same state.

## 3. Abstraction ladder and lineage

### Verified behavior

- `_abstract_low_fidelity` summarizes every eligible active item and appends a new active `MemoryItem`; the original remains active (`memory_store.py:911-939`). This is node growth, not active-set compaction.
- The decisive constructor is `memory_store.py:919-929`:
  - `timestamp=time.time()` refreshes recency;
  - `fidelity=min(1.0,item.fidelity+0.5)` raises authority;
  - `level=item.level+1` advances the ladder;
  - `meta={"abstracted_from":item.id,"summary":summary_text}` drops all source metadata before lattice placement is added.
- Consequently tenant/client/session/instance, thread/project/relationship, kind/phase, trust, lifecycle, claim/expiry, source, and provenance are absent. Strict-scope retrieval filters on those fields (`memory_store.py:1066-1090`), so the gist disappears from its own scope. The probe returned only original ID 0 and excluded gist ID 1.
- `summary_of` and `_lineage` do preserve resolvable IDs. `_register_lineage` stores every new item, export includes lineage, and `lineage_items` resolves IDs (`memory_store.py:461-512,831-850,944-945,1133-1135`). The probe resolved the original before and after export/import. Capacity eviction also leaves archived lineage objects, although that is not exposed as a read-side drill-down API.
- The only production-code caller of `lineage_items` is `run_repair_cycle`, which regenerates summaries from children (`maintenance.py:26-73`). It is not called by `retrieve_context`.
- The repository test `test_decay_adjusts_abstraction_level` only checks that some level rises and fidelity is at most one (`tests/test_dml.py:151-160`). There is no repository test for abstraction metadata preservation, repeated-pass idempotence, or abstraction lineage resolution. The scratch probe covered those gaps.

### Minimal repair spec

- Construct the gist from a deep copy of source authority metadata, then update only derivation-specific fields. Preserve all scope/trust/kind/lifecycle/expiry/provenance fields and attach exact source digest(s).
- Replace the source in the **active retrieval projection** with the gist while retaining the source in immutable lineage/archive. For multi-source compaction, replace N active sources with one gist; do not leave both sides eligible for ordinary retrieval.
- Keep source timestamp and non-boosted fidelity, cap level, and make the transition idempotent. Separate active-read compaction from physical storage reclamation; lineage retention means byte savings require an explicit retention policy.
- Expose a bounded, scope-checked lineage resolver returning source records and digests. Use it from read drill-down, not only maintenance.

**Proof tests:** after aging, strict-scope retrieval returns the gist and not the raw duplicate; trust/expiry/supersession policies still apply; repeated aging adds no nodes; active count is nonincreasing and N-source compaction reduces it; lineage resolves exact source text/vector/digest after eviction and restart; wrong-scope lineage lookup fails closed.

## 4. Retrieval traversal and relationship schema

### What the current retrieval actually does

- Core scoring is `cosine + eta*recency + gamma*salience + kappa*fidelity`, followed by a similarity floor and top-k (`memory_store.py:855-872,989-1051`). **`level` is absent.** The equal-score probe selected the lower-ID level-0 record, not the level-4 gist.
- `LiteralRetriever` prefers level-0 text and nearby chunks from the same source (`retrievers.py:32-90,167-204`). That is literal document-window expansion, not lattice traversal.
- `PersistentVectorIndex.search` is flat cosine top-k over opaque payloads (`persistent_index.py:107-129`).
- `select_scoped_context` calls strict-scope `retrieve_filtered`, then recent fallback on an empty result; lifecycle suppression is an eligibility predicate (`services/scoped_retrieval.py:73-108`). It does not expand neighbors or lineage.
- `retrieve_context` goes directly from item selection to survival-ledger/personality additions and bounded compaction (`dml_adapter.py:2620-2704`). `compact_context` calls `cached_summary` for every selected level (`services/context.py:18-54`). This is summary rendering of a flat selection, not gist-first traversal.
- The campaign bridge then maps selected items back to their original `MemoryEvent` records and presents those records (`services/m8_dml_memory.py:216-260`), so even cached legacy summaries are not the campaign's answer evidence.

### What “relationship metadata” means today

There is no typed relationship-edge record or graph query engine. The current schema has four different things often conflated as relationships:

1. **Scope/partition labels:** `tenant_id`, `client_id`, `session_id`, `instance_id`, `thread_id`, `project_id`, `relationship_id`, plus kind/phase/trust/lifecycle/claim keys. These drive exact filtering and merge compatibility (`memory_store.py:23-35,1066-1090`).
2. **Lineage IDs:** `summary_of`/`children`, which link derived nodes to sources.
3. **Placement/neighbor metadata:** grid coordinates and up to eight nearest-embedding `lattice_neighbors` assigned at ingest (`memory_store.py:574-650`). These are untyped, similarity-derived IDs.
4. **Free-form metadata:** source/provenance/conflict fields can be present in `meta`, but are not a core typed edge schema.

The reviewer is correct that main retrieval does not traverse lattice edges. A precision qualifier: neighbor metadata is not completely unused. The auxiliary `DMLSemanticPageCatalog` intersects `causal_anchor_ids` with `lattice_neighbors` for a bounded score (`context/adapters/dml_catalog.py:203-220`), and visualizers render the links. Neither behavior traverses the graph or affects `retrieve_context`.

### Minimal repair spec

Implement a two-phase read contract rather than adding generic graph walking:

1. Select scoped, lifecycle-eligible **active gist/summary nodes** using the existing similarity/recency/salience/fidelity score. Return level, fidelity, lineage handles, and source digests.
2. On an explicit detail request or a declared degradation policy, resolve `summary_of` through the bounded lineage resolver, recheck scope/lifecycle/digests, and return exact source detail. Only then invoke archive RAG if local detail is unavailable or stale.

Bounded one-hop `lattice_neighbors` expansion can be an ablation later, with scope/lifecycle revalidation; it is not necessary for the mission's gist → lineage → archive path.

**Proof tests:** a controlled fixture selects a gist without a raw duplicate; detail request returns the exact source; low-fidelity gist follows the declared drill-down policy; cross-scope/wrong-digest neighbors and lineage are rejected; healthy high-fidelity reads pay no expansion cost. Include a level-ablation proving any win comes from the new traversal rather than prompt wording.

## 5. RAG degraded-mode drill-down

### Verified status

- `MultiRAGStore.report_all` embeds a prompt and calls each available backend; `primary_report` returns `reports[0]` without even selecting the first available report (`multi_rag.py:339-418`). This is backend comparison/fanout.
- `DMLAdapter.compare_responses` and the server RAG comparison endpoint call `report_all`; main `retrieve_context` does not (`dml_adapter.py:1120-1122,2523-2704`).
- There is no degraded-mode branch, `lineage_items` call, or RAG invocation in `retrieve_context`. The live spy returned a 0.01-fidelity entry and observed zero RAG calls.
- The RAG backend protocol accepts only an embedding and `top_k`, with no source-ID, digest, scope, or lineage filter (`multi_rag.py:27-52`). A raw semantic RAG query is therefore not a safe exact drill-down mechanism.
- Receipt ingestion does not mirror to RAG (`dml_adapter.py:2134-2144`). A durable archive mapping must exist before receipted drill-down can work.

### Minimal repair spec

- Persist archive records keyed by immutable source/event ID, full-record digest, embedding identity, and exact scope. Point each gist's lineage handles at those keys.
- Add an exact scoped archive fetch API; do not implement drill-down as an unfiltered prompt embedding search. Extend backend protocols only as needed for exact IDs/digests.
- In `retrieve_context`, apply a declared degradation policy after gist selection. Resolve local lineage first; if detail is absent/stale, fetch archive records by ID/digest. Return explicit `degraded`, `drilldown`, source, and archive-miss telemetry. Never silently substitute an unrelated semantic match.
- Fix primary backend selection if it remains public: choose an explicitly configured available backend or report failure, not `reports[0]` unconditionally.

**Proof tests:** healthy gist causes zero archive calls; degraded gist performs exactly one exact scoped fetch for the expected source IDs; local lineage avoids archive cost; wrong scope/digest and archive miss return explicit degradation without stale or cross-tenant content; repeated reads honor the declared cache/cost policy.

## 6. Economics instrumentation

### What can and cannot be measured today

- `Summarizer.summarize` returns only a string, and `LLMSummarizer` discards everything else (`summarizer.py:12-28`). `GPTRunner` can hold `last_usage` for some backends (`gpt_runner.py:159-181,197-207`), but no memory operation reads, attributes, or persists it. Other backends may not supply usage at all.
- `DevelopmentAccounting` records admitted reader input/output token IDs and caller-reported stage metrics (`services/m8_accounting.py:47-160`). `EpisodeMetering` can record embedding, wall/CPU stage, disk, and caller-reported GPU metrics (`m8_accounting.py:384-450`). Neither has a summarizer input/output token channel or automatic lattice hooks.
- Repository references to those classes are tests plus `test_m8_development_integration`; no merge, abstraction, `MemoryStore`, `DMLAdapter`, or `MultiRAGStore` path constructs them. They are available building blocks, not current lifecycle measurement.
- Context reporting labels token counts as estimates (`services/context.py:103-107`). `MultiRAGStore` also estimates rendered context tokens (`multi_rag.py:372-390`).
- Campaign terminals set `maintenance_tokens: 0` and explicitly state that no maintenance model is used (`services/episode_outcomes.py:19-26,82-95`). This cannot measure merge/summarize/abstract cost.
- Legacy full ingest embeds for DML and then calls `rag_store.add_document` without passing the vector, causing a second embedding (`dml_adapter.py:607-624`; `multi_rag.py:304-309`). Any economic repair must count dual writes/storage and repeated merge summarization.

**Conclusion:** existing code can provide partial reader-dispatch usage and rough context estimates. It cannot produce a defensible write-cost versus read-cost or cost-per-correct-success comparison today.

### Minimal repair spec

Add one failure-inclusive `MemoryCostEvent` stream shared by legacy and campaign harnesses:

- Fields: operation/event ID, store revision, stage (`ingest`, `merge`, `abstract`, `repair`, `retrieve`, `drilldown`, `checkpoint`, `rebuild`), model/tokenizer identity, exact input/output tokens or `None + usage_unknown`, embedding tokens/calls, wall/CPU/GPU observations, bytes read/written, and estimated-vs-exact labels.
- Capture usage at the actual summarizer backend boundary and propagate it through `Summarizer`; instrument `_try_merge`, `_abstract_low_fidelity`, repair, embedding calls, `retrieve_context`, archive drill-down, persistence, and RAG mirror writes.
- Feed those events into `EpisodeMetering`/durable evidence rather than maintaining a separate reader-only total. Never convert missing usage to zero. Charge failed and duplicate attempts.
- Run paired workloads varying writes N and reads Q, then report the crossover against strong versioned hybrid/reranked RAG. Output tokens alone are not the denominator.

**Proof tests:** known summarizer usage produces exact per-merge totals; unknown usage makes total cost unknown; two writes/one merge attribute all three current summarizer calls (or the repaired call count) to the correct stages; aging and drilldown appear in maintenance/read costs; reader prompt tokens come from the exact compiled request; dual embedding and storage writes are counted once per actual backend call.

## Focused verification performed

Environment: Python **3.12.13**, SQLite **3.53.4**, repository branch `codex/remote-vllm-candidate`, HEAD `3ec256f`. No full-suite or station campaign was run.

### Existing tests

Command shape (all selected tests in one run):

```bash
PYTHONPATH=dml_core DML_SKIP_VENV_REEXEC=1 \
DYLD_LIBRARY_PATH=~/Library/Caches/dml-test-sqlite \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
~/Library/Caches/dml-m8-venv/bin/python -m pytest \
  dml_core/daystrom_dml/tests/test_dml.py::test_merging_stabilises_memory_count \
  dml_core/daystrom_dml/tests/test_dml.py::test_decay_adjusts_abstraction_level \
  dml_core/daystrom_dml/tests/test_dml.py::test_ingest_assigns_first_class_lattice_metadata \
  dml_core/daystrom_dml/tests/test_summary_cache.py \
  dml_core/daystrom_dml/tests/test_maintenance.py \
  dml_core/tests/test_production_profile_integration.py::test_selected_profile_never_starts_mutating_background_workers \
  dml_core/tests/test_promotion_integration.py::test_singleton_public_receipt_can_promote_without_relaxing_no_merge \
  dml_core/tests/test_m8_accounting.py -q \
  --junitxml=~/.hermes/cache/scratch/dml-lattice-core-focused.xml
```

**Result: 25 tests, 0 failures, 0 errors, 0 skipped**, confirmed from JUnit XML. These passes establish current legacy merge/caching/maintenance, no-background-worker, explicit singleton promotion, and accounting-helper behavior. They do not contradict the defects above because those invariants lack repository coverage.

### Scratch probe

`~/.hermes/cache/scratch/dml_lattice_core_probe.py`, run with the same environment. Final result: all six probe blocks passed their assertions and emitted JSON.

Key emitted observations:

- Merge: `active_count=1`, `summary_of=[0,1]`, `lineage_ids=[0,1]`, `source_ids=["a","b"]`, `summarizer_calls=3`.
- Decay formula: nonincreasing bounded fidelity and nondecreasing bounded level across 0, 1, 24, 168, 720, and 100,000 hours.
- Abstraction: two active nodes after one public step and three after the next; gist metadata contained only derivation/lattice fields; strict scope returned `[0]`; source fidelity `0.064378→0.128756`, gist level `4→1` on reapplied decay; restored lineage contained source 0.
- Ranking: selected level-0 ID 0 over level-4 ID 1 under otherwise identical scores.
- Corrected summary: the update-decision marker returned corrected text; without it, the stale summary was returned.
- RAG: returned fidelity `0.01`, `rag_report_all_calls=[]`.

## Repair order and stop gates

1. **Correctness first:** repair abstraction/decay invariants, metadata/lineage preservation, and derived-summary invalidation. Do not enable current aging on receipted data.
2. **Durable write transitions:** add explicit receipted merge/compaction and maintenance operations with immutable receipts and CAS. Keep semantic merge behind an experimental opt-in.
3. **Read protocol:** wire active-gist selection → bounded lineage detail → exact scoped archive failover. Only then run gist/drill-down quality tests.
4. **Lifecycle accounting:** instrument every actual write, maintenance, read, and archive call before benchmarking. Unknown cost remains unknown.
5. **Gated evidence:** run component ablations (no-merge, no-aging, no-lineage, no-failover) and paired cost/fidelity workloads. Stop if scope/trust or correction fidelity fails, if lineage cannot recover exact detail, or if total lifecycle cost does not cross the strong baseline at a useful Q/N.

The receipted journal, explicit promotion proof, lifecycle filters, and `cached_summary` content-update guard are useful foundations. The mission-critical missing piece is not another ranking tweak: it is a correct, durable, instrumented state-transition protocol connecting those foundations.
