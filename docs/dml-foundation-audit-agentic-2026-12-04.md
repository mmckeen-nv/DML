# DML agentic-path foundation audit — 2026-12-04

**Auditor:** agentic-path foundation audit, kimi-k3.1-pro  
**Decision:** **NOT YET A LEARNING SYSTEM — repair the durable state boundary before closing the outcome loop.**  
**Source:** working tree on `codex/remote-vllm-candidate`, final audit HEAD `836b77c9e93d27bd199147bb0121aedd2e477b13`. HEAD advanced from `3ec256f` during the audit; the concurrent commit changed only unrelated M10 files, and every audited source file remained identical to the initial baseline. Pre-existing unrelated working-tree changes were left untouched.  
**Scope:** `ingest_agentic`, schema/promotion, `retrieve_context` and both routers, episode outcome capture, the Hermes cookbook seam, and both evaluation paths. This was a local source audit plus lightweight live probes, not a model-quality campaign or a review of raw M8–M10 evidence.

## Verdict and top-five gaps

DML currently has **persistent raw episode-like records, text/vector retrieval, separate terminal-outcome accounting, and an optional Hermes distillation worker**. It does not have an authoritative scratch → verified → durable lifecycle, a default retrieval path that reliably surfaces those records as cookbooks, or a measured outcome → memory → reuse → outcome loop. More ingested runs therefore mean more raw records, not automatically better evidence or better later performance.

| Rank | Gap | Status | Consequence |
|---:|---|---|---|
| **1** | **Promotion is neither persistent nor authoritative for retrieval.** Raw `MemoryStore` writes persist, but the three promotion stores are process-local lists; retrieval never consults them. Scratch and even `outcome="fail"` records are retrievable before promotion. | **BROKEN / MISSING** | The system cannot distinguish an unverified attempt from a trusted reusable recipe, across restart or within one process. |
| **2** | **The learning loop is open.** Real episode terminals become evidence JSON, not agentic memories. The separate Hermes hook writes raw tool events, but there is no verified recipe-use/outcome feedback loop. | **MISSING** | Success/failure capture does not itself improve later tasks; bad recipes cannot be systematically reinforced, repaired, or suppressed from downstream evidence. |
| **3** | **Default cookbook retrieval is misrouted and most router policy is decorative.** Real agent queries resolve to `chat`, whose default kinds exclude `action`; threshold, token budget, allocation, recency, and commitment overrides are not applied. | **BROKEN / DEAD** | A stored relevant run can be invisible by default. When explicitly requested, ranking is flat text/vector recall rather than task/applicability-aware cookbook selection. |
| **4** | **The write/schema contract is too weak and partly ignored.** Provenance and outcome are optional, invalid input is silently dropped with the same `None` return as success, nested promotion configuration is ignored, and the agentic write API is unavailable on the receipted production profile. | **BROKEN / MISSING** | Records lack stable task/verification/applicability semantics, callers cannot acknowledge or repair failed writes, and the strongest durable store cannot be used by `ingest_agentic`. |
| **5** | **There is no valid transfer evaluation.** The documented `eval/harness` is a simulation and currently does not import; the real episode harness measures synthetic fixture QA, not cookbook transfer, and does not write terminals back as cookbooks. | **BROKEN / MISSING** | There is no evidence that an additional past run makes a new real task faster, cheaper, or more successful, or that transfer is safe. |

## Evidence and status legend

**Status terms:** **EXISTS** = implementation is present; **WIRED** = a real caller reaches it; **DEAD** = present but no meaningful production caller/effect; **MISSING** = required behavior is absent; **BROKEN** = present behavior contradicts its contract. Categories are combined where necessary.

### Live verification performed

Environment: Python 3.12.13 from `~/Library/Caches/dml-m8-venv/bin/python`, SQLite 3.53.4, `PYTHONPATH=dml_core`, `DML_SKIP_VENV_REEXEC=1`, and `DYLD_LIBRARY_PATH=~/Library/Caches/dml-test-sqlite`.

1. Ingested three fake past-task episodes through the real `DMLAdapter.ingest_agentic`, queried a related deployment task with the real `retrieve_context`, exercised manual/automatic promotion, closed and reopened the store, and checked schema/config behavior.
2. Queried with a coding/devops prompt under the plan phase and captured the actual `RouterDecision`. The router selected **chat**, requested `top_k=12`, `token_budget=300`, and `similarity_threshold=0.25`; the report used **top_k=10**, returned **370 tokens**, and left the store threshold at **0.32**. This confirms top-k is applied subject to the global cap while the router budget and threshold are not.
3. Reproduced the Hermes CLI seam using its actual `adapter.ingest` operation: one `kind="action"` cookbook event produced raw-store count 1 and scratch/verified/durable counts 0/0/0. Default retrieval returned no items with kinds `["note", "plan"]`; explicit `kinds=["action"]` returned the event.
4. `python -m daystrom_dml.eval.harness` failed with `ModuleNotFoundError: No module named 'daystrom_dml.eval.agent_schema'` from `eval/harness.py:11`.
5. Focused baseline tests: **62 passed, 0 failed, 0 errors, 0 skipped** (JUnit count, not dots):

```bash
PYTHONPATH=dml_core DML_SKIP_VENV_REEXEC=1 \
DYLD_LIBRARY_PATH=~/Library/Caches/dml-test-sqlite \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
~/Library/Caches/dml-m8-venv/bin/python -m pytest \
  dml_core/daystrom_dml/tests/test_agentic.py \
  dml_core/tests/test_episode_outcomes.py \
  integrations/hermes/tests/test_daystrom_dml_tool_cookbook.py \
  integrations/hermes/tests/test_daystrom_dml_cookbook_worker.py \
  -q -o addopts= \
  --junitxml=/Users/markmckeen/.hermes/cache/scratch/dml_agentic_audit_tests.xml
```

These green tests validate isolated existing behavior; they do not test persistence/gating, default cookbook recall, or transfer. Transient probe evidence hashes (SHA-256): probe script `1623f8cc9d2dedf27d6562592868c53819ef45b5e7c175728d79e5d227d76cf2`, probe JSON `65bd3a84c03c0e2354d3e9b013c832985286f8d5a9d8053e5bc53b3d49377e27`, JUnit XML `79c0c68adfd3fa689a72b70b935e41de2e1624347ec2154ccbfa73483abe9827`. Per the one-deliverable constraint, no second repository artifact was created.

## 1. Write path: `ingest_agentic` and schema

### Status

- **Raw legacy write: EXISTS / WIRED.** The method normalizes `MemoryKind`, applies procedural hygiene, embeds the text, writes `MemoryStore`, optionally mirrors RAG, creates a separate `MemoryEntry`, and persists DML state. The main-store write occurs **before** any promotion operation. ([dml_adapter.py:647-727](../dml_core/daystrom_dml/dml_adapter.py#L647-L727))
- **Promotion entry creation: EXISTS / PARTIALLY WIRED.** Actions, observations, and errors go to scratch; other kinds go directly to verified. This happens when agentic mode is on and a router object exists—even if that router is disabled. No transition to durable occurs here. ([dml_adapter.py:702-722](../dml_core/daystrom_dml/dml_adapter.py#L702-L722))
- **Schema: EXISTS / BROKEN AT THE EDGES.** `AgenticMemorySchema` validates a small metadata subset, but the adapter hardcodes `strict=True`; the README's nested `agentic_promotion.strict_mode`, `allow_action_observation`, and `commitment_threshold` settings are not read. Only top-level `commitment_threshold` or `dml.commitment_threshold` affects the pipeline, while the other two constructor values are hardcoded. ([agent_schema.py:70-127](../dml_core/daystrom_dml/agent_schema.py#L70-L127), [dml_adapter.py:404-411](../dml_core/daystrom_dml/dml_adapter.py#L404-L411), [README_AGENTIC.md:95-103](../dml_core/daystrom_dml/README_AGENTIC.md#L95-L103))
- **Caller result: BROKEN.** Rejection only logs and returns; success also returns `None`. No memory ID, promotion state, validation errors, or receipt reaches the caller. ([dml_adapter.py:678-685](../dml_core/daystrom_dml/dml_adapter.py#L678-L685))
- **Receipted production path: MISSING.** `ingest_agentic` is outside the production profile, and the serialized legacy mutation boundary rejects receipt-journal adapters. The existing durable append/promote APIs are separate. ([dml_adapter.py:85-97,647-654,1629-1635](../dml_core/daystrom_dml/dml_adapter.py#L85-L97), [receipt_ingestion.py:174-269](../dml_core/daystrom_dml/services/receipt_ingestion.py#L174-L269), [receipt_promotion.py:211-316](../dml_core/daystrom_dml/services/receipt_promotion.py#L211-L316))

### Required versus optional metadata today

| Field | Strict agentic-mode behavior | Notes |
|---|---|---|
| `text` | Practically required; empty text returns silently | No length/type contract beyond the truthiness check. |
| `kind` | Required and must be one of `action`, `observation`, `plan`, `artifact_ref`, `error`, `note` | The method argument supplies `meta["kind"]`. With agentic mode off, validation is skipped. |
| `phase` | **Optional**; if present, must be `plan`, `build`, `execute`, `debug`, or `reflect` | Non-strict standalone validation does not validate it. |
| `tool` | **Optional** | No type or vocabulary validation. |
| `outcome` | **Optional**; if present, must be `success`, `fail`, or `partial` | Non-strict standalone validation does not validate it. |
| `provenance` | **Optional**; if present, must be a dict containing `task_id`, `step_id`, `episode_id`, `timestamp` | Presence of those keys is checked, but not nonempty strings, finite time, or `code_ref`. |
| scope, goal/applicability, environment/tool versions, verification evidence, recipe lineage | **Not required; mostly no schema at all** | These are necessary for safe task transfer, not optional niceties. |

([agent_schema.py:12-45,83-127](../dml_core/daystrom_dml/agent_schema.py#L12-L45), [README_AGENTIC.md:105-131](../dml_core/daystrom_dml/README_AGENTIC.md#L105-L131))

The standalone non-strict validator still rejects an invalid `kind` when present; non-strict mode relaxes required-kind, phase, and outcome checks rather than disabling all validation. The live adapter probe confirmed that invalid phase/outcome was rejected without an exception or changed count, while a record with no phase, outcome, or provenance was accepted. It also confirmed that supplying nested `dml.agentic_promotion` values left the actual pipeline at threshold **0.75**, strict **True**, and allow-action/observation **True**.

### Additional fidelity/identity defect

The pipeline `MemoryEntry` does not inherit the main item's ID or fidelity. It defaults to `id=0`, `fidelity=0.5`, while the raw `MemoryStore` item defaults to fidelity 1.0. Promotion decisions can therefore be made on values unrelated to the retrieved record. ([promotion_pipeline.py:14-30](../dml_core/daystrom_dml/promotion_pipeline.py#L14-L30), [dml_adapter.py:687-713](../dml_core/daystrom_dml/dml_adapter.py#L687-L713), [memory_store.py:170-210](../dml_core/daystrom_dml/memory_store.py#L170-L210))

## 2. Promotion pipeline: persistence, readiness, and retrieval gating

### Status

- **Scratch/verified/durable containers: EXISTS / WIRED ONLY AS PYTHON LISTS.** Each store owns an ordinary `list[MemoryEntry]`; there is no SQLite, JSONL, journal, snapshot, or checkpoint hook in `promotion_pipeline.py`. ([promotion_pipeline.py:33-68,103-145](../dml_core/daystrom_dml/promotion_pipeline.py#L33-L68))
- **Automatic transition: DEAD OUTSIDE TESTS.** Repository-wide caller search found `get_ready_for_durable` called only by `PromotionPipeline.auto_promote_all` (`promotion_pipeline.py:233`). `auto_promote_all` itself is called only by `test_agentic.py:211`; no adapter/service production caller invokes it. `ingest_agentic` calls none of `promote_to_verified`, `promote_to_durable`, or `auto_promote_all`.
- **Readiness threshold: EXISTS / NARROWER THAN DOCUMENTED.** `get_ready_for_durable` accepts any success regardless of fidelity, accepts partial only at/above threshold, and rejects other outcomes. `promote_to_durable` likewise applies the threshold only to partial. It does not require success at 0.75. ([promotion_pipeline.py:68-100,189-218](../dml_core/daystrom_dml/promotion_pipeline.py#L68-L100))
- **Retrieval gate: MISSING.** `retrieve_context` reads `MemoryStore` through scoped or unscoped retrieval and never reads `agentic_promotion`, `DurableStore`, `promoted`, or `is_durable`. ([dml_adapter.py:2569-2704](../dml_core/daystrom_dml/dml_adapter.py#L2569-L2704))
- **Persistence of raw records versus promotion: BROKEN.** Adapter startup loads only the `MemoryStore` snapshot; checkpoint state likewise contains DML/RAG/stats, not the promotion lists. ([dml_adapter.py:1563-1580,1616-1627](../dml_core/daystrom_dml/dml_adapter.py#L1563-L1580), [memory_store.py:461-512](../dml_core/daystrom_dml/memory_store.py#L461-L512))

### Live proof

- After three action episodes: scratch=3, verified=0, durable=0; `auto_promote_all()` promoted 0.
- All three raw records were retrievable with explicit `kinds=["action"]` despite zero verified/durable entries; their raw metadata had no `promoted` or `is_durable` value.
- Manually verifying one success and calling auto-promote produced durable=1. Its pipeline fidelity was **0.5** and it promoted despite threshold **0.75**, confirming that success bypasses the threshold.
- After close/reopen, all raw texts remained but scratch/verified/durable reset to **0/0/0**.

### Failure handling is inconsistent, not simply “failures are quarantined”

Promotion rejects `outcome="fail"` from verified. Raw retrieval is independent of that decision. Procedural hygiene considers `kind="error"` a failure, but its textual status markers omit the exact token `"fail"`; consequently the probe's valid enum value `outcome="fail"` was **not quarantined** and was retrievable. By contrast, an unrepaired `kind="error"` is quarantined and excluded by default. Thus failures can either leak as ordinary raw context or be suppressed as negative lessons depending on representation. ([promotion_pipeline.py:179-187](../dml_core/daystrom_dml/promotion_pipeline.py#L179-L187), [dml_adapter.py:2960-3003](../dml_core/daystrom_dml/dml_adapter.py#L2960-L3003), [lifecycle.py:8-27](../dml_core/daystrom_dml/services/lifecycle.py#L8-L27))

A durable receipted promotion mechanism already exists: it atomically appends a level-one derived record with immutable source proofs and a receipt. It is not the same scratch-state machine, but it is the right persistence primitive to reuse rather than adding a fourth store. ([receipt_promotion.py:47-72,164-176,211-316](../dml_core/daystrom_dml/services/receipt_promotion.py#L47-L72))

## 3. Retrieval path and routers

### Core retrieval: EXISTS / WIRED, with inconsistent filtering

`retrieve_context` embeds the **prompt text**, then performs scoped `MemoryStore.retrieve_filtered` or unscoped semantic + literal retrieval. Stored embeddings are also computed from **raw record text**. Provenance `task_id`, `episode_id`, tool, environment, and outcome are not part of the embedded text unless the caller manually repeats them in that text. ([dml_adapter.py:687-690,2523-2567,3209-3273](../dml_core/daystrom_dml/dml_adapter.py#L687-L690))

Scoped retrieval filters exact scope and kinds before ranking; phase is applied only by the recent fallback. Unscoped retrieval obtains semantic/literal top-k first and then applies kind/phase filtering; execute/debug phases filter, while plan/build/reflect do not directly filter item phase. Unscoped kind matching is substring-based, whereas scoped matching is exact. These differences can displace a relevant record before filtering and can produce different answers for the same logical query. ([memory_store.py:228-280](../dml_core/daystrom_dml/memory_store.py#L228-L280), [scoped_retrieval.py:73-150](../dml_core/daystrom_dml/services/scoped_retrieval.py#L73-L150), [dml_adapter.py:3209-3273](../dml_core/daystrom_dml/dml_adapter.py#L3209-L3273))

The score is cosine similarity + fixed recency + salience + fidelity. There is no task-signature hybrid score, recipe reranker, recipe-use feedback, or episode grouping. ([memory_store.py:855-872,989-1051](../dml_core/daystrom_dml/memory_store.py#L855-L872))

### `PolicyRouter`: EXISTS / PARTIALLY WIRED; most controls DEAD

`PolicyRouter.decide` is called by `retrieve_context` in agentic mode, but receives only `{"prompt": prompt[:100]}`. Task detection instead examines `meta["tools"]`, so a normal call with nonempty prompt metadata resolves to `TaskType.CHAT`. Real non-chat selection currently requires a forced profile or a different direct caller; the standalone tests supply `tools` explicitly, unlike the adapter. ([policy_router.py:148-172,198-242](../dml_core/daystrom_dml/policy_router.py#L148-L172), [dml_adapter.py:2595-2602](../dml_core/daystrom_dml/dml_adapter.py#L2595-L2602), [test_agentic.py:221-263](../dml_core/daystrom_dml/tests/test_agentic.py#L221-L263))

| Router output | Applied by `retrieve_context`? | Actual behavior |
|---|---|---|
| `top_k` | **Yes**, only when caller omitted top-k | Global resolver caps at 10. |
| `allowed_kinds` | **Yes**, only when caller omitted kinds | Chat defaults to note/plan, hiding actions/observations/errors. |
| `similarity_threshold` | **No** | Store uses its configured threshold. |
| `token_budget` | **No** | Compaction uses global `config["token_budget"]`, default 600. |
| `semantic_pct`, `literal_pct`, `free_pct` | **No** | Retrieval composition is not driven by these values. |
| `recency_weight` | **No** | Store uses configured `eta`. |
| `commitment_threshold` | **No** | Promotion keeps its constructor value and is not consulted by reads anyway. |

([dml_adapter.py:2607-2627,2684,2951-2958](../dml_core/daystrom_dml/dml_adapter.py#L2607-L2627), [policy_router.py:23-44,231-242](../dml_core/daystrom_dml/policy_router.py#L23-L44))

The separate `router.py::decide_mode` is genuinely used by `query_database(mode="auto")` and the STM controller for semantic/literal/hybrid selection. It does not repair the agentic `PolicyRouter` path. ([router.py:12-47](../dml_core/daystrom_dml/router.py#L12-L47), [dml_adapter.py:1941-1966](../dml_core/daystrom_dml/dml_adapter.py#L1941-L1966), [stm/controller.py:67-70](../dml_core/daystrom_dml/stm/controller.py#L67-L70))

## 4. Outcome recording and whether the loop closes

### Real episode accounting: EXISTS / WIRED TO EVIDENCE, NOT MEMORY LEARNING

`episode_outcomes.py` builds failure-inclusive terminals with verifier result, success, usage/unknowns, latency, retrieval latency, and evidence digest; it summarizes attempted tasks without inventing missing costs. This is solid evaluation accounting, but the module has no memory write API. ([episode_outcomes.py:19-101,104-186](../dml_core/daystrom_dml/services/episode_outcomes.py#L19-L101))

The real episode service appends and validates a terminal event. The campaign runner writes `report.json` and a campaign artifact. It does not call `ingest_agentic` or otherwise turn the terminal into a reusable cookbook. Its `repeat_from` support passes selected prior terminal fields directly to a later scripted task; that is explicit prior context, not retrieval from stored cookbooks. ([agent_episode.py:365-387](../dml_core/daystrom_dml/services/agent_episode.py#L365-L387), [scripts/agent_episodes.py:159-168,194-222](../dml_core/scripts/agent_episodes.py#L159-L168))

The real harness does use a real receipted store: fixture seeds are appended through `ingest_memory_receipted`, and retrieve tools call `retrieve_context`. That makes it a real memory-backed QA harness, but still not a terminal-outcome-to-cookbook loop. ([agent_episode.py:499-544](../dml_core/daystrom_dml/services/agent_episode.py#L499-L544), [episode_tools.py:341-389](../dml_core/daystrom_dml/services/episode_tools.py#L341-L389))

### Hermes tool outcomes: EXISTS / WIRED SEPARATELY, BYPASSING AGENTIC PROMOTION

The provider's `on_tool_result` records compact redacted tool successes/failures and invokes the CLI with `kind="action"`. The OpenClaw CLI then calls **`adapter.ingest`**, not `ingest_agentic`, bypassing schema validation, procedural hygiene, and the promotion lists. Retrieval calls `retrieve_context` without kinds; under the default chat decision, action cookbook events are excluded. The direct probe reproduced all three facts: raw write present, promotion counts zero, default recall empty. ([integrations/hermes/plugins/daystrom_dml/__init__.py:1253-1323](../integrations/hermes/plugins/daystrom_dml/__init__.py#L1253-L1323), [openclaw-wrapper/scripts/dml_memory.py:1192-1217,1428-1495,1950-1974](../openclaw-wrapper/scripts/dml_memory.py#L1192-L1217))

The optional Ollama worker is a real distillation seam and retains `source_event_ids`. However, it scans the JSONL file, chooses the last pending events without tenant/task/tool/environment grouping, and writes the recipe through the same legacy `ingest` path. It neither verifies the recipe in a new episode nor records downstream use/outcome. It also does not consume the receipted SQLite authority. ([cookbook_worker.py:55-74,96-132,187-229,232-277](../integrations/hermes/plugins/daystrom_dml/cookbook_worker.py#L55-L74))

**Loop verdict:** outcome capture exists; durable verified learning does not. There is also no first-class `recipe_usage` record linking retrieved recipe IDs → whether the agent applied one → the independently verified downstream outcome.

## 5. The cookbook question and live three-episode probe

### Can a relevant past run be surfaced?

**Only as flat raw-text retrieval under permissive explicit filtering; not as a dependable default cookbook.**

Probe episodes were a successful payments-API Docker deployment, a successful PostgreSQL/S3 backup, and a failed payments-API deployment. The new query concerned payments-API Docker deployment and health verification.

| Query | Result |
|---|---|
| Default agentic router | **0 items**, `top_k=4`, kinds `["note", "plan"]` |
| Explicit `kinds=["action"]`, top_k=3 | Returned all 3 raw scratch records despite verified=0 and durable=0 |
| Ranking under the configured deterministic lightweight embedder | failed deployment **#1**, unrelated database backup **#2**, relevant successful deployment **#3** |
| Same query with `include_quarantined=True` | Same 3 records; `outcome="fail"` had not been quarantined |

The ranking result is a probe of this lightweight configuration, **not a benchmark of a production embedding model**. It demonstrates reachability and the absence of task-aware safeguards, not a general embedding-quality score. With a stronger embedder the related success may rank better, but the default kind exclusion, lack of promotion gate, lack of applicability filtering, and lack of outcome feedback remain structural.

There is no retrieval keyed to a structured task signature. `task_id` and `episode_id` are optional metadata, not an exact retrieval API; a past episode is just one or more independent text records. There is no test showing that increasing N improves selection quality, and no telemetry showing that a returned recipe caused a later action or improved its terminal result.

## 6. Evaluation

### Documented `eval/harness`: BROKEN and simulation-only

- Its import is wrong for the package layout: `from .agent_schema ...` seeks `daystrom_dml.eval.agent_schema`, while the module is `daystrom_dml.agent_schema`. The documented command failed live. ([eval/harness.py:1-13](../dml_core/daystrom_dml/eval/harness.py#L1-L13), [README_AGENTIC.md:150-173](../dml_core/daystrom_dml/README_AGENTIC.md#L150-L173))
- Even after repairing the import, `evaluate` simulates steps by appending text, checks substring success signals, and never constructs an adapter, model, tool runner, or store. `total_tokens` stays zero. A signal already in `initial_context` can count as success without agent work. ([eval/harness.py:56-114](../dml_core/daystrom_dml/eval/harness.py#L56-L114))
- The README correctly admits simulation; that disclosure does not make it transfer evidence. ([README_AGENTIC.md:202-207](../dml_core/daystrom_dml/README_AGENTIC.md#L202-L207))

### Real episode harness: EXISTS / WIRED, wrong question for this mission

It executes actual model/tool loops against real receipted memory and has strong failure-inclusive evidence. It does not compare no-memory/raw-episode/flat-playbook/cookbook arms on disjoint real tasks, does not persist terminal outcomes as agentic memories, and does not measure downstream recipe use or harmful transfer. Existing M8–M10 results therefore cannot substantiate the agentic mission claim.

## Minimal repair specifications in dependency order

**Order rationale:** a small schema/identity contract must come first so persisted records are addressable. Next make persistence and retrieval gating authoritative. **Do not close the outcome loop before that gate**, or higher outcome volume simply produces more immediately retrievable scratch. Then close the outcome loop, repair task-aware retrieval, and only finally evaluate transfer.

### R0 — Versioned episode/recipe contract and acknowledged writes (prerequisite)

**Minimal change**

- Add a versioned agentic metadata contract requiring nonempty `task_id`, `step_id`, `episode_id`, finite timestamp, valid kind/phase/outcome, and explicit complete scope. Require a goal/applicability signature for reusable recipes: goal, preconditions, tool/environment versions, and source event IDs; include verification evidence and supersession/expiry where applicable.
- Return an explicit result containing memory ID, accepted/rejected state, validation errors, promotion state, and receipt where available. Never return the same silent `None` for success and rejection.
- Wire documented strict/config fields or reject unknown configuration; do not silently ignore them.

**Proof tests**

1. Parameterized invalid/missing provenance, nonfinite timestamp, bad enum, missing scope/signature, and malformed source IDs each cause no write and return structured errors.
2. Valid write returns the actual persisted memory ID/state; strict and threshold settings match their nested configuration.
3. The same input behaves identically through direct adapter and Hermes CLI ingestion; legacy `ingest` cannot bypass the agentic contract when `memory_class` is an episode/recipe type.

### R1 — One canonical persisted promotion state, gated by retrieval (first foundation repair)

**Minimal change**

- Stop treating the three Python lists as authority. Store `promotion_state` and stable episode/recipe identity on the canonical memory record. Use the existing receipt journal for new agentic writes and explicit verification/promotion, including CAS/idempotent transitions and source-event lineage. For the legacy JSONL path, persist the same state atomically until migration; do not create a parallel promotion database.
- Default cookbook retrieval admits only the explicitly eligible state (normally verified/durable). Add a separate trusted `include_scratch` diagnostic option; do not overload `include_quarantined`, which also bypasses lifecycle suppression.
- Define success/partial/failure semantics. Verification evidence—not the pipeline's default fidelity 0.5—must authorize durability. Preserve failures as labeled negative lessons, linked to any verified repair, with an explicit retrieval policy.

**Proof tests**

1. Scratch action/success/fail records are absent from default retrieval before and after restart; verified/durable records survive and are retrievable.
2. Promoting one record changes the same canonical record/state, produces a receipt, survives restart/replay, and cannot be duplicated by an idempotent retry.
3. A failed CAS or crash cannot expose a partially promoted record. Existing receipted append/promote replay tests remain green.
4. Success below an arbitrary default fidelity cannot self-promote; partial threshold behavior is tested at exactly below/equal/above 0.75; negative lessons follow the declared policy rather than the current `fail`/`error` accident.

### R2 — Close terminal outcome and recipe-use feedback (second)

**Minimal change**

- After independent verification, persist a compact episode outcome and its evidence digest through the R0/R1 path. Record the memory/recipe IDs retrieved for that episode.
- Add a compact `recipe_usage` relation: recipe ID, episode/task ID, retrieved/applied flags, terminal success/failure, verifier digest, and timestamp. A later failure can mark a recipe suspect or supersede it only from explicit evidence.
- Route Hermes `on_tool_result` and the distillation worker through this contract. Group distillation by tenant and applicability signature, not the last 12 global events. Preserve worker/model cost in evaluation.

**Proof tests**

1. A deterministic two-task integration test uses a real temporary store: task A terminal persists → verification creates a recipe candidate → restart → task B retrieves it → task B terminal writes a usage/outcome relation.
2. No terminal or failed verification means no durable recipe. Failure and repaired-failure lineage remain queryable under their declared policies.
3. A bad recipe's downstream verified failure prevents further default use; an unrelated scope/task cannot be distilled into the same recipe.
4. Hermes action events enter promotion state and remain visible under the intended agent retrieval profile.

### R3 — Make routing and task-aware retrieval real (third)

**Minimal change**

- Pass an explicit router state (`task_type` or tools, phase, token pressure, stuckness, recency need) instead of a prompt snippet. Unknown task type must not silently turn an agent action query into chat-only recall.
- Apply every advertised knob in one immutable per-request plan, or remove unsupported knobs/documentation. Token compaction must consume the decision budget; similarity filtering must happen before top-k; recency/allocation weights must affect the actual scorer; report the decision.
- Filter scope/kind/phase/promotion/applicability before ranking in both scoped and unscoped paths. Add exact task/episode filters and hybrid ranking over goal + tool/environment signatures. Rerank successful recipes and relevant negative lessons separately rather than treating all past text as equivalent.

**Proof tests**

1. Coding and devops queries select their declared profiles; an unknown task fails closed or uses an explicit generic agent profile rather than chat.
2. Router budget 300 yields at most 300 actual context tokens; threshold, top-k, kind, phase, allocation, and recency tests each change only the intended behavior. The plan top-k 12/global cap 10 conflict has an explicit tested resolution.
3. The three-episode fixture returns the applicable successful deployment recipe and its labeled related failure, never the unrelated backup, with scratch excluded. Scoped/unscoped results agree.
4. Exact task-ID/episode-ID lookup works without relying on words embedded in the raw text.

### R4 — Replace simulation claims with paired real-agent transfer evidence (last)

**Minimal change**

- Fix or retire the broken old harness import and label any retained simulation unmistakably; its score is never admissible as transfer evidence.
- Build the transfer gate on the real episode runner/Hermes and a real restarted store. Predeclare disjoint but related training/test tasks and paired arms: no memory, raw episodes, flat-playbook RAG, and distilled cookbook. Measure task success, harmful transfer, repeated errors, steps/tool calls, wall time, all model/write/distillation tokens, and cost per success, with recipe-use telemetry.

**Proof tests / acceptance gate**

1. CI imports the documented harness and runs one deterministic real-store end-to-end smoke; this proves wiring only.
2. A small real-agent pilot proves every arm uses the intended memory source and restart boundary, with complete failure-inclusive raw evidence.
3. The mission claim passes only if fresh sealed tasks show a predeclared statistically/operationally meaningful cookbook gain over both raw-episode and flat-playbook baselines without unacceptable harmful transfer. Otherwise report no agentic learning benefit.

## Bottom line

The review's central promotion/router/simulation findings are confirmed, with two refinements: **raw episodes themselves do persist**, and **`outcome="fail"` can remain ordinarily retrievable because hygiene misses that exact token**. The minimal safe sequence is therefore **contract → authoritative persisted gate → outcome/use loop → task-aware retrieval → real transfer evaluation**. Until R1 and R2 exist, more runs only enlarge an ungated raw corpus; until R4 passes, faster/better later completion remains an unmeasured hypothesis.
