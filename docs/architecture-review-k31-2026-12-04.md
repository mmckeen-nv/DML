# DML architecture review — 2026-12-04

**Reviewer:** independent architecture review, kimi-k3.1-pro  
**Decision:** **PIVOT — narrowly, and with a stop gate.**  
**Scope:** current working-tree code plus the repository's M8–M10 campaign reports. I did not rerun the station campaigns or inspect their raw JSONL. The existing independent drift audit limits what the latest result can prove; this review does not treat a hash pin as evidence of experimental freshness.

## Verdict first

Stop funding DML as a general-purpose “human memory lattice” replacement for modern RAG. Fund one bounded attempt to turn its strongest parts into a **durable, correction- and conflict-aware memory service with measured procedural-memory transfer**. Keep the receipted journal, CAS supersession, lifecycle/trust controls, and failure-inclusive episode accounting. Put automatic semantic merging, embedding averaging, aging/abstraction, and the “lattice” terminology behind experimental gates. Use a strong hybrid/reranked, versioned RAG baseline—not another frozen-top-k strawman.

The sharpest problem is not the 92/144 tie. **The campaigns did not exercise the architecture they are supposed to validate.** Receipt ingestion explicitly does not merge or promote and forces `no_merge=True`; it creates level-0 records with salience and fidelity fixed at 1. Receipt-journal adapters do not start the aging loop. The M8 bridge then presents the original event records through the same whole-record/token-budget machinery as RAG. Thus the campaigns compare a receipted append/current-view store with simple persistent RAG. They do **not** test write-time merge compaction, salience-driven compaction, cold-node gist, lineage drill-down, RAG failover, or agentic cookbooks. ([receipt_ingestion.py:1-4,112-141,224-240](../dml_core/daystrom_dml/services/receipt_ingestion.py#L1-L4), [dml_adapter.py:505-511](../dml_core/daystrom_dml/dml_adapter.py#L505-L511), [m8_dml_memory.py:216-260](../dml_core/daystrom_dml/services/m8_dml_memory.py#L216-L260))

The 21.5% → 63.9% improvement shows that curriculum repair improved a policy. It does not show that a lattice improved memory. On the latest report, both backends are 92/144 and both are 0/48 on dependent lookups. ([M10 v5:5-21](m10-gate-candidate-v5-2026-11-13.md#L5-L21))

## 1. Is this genuinely differentiated from modern RAG?

### Mostly not at the retrieval layer; yes at the transactional-governance layer

Taking the brief's modern-RAG comparison set as given—metadata filtering, hybrid retrieval, reranking, ingest summarization/hierarchies, and GraphRAG—DML has no defensible general retrieval moat.

- **The “relationship lattice” is not graph retrieval.** Ingest assigns grid coordinates and up to eight nearest-embedding neighbors. Core retrieval then scores candidate embeddings by cosine similarity + recency + salience + fidelity and takes top-k. It does not traverse `lattice_neighbors`, perform typed relationship queries, or do graph reasoning. The coordinates are principally visualization/metadata around vector search, not a GraphRAG alternative. ([memory_store.py:574-650,855-872,989-1051](../dml_core/daystrom_dml/memory_store.py#L574-L650))
- **Write-time summaries are not unique.** MemGPT-style hierarchies, chunk summarization, GraphRAG indexing, and ordinary ETL can all precompute summaries. DML's legacy path does cache a summary on every new item and on merges, but it retains raw text and lineage too. This is a latency/storage/quality tradeoff, not a new category of memory. ([memory_store.py:193-209,805-852,966-987](../dml_core/daystrom_dml/memory_store.py#L193-L209))
- **The implemented abstraction is not even clean storage compaction.** `_abstract_low_fidelity` appends a new summary node while leaving the old node active, copies the old embedding, resets the timestamp, raises fidelity, and increments level. Worse, the new node's metadata contains only `abstracted_from` and `summary`: tenant/scope, source trust, kind, expiry, and other provenance are dropped. That can make scoped retrieval lose the gist and unscoped retrieval lose its authority context. Repeated summaries can drift while total node count grows. ([memory_store.py:902-939](../dml_core/daystrom_dml/memory_store.py#L902-L939))
- **RAG failover for degraded nodes is not wired into the main read path.** `MultiRAGStore` fans writes and reports out to backends; `primary_report` merely returns the first report. `retrieve_context` selects and compacts `MemoryStore` items; it does not detect low fidelity, traverse lineage, or issue a RAG drill-down query. Backend fanout is not the claimed gist → full-fidelity failover protocol. ([multi_rag.py:261-269,339-418](../dml_core/daystrom_dml/multi_rag.py#L261-L269), [dml_adapter.py:2628-2704](../dml_core/daystrom_dml/dml_adapter.py#L2628-L2704))

### What the receipted ledger genuinely buys

The valuable differentiation is **database discipline around mutable memory**, not magical retrieval:

1. **Idempotent, auditable writes.** Canonical scoped requests and digests, durable receipts, explicit handling of uncertain commits, embedding-space contracts, and CAS revision checks provide a serious mutation boundary. This is stronger than “add documents to a vector DB.” ([receipt_ingestion.py:45-93,112-141,174-269](../dml_core/daystrom_dml/services/receipt_ingestion.py#L174-L269))
2. **Safe correction semantics.** Supersession checks full-record digests for both source and replacement, rejects stale/ineligible records, marks the old record superseded, and retains a historical receipt. This is useful for correcting agent/user memory without silently rewriting history. ([receipt_supersession.py:104-188](../dml_core/daystrom_dml/services/receipt_supersession.py#L104-L188))
3. **Lifecycle and trust enforcement.** Quarantined, deleted, superseded, expired, and untrusted records are excluded by explicit policy. Trust labels are operator assertions, not truth verification—but making suppression systematic is valuable. ([lifecycle.py:8-27](../dml_core/daystrom_dml/services/lifecycle.py#L8-L27), [promotion-hardening:75-80](promotion-hardening-2026-09-17.md#L75-L80))
4. **Write-merge boundaries.** The legacy merge candidate set includes tenant/client/session/instance, thread/project/relationship, kind/phase, trust, lifecycle, claim key, and expiry. `no_merge` and claim-value checks reduce the chance that semantic similarity collapses unrelated claims. ([memory_store.py:23-35,775-803](../dml_core/daystrom_dml/memory_store.py#L775-L803))

These features can produce fewer stale answers, better source attribution, safer retries, and reproducible operations. The conflict/adverse results are consistent with that narrow advantage.

### What they do not buy

- Better embeddings, learned reranking, query rewriting, hybrid retrieval, or multi-hop reasoning.
- A unique correction model. The campaign RAG baseline itself preserves append-only history and excludes any record with a successor from its current view. DML's receipts are stronger operationally, but “RAG cannot supersede” is false. ([m8_memory_baseline.py:157-218](../dml_core/daystrom_dml/services/m8_memory_baseline.py#L157-L218))
- Guaranteed conflict preservation. When legacy `_try_merge` does fire, it concatenates texts, asks an LLM for one 256-character summary, and averages embeddings pairwise. Same-scope contradictions can still be flattened by the summarizer; pairwise averaging is order-dependent. ([memory_store.py:805-852](../dml_core/daystrom_dml/memory_store.py#L805-L852))
- Accuracy, lower token cost, fast ingress, durable agentic promotion, or cookbook learning. Those require separate evidence.

**Bottom line:** the defensible product is a versioned, receipted memory ledger with retrieval. The current “relationship lattice” is mostly RAG plus metadata, summaries, and governance. Governance is useful; it is not a retrieval revolution.

## 2. Does write-time compaction have an economic case?

### The crossover is real arithmetic, not a slogan

Let:

- `N` be ingested items/merge operations and `Q` later queries;
- `Wᵢ` be raw tokens sent to the summarizer for write `i`;
- `Sᵢ` be summary output tokens;
- `M` be all aging/merge maintenance, extra storage, and duplicated embedding cost;
- `D` be the **actual answer-model input tokens saved per query** versus the strongest RAG alternative;
- `pₛᵢₙ`, `pₛₒᵤₜ`, and `pᵣᵢₙ` be summarizer-input, summarizer-output, and reader-input prices.

Ignoring common costs, DML starts winning only when:

```text
Q × D × pᵣᵢₙ  >  Σᵢ(Wᵢ × pₛᵢₙ + Sᵢ × pₛₒᵤₜ) + M
```

Therefore:

```text
Q* > [Σᵢ(Wᵢ × pₛᵢₙ + Sᵢ × pₛₒᵤₜ) + M] / (D × pᵣᵢₙ)
```

With identical input prices and negligible output/maintenance cost, the rough break-even is `Q* ≈ ΣWᵢ / D`. Real output prices, repeated merge summarization, dual writes, and aging raise it. A high-write/low-read workload may never cross over. A long-lived, frequently read store with large, reliable read savings may cross quickly. “Pay at write time” merely moves cost; it does not remove it.

### The current implementation makes the case harder, not easier

- Every ordinary new item invokes the summarizer, not just compacted merges. A merge summarizes the entire concatenation again, so repeated merges can repeatedly process an expanding `best.text`. ([memory_store.py:203,805-827,966-979](../dml_core/daystrom_dml/memory_store.py#L805-L827))
- Legacy full ingest embeds once for DML and then calls `MultiRAGStore.add_document` without passing that vector, causing another embedding for the RAG mirror, while also persisting both systems. The economics must include this duplicated work. ([dml_adapter.py:595-630](../dml_core/daystrom_dml/dml_adapter.py#L595-L630), [multi_rag.py:304-323](../dml_core/daystrom_dml/multi_rag.py#L304-L323))
- Cold abstraction adds summary nodes and retains originals; it is not automatic byte-capacity reduction. Its scope/trust metadata loss is also a correctness cost that must be fixed before benchmarking. ([memory_store.py:911-939](../dml_core/daystrom_dml/memory_store.py#L911-L939))

### The campaign token data does not support a cost claim

The M8 campaign tables report **output tokens**, not the full reader-input + output + write + maintenance lifecycle cost required by the mission. Both M8 arms use the same 2,048-token whole-record presentation path. The outcome builder hardcodes `maintenance_tokens=0` and explicitly says no maintenance model is used. ([M8 closure:33-55](m8-closure-evidence-pack-2026-11-12.md#L33-L55), [m8_memory_baseline.py:101-118,193-218](../dml_core/daystrom_dml/services/m8_memory_baseline.py#L193-L218), [episode_outcomes.py:19-26,82-95](../dml_core/daystrom_dml/services/episode_outcomes.py#L19-L26))

| Campaign | DML / RAG output tokens | Absolute output ratio | Output tokens per valid answer, DML / RAG | What it shows |
|---|---:|---:|---:|---|
| Dev pilot | 24,678 / 23,236 | 1.062 | 587.6 / 516.4 | DML 13.8% worse on this partial metric |
| M8 held-out | 16,325 / 15,669 | 1.042 | 526.6 / 602.7 | DML 12.6% better on this partial metric |

That is not a consistent efficiency signal, and “per valid answer” here still omits reader-input and all write/maintenance work. M10's v5 report supplies no comparable token table. The original fairness manifest correctly demanded all LLM input/output/maintenance tokens, embeddings, ingestion, compaction, rebuild, storage, and cost per correct success; the published closure tables do not satisfy that vector. ([M8 fairness manifest:41-51,65-70](m8-fairness-manifest-2026-09-29.md#L41-L51))

**Economic verdict:** plausible hypothesis, currently unproven—and negative by construction in the legacy dual-write path. Nothing in M8–M10 measures the claimed crossover.

## 3. What does the accuracy tie mean?

It means **a receipted, non-compacting current-view store can tie a deliberately simple persistent-RAG arm under one heavily tuned policy on synthetic exact-key QA**. It does not establish that the compaction substrate is sound. Nor does it establish that conflict/correction differentiators are worthless; those mechanisms are exactly where the small wins cluster.

Three facts limit the inference:

1. **The benchmark is substantially policy-limited.** In v5, dependent lookups are 0/48 for both arms. The failure analysis finds the second-hop record was presented in 45/48 DML cases, the discovered-token re-query occurred in 47/48, and concludes the cause is final-answer shape and policy behavior, “not the memory backend.” ([M10 non-transfer:12-35,186-188](m10-dependent-lookups-nontransfer-2026-11-13.md#L12-L35))
2. **The differentiating signal is narrow but real enough to investigate.** M8's 6-win/1-loss margin lives in the conflict family. M10 reports conflicts at 11/12 DML/RAG and stable-adverse at 23/20, while changing facts and explicit corrections tie at 12/12 and 24/24. This points to conflict presentation/lifecycle value, not broad QA superiority. ([M10 charter:11-20](m10-charter-2026-11-12.md#L11-L20), [M10 v5:14-21](m10-gate-candidate-v5-2026-11-13.md#L14-L21))
3. **The latest 63.9% is not clean confirmatory generalization.** Heldout2 informed successor curricula and generator repairs, so the independent audit correctly calls it burned for a fresh-gate claim. The raw 92/144 tie remains useful development evidence, not proof of substrate quality. ([M10 drift audit:33-47,103-107](m10-drift-audit-2026-11-20.md#L33-L47))

The baseline is fair enough to answer a narrow engineering comparison—same events, embedder, presentation, top-k cap—but it is not a state-of-the-art RAG ceiling. Its retrieval is exact cosine + recency with a frozen maximum of eight, without hybrid retrieval or reranking. Parity with it is a minimum viability check, not a market advantage. ([m8_memory_baseline.py:193-218](../dml_core/daystrom_dml/services/m8_memory_baseline.py#L193-L218), [runner_transport_native.py:41-56,83-90](../dml_core/scripts/m8_battery/runner_transport_native.py#L41-L56))

### Measurements that would actually prove the mission

1. **Lifecycle cost per correct answer at scale.** Vary events-per-store and queries-per-event across several orders of magnitude, including beyond-context histories. Predeclare cold/warm/rebuild conditions. Charge every write embedding, summarizer input/output, repeated merge, aging pass, checkpoint, receipt, storage byte, read input/output, failed attempt, and p50/p95/p99 latency. Compare against strong hybrid + reranked RAG and against versioned RAG without DML compaction. Report cost curves versus `Q/N`, not one favorable amortization point.
2. **Correction fidelity over time.** Use long streams of corrections, independent conflicts, untrusted injections, restarts, retries, and competing writers. Measure stale-answer rate, correct both-sides attribution, trust/scope violations, replay/idempotency correctness, and historical drill-down. Include ordinary RAG, versioned RAG, receipted DML without compaction, and full DML to isolate which layer causes any win.
3. **Abstraction-ladder fidelity and compaction.** After controlled aging, test hot detail, cold gist, and explicit lineage drill-down separately. Measure summary distortion, contradictions introduced, provenance/scope preservation, actual bytes/node counts, maintenance cost, and failover correctness. “A summary exists” is not a pass; cold gist must preserve the intended answer while using fewer total resources.
4. **Cookbook transfer on real agent tasks.** Train on one task family and test on disjoint but related tasks with paired no-memory, raw-episode RAG, flat-playbook RAG, and distilled-cookbook arms. Measure success, harmful transfer, repeated-error rate, tool calls/steps, wall time, all tokens, and cost per success across restart. Usage telemetry must show which recipe caused the action.
5. **Component ablations.** No-receipts, no-merge, no-aging, no-lineage, and no-router arms are necessary. Without them, a win cannot be attributed to the lattice rather than the ledger, prompt, or policy.

## 4. Is the agentic cookbook design sound?

### The schema is a reasonable start; the implementation is not yet a learning system

Kinds, phases, outcomes, and episode/step provenance are sensible primitives. Failure-inclusive accounting that retains unknown usage instead of inventing zero cost is also good engineering. ([agent_schema.py:12-66,83-127](../dml_core/daystrom_dml/agent_schema.py#L12-L66), [episode_outcomes.py:104-185](../dml_core/daystrom_dml/services/episode_outcomes.py#L104-L185))

But the core path has structural defects:

- **Promotion does not gate the durable memory actually retrieved.** `ingest_agentic` writes the main `MemoryStore` first, adds a separate `MemoryEntry` to scratch/verified lists, then persists DML state. It never calls `promote_to_verified`, `promote_to_durable`, or `auto_promote_all`; retrieval reads `MemoryStore`, not `DurableStore`. The three promotion stores are ordinary Python lists and the README admits they do not survive restart. ([dml_adapter.py:687-727](../dml_core/daystrom_dml/dml_adapter.py#L687-L727), [promotion_pipeline.py:33-116](../dml_core/daystrom_dml/promotion_pipeline.py#L33-L116), [README_AGENTIC.md:202-215](../dml_core/daystrom_dml/README_AGENTIC.md#L202-L215))
- **“Learn from failures” contradicts promotion and hygiene.** Promotion rejects outcomes other than success/partial, and unrepaired procedural failures are quarantined. Failure memories may exist in raw storage, but the supposed trusted learning path systematically suppresses the negative lessons needed to avoid repeated mistakes. ([promotion_pipeline.py:76-100,179-187](../dml_core/daystrom_dml/promotion_pipeline.py#L76-L100), [dml_adapter.py:2960-3003](../dml_core/daystrom_dml/dml_adapter.py#L2960-L3003))
- **The router is mostly decorative in the actual adapter.** `retrieve_context` passes only a prompt snippet as metadata; task detection looks at `tools`, so this call resolves to the chat profile rather than detecting coding/devops/research. Of the emitted overrides, the adapter applies top-k and allowed kinds; it does not apply the router's similarity threshold, token budget, semantic/literal allocation, recency weight, or commitment threshold. ([policy_router.py:148-172,198-242](../dml_core/daystrom_dml/policy_router.py#L148-L172), [dml_adapter.py:2595-2627,2684](../dml_core/daystrom_dml/dml_adapter.py#L2595-L2627))
- **The documented evaluation is a simulation.** It is not evidence that a real agent retrieves a recipe, applies it appropriately, and finishes faster or more reliably. ([README_AGENTIC.md:150-173,202-207](../dml_core/daystrom_dml/README_AGENTIC.md#L150-L173))

The later Hermes hook is more promising: it records redacted tool outcomes and an Ollama worker distills reusable recipes with source-event IDs. That is a real integration seam, but still not a measured learning result. The worker selects the last pending events without tenant/task/tool grouping, then writes one recipe under a supplied scope; cross-task or cross-scope contamination is possible unless the store itself is carefully partitioned. ([Hermes README:28-49](../integrations/hermes/README.md#L28-L49), [cookbook_worker.py:96-164,232-277](../integrations/hermes/plugins/daystrom_dml/cookbook_worker.py#L96-L164))

### Required to make it real

1. Persist episodes, promotion state, recipes, and receipt lineage across restart; make promotion actually govern retrievability. Preserve failures as quarantined-but-retrievable negative lessons when relevant, and link them to verified repairs rather than discarding them.
2. Add task/applicability signatures: goal, preconditions, environment, repository/tool/model versions, permissions, failure mode, verification evidence, expiry/supersession, and scope. Group distillation by those fields. Track recipe use and downstream outcome so bad recipes lose salience or are superseded.
3. Implement real retrieval: hybrid candidates, applicability filtering, reranking, negative-transfer guards, and actual use of router knobs. A flat Markdown playbook retrieved by strong RAG is the baseline to beat.
4. Replace simulation claims with the paired real-agent transfer evaluation above. Measure both beneficial and harmful transfer and include the distillation worker's LLM cost.

## 5. Funding decision and stop conditions

### Pivot toward this

Build **receipted, versioned procedural and factual memory** on a conventional durable store with strong hybrid retrieval. Treat conflict preservation, supersession, trust, and compact cookbooks as the product. Treat automatic merge/abstraction as optional optimizations that must earn their complexity. Do not spend another milestone trying to make exact-key synthetic QA declare the lattice superior.

### Continue only if one bounded milestone proves all three

- **Differentiation:** on fresh sealed correction/conflict workloads, DML beats both ordinary modern RAG and versioned modern RAG on predeclared stale/contradictory-claim and attribution metrics, with adequate paired power. Ordinary QA needs only a prospectively chosen non-inferiority margin.
- **Economics and abstraction:** the actual full-lifecycle cost curve crosses the strong baseline at a stated, useful `Q/N`; cold gist preserves scope/trust and answer fidelity, reduces total resource use, and supports correct detail drill-down. Fix metadata-preserving abstraction before running this gate.
- **Agentic value:** durable cookbooks produce a statistically and operationally meaningful transfer gain on disjoint real tasks—higher success or lower cost per success without unacceptable harmful transfer—against flat-playbook RAG.

### Stop if

- versioned RAG matches correction/conflict fidelity once given the same metadata and presentation;
- compaction savings do not cover summarization, dual-storage, and maintenance at the target read/write ratio;
- gist loses provenance or correction fidelity, or drill-down cannot recover the required detail;
- cookbooks do not outperform raw episodes or flat playbooks on real tasks; or
- another cycle mainly produces benchmark-specific policy gains while the write-side, persistence, and transfer gates remain unmeasured.

**Funding call:** do not continue the broad lattice thesis on the present evidence. The receipted conflict/correction substrate is worth one focused validation investment. Everything else is currently an unproven cost center.
