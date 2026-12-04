# Agentic Mode

DML now supports **agentic mode** - an adaptive memory substrate for intelligent agents with policy-based routing and strict memory promotion.

## Quickstart

### Enable Agentic Mode

```yaml
# In your config.yaml
agentic_mode:
  enabled: true
router:
  enabled: true
  log_level: info
```

### Use in Code

```python
from daystrom_dml.dml_adapter import DMLAdapter

# Initialize with agentic mode enabled
adapter = DMLAdapter(
    config_overrides={
        "agentic_mode": {"enabled": True},
        "router": {"enabled": True},
    }
)

# Ingest memories with explicit types
adapter.ingest_agentic(
    text="Deployed container to production",
    kind="action",
    meta={
        "phase": "execute",
        "tool": "docker",
        "outcome": "success",
        "provenance": {
            "task_id": "task-123",
            "step_id": "step-1",
            "episode_id": "episode-1",
            "timestamp": time.time(),
        }
    }
)

# Retrieve with phase-aware filtering
report = adapter.retrieve_context(
    prompt="What happened in the deployment?",
    kinds=["action", "observation", "error"],
)
```

## Configuration

### Agentic Mode Settings

```yaml
agentic_mode:
  enabled: false                    # Enable agentic mode
router:
  enabled: true                     # Enable policy router; defaults on when agentic_mode is on
  profile: null                     # Force specific profile (debugging)
  log_level: info                   # Router log level
```

Compatibility note: current DML also accepts legacy flat override keys such as
`"dml.agentic_mode.enabled"` and the older documented `dml: agentic_mode:` YAML
shape. Prefer the top-level nested form above for portable harness profiles.

### Task Type Profiles

The router automatically selects settings based on detected task type:

| Task Type | Similarity Threshold | Top K | Token Budget | Kinds Allowed |
|-----------|---------------------|-------|--------------|---------------|
| **devops** | 0.4 | 6 | 400 | observation, action, plan |
| **coding** | 0.35 | 10 | 500 | action, observation, plan, artifact_ref |
| **research** | 0.5 | 10 | 600 | observation, plan, note |
| **chat** | 0.3 | 4 | 300 | note, plan |

### Phase Modifiers

Retrieval behavior changes based on execution phase:

| Phase | Similarity Threshold | Top K | Focus |
|-------|---------------------|-------|-------|
| **plan** | 0.25 (lower for exploration) | 12 | More context |
| **build** | 0.4 | 8 | Balanced |
| **execute** | 0.5 | 6 | Recent actions |
| **debug** | 0.6 (high precision) | 4 | Errors, observations |
| **reflect** | 0.35 | 8 | Plans, observations |

### Memory Promotion

```yaml
dml:
  agentic_promotion:
    commitment_threshold: 0.75      # Minimum fidelity for durable promotion
    allow_action_observation: true  # Allow action/observation in verified
    strict_mode: true               # Fail closed on invalid entries
```

These keys are enforced by `PromotionPipeline.from_config(config, ...)`, which
accepts the nested mapping above, a top-level `agentic_promotion` mapping, or
dotted `dml.agentic_promotion.<key>` keys. Nested keys take precedence over the
legacy top-level `commitment_threshold` / `dml.commitment_threshold` keys;
unknown keys or invalid values raise `ValueError` fail-closed rather than being
silently ignored. Every promotion rejection is typed
(`AgenticMemoryRejected`, with the failed field named), logged, and available
on `pipeline.last_rejection` / `pipeline.rejections`; rejected writes are never
silently dropped.

The adapter constructs the pipeline via `from_config`, so the nested keys are
honored on the real path. When legacy JSONL persistence is enabled, promotion
state is persisted to `agentic_promotion_state.jsonl` in the storage dir, so
the scratch/verified/durable lifecycle and the retrieval gate survive restart.
Receipt-journal adapters keep the pipeline process-local: the receipt store is
the canonical authority there and agentic ingest is outside that profile.

## Retrieval Gating (M11 F1)

`retrieve_context` consults promotion state whenever agentic mode is on:

- **Scratch (unverified) records are excluded by default** — the audit's
  scratch-leak probe is impossible without an explicit opt-in.
- **Failed-outcome records are excluded by default** (`outcome` of
  `fail`/`failed`/`error`), including untracked legacy writes that carry an
  explicit failed outcome.
- Verified and durable records are retrievable.
- Operator inspection opt-ins: `include_scratch=True` and
  `include_failed=True` (both are needed to see a failed scratch record).
- The report's `promotion_gate` field carries the gate evidence:
  `enabled`, the two opt-in flags, and `gated_ids` (IDs excluded by the gate).

`ingest_agentic` returns an acknowledged write result
(`accepted` / `memory_id` / `promotion_state` / `errors`); rejections are
explicit, never the same silent `None` as success. Promotion entries share the
canonical store record's identity (`id`, `fidelity`, `salience`, `level`), so
promotion decisions and gating act on the record actually written.

## Router Wiring in the Real Path (M11 F7)

When agentic mode is on, `retrieve_context` calls
`PolicyRouter.route(prompt, phase)` and applies the decision:

- `similarity_threshold` is bound to the store for the duration of the
  request (and restored afterwards); `top_k` and `allowed_kinds` apply when
  the caller did not pass explicit values. The global top-k cap
  (`MAX_RETRIEVAL_TOP_K = 10`) is the explicit resolution when a profile
  requests more (e.g. plan phase's `top_k=12`): the decision record shows the
  requested value, the report's `top_k` shows the applied one.
- The compacted context is passed through `router.apply_budget`, so the
  decision's `token_budget` binds the returned context. The report's `budget`
  field is the declared counter (`budget`, `original_tokens`,
  `returned_tokens`, `truncated`, `dropped_tokens`); the audit's
  requested-300/returned-370 case cannot recur.
- `report["router_decision"]` carries the full decision record (also appended
  to `router.decision_log`). A disabled router still returns/logs a record
  with `applied=False`, and no overrides or budget are applied.

## RAG Drill-Down (M11 F5)

A degraded lattice result — empty after gating (`empty_result`), or best
served fidelity below the floor (`low_fidelity:<fidelity>`) — triggers
`MultiRAGStore.drill_down` inside `retrieve_context`. The failover report is
embedded at `report["drilldown"]` (`failover_reason`, `backend_used`,
`records`, `cost`, per-backend health). Drill-down is **fail-closed**: it only
runs when a multi_rag store with backends is configured, so existing callers
without one see no behavior change. Config: `dml.drilldown_enabled` (default
`true`) and `dml.drilldown_fidelity_floor` (default `0.3`).

## Outcome Write-Back (M11 F6)

`adapter.record_outcome(terminal, *, outcome=None)` persists a terminal
episode outcome (`episode_outcomes.build_terminal` shape) through
`ingest_agentic` with task/episode provenance and outcome typing
(`success`→success, otherwise `fail`; overridable with `outcome="partial"`).
Terminal outcomes land as **gated scratch records**: they are invisible to
default retrieval until explicit verification promotes them
(`promotion_pipeline.promote_to_verified`). The result echoes `memory_id`,
`promotion_state`, `outcome`, `task_id`, and `episode_id`.
`episode_outcomes.outcome_memory_payload(terminal)` is the mapping seam;
unknown token usage stays `None`, never zero-filled.

## Economics (M11 F8)

The retrieval report carries a cost ledger at `report["cost"]`
(`dml-cost-ledger-v1`):

- `read`: tokens served by level — `gist_tokens` (abstracted nodes) vs
  `record_tokens` (full records) vs `drilldown_tokens` (archive failover),
  plus `served_tokens`. Read counts use the repo estimator and are labeled
  `token_counts_estimated: true`.
- `write`: compaction tokens spent — metered summarizer calls from
  ingest/merge (`summarizer_calls` exact; `input_tokens`/`output_tokens` are
  consumer-reported and become `None` with a nonzero `unknown_usage_calls`
  when the backend reports no usage, following `m8_accounting` conventions).
- `maintenance`: the same counters for aging/abstraction/maintenance passes.
  Maintenance cost is metered, never hardcoded zero: with zero maintenance
  calls the totals are exactly `0`; once maintenance summarization runs, calls
  are counted and unmeasured usage stays `None`.

## Memory Schema

Agentic memories have structured metadata:

```python
from daystrom_dml.agent_schema import MemoryKind, MemoryPhase, MemoryOutcome

# Memory kinds
MemoryKind.ACTION    # Actions taken
MemoryKind.OBSERVATION  # Observations made
MemoryKind.PLAN    # Plans and strategies
MemoryKind.ARTIFACT_REF  # Code/artifact references
MemoryKind.ERROR    # Errors encountered
MemoryKind.NOTE    # General notes

# Execution phases
MemoryPhase.PLAN
MemoryPhase.BUILD
MemoryPhase.EXECUTE
MemoryPhase.DEBUG
MemoryPhase.REFLECT

# Action outcomes
MemoryOutcome.SUCCESS
MemoryOutcome.FAIL
MemoryOutcome.PARTIAL
```

## Retrieval Report

`retrieve_context()` returns a detailed report:

```python
report = adapter.retrieve_context(
    prompt="What happened in deployment?",
    kinds=["action", "observation"],
)

print(report["raw_context"])  # Formatted context for model
print(report["context_tokens"])  # Token count
print(report["top_k"])  # Number of items retrieved
print(report["kinds"])  # Requested kinds
print(report["items"])  # List of retrieved items with metadata

# Agentic mode adds the M11 wave-2 fields:
print(report["router_decision"])  # route() record: profile, overrides, reasons
print(report["budget"])  # budget enforcement counter (F7)
print(report["promotion_gate"])  # gate flags + gated_ids (F1)
print(report["serving"])  # served level/fidelity/lineage per item (F3)
print(report["drilldown"])  # RAG failover report when degraded (F5)
print(report["cost"])  # read/write/maintenance token ledger (F8)
```

## Evaluation Harness

Run multi-objective evaluation:

```bash
python -m daystrom_dml.eval.harness
```

Or create custom tasks:

```python
from daystrom_dml.eval.harness import AgenticEvaluator

evaluator = AgenticEvaluator()
task = evaluator.create_task(
    name="git_commit",
    description="Test git commit functionality",
    initial_context="Modified files: main.py",
    expected_success_signals=["commit", "git"],
)
result = evaluator.evaluate(task)
evaluator.print_scoreboard()
evaluator.save_results()
```

The default mode is a **simulation** (results are labeled `mode="simulation"`
and are not transfer evidence). For a real persisted store, pass `store_dir`
(the evaluator owns and closes the adapter) or a caller-owned `adapter`:

```python
evaluator = AgenticEvaluator(store_dir="/tmp/dml-eval-store")
result = evaluator.evaluate(task)  # real writes, real retrieve_context reads,
                                   # real token counts, terminal outcome persisted
evaluator.close()  # persists the store; a fresh adapter can reopen it
```

## Integration APIs (M11)

### Router decision API: `PolicyRouter.route(task_text, phase, ...)`

Returns a JSON-safe decision record with the applied profile
(`similarity_threshold`, `top_k`, `token_budget`, `allowed_kinds`, ...)
and appends it to `router.decision_log`. Task type resolves from an explicit
`task_type`, `meta["tools"]`, then keyword signals in `task_text`; tasks with
no signal use the explicit generic agent profile (`other`) instead of silently
degrading to chat. A disabled router still returns/logs a record with
`applied=False`.

Budgets are enforceable: `router.apply_budget(text, decision)` (or the
module-level `enforce_token_budget(text, budget)`) truncates context text to
the decision's token budget and returns a declared counter (`budget`,
`original_tokens`, `returned_tokens`, `truncated`, `dropped_tokens`,
`token_counts_estimated`).

### RAG drill-down: `MultiRAGStore.drill_down(query, scope, reason)`

Given a low-fidelity or missing lattice result, `drill_down` routes the query
to the RAG backends in order and returns a structured report: `backend_used`,
`records`, `cost` (embedding/backend calls, estimated tokens, latency),
`failover_reason`, per-backend `backend_reports`, and a `degraded` flag.
Unavailable backends (including ones that fail mid-call) are reported and
marked unavailable — never raised.

## Troubleshooting

### Router Not Applying Settings

1. Check `agentic_mode.enabled` is `true`.
2. If no `router` block is present, the router defaults to enabled when agentic mode is enabled.
3. To override it explicitly, set `router.enabled: true` and enable debug logging with `router.log_level: debug`.
4. Legacy `dml.agentic_mode.enabled` / `dml.router.enabled` flat override keys remain supported, but should not be used for new portable YAML profiles.

### Memory Rejected

1. Verify memory schema in strict mode
2. Check `commitment_threshold` in promotion pipeline
3. Ensure provenance fields are present

### Retrieval Not Phase-Aware

1. Check phase parameter in `retrieve_context()`
2. Verify kinds filtering is working
3. Check router decision logs

### Performance Issues

1. Reduce `top_k` in phase modifiers
2. Decrease `token_budget` for resource-constrained environments
3. Disable router for baseline performance

## Limitations

- Agentic mode requires structured metadata for full functionality
- Router decisions are deterministic but may not cover all edge cases
- Evaluation harness simulation mode is not transfer evidence - use `store_dir`/real-store mode for store-backed runs
- Promotion state persists on the legacy JSONL path (`agentic_promotion_state.jsonl`); receipt-journal adapters keep the pipeline process-local because agentic ingest is outside the receipted production profile
- Untracked records (plain `ingest` writes) are outside the promotion gate's authority; only an explicit failed outcome is excluded by default for them

## Next Steps

- Implement online autotuner (Step 7 of original plan)
- Add more task type profiles
- Enhance retrieval scoring with recency/fidelity weights
- Integrate with real agent workflows
- Add regression testing for agentic mode