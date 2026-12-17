# M16 Track B — cookbook distillation worker on the measured small-model stack (2026-12-16)

**Status: landed, including charter amendments 1 (reinforcing/advisory, merge consolidation) and 2 (first-class Gotchas, domain-organized). The cookbook worker distills through vllm-small (qwen3-4b, temperature 0) with consumer-reported metering in the m12 ledger shape. Ollama remains the byte-compatible default. Smoke against the live stack: 20/20 checks PASS across fresh → merge → no-op legs.**

## What changed

`integrations/hermes/plugins/daystrom_dml/cookbook_worker.py`:

- **`--backend ollama|openai`** (default `ollama`, unchanged). The `openai` backend calls any OpenAI-compatible chat-completions endpoint (`--base-url`, `--model`, optional `--api-key`) at **temperature 0, stream off**. The Ollama request payload, defaults, and response handling are untouched.
- **429 handling**: on HTTP 429 the worker sleeps a uniform random interval in **90–150s** and retries, up to `--max-retries` (default 2) extra attempts, then fails honestly.
- **Canonical preservation (the v3 lesson)**: distillation prompts are pinned module constants (`COOKBOOK_PROMPT_TEMPLATE_V2`, `COOKBOOK_MERGE_PROMPT_TEMPLATE_V2`; sha256 exported). Exact commands, file paths, identifiers, URLs, flags, and values from the source events are **canonical**: copied character for character, verbatim and terminal — never rephrased, normalized, recapitalized, reordered, abbreviated, or dropped.
- **Amendment 2 recipe schema**: sections are `# Tool Cookbook`, `## Domain / Application`, `## Worked`, `## Gotchas`, `## Reuse Next Time`, `## Evidence Event IDs`. Every success lands in Worked (exact command/path verbatim); every failure or blocked call lands in Gotchas (what failed, why, the don't-do) — a failed/blocked call is gotcha material, never noise. Recipe meta carries `domain`, `recipe_role: "advisory"`, `confidence`, `reuse_count` (the menu-not-flood retrieval fields).
- **Amendment 1 merge consolidation**: events are keyed to a deterministic `task_family` (tool + first command token; heterogeneous batches get a content-hashed `mixed:` key). When an active recipe already exists for the family, distillation runs in **merge mode**: the model consolidates the new events into the existing recipe (gotchas merge exactly like worked steps), and the new record **supersedes** the old (`supersedes_recipe_ids`), increments `consolidation_count`, and bumps `confidence` (+0.1, cap 0.99) — repetition consolidates, no duplicate forks. `active_recipes()` yields at most one recipe per family. `apply_reuse_feedback(meta, success=...)` implements the runtime reinforcement update (verified reuse +0.1; failed/stale −0.15, floor 0.05) for Track C.
- **Recipe text keeps its newlines** on the openai path (`clean_recipe_text`); redaction unchanged.

## Metering (write-side maintenance)

Every distillation call — success or failure, fresh or merge, dry-run included — is recorded into two artifacts inside the DML storage dir:

1. **`cookbook_metering.jsonl`** — one attribution row per call, schema `dml.m16.cookbook-distillation-usage.v1`: `recorded_at`, `bucket: "maintenance"`, `ok`, `dry_run`, `backend`, `model_id`, `prompt_template_sha256` (the actual template used, fresh or merge), `task_family`, `distillation_mode`, `input_tokens`, `output_tokens`, `usage_source`, `event_count`, `source_event_ids`, `error?`.
2. **`cookbook_lifecycle_ledger.json`** — an aggregate ledger in the **exact `dml.m12.lifecycle-cost-ledger.v1` shape** (`write`/`maintenance` buckets, identical counter names) so the frozen M12 validators/delta tooling can consume it. Distillation lands in `maintenance`. Per the charter, the frozen `m12_metering` module is **not imported** — the shape is mirrored on the integration side.

Token totals accumulate **only from consumer-reported usage** (OpenAI `usage.prompt_tokens`/`completion_tokens`; Ollama `prompt_eval_count`/`eval_count`). Calls without reported usage increment `unknown_usage_calls` and the bucket's `input_tokens`/`output_tokens` go `None` — never estimated, never fabricated (the `_MeteringSummarizer` semantics, mirrored).

## Idempotency

A recipe's `source_event_ids` cover its source events (merged recipes carry the union), so re-distillation with no new events finds zero pending events and dispatches no model call and no second recipe; a failed distillation covers nothing, so the events stay pending for the next run. Failures are metered (`failed_calls`, unknown usage) and re-raised.

## Smoke evidence (live vllm-small, 2026-12-16)

Probe: 3-leg CLI run, `--backend openai --base-url http://192.168.50.133:8000/v1 --model qwen3-4b`, dry-run with simulated ingest between legs.

- Sealed evidence: `docs/artifacts/m16-cookbook-worker-smoke-2026-12-16.json` (events, full verbatim recipes, per-check results, metering rows, ledger).
- **Leg 1 (fresh)**: 3 synthetic `tool_cookbook_event` records in the provider's exact schema (a `ruff check` success, a `pytest` wrong-cwd failure, a policy-blocked `rm -rf`). The recipe preserved all three canonical strings character-for-character; the success landed in **Worked**, the failure and the blocked call in **Gotchas**.
- **Leg 2 (merge, amendments 1+2)**: 3 more same-family events (a `pytest` success, a `ruff --statistics` failure, a second blocked `rm -rf`). The worker ran merge mode: the consolidated recipe supersedes leg 1's, `consolidation_count: 1`, `confidence: 0.5 → 0.6`, source-event-id union coverage, the leg-1 pytest failure retained in Gotchas while the leg-2 pytest success joined Worked (learn-through-failure), and the new `--statistics` failure merged into Gotchas. Exactly **one active recipe** afterwards — no fork.
- **Leg 3**: no new events → `not_enough_events` no-op, no model dispatch.
- **20/20 checks PASS.** Consumer-reported usage across both distillations is in the ledger (`maintenance` bucket; `unknown_usage_calls: 0`).

## Tests

`integrations/hermes/tests/test_daystrom_dml_cookbook_worker.py` — 21 worker tests (37/37 green across `integrations/hermes/tests`). Coverage: pinned template shas + canonical-preservation/gotcha/advisory language; openai request shape (temp 0, stream off); consumer-usage capture with newline preservation; 429 backoff in [90, 150]s and exhaustion; metering row schema + m12-shape ledger on success, unknown usage (tokens → `None`), and failure (`failed_calls`, events retained); re-distillation no-op; task-family keying; same-family merge consolidates and increments reinforcement metadata without forking; different families never merge; `apply_reuse_feedback` increment/decay/bounds; failure/blocked events survive selection as gotcha material; the owner's Rhino MCP example shape (C# rejection → Gotchas, python massing calls → Worked, domain metadata). `ruff check` clean.

## Not done / next

- Track A (live wiring): point the worker at the real store; the provider's retrieval side implements menu-not-flood injection using the recipe menu meta (`domain`, `confidence`, `reuse_count`). Recipe bodies are drill-down payloads, never injected.
- Track C (battery): the third warm round tracks the reinforcement trajectory via `apply_reuse_feedback` per verified reuse; one declared task pair exercises the diagnose-adjust-succeed gotcha loop.
