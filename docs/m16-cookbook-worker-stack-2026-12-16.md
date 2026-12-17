# M16 Track B — cookbook distillation worker on the measured small-model stack (2026-12-16)

**Status: landed (commit pending at authoring time; see git log). The cookbook worker now distills through vllm-small (qwen3-4b, temperature 0) with consumer-reported metering in the m12 ledger shape. Ollama remains the byte-compatible default. Smoke against the live stack: 6/6 checks PASS.**

## What changed

`integrations/hermes/plugins/daystrom_dml/cookbook_worker.py`:

- **`--backend ollama|openai`** (default `ollama`, unchanged). The `openai` backend calls any OpenAI-compatible chat-completions endpoint (`--base-url`, `--model`, optional `--api-key`) at **temperature 0, stream off**. The Ollama request payload, defaults, and response handling are untouched.
- **429 handling**: on HTTP 429 the worker sleeps a uniform random interval in **90–150s** and retries, up to `--max-retries` (default 2) extra attempts, then fails honestly.
- **Canonical preservation (the v3 lesson)**: the distillation prompt is now the pinned module constant `COOKBOOK_PROMPT_TEMPLATE_V2` (sha256 exported as `COOKBOOK_PROMPT_TEMPLATE_SHA256`). It makes exact commands, file paths, identifiers, URLs, flags, and values from the source events **canonical**: copy character for character, verbatim and terminal — never rephrase, normalize, recapitalize, reorder, abbreviate, or drop. A recipe that paraphrases a command or path is a failure, not a summary.
- **Recipe text keeps its newlines** on the openai path (`clean_recipe_text`) — the legacy whitespace-collapsing clean would destroy the Markdown section structure. Redaction is unchanged.

## Metering (write-side maintenance)

Every distillation call — success or failure, dry-run included — is recorded into two artifacts inside the DML storage dir:

1. **`cookbook_metering.jsonl`** — one attribution row per call, schema `dml.m16.cookbook-distillation-usage.v1`: `recorded_at`, `bucket: "maintenance"`, `ok`, `dry_run`, `backend`, `model_id`, `prompt_template_sha256`, `input_tokens`, `output_tokens`, `usage_source`, `event_count`, `source_event_ids`, `error?`.
2. **`cookbook_lifecycle_ledger.json`** — an aggregate ledger in the **exact `dml.m12.lifecycle-cost-ledger.v1` shape** (`write`/`maintenance` buckets, identical counter names) so the frozen M12 validators/delta tooling can consume it. Distillation lands in `maintenance`. Per the charter, the frozen `m12_metering` module is **not imported** — the shape is mirrored on the integration side.

Token totals accumulate **only from consumer-reported usage** (OpenAI `usage.prompt_tokens`/`completion_tokens`; Ollama `prompt_eval_count`/`eval_count`). Calls without reported usage increment `unknown_usage_calls` and the bucket's `input_tokens`/`output_tokens` go `None` — never estimated, never fabricated (the `_MeteringSummarizer` semantics, mirrored).

## Idempotency

Unchanged mechanism, now pinned by tests: a recipe's `source_event_ids` cover its source events, so re-distillation finds zero pending events and dispatches no model call and no second recipe; a failed distillation covers nothing, so the events stay pending for the next run. Failures are metered (`failed_calls`, unknown usage) and re-raised.

## Smoke evidence (live vllm-small, 2026-12-16)

Probe: 3 synthetic `tool_cookbook_event` records in the provider's exact schema (a `ruff check` success, a `pytest` failure, a policy-blocked `rm -rf`) → one recipe via the worker CLI, `--backend openai --base-url http://192.168.50.133:8000/v1 --model qwen3-4b`, dry-run, then a simulated ingest + re-run for the idempotency leg.

- Sealed evidence: `docs/artifacts/m16-cookbook-worker-smoke-2026-12-16.json` (events, full verbatim recipe, per-check results, metering rows, ledger).
- **Checks 6/6 PASS**: exact command `ruff check dml_core/daystrom_dml/services/m12_metering.py`, exact path `/Users/markmckeen/dev/DML-test-run/DML/docs/artifacts`, and exact `pytest dml_core/tests/test_m12_metering.py -q` all preserved character-for-character in the recipe; recipe carries all required sections; re-distillation is a no-op (`not_enough_events`); exactly one recipe record.
- **Consumer-reported usage**: 577 input / 385 output tokens, wall 2.6s. Ledger `maintenance` bucket: `summarizer_calls: 1`, `failed_calls: 0`, `unknown_usage_calls: 0`, `input_tokens: 577`, `output_tokens: 385`.

## Tests

`integrations/hermes/tests/test_daystrom_dml_cookbook_worker.py` — 13 tests, all green (plus the rest of `integrations/hermes/tests`: 29/29). Coverage added: pinned template sha + canonical-preservation language; openai request shape (temp 0, stream off, model id); consumer-usage capture with newline preservation; 429 backoff in [90, 150]s and exhaustion; metering row schema + m12-shape ledger on success, on unknown usage (tokens → `None`), and on failure (`failed_calls`, events retained); re-distillation never duplicates a recipe. `ruff check` clean.

## Not done / next

- Track A (live wiring) must point the worker at the real store; the metering artifacts then accumulate per run for the economics clause.
- Track C's battery consumes the distilled recipes; recipe-cited steps verify against reality per the charter's fabrication clause.
