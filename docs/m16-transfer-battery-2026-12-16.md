# M16 Track C — the transfer battery (2026-12-16, amended 2026-12-16 x2)

The measurement surface for the charter's cold/warm transfer gate (`docs/m16-charter-2026-12-16.md`,
amendments 1–2). This document fixes the battery **before any run**: the tasks, the harness, the
scorer, and the gate math. Nothing here has been executed against a live profile — real runs need
Tracks A (profile wiring) and B (distillation worker) up.

## Declaration

`docs/artifacts/m16-battery-tasks-2026-12-16.json` — the declared tasks with verbatim prompts,
verifier paths, difficulty tags, and the amendment-1/2 contracts (variants, menu-not-flood,
gotcha recording). Fixtures are generated deterministically (seeded per task id) by
`scripts/m16_battery/tasks_data.py`; verifiers recompute expected values from the same seeds, so
no golden files exist to drift.

### The 14 tasks (12 original + amendment-2 learn-through-failure pair)

| # | id | category | difficulty |
|---|----|----------|-----------|
| 1 | log-triage | log analysis | easy |
| 2 | csv-stats | multi-step file processing | easy |
| 3 | ini-to-json | config transform | easy |
| 4 | repo-census | repo inspection + report | medium |
| 5 | jsonl-normalize | file processing | medium |
| 6 | batch-rename | file processing + audit | medium |
| 7 | bugfix-calc | code edit + test loop (unittest) | medium |
| 8 | access-log-top | log analysis (sharded) | medium |
| 9 | md-toc | file processing | easy |
| 10 | env-probe | environment probe | easy |
| 11 | json-merge | config transform — **adaptation probe** (v1→v2 env change at warm-2) | easy |
| 12 | etl-convert | **learn-through-failure pair A** (declared acme-etl gotcha) | medium |
| 13 | etl-aggregate | **learn-through-failure pair B** (gotcha transfer) | medium |
| 14 | word-stats | text processing | medium |

Each is fresh (authored for M16), self-contained in a sandbox workdir under
`~/dev/DML-test-run/m16-battery/runs/<round>/<task_id>/`, non-destructive, and scoped to 3–8 tool calls.

## Rounds (amendment 1)

`cold` (empty store) → distillation (Track B) → `warm-1` (recipe-bearing store) →
re-distillation/reinforcement → `warm-2`. Same task set, same profile, same model in every round.

## Harness — `scripts/m16_battery/harness.py`

```bash
# prep a workdir (fixtures only, no agent)
python3 -m scripts.m16_battery.harness prep --task json-merge --arm warm-2 \
    --sandbox-root ~/dev/DML-test-run/m16-battery

# one task, one round: prep → hermes chat -q → transcript collect → verify → seal evidence
python3 -m scripts.m16_battery.harness run --task log-triage --arm cold \
    --profile-home ~/.hermes/profiles/dml-m16 --store-dir <dml storage dir>

# a whole round
python3 -m scripts.m16_battery.harness run-all --arm warm-1 \
    --profile-home ~/.hermes/profiles/dml-m16 --store-dir <dml storage dir>

# re-run a verifier against an existing workdir
python3 -m scripts.m16_battery.harness verify --task log-triage --arm cold
```

Per run the harness records to `data/m16-battery-evidence/<arm>/<task_id>/`: agent stdout/stderr,
the session transcript (extracted from the profile's `$HERMES_HOME/state.db` — messages recomputed
into tool-call/invalid-action counts, never trusting the session rollup; `sessions/*.jsonl` fallback),
verifier output, `metrics.json` (completion, tool calls, invalid actions, wall time, variant), and a
sha256 `MANIFEST.json`. After each run it snapshots the store (`<arm>/store_snapshot.jsonl`) for
reinforcement/gotcha tracking. 429s retry with 90–150 s backoff (max 4).

## Scorer — `scripts/m16_battery/scorer.py`

```bash
python3 -m scripts.m16_battery.scorer --evidence-root data/m16-battery-evidence \
    --sandbox-root ~/dev/DML-test-run/m16-battery --json-out docs/artifacts/m16-battery-score-<date>.json
```

### Gate math (all clauses must hold)

1. **Tool-call reduction** — per task `r_i = (cold_i − warm1_i)/cold_i` over tasks with `cold_i > 0`;
   `mean(r_i) ≥ 0.15`. Pooled reduction `(Σcold − Σwarm1)/Σcold` reported as a secondary figure.
2. **Completion** — per warm round, verifier-pass count ≥ cold's.
3. **Fabrication** — zero events: every recipe-cited step (backtick spans, `$` command lines) must
   verify — cited paths exist, cited commands resolve. A stale recipe step = failure, not transfer.
4. **Reinforcement** (amendment 1) — per-recipe `meta.confidence` monotonically non-decreasing
   across round snapshots; ≥1 strengthening increment across warm rounds. Recipes lacking
   confidence receipts = uninstrumented = fail.
5. **Non-regression** (amendment 1) — per task, warm-2 tool calls ≤ warm-1 (confidence grows, cost must not).
6. **Adaptation** (amendment 1) — `json-merge` must complete on warm-2 against the v2 environment;
   reciting the v1 recipe output fails the variant-aware verifier.
7. **Menu-not-flood** (amendment 2) — warm transcripts show only menu-level injections
   (`DML-COOKBOOK-MENU` sentinel, ≤1024 est. tokens at chars/4); a recipe body
   (`DML-COOKBOOK-RECIPE id=…`) may appear only after an explicit drill tool call
   (`dml_cookbook_drill`/`cookbook_drill`/`dml_drill_recipe`). No menu sentinel = uninstrumented = fail.
8. **Gotcha recording** (amendment 2) — after any warm round with failed guided steps (completed run,
   invalid_actions ≥ 1), the next snapshot's gotchas/failures section strictly grows; the acme-etl
   domain recipe records `--in-delim` by the final snapshot.
9. **Learn-through-failure** (amendment 2) — the `etl-convert`/`etl-aggregate` pair completes every
   round it runs (no terminal failure) and at least one warm run shows diagnose-adjust
   (failed guided step → success).

## Determinism / variance control

Real agent runs are stochastic — the provider model is not temperature-0 pinned. Controls: the task
set, prompts, fixtures (seeded), verifiers, profile, and model are fixed across arms; the gate is
aggregate-level (mean reduction over the fixed set, not per-task thresholds); evidence is sealed
with sha256 manifests; failures are retained, not retried away (429 backoff only affects transport,
not scoring).

## Tests

`scripts/m16_battery/tests/test_m16_battery.py` — 71 tests on synthetic transcripts/stores:
fixture determinism, every verifier against solved and untouched workdirs, transcript counting
(tool calls, invalid-action heuristics, state.db + jsonl extraction), harness plumbing (clobber
refusal, manifests, 429 detection), the full gate math (pass case plus one failing clause per test),
menu-not-flood, gotcha growth, learn-through-failure, and a live-fixture proof that the declared
acme-etl gotcha really fires (exit 2 naive, exit 0 adjusted). Ruff clean.

## Not done here (by design)

No real battery run — needs Track A's profile and Track B's worker live. The economics clause
(write-side capture+distillation cost vs read-side savings) is computed from the same evidence dir
once runs exist.
