# M16 battery — RUN 2 report (r2 build, 2026-12-17)

**Verdict: FAIL — 5/9 clauses pass (run 1: 4/9).** Same 14-task battery, same gates, FRESH store, r2 build at HEAD `a347219` (inline-gotcha menu rows + normative drill header; structured extractive recipes with verbatim provenance). Evidence sealed under `data/m16-battery-evidence/run2-{cold,warm-1,warm-2}/` (252 files sha256-verified post-seal, 0 bad); runner scripts/logs in `run2-scripts/`. Score artifact: `docs/artifacts/m16-battery-score-run2-2026-12-17.json`.

## Preconditions (verified)

- Profile plugin serves HEAD `a347219`: `~/.hermes/profiles/dml-m16/plugins/daystrom_dml -> _daystrom_dml_r2`, `__init__.py` sha256 `b2e8f40d…` == repo; `cookbook_worker.py` sha256 `f2801a32…` == repo. Path-digest trick re-applied (new dir `_daystrom_dml_r2`, symlink repointed).
- Menu shape verified live: cold-round transcripts (etl-convert, etl-aggregate, word-stats) show the r2 menu — normative header `Matching cookbook available — drill dml_cookbook_recipe(id) before starting.` and inline `| worked: … DON'T: …` excerpts on rows. Standalone render of `_cookbook_menu_from_store` against the live store reproduces the same block (1586 chars).
- Fresh store: run-1 store moved to `~/dev/DML-test-run/m16-store-run1-2026-12-16` (kept as evidence); run-2 store started empty. Run-1 sandbox workdirs moved to `m16-battery/runs/run1-*`; run-1 sealed evidence untouched at `data/m16-battery-evidence/{cold,warm-1,warm-2}`.

## Gate — 9 clauses, run 2 vs run 1 (scorer JSONs authoritative)

| # | Clause | Run 1 | Run 2 | Δ |
|---|--------|-------|-------|---|
| 1 | Tool-call reduction ≥15% | **FAIL** mean +6.0%, pooled +6.9% | **FAIL** mean **−23.9%**, pooled −14.0% | worse |
| 2 | Completion warm ≥ cold | **FAIL** 14 → 13/14 (w1) → 14/14 | **PASS** 13 → **14/14** (w1) → 13/13 (w2) | fixed |
| 3 | Fabrication = 0 | **FAIL** 42 events | **FAIL** **1 event** (of 35 checked steps, 5 recipes) | −97.6%, not zero |
| 4 | Reinforcement monotonic + ≥1 increment | PASS (3 events; 0.50→0.58→0.75) | **PASS** (3 events; 0.50→0.99 cap) | held |
| 5 | Non-regression warm-2 ≤ warm-1 | **FAIL** 7 violations¹ | **FAIL** 4 violations (log-triage 3→4, ini-to-json 3→4, repo-census 4→6, word-stats 4→7) | improved, still failing |
| 6 | Adaptation (json-merge v2 @ warm-2) | PASS | **PASS** (completed, 3 calls) | held |
| 7 | Menu-not-flood | PASS (28 menus, 0 violations) | **PASS** (28 menus, 0 violations; max 2125 B ≈ 532 est-tok ≤ 1024) | held |
| 8 | Gotcha recording | PASS | **PASS** (2 acme-etl recipes, `--in-delim` recorded; no guided-failure arms → growth checks vacuous) | held |
| 9 | Learn-through-failure | **FAIL**¹ (pair completes, but diagnose-adjust not observed by scorer) | **FAIL** (pair completes all rounds; `diagnose_adjust_observed: false`; invalid_actions 0 in all 6 pair runs) | still failing |

¹ Run-1's narrative report (`m16-battery-run-report-2026-12-16.md`) claims clauses 2, 5, 9 PASS; the run-1 score JSON (`m16-battery-score-2026-12-16.json`, regenerated ~4 min later) records them FAIL. The score JSONs are used here for both runs. Run-1 pass count is 4/9 by scorer, not the report's "FAIL 4/9" headline either way.

## Per-task tool calls (cold / warm-1 / warm-2) and completion

| task | r1 calls | r2 calls | r2 completed | r2 drills |
|---|---|---|---|---|
| log-triage | 5/5/5 | 6/3/4 | Y/Y/Y | 0/0/0 |
| csv-stats | 4/3/3 | 4/4/3 | Y/Y/Y | 0/0/0 |
| ini-to-json | 4/3/4 | 4/3/4 | Y/Y/Y | 0/0/0 |
| repo-census | 4/4/6 | 5/4/6 | **N**/Y/Y | 0/0/0 |
| jsonl-normalize | 3/3/6 | 3/4/2 | Y/Y/Y | 0/0/0 |
| batch-rename | 6/5/5 | 4/7/5 | Y/Y/Y | 0/0/0 |
| bugfix-calc | 5/5/5 | 5/5/5 | Y/Y/Y | 0/0/0 |
| access-log-top | 7/6/6 | 4/11/8 | Y/Y/Y | 0/0/0 |
| md-toc | 2/2/3 | 2/4/2 | Y/Y/**N** | 0/0/0 |
| env-probe | 2/1/2 | 2/2/2 | Y/Y/Y | 0/0/0 |
| json-merge | 5/4/5 | 5/4/3 | Y/Y/Y (v2 ✓) | 0/0/0 |
| etl-convert | 4/4/4 | 4/4/4 | Y/Y/Y | 0/0/0 |
| etl-aggregate | 4/4/5 | 3/6/4 | Y/Y/Y | 0/0/0 |
| word-stats | 3/5/4 | 6/4/7 | Y/Y/Y | 0/0/0 |
| **totals** | 58/54/63 | **57/65/59** | 13/14/13 | **0/0/0** |

## Watch items (run-1 lessons)

- **(a) Drill calls: 0 in all 42 run-2 runs (0/28 warm).** The normative header, inline gotchas, system-prompt block and the tool's NORMATIVE description are all live and visible in transcripts; the drill tool `dml_cookbook_recipe` is registered (provider logs `registered (1 tools)`); the model never calls it. The r2 transfer mechanism engaged the *menu* (clause 7 menus present, inline excerpts read) but not the *drill*. Tool-call totals went UP warm (57→65→59): inline menu excerpts did not substitute for procedure, and no bodies were ever loaded.
- **(b) Fabrication: 42 → 1.** Structured extractive recipes work (all recipes schema v2; every citable step verbatim-traceable). The single remaining event is verbatim, not model prose — recipe id 61, step `python3 -c " import re line = '1|1700000044 /api/items 301' …"`; scorer failure: `cited path does not exist: /api/items`. The "path" is log *payload data* inside a verbatim command (access-log-top fixture); the scorer's PATH_RE cannot distinguish payload from filesystem citation. Report verbatim; this is scorer strictness, not a distilled fabrication.
- **(c) --no-chunk:** HEAD's worker passes `--no-chunk` internally (cookbook_worker.py ingest command); no chunked fragments this run. 3 cold recipes landed whole.
- **(d) Glue fallback:** not needed on model path — glue_source=model for 5 of 6 distillation batches (1 fallback in the pre-run smoke artifact). Fail-closed path unchanged.
- **(e) Menu prefetch timeouts:** none. errors.log in all run-2 windows shows only 5 benign `Memory shutdown drain timed out … 1 queued prefetch(es)` warnings (the off-critical-path recall queue, present in run 1 as well).

## Confidence trajectory / reinforcement

Cold-distilled recipes 38/39/40: `0.50` (warm-1 snapshot) → `0.99` (warm-2 snapshot) — reuse_count 14 each, cap-reached. 42 reuse applications after warm-1, 65 after warm-2 (run 1: 33/21). Every completed warm run's menu listed all 3 recipes, so each applied an increment per task (same driver rule as run 1). Warm-1 distillates 61/62 entered at 0.5; final warm-2 distillate landed after the last snapshot (run-1 pattern).

## Gotchas

`--in-delim` recorded in the acme-etl domain recipes in the final snapshot (2 recipes); no warm run had invalid_actions ≥ 1, so no growth obligations triggered. Note: the acme-etl gotcha never *fired* in run 2 — the cold etl-convert run read `acme_etl.py` before invoking and called `python3 acme_etl.py convert data.csv clean.json --in-delim ,` correctly on the first attempt (4 calls, 0 invalid). Learn-through-failure had nothing to learn through; the recipe's gotcha content comes from a cold `read_file` failure event instead.

## Economics (distillation, consumer-metered)

Run 2: 6 distillation calls, 11,665 input + 822 output tokens (qwen3-4b, temp 0, openai backend, vllm-small). Run 1: 10 calls, 19,493 input + 9,285 output tokens. Write-side cost fell with the structured schema (model writes glue only).

## Wall time

Per-task wall sums: cold 592 s, warm-1 620 s, warm-2 545 s (run 1: 556/539/575 s). Round wall-clock ≈ 14/13/13 min including CLI startup. End-to-end run 2: ~55 min of harness time + 2 distillation passes (<1 min each) + scoring; split across the owner-exit interruption (cold finished 23:39 Dec 16; warm rounds 07:45–08:15 Dec 17).

## Anomalies (verbatim)

1. **Reuse-feedback driver parse bug (fixed in-run, evidence kept).** Run-1's driver parsed menu recipe ids by `rsplit("id=",1)` to end-of-line; r2 rows append inline excerpts after the id (`id=40 | worked: …`), so the first warm-1 application skipped all 112 receipts (`{"arm": "warm-1", "applications": 0, "skipped": 112}`). Parser fixed to regex `\bid=([^\s,|]+)`, buggy receipt preserved as `warm-1/reuse_feedback_receipts.parse-bug-superseded.json`, re-applied cleanly (42 applications). No store mutation occurred on the buggy pass (payload unchanged; header count/checksum recomputed identically).
2. **repo-census cold incomplete** (5 calls, retained) — the same cell that failed in run-1 warm-1. **md-toc warm-2 incomplete** (2 calls, retained). Both verifier outputs sealed in evidence.
3. **Smoke-session menu miss.** A manual `hermes chat -q` smoke (session `local-51051f41…`, 07:43) got no memory-context block despite a non-empty store and an active provider; harness-driven sessions in the same window got menus. Standalone render from the live store is correct. Cause not isolated; harness path (the measured surface) is unaffected.
4. **run-1 report vs run-1 score JSON disagree** on clauses 2/5/9 (see footnote above).
