# M15 Track A build note — the extractive-first compactor (2026-12-16)

Charter: `docs/m15-charter-2026-12-16.md` (Track A, targets clause 5).
Root cause it answers: `docs/m14-compaction-volume-rootcause-2026-12-16.md` —
0/888 gate records needed model abstraction; ~95% of every compaction call is
prompt template on ~20-token payloads (v3 ≈ 973 template tokens per call).

## What was built

### The extractive tier (`daystrom_dml/extractive_compactor.py`)

A deterministic compactor: a record compacts with ZERO model calls when
deterministic extraction preserves everything the compaction contract
requires; anything else escalates to the model tier (fail-closed). The
admissibility checks are exactly the ones the v3 station probe gates on
(`scripts/m12_longhaul/probe_summarizer_station_v3.py`), made deterministic
and re-run against every extraction candidate independently of the extractor:

1. **verbatim** — every canonical fact statement in the source (all four
   enumerated v3 forms — `X is <value>.`, `X remains <value>.`,
   `X stands as <value>.`, `X stands at <value>.` — list-valued forms
   included) survives character-for-character.
2. **terminal** — the source's last canonical statement is the gist's final
   sentence (the frozen `status_value` verifier partitions the served text at
   its final verb form).
3. **no-new-facts** — the gist is a verbatim prefix of the source (nothing
   inserted, reworded, reordered, or recapitalized).
4. **single paragraph** — no line breaks.

Extraction shapes:

- **Single-sentence record → the record verbatim.** Nothing is dropped, so
  every fact (canonical or not) and every stale/supersession marker survives
  by construction. This is the measured 100% of the gate workloads
  (single-sentence canonical facts, list-valued canonical forms, the
  one-sentence margin-family records) and 100% of the sealed M11 workload
  (296/296 records, ≤133 chars, zero declines, zero compressions).
- **Multi-sentence record with a canonical anchor → the verbatim prefix
  ending at the last canonical statement** (record label and earlier
  sentences kept verbatim; the trailing prose is exactly what v3 rule 3
  deletes). Fail-closed guards on the dropped suffix: any stale/supersession
  marker vocabulary (`superseded`, `retired`, `replaced`, `disregard`, …) or
  any canonical verb form the detection did not admit declines the record.
- **Everything else declines**: multi-sentence without a canonical anchor,
  line-broken records, over-`max_len` (word contract), untrustworthy sentence
  parses — including the abbreviation mis-split hazard (`... is Dr. Noa
  Quist.` must never fabricate the truncated statement `... is Dr.`).

Validation is fail-closed and independent of extraction: a bug in the
extractor can only cost a model call, never ship an inadmissible gist.

### The tier wrapper (`daystrom_dml/summarizer.py::ExtractiveFirstSummarizer`)

Wraps any `Summarizer`. Extractive hit: the inner summarizer is never invoked
(no station round-trip), the call is attributed `last_compactor=extractive`
with the true-zero usage `{input_tokens: 0, output_tokens: 0}` and usage
source `deterministic-extractive`. Decline: the inner (model) summarizer runs
— the v3 station template in the declared configuration — attributed
`model` with the inner's consumer-reported usage. Attribution resets before
every attempt (the M12 no-leak discipline). The wrapper's `identity` is the
inner identity verbatim plus a `compactor` block naming the tier
(`extractive-first-v1`), the extractor (`dml-extractive-canonical-v1`), the
admissibility check set, and the **escalation template** (the inner
identity's pinned `prompt_template_sha256`).

### Ledger attribution (receipts + metering)

- Every store compaction receipt (`MemoryStore._compaction_log`) gains
  `compactor: extractive|model` and `usage_source`
  (`consumer` | `deterministic-extractive` | `unknown`). A summarizer that
  declares no tier attributes as `model` — undeclared is never credited as
  extractive. `compaction_trigger_report()` gains the per-compactor split
  (`compactors`) under the same known/unknown convention as the trigger
  buckets.
- The adapter's metered ledger (`_MeteringSummarizer`) counts every call in
  its stage bucket as before and additionally maintains the exact
  `extractive_calls`/`model_calls` split, exposed via
  `DMLAdapter.compactor_attribution()`. A zero-token extractive call lands as
  KNOWN zero usage (0/0) — the true zero, not a fabricated consumer row and
  not unknown usage. **The frozen M12 v1 lifecycle ledger shape is
  untouched**: the scorer's `_validate_ledger` admits exactly the v1 bucket
  shape and does not move; the split rides in the raw counters and the
  compaction evidence blocks, never in the v1 snapshot.
- `m12_metering.build_extractive_first_summarizer(config_path)` builds the
  declared stack: the station-backed consumer-reported summarizer as the
  escalation tier inside the extractive-first wrapper (no network dispatch at
  construction, same as `build_summarizer`).

### The runners expose the tier honestly

- M12 runner: the live summarizer build is the extractive-first stack;
  `launch.json` gains the `compactor` identity block (None on a model-only
  injected stack), the summarizer-identity block records the escalation
  template sha256, and `lifecycle/compaction.json` gains
  `compactor_attribution` (the metered extractive/model split per stage
  bucket).
- M11 runner: `--compactor {model-only, extractive-first}` (closed flag;
  `model-only` is the default and the historical behavior). Under
  `extractive-first` the estimator double sits INSIDE the tier, so its
  counters measure exactly the model-tier volume; the phase economics
  reconcile estimator calls against the metered ledger's MODEL call delta,
  and the store's per-compactor receipt split is cross-checked against the
  metered attribution per tier — any divergence fails the run closed.
  `summary["compaction"]["compactor"]` records the declared tier and the
  measured split.

## Measured on the M11 instrument (296 events, 40 queries, 7-pass schedule)

Artifact: `docs/artifacts/m15-extractive-compactor-2026-12-16.json`
(regenerable: `python -m scripts.m11_longhaul.runner --workload <sealed> --out
<dir> --compaction-policy <policy> --compactor <tier>`).

| Policy | Tier | Compactions | Extractive | Model | Model-tier maintenance tokens (estimator) |
|---|---|---|---|---|---|
| eager | model-only | 294 | 0 | 294 | 9,436 |
| eager | extractive-first | 294 | **294** | **0** | **0** |
| lazy | model-only | 296 | 0 | 296 | 9,500 |
| lazy | extractive-first | 296 | **296** | **0** | **0** |

The workload is fully extractable, so the tiered runs' answer rows are
**byte-identical per row** to the model-only runs under the same policy
(every compaction is a verbatim copy of a ≤133-char single-sentence record).
Under the tier, the M12 consumer ledger's maintenance bucket is a KNOWN exact
zero (294/296 calls, 0 in / 0 out, `unknown_usage_calls: 0`) — not None, not
estimated. The M11 standards hold under the tier at both policies: gist
correctness 19/20 (14/14 cold gists served from gists), correction fidelity
18/18 with 18/18 superseded values rejected, gated verdicts
`{read_cost: PASS, correction_fidelity: PASS}`.

At gate scale this is option B/C of the root-cause projection: with 100% of
the workload extractive, model-tier maintenance volume goes to zero regardless
of template size, and the clause-5 maintenance term is bounded by the
escalation rate (0% here; the longhaul6 gate measures it on the fresh set).

## Regression evidence

- `tests/test_m15_extractive_compactor.py` — extractor/validator units
  (enumerated forms, list-valued, dotted values, decline shapes), wrapper
  attribution and no-leak, store receipts, adapter metering + frozen v1
  ledger shape, the station builder's no-dispatch extractive path, the M12
  mini matrix under the tier (identical verdicts, zero model calls, metered
  zeros), launch.json compactor identity, and the M11 instrument under the
  tiered compactor (standards + per-row identity + split).
- `tests/test_m11_longhaul_runner.py`, `tests/test_m12_metering.py` — unchanged, pass.
- `tests/test_m12_longhaul_runner.py`, `tests/test_m12_summarizer_station.py`,
  `tests/test_m14_lazy_compaction.py`, `tests/test_m14_lazy_m11_instrument.py`
  — unchanged, pass (the model-only default is byte-preserved; the sealed
  fixture ledgers stay v1).

## Notes and bounds

- The extractive tier changes gist CONTENT nowhere the workload is fully
  extractable: the extractive gist is the verbatim record, exactly what the
  deterministic instrument double (and a contract-compliant v3 station)
  returns for these single-sentence records.
- Escalation is cheap insurance, not a regression path: any record shape the
  extractor cannot prove admissible pays exactly one v3-template model call,
  attributed `model`.
- `maintenance_cost()` and the clause-5 economics read the same v1 ledger; the
  compactor split is additive evidence, never a schema change.
