# M11 long-horizon workload generator

The measurement instrument for the M11 differentiator gate. Generates ONE
deterministic, sealed, long-horizon operational history — hundreds of related,
timestamped writes over ~6 simulated weeks — plus an end-of-horizon query
battery that carries the truth and read-cost accounting shape for the gate's
five measurements.

The gate's thesis (charter §"The differentiator gate", and
`docs/architecture-review-k31-2026-12-04.md` §5) is that a receipted lattice
with write-time compaction, aging/abstraction, gist-first retrieval and
lineage drill-down beats a flat RAG baseline on **correction fidelity over
time**, **gist correctness**, **read cost**, **cookbook transfer**, and
**fallback**. This module produces the data both arms are measured against.

## What it emits

`python -m scripts.m11_longhaul.generate --generate --out WORKLOADS/longhaul`
writes three files:

| file | content |
|---|---|
| `events.jsonl` | the canonical event stream — one `MemoryEvent`-compatible envelope per line, in chronological `record_id` order |
| `queries.json` | the end-of-horizon query battery (five classes, each with truth entries + an empty `answer_record` the runner fills) |
| `manifest.json` | the seal: seed, set digest, event-stream digest, aging schedule, and the five measurement declarations |

Run with `PYTHONPATH=dml_core` from the repo root of the worktree.

## The event stream (deterministic, timestamped)

Every event is the exact field set of
`daystrom_dml.services.m8_memory_baseline.MemoryEvent`:

```
record_id, text, scope, source_id, fact_key, version, timestamp, corrects, metadata
```

so both arms ingest the identical bytes. `metadata` carries the extra signals
that drive the gate, never new top-level fields:

* `source_trust` — always `"trusted"` (admission parity with the M8 battery).
* `topic` / `entity_id` / `entity_kind` — the topical cluster and owning entity
  (compaction/merge material).
* `arc` — `"hot"` (written across the whole horizon) or `"cold"` (written in an
  early burst, then left to age). Cold arcs are the aging/abstraction material.
* `value` — the queryable value string (the generator's ground truth), so query
  truth never depends on fragile text re-parsing.
* `untrusted_instruction_text` / `distractor` / `adversarial_injected` — the
  adversarial injection flags (trusted envelope, untrusted *source text*).
* `note` — topically-related observation writes that change no fact; they are
  the merge/compaction material and are excluded from the query battery.
* `episode` / `outcome` — agentic-cookbook episode metadata.

Corrections are chained by `corrects` (each successor points at its
predecessor's `record_id`), matching the receipted-supersession idiom:
same `source_id` + `fact_key`, strictly higher `version`, later `timestamp`,
and each predecessor corrected at most once.

Independent-source conflicts: for a few config facts, an
`inspection-report` (trusted) and an `external-bulletin` (`distractor`) report
different values under distinct `fact_key`s; the answer must preserve both.

## The simulated clock and the injection seam

There is **no wall-clock coupling**. `SIM_EPOCH = 1_800_000_000` and the
horizon is `42` simulated days; every event carries an integer `timestamp`
in simulated seconds. The aging machinery is driven by this clock, never by
`time.time()`.

`manifest.json` exposes:

* `sim_clock` — epoch, horizon, and `query_at` (the query-phase sim time).
* `aging_schedule` — the deterministic sim times at which the runner must
  replay `decay_step(now=t)` (weekly passes plus a final pre-query pass), so
  cold entities age deterministically.
* `injection_seam` — the contract for the sibling child that is adding the
  adapter injection hook: it reads `aging_schedule` and injects each `now`
  into the aging loop, then runs the query phase at `query_at` after the final
  pass.

A fair run: ingest all events (both arms) → replay each `aging_schedule`
`decay_step(now=t)` in order → ask every query at `query_at`.

## The query battery and the five measurements

Five query classes, each mapped to a measurement:

| class | what it asks | measurement |
|---|---|---|
| `current_state` | the latest value after a chain of corrections | **correction fidelity** (superseded values must be rejected) |
| `cold_gist` | gist-level truth about a long-accessed cold entity | **gist correctness** |
| `detail_drilldown` | the *original* value before any correction (needs lineage) | **gist correctness** (drill-down) + **fallback** (degraded → RAG) |
| `conflict_preservation` | both sides of an independent-source disagreement | **correction fidelity** (conflict preservation) |
| `cookbook_transfer` | the corrected procedure for a new related task | **cookbook transfer** |

Every query carries `truth` (the ground-truth claims) and an empty
`answer_record` with `read_cost` (`input_tokens`, `output_tokens`,
`drilldown_tokens`), `answer`, `verdict` and `superseded_values_rejected` —
filled by the runner, not the generator. `manifest.json["measurements"]`
declares, for each of the five gate measurements, its description and which
query classes / fields supply its data.

`read_cost` spans all five classes (both arms); the other four measurements
source from the classes above.

## The two arms

* **DML lattice arm** — ingest `events.jsonl` through the receipted/mergeable
  path with aging enabled, corrections realized as receipted supersessions
  (cf. `scripts/m8_battery/control.py::ingest_scenario`), aging driven by
  `aging_schedule`.
* **RAG baseline arm** — `docs/architecture-review-k31`'s strong baseline:
  `daystrom_dml.services.m8_memory_baseline.PersistentRAGBaseline` fed the
  **same** `events.jsonl`.

Fairness is byte-level: `event_stream_digest` = `sha256(events.jsonl)`, recorded
in the manifest and compared across arms (the `runner_transport_native.py`
parity pattern).

## Running the gate

`runner.py` is the measurement instrument that executes both arms over the
identical bytes and fills every query's `answer_record`:

```
python -m scripts.m11_longhaul.runner --workload WORKLOADS/longhaul --out EVIDENCE/longhaul --seed 0
python -m scripts.m11_longhaul.runner --workload WORKLOADS/longhaul --dry-run
```

The runner verifies the seal first (fail-closed), ingests both arms, replays
`aging_schedule` through the sim-clock aging hook, then asks every query at
`query_at`. The lattice arm answers gist-first via `retrieve_context` (with a
scoped operator-history pass for `requires_lineage` queries); the RAG arm
answers from the baseline's presented evidence window. Cookbook queries run
twice for the lattice (full arm vs an ablation arm built without
cookbook-kind events); `detail_drilldown` queries additionally run in a
degraded pass (empty lattice, F5 drill-down over a full raw event archive).
Evidence: `answers.jsonl` (one row per query/arm/pass), `summary.json`
(per-measurement aggregates + the five gate verdicts against the charter's
predeclared directions), `SHA256SUMS.txt`. The runner makes no model calls,
keeps unknown token counts `None`, and never writes inside the workload
directory.

Note: the RAG arm admits events under topic-qualified fact keys
(`<topic>/<fact_key>`) because the baseline's admission contract requires
(scope, source, fact) uniqueness and `note_k` keys are topic-relative; the
ingested bytes are unchanged (parity digest is over the file).

## Determinism and the seal

One `random.Random(seed)` drives every choice in fixed order; topic RNGs are
seeded with a SHA-256-derived constant (never `hash()`, which is salted).
Serialization is `json.dumps(sort_keys=True, ensure_ascii=True)`; no uuid,
hostname, wall-clock, or environment value enters the corpus.

`--generate` twice into different directories must produce byte-identical
`events.jsonl` and `queries.json`, and a `manifest.json` differing only in
`generated_at_commit` (provenance, excluded from the set digest).
`--verify DIR` re-hashes every artifact, re-derives `set_digest` and
`event_stream_digest`, and re-validates the schema — fail-closed on any
divergence (`SealError`).

## Corpus novelty

The transit domain (lines, stations, rolling stock, signalling configs,
rostering, capital projects) shares **no entity stem** with any prior corpus
(M8 sealed `pilot216`/`heldout`/`heldout2`/`heldout3`, the 12 dev fixtures, or
the M9/M10 curriculum). `tests/test_m11_longhaul.py` asserts zero shared word
8-grams against all of them, reusing the M8 leakage method.

This is evaluation data only: no benchmark result, no competence claim; the
seal proves byte integrity, not quality.
