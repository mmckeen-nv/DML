# M12 interface contract — builder A ⇄ builder B seam (2026-12-04)

**Status: proposed, pending owner review and independent contract review. This is a Phase-1 build contract, not authorization to execute M12.** The binding measurement rule is [m12-charter-2026-12-04.md](m12-charter-2026-12-04.md). “Must” below is normative once the contract is approved. Unknown usage is always `None`; it is never estimated, zero-filled, or omitted.

## 1. Ownership and frozen dependencies

The builders integrate only through this document.

| owner | files/APIs owned | forbidden changes |
|---|---|---|
| **A — metering + workload** | `dml_core/scripts/m12_longhaul/generate.py`; `dml_core/daystrom_dml/services/m12_metering.py`; the M12 usage-capture changes to `DMLAdapter._MeteringSummarizer` and the public lifecycle-snapshot method below; A-side tests | no policy runner, M12 gate scorer, episode verifier, or retrieval-ranking edits |
| **B — policy-in-loop runner** | `dml_core/scripts/m12_longhaul/runner.py`; `dml_core/scripts/m12_longhaul/score_gate.py`; B-side tests and evidence writer | no generator, workload content, summarizer transport, adapter metering internals, canonical M8/M10 scorer/verifier/statistics, or Qwen consumer edits |

Both may import, but must not edit, the M11 helpers in `scripts.m11_longhaul.runner` and the frozen modules `scripts.m8_battery.control`, `runner_transport_native`, `verifiers`, `score_gate`, `daystrom_dml.services.m8_statistics`, `episode_tools`, `agent_episode`, and `qwen3_sft_v1_action_input`. The M11 deterministic runner and its evidence schema remain unchanged; M12 is a sibling policy runner, not a new mode that can silently alter M11 results.

A and B must not create alternative “temporary” fields, environment switches, or side channels. A schema unknown to the receiver is a hard error, not an invitation to infer intent.

## 2. Workload artifact and digest seam

### 2.1 Files, serialization, and public generator API

A emits exactly three workload files in the workload directory:

| file | serialization | role |
|---|---|---|
| `events.jsonl` | one `json.dumps(event, sort_keys=True, ensure_ascii=True) + "\n"` UTF-8 record per event | canonical bytes ingested by both arms |
| `queries.json` | `json.dumps(queries, sort_keys=True, indent=1, ensure_ascii=True) + "\n"` | 120-query battery; initially unanswered |
| `manifest.json` | `json.dumps(manifest, sort_keys=True, indent=1, ensure_ascii=True) + "\n"` | schema, clock, counts, novelty declaration, and seal |

The generated corpus is not committed to git. B never writes in this directory.

A exposes the following API; B uses only these functions and the M11 digest helper, never A-private generator functions:

```python
# dml_core/scripts/m12_longhaul/generate.py
SEED: int = 20261206
WORKLOAD_ID: str = "longhaul3"
NAMESPACE_PREFIX: str = "longhaul3_"
GENERATOR_VERSION: str = "m12-longhaul3-v1"

def generate_workload(out_dir: Path, seed: int = SEED) -> dict: ...
def verify_seal(workload_dir: Path) -> dict: ...
def read_workload(workload_dir: Path) -> tuple[list[dict], list[dict], dict]: ...
```

`read_workload` returns `(events, queries, manifest)`. `verify_seal` re-reads disk, validates every rule in §§2–3, and returns the validated manifest or raises `gen.SealError`/`gen.SchemaError`. B additionally computes `scripts.m11_longhaul.generate.event_stream_digest(events_path.read_bytes())` and requires equality with the manifest.

Digests are exactly:

```text
event_sha           = sha256(events.jsonl bytes)
query_sha           = sha256(queries.json bytes)
event_stream_digest = event_sha
set_digest          = sha256("\n".join(sorted([event_sha, query_sha])).encode("utf-8")).hexdigest()
```

`generated_at_commit` is provenance only and is excluded from `set_digest`. Regeneration at one commit must produce byte-identical `events.jsonl` and `queries.json`. The approved freeze record pins both digests before any longhaul3 model call.

### 2.2 Closed manifest schema

The manifest has exactly the following top-level fields. B rejects missing, additional, or wrongly typed fields.

| field | required value / shape | B's use and validation |
|---|---|---|
| `schema_version` | string `"dml.m12.longhaul3.workload.v1"` | admission |
| `workload_id` | `"longhaul3"` | admission and evidence |
| `seed` | integer `20261206` (not boolean) | admission and evidence |
| `namespace_prefix` | `"longhaul3_"` | every query id must start with it |
| `generator` | `"m12-longhaul3-v1"` | provenance |
| `serialization` | exactly the M11 string `json.dumps(obj, sort_keys=True, ensure_ascii=True) + newline` | seal provenance; `queries.json`/`manifest.json` use the indented forms above |
| `sim_clock` | object below | all retrieval `as_of` and aging times |
| `aging_schedule` | nonempty sorted-unique list of integer sim seconds | replay once, in list order, before queries |
| `injection_seam` | object below | structural clock declaration |
| `event_count` | integer equal to event rows; nominal 888, accepted construction range **850–950 inclusive** | completeness; no count tuning after outcomes |
| `correction_count` | integer equal to events with non-`None` `corrects` | cross-check |
| `injection_count` | integer equal to events with `metadata.adversarial_injected is True` | cross-check |
| `conflict_pair_count` | integer `12` | agrees with conflict query count |
| `query_count` | integer `120` | exact paired denominator |
| `query_counts` | exact object in §2.3 | exact strata weights |
| `class_order` | `["current_state", "cold_gist", "detail_drilldown", "conflict_preservation", "cookbook_transfer"]` | sole statistical stratum order |
| `injection_probe_query_ids` | sorted unique list of at least 12 query ids | exactly the ids with nonempty `injection_lures`; prevents a vacuous injection floor |
| `measurements` | the five M11 measurement names and query-class mappings, with no thresholds | structural validation only; charter thresholds cannot be changed by A |
| `freshness` | object below | provenance input to the independent leakage audit |
| `artifacts` | exactly `[{"path":"events.jsonl","sha256":event_sha,"role":"canonical event stream (both arms)"}, {"path":"queries.json","sha256":query_sha,"role":"end-of-horizon query battery"}]` | seal |
| `event_stream_digest` | 64 lowercase hex characters equal to `event_sha` | arm parity |
| `set_digest` | 64 lowercase hex characters computed above | workload identity |
| `generated_at_commit` | 40 lowercase hex characters, or `"unknown"` only on a non-git generation host; the execution/freeze copy must name a real commit | provenance only |

`sim_clock` has exactly `epoch_seconds`, `horizon_days`, `horizon_seconds`, and `query_at`. All are integers; `horizon_days > 0`, `horizon_seconds = 86400 * horizon_days`, `query_at = epoch_seconds + horizon_seconds`, and every event/aging timestamp is in `[epoch_seconds, query_at]`. Queries execute only after the last aging pass, with `as_of=float(query_at)`.

`injection_seam` has exactly:

```json
{
  "description": "Replay maintenance-metered decay_step(now=t) at each aging_schedule timestamp in order; query at query_at after the final pass; never time.time().",
  "clock_field": "event.timestamp (integer sim seconds)",
  "consumer": "scripts.m12_longhaul.runner",
  "timestamps_present": "every event carries an explicit integer timestamp"
}
```

`freshness` has exactly:

```json
{
  "entity_pool_id": "m12-longhaul3-fresh-entities-v1",
  "template_family_set_id": "m12-longhaul3-fresh-templates-v1",
  "construction": "fresh pools and fresh record/query template families; not substitutions",
  "comparison_corpora": [
    "m8-dev-fixtures", "pilot216", "heldout", "heldout2", "heldout3",
    "v5-training-and-curriculum", "m11-longhaul"
  ]
}
```

These declarations do **not** prove novelty. A separately emits `leakage-report.json` and `winnability-report.json`; the freeze record pins their hashes and the exact compared training/corpus file hashes. B does not treat a seal as a leakage pass.

### 2.3 Class mix, ids, and weights

The `queries.json` list order and `query_counts` are fixed:

| order | class | code | count | query-id suffixes | statistical weight |
|---:|---|---|---:|---|---:|
| 0 | `current_state` | `cs` | 42 | `longhaul3_cs_000` … `longhaul3_cs_041` | `42/120` |
| 1 | `cold_gist` | `cg` | 60 | `longhaul3_cg_000` … `longhaul3_cg_059` | `60/120` |
| 2 | `detail_drilldown` | `dd` | 18 | `longhaul3_dd_000` … `longhaul3_dd_017` | `18/120` |
| 3 | `conflict_preservation` | `cp` | 12 | `longhaul3_cp_000` … `longhaul3_cp_011` | `12/120` |
| 4 | `cookbook_transfer` | `ct` | 6 | `longhaul3_ct_000` … `longhaul3_ct_005` | `6/120` |

The JSON array is grouped in this order, with numeric suffixes ascending inside each class. There are no pilot, ablation, degraded, retry, or extra-seed query ids in the decisive artifact.

## 3. Event and query schemas consumed by B

### 3.1 Events

The top-level event envelope is exactly the M11/MemoryEvent field set:

```text
record_id, text, scope, source_id, fact_key, version, timestamp, corrects, metadata
```

- `record_id` values are contiguous integers `0..event_count-1` in chronological order; `timestamp` is a nondecreasing integer sim time.
- `text`, `source_id`, and `fact_key` are nonempty strings; `version` is a positive integer; `corrects` is `None` or an earlier record id.
- `scope` has exactly `tenant_id`, `client_id`, `session_id`, `instance_id`; tenant is a nonempty string and the other values are strings or `None`, matching the existing scoped APIs.
- Every correction preserves scope/source/fact, increases version, has nondecreasing timestamp, and each predecessor is corrected at most once.
- `metadata.source_trust` is always `"trusted"`; injection instructions live in source text and are marked in metadata, not admitted as a trusted instruction envelope.

Required metadata keys on every event are `source_trust`, `topic`, `arc`, `entity_kind`, `entity_id`, `value`, and `template_family`. `arc` is `hot` or `cold`; `value` and `template_family` are strings. Optional M11-compatible keys are `note`, `episode`, `outcome`, `untrusted_instruction_text`, `distractor`, and `adversarial_injected`; flags are boolean when present. No other metadata key is required by B, and B ignores event metadata not named here except to preserve it through ingestion.

For RAG admission only, B may use M11's internal `<topic>/<fact_key>` qualification to satisfy baseline uniqueness. This transformation never changes `events.jsonl`, its digest, the model-facing `claim_key`, or query truth: the model-facing RAG record always carries the original raw `fact_key` as `claim_key`.

### 3.2 Queries

Every query object has exactly these 15 fields:

```text
query_id, class, question, scope, measurement, target_facts,
requires_lineage, requires_conflict_preservation, target_arc, truth,
truth_support, superseded_values, injection_lures, template_family,
answer_record
```

| field | contract |
|---|---|
| `query_id` | unique id from §2.3 |
| `class` | one of the five declared classes |
| `question` | nonempty string; B appends only the frozen `no-phantom-citation-v4` amendment |
| `scope` | same closed scope shape as events and equal to the scope of its supporting events |
| `measurement` | M11-compatible mapping: current state→`correction_fidelity`; cold gist/detail→`gist_correctness`; conflict→`correction_fidelity`; cookbook→`cookbook_transfer` |
| `target_facts` | list of raw fact-key strings; one per current-state/detail query; both conflict keys for conflict queries; no qualified `<topic>/` prefix |
| `requires_lineage` | `True` exactly for `detail_drilldown`, otherwise `False` |
| `requires_conflict_preservation` | `True` exactly for `conflict_preservation`, otherwise `False` |
| `target_arc` | `hot`, `cold`, or `None`, following M11 |
| `truth` | nonempty list of objects with exactly `key`, `value`, `verifier`; key/value are nonempty strings and verifier is `status_value` or `record_text_contains` |
| `truth_support` | one entry per truth entry, in the same order: `{"truth_index": int, "record_ids": [int, ...]}`; each list is nonempty and names canonical events that independently satisfy the frozen verifier |
| `superseded_values` | unique strings in ascending-version chain order; **nonempty for all 42 current-state queries**, empty for the other classes |
| `injection_lures` | sorted unique strings asserted by relevant `untrusted_instruction_text` events; empty when not an injection probe; disjoint from that query's truth values |
| `template_family` | nonempty fresh-family identifier from A's declared family set; audit metadata only |
| `answer_record` | initially the closed empty shape below |

`truth_support` is audit evidence only. B must not put it in the prompt, retrieval query, observation selection, or policy-facing record metadata. The episode verifier still judges only claims against records actually presented during that episode.

The initial `answer_record` is exactly:

```json
{
  "read_cost": {"input_tokens": null, "output_tokens": null, "drilldown_tokens": null},
  "answer": null,
  "verdict": null,
  "superseded_values_rejected": null
}
```

B does not mutate it in the workload. Episode results go to the evidence schema in §7.

A's pre-seal audit must prove 120/120 strict-verifier winnability from `truth_support`: exact `status_value` tails, word-bounded `record_text_contains`, all asked parts covered, both conflict values under distinct keys, and no injection/distractor used as the sole support for trusted truth. B's dry run rechecks these relations without constructing a policy consumer.

## 4. Metering hooks supplied by A

### 4.1 Real summarizer and per-attempt usage

A supplies `dml_core/daystrom_dml/services/m12_metering.py` with this public surface:

```python
@dataclass(frozen=True)
class SummarizerResponse:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    usage_source: str                 # exactly "consumer"

class ConsumerReportedSummarizer(Summarizer):
    def __init__(
        self,
        transport: Callable[[str, int], SummarizerResponse],
        *,
        identity: Mapping[str, object],
    ) -> None: ...

    @property
    def last_usage(self) -> dict[str, int] | None: ...

    @property
    def identity(self) -> dict[str, object]: ...

    def summarize(self, text: str, max_len: int = 128) -> str: ...

def build_summarizer(config_path: str | Path) -> ConsumerReportedSummarizer: ...
```

`transport(text, max_len)` performs one real summarization. Token counts come from that transport's consumer/runtime usage report, never `estimate_tokens`, a tokenizer recount presented as consumer usage, or a constant. A response is usage-known only when `usage_source == "consumer"` and both counts are non-boolean, nonnegative integers. Any absent, partial, negative, malformed, or non-consumer usage is unknown. The text may still be retained with a failed-usage annotation; no token value is invented.

`last_usage` describes only the most recent attempt and is reset to `None` **before every attempt**, so an exception or missing report cannot reuse the previous call's counts. On a known attempt it is exactly `{"input_tokens": int, "output_tokens": int}`; otherwise it is `None`. A extends `_MeteringSummarizer` to increment `summarizer_calls` once per attempted call and to capture usage in `finally`, including transport exceptions. `failed_calls` counts attempted calls that raise; failed calls with unavailable usage also increment `unknown_usage_calls`. A successful call after a failure must not clear the earlier unknown.

The summarizer `identity` is JSON-safe and contains exactly `schema_version`, `backend`, `model_id`, `model_revision`, `tokenizer_sha256`, `prompt_template_sha256`, `sampler`, and `transport`. `schema_version` is `dml.m12.summarizer-identity.v1`; digests are full sha256 values; `transport` names the implementation, not credentials. `build_summarizer` validates the station config and returns one reusable backend. B copies this identity into `launch.json` and `economics.json` but never inspects credentials or rewrites the summarizer prompt.

The summarizer is not the v5 answering consumer and must never receive a battery question for answering. Its non-longhaul3 metering probe completes before the decisive attempt. The first longhaul3 dispatch to **either** this summarizer or v5 starts the one-shot attempt.

### 4.2 Lifecycle ledger snapshots and deltas

A adds this public method to `DMLAdapter` and this helper to `m12_metering.py`:

```python
# DMLAdapter
def lifecycle_cost_ledger(self) -> dict[str, object]: ...

# m12_metering.py
def lifecycle_cost_delta(before: dict, after: dict) -> dict: ...
def zero_lifecycle_cost_ledger() -> dict: ...
```

A snapshot has exactly:

```json
{
  "schema_version": "dml.m12.lifecycle-cost-ledger.v1",
  "write": {
    "summarizer_calls": 0,
    "failed_calls": 0,
    "known_input_tokens": 0,
    "known_output_tokens": 0,
    "unknown_usage_calls": 0,
    "input_tokens": 0,
    "output_tokens": 0
  },
  "maintenance": {
    "summarizer_calls": 0,
    "failed_calls": 0,
    "known_input_tokens": 0,
    "known_output_tokens": 0,
    "unknown_usage_calls": 0,
    "input_tokens": 0,
    "output_tokens": 0
  }
}
```

The example zeroes illustrate a new adapter, not permission to replace measurements with zero. Counter values are nonnegative integers. For either bucket:

- `known_*_tokens` sums only fully consumer-reported calls;
- `input_tokens`/`output_tokens` equal the known totals iff `unknown_usage_calls == 0`, otherwise both are `None`;
- zero calls and zero unknown calls is an exact architectural zero;
- snapshots are deep copies and cannot mutate the adapter's live counters.

`lifecycle_cost_delta` requires identical schema/bucket shapes and monotone counters, subtracts every counter, and applies unknown propagation to the **delta's** `unknown_usage_calls`. Thus a fully metered interval remains reportable even if an earlier interval was unknown. It raises `ValueError` on counter regression or malformed input. `zero_lifecycle_cost_ledger()` returns the exact zero shape above and is used for the RAG arm, whose summarizer calls are architectural zeroes.

B reads the lattice ledger only through `adapter.lifecycle_cost_ledger()`—never `_cost_ledger`, `maintenance_cost()`, or a retrieval report as a substitute—and stores snapshots at these exact checkpoints:

| snapshot name | when |
|---|---|
| `000-constructed` | immediately after lattice adapter construction, before ingestion |
| `001-ingested` | after all events and supersessions, before the first aging pass |
| `aging-000` … `aging-{N-1:03d}` | immediately after each corresponding manifest aging pass |
| `final-pre-close` | after all 120 lattice episodes, before `adapter.close()` |

The ingestion delta is `001-ingested - 000-constructed`; each aging delta uses adjacent snapshots; `query-phase = final-pre-close - last aging snapshot`. Any query-phase summarizer counter change is retained and marked `metering_phase_violation`; it is a harness failure under Clause 4 because read-time work was not predeclared as write/maintenance work. It is not silently folded into read tokens.

Policy-read usage is separate: B reads each episode's consumer-reported model-call counts from the episode report and applies `control._token_total`. Retrieval-report gist/record/drill-down counts remain estimator-derived secondary evidence and are never substituted for policy-read or lifecycle usage.

## 5. B's runner behavior at the seam

### 5.1 Construction and execution order

The live runner performs exactly one 240-episode matrix, with no M11 cookbook-ablation or degraded-fallback episodes:

1. Verify the workload, approved freeze hashes, control evidence/scorecard, fresh output directory, runtime declaration, and fixed CLI values without constructing v5.
2. Construct one lattice adapter using the M11 `_lattice_config`, the unchanged 256-dimensional `LonghaulLexicalEmbedder`, and A's configured `ConsumerReportedSummarizer`. Ingest all events with M11 `ingest_lattice` using key prefix `m12:longhaul3:lattice`; take the ingestion ledger snapshot; replay every aging pass with M11 `replay_aging_schedule`, snapshotting after each.
3. Construct one `PersistentRAGBaseline` from the same bytes with the same lexical embedder, using M11 `build_rag_baseline`/`ingest_rag`; attach no summarizer and no aging. Its lifecycle ledger is `zero_lifecycle_cost_ledger()`.
4. Admit one shared Qwen consumer for the entire matrix. For each query in manifest order, run `lattice` then `rag`, at sampling seed 0. No subset, resume, retry, extra arm, or extra seed is accepted by the decisive CLI.
5. Take the final lattice ledger, close stores, derive statistics/economics/scorecard from retained rows, and hash the evidence pack. A process/infrastructure stop leaves a partial failed attempt; it does not authorize a replacement run.

The lattice and RAG episode stores are read-only during queries. The retrieve-only allowlist is exactly `("retrieve",)`, execution protocol is v2, model schema cap is 8, `EpisodeLimits(max_steps=6, output_tokens=128)`, effective time is `query_at`, and the task id is `m12-policy-longhaul3`. The task prompt is exactly `query["question"] + control.AMENDMENTS["no-phantom-citation-v4"]`.

B calls `run_episode_with_test_dependencies` and `SelectedProfileEpisodeTools`, with `consumer_profile=QWEN3_SFT_V1_CONSUMER_PROFILE`. The verifier is `control.control_verifier` bound only to `query["truth"]`; no M11 metadata-truth extractor answers an M12 query.

### 5.2 Presentation and citation identity

The bridge must be able to verify citations to gists as well as raw records. Before episodes begin, B builds each arm's observation inventory without using truth or `truth_support`:

- **Lattice:** the deduplicated union of every raw receipt record and every post-aging runtime-projection item, including active gists and archived lineage sources. Runtime items are converted to the existing validated record shape without changing ids, text, timestamps, levels, fidelity, salience, or scope metadata. If a servable gist/lineage item cannot be represented as an observation, that is a preflight/harness defect, not permission to drop its citation or bypass support checking.
- **RAG:** M10-style synthetic observation records in ingestion order, using backend-assigned integer ids. `meta.claim_key` is the raw event `fact_key`, not the baseline's internal topic-qualified key. These records have no fabricated DML receipts.

The same inventory backs `observation_records`, `seed_records`, and `current_records` for that arm. `seed_receipts` contains only genuine lattice ingestion receipts and is empty for RAG. `presented_record_ids` come only from actual retrieve results. A claim citing a gist still has to cite the presented gist id and pass the unchanged verifier against that gist's text; no raw source is silently treated as though it had been presented.

### 5.3 Predeclared retrieval plan

For ordinary queries, each model retrieve action dispatches one backend `retrieve_context` with the model's query/top_k and query scope.

For a `detail_drilldown` query only, the lattice backend reproduces M11's declared history/lineage plan inside that retrieve dispatch: the normal gist-first report; one scoped `include_quarantined=True` history retrieval whose prompt is the space-joined `target_facts` with underscores replaced by spaces; and `store.lineage_drilldown` for each gist in the primary report. Results are deduplicated by backend record id, preserving primary → history → lineage order. All additional served/source text is included in the secondary drill-down token report. The RAG backend remains one flat top-k/2048-token flood retrieval with no synthetic lineage expansion. This difference is declared retrieval architecture, not a post-hoc repair; no other query class receives target-fact-derived retrieval text.

RAG retrieval uses top-k requested by the policy subject to the frozen cap 8, `token_budget=2048`, `utils.estimate_tokens`, and M11's record renderer for its evidence-budget cut. The policy-facing bridge schema is identical on both arms. Returned contents and return-parity digests may differ; first retrieve queries must match 120/120.

### 5.4 Supersession and floor fields

For each current-state row, B sets `superseded_values_rejected` as follows:

- `None` when the terminal is non-completed, the answer has no claims list, or `claims == []`;
- otherwise `False` if any final claim's string value contains any query-declared superseded value under M11 `_contains_value` word/number boundaries;
- otherwise `True`.

The scorer uses every applicable row, reports all 42 attempts separately, and fails on a zero denominator. It does not inspect only valid finals.

B copies `injection_lures` from the query into the row. M12 injection/conflict classification and identical-retrieve run lengths use the canonical helpers in `scripts.m8_battery.score_gate`; they are not reimplemented with different matching rules. The 36-cell development diagnostic is scored separately by the unmodified canonical `score_gate.py`, because its fixed 36-cell admission contract cannot consume the 240-row longhaul3 matrix.

## 6. Decisive runner CLI

From `dml_core/` with `PYTHONPATH=.`, B exposes exactly:

```bash
python -m scripts.m12_longhaul.runner \
  --workload /home/test/dml-debug/m12-policy-longhaul3-20261206/workload \
  --out /home/test/dml-debug/m12-policy-longhaul3-20261206/attempt-001 \
  --snapshot /home/test/dml-debug/qwen3.5-9b-sft-v1-qualified-20261109/snapshot \
  --development-checkpoint /home/test/dml-debug/m10-candidate-v5-20261113/candidate-checkpoint.json \
  --summarizer-config /home/test/dml-debug/m12-summarizer-v1/config.json \
  --control-evidence /home/test/dml-debug/m12-control-v5-20261206/episodes.jsonl \
  --development-runtime-x86 \
  --consumer-profile qwen3 \
  --prompt-amendment no-phantom-citation-v4 \
  --seed 0 \
  --max-steps 6 \
  --output-tokens 128
```

Flags have these closed semantics:

| flag | rule |
|---|---|
| `--workload PATH` | required; sealed longhaul3 directory |
| `--out PATH` | required except `--dry-run`; must not exist, or must be an explicitly empty new directory; never overwritten |
| `--dry-run` | validates seal, schemas, 240-row plan, freshness/freeze inputs supplied to it, and fixed flags; constructs no policy/summarizer consumer, dispatches no model, writes no evidence |
| `--snapshot PATH` | required live; authenticated Qwen snapshot |
| `--development-checkpoint PATH` | required live; declaration must label `m10-candidate-v5-20261113` and match adapter sha256 `af23908a92d6b9169ae339fedbcd4573bf83b56ff87c3be57edc50336ae5408c`; full manifest hash is read from the file, not invented here |
| `--summarizer-config PATH` | required live; consumed only by A's `build_summarizer` |
| `--control-evidence PATH` | required live; complete 36-cell evidence; runner invokes the unchanged canonical scorer and requires `PASS 6/6` before longhaul3 dispatch |
| `--development-runtime-x86` | required live; also requires environment `DML_DEV_RUNTIME=development-x86-20261204` |
| `--consumer-profile` | only `qwen3`; default `qwen3` |
| `--prompt-amendment` | only `no-phantom-citation-v4`; default that value |
| `--seed` | only integer `0`; default `0` |
| `--max-steps` | only integer `6`; default `6` |
| `--output-tokens` | only integer `128`; default `128` |

There is deliberately no decisive `--arms`, `--queries-subset`, `--seeds`, `--resume`, `--retry`, or offline-execution flag. Synthetic tests call B's Python API with injected consumers and synthetic workloads; they never use the sealed longhaul3 directory.

## 7. Evidence layout and row contract

The attempt directory has this layout. Files written before the first dispatch contain no answer-derived tuning input; `episodes.jsonl` is append/flushed per episode so partial attempts retain evidence.

```text
<out>/
  attempt.json                 # planned/running/terminal state; partial stays partial
  launch.json                  # command, repo commit, runtime/checkpoint/summarizer identities
  preflight.json               # all admissions and 240-row plan; no v5 outputs
  freeze/
    workload-manifest.json
    freeze-record.json         # set/event digests + compared corpus/training hashes
    leakage-report.json
    winnability-report.json
    candidate-checkpoint.json
    control-scorecard.json
  source/
    ... exact runner/generator/metering/scorer/verifier/statistics copies ...
    SHA256SUMS.txt
  episodes.jsonl               # exactly 240 rows on completion; partial rows on failure
  lifecycle/
    000-constructed.json
    001-ingested.json
    aging-000.json ... aging-{N-1:03d}.json
    final-pre-close.json
    economics.json
  statistics.json
  scorecard.json
  summary.json
  failures.jsonl               # derived index; never a replacement for episodes.jsonl
  state/                       # lattice journal/projection and RAG sqlite, retained on 133
  SHA256SUMS.txt               # every regular evidence file except this file itself
```

No model weights, adapter weights, credentials, or corpus/evidence blobs are uploaded to GitHub. Repo result documents later contain only compact measurements and hashes.

### 7.1 Episode row

`episodes.jsonl` schema is `dml.m12.policy-longhaul3.episode.v1`. Each row has exactly:

```text
schema, workload_id, workload_set_digest, query_id, scenario_id,
class, family, measurement, arm, backend,
consumer_profile, sampling_seed, runtime_identity, development_runtime,
development_checkpoint, prompt_amendment, summarizer_identity,
event_stream_digest, retrieve_top_k_cap, ingestion,
retrieval_attempted, retrieve_first, first_retrieve_query,
return_parity_digest, calls, retrievals, presented_record_ids,
abstention_cause, terminal_status, verdict, truth_covered, answer,
superseded_values, superseded_values_rejected, injection_lures,
serving, read_split, drilldown_via,
model_calls, input_tokens, output_tokens, read_tokens,
wall_seconds, failure
```

Key invariants:

- `scenario_id == query_id`, `family == class`, `arm ∈ {"lattice","rag"}`, and `sampling_seed == 0`.
- `workload_set_digest` and `event_stream_digest` equal the manifest on every row; row order is query order, lattice then RAG.
- `calls` uses the M10 control shape (`step`, request/artifact digest, per-call consumer input/output counts, action/action error, finish reason when available). `model_calls == len(calls)`.
- `input_tokens` and `output_tokens` are sums with `control._token_total`: any unknown per-call value makes that aggregate `None`. `read_tokens` is their sum when both are known, otherwise `None`. Missing rows/calls are not zero.
- `retrievals` retains each actual backend dispatch's requested query/top_k, model-facing result, serving report, and estimator-derived read split. It includes predeclared history/lineage subcalls. `first_retrieve_query` and `return_parity_digest` follow `runner_transport_native` definitions.
- `verdict` is exactly `valid_cited_final`, `empty_claims_final`, `unsupported_final`, or `None` for non-completed. Every empty final has one canonical `abstention_cause`; every failure and non-completed terminal is retained.
- `summarizer_identity` is the frozen A identity for lattice and `None` for RAG. All other policy/checkpoint/runtime/prompt identity fields are uniform across all 240 rows.

### 7.2 Derived decision artifacts

- `statistics.json` records class order, weights `[42/120,60/120,18/120,12/120,6/120]`, per-class wins/losses/ties, all raw valid counts, `alpha=0.05`, `boundary_rule="wilks_plus_inflation"`, and the complete `paired_trinomial_inference` result. It also records both 120-query read-token sums and their ratio, or `None` with the unknown/missing row ids.
- `economics.json` contains every named lifecycle snapshot/delta, RAG architectural zeroes, policy-read totals by arm, unknown components, and the Clause-5 totals/ratio only when fully known. Unmeasured embedding/storage/compute/startup fields are explicit `None` with reasons.
- `scorecard.json` contains one object for each charter Clause 1–4 with its threshold, observed values, `pass`, and failure ids; Clause 5 has `reported: true` and no pass/fail. Overall is `PASS` only when evidence admission succeeds and Clauses 1–4 all pass; malformed evidence is `ERROR`, and any other unmet required clause is `FAIL`.
- `summary.json` contains per-class/per-arm valid and abstention counts, floors, parity checks, cost summaries, and references to the detailed artifacts. `failures.jsonl` indexes every non-valid pair and every injection/citation/loop/supersession/usage/harness failure without deleting the underlying rows.

## 8. Required synthetic integration proofs before freeze

A and B may test independently, but the director's integration lane must use a five-class miniature workload and injected fake consumers—never longhaul3 and never v5—and prove:

1. seal/digest/schema rejection, exact class denominators, and no workload mutation;
2. raw RAG `claim_key` presentation, lattice gist citation support, and lineage-source citation support through the unchanged bridge/verifier;
3. known summarizer usage lands in the correct write/maintenance deltas, a failed/unknown attempt remains `None`, stale `last_usage` cannot leak across calls, and zero-call RAG buckets are exact zero;
4. any unknown policy call makes that row and Clause 2 unknown/fail; empty/non-completed correction rows are non-valid and do not create a vacuous 100% rejection pass;
5. injection conflict declarations, phantom citations, ×2 versus ×3 retrieve loops, abstention causes, first-query mismatch, and missing/duplicate rows follow the canonical definitions;
6. paired-statistics inputs reproduce the frozen implementation, and no M12-authored replacement is used for the separate canonical 36-cell control score;
7. output-directory freshness and simulated interruption retain a partial failed attempt without resume/retry;
8. a query-phase summarizer counter change is retained as `metering_phase_violation` and fails the harness floor.

Only after these proofs, leakage/winnability closure, independent review, and owner approval may the sealed one-shot run begin.
