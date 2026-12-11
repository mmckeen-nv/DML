# M12 zero-dispatch defect — root cause, fix spec, preflight addition

Date: 2026-12-11. Repo HEAD: 736ecb0. Offline analysis of the sealed attempt-1
evidence (`m12-gate-v5-20261204/attempt-1/`); no re-dispatch was performed.

## Verdict (one paragraph)

The policy was never the problem. The m12 runner passed
`tool_top_k_max=PRESENTED_TOP_K_CAP` (8) into `run_episode_with_test_dependencies`,
which makes `build_episode_request` **mutate the retrieve tool schema**
(`top_k.maximum` 10 -> 8). Both SFT consumers pin the canonical *uncapped* schema
in `source_order_request`, so the first `consumer.compile()` of every episode
raised `ModelInputError("Tool schema differs from original DML definition")`. The
episode loop's compile-phase catch converts any compile exception into a terminal
`model_error` **before** the `model_requested` event is emitted, so every one of
the 240 episodes recorded `terminal_status: model_error` with `calls: []` /
`model_calls: 0` at ~0.24s wall, the GPU was never touched, and the scorecard
failed closed (exit 1). The control run passed hours earlier because the working
battery path never passes `tool_top_k_max` — the m12 runner is the **only** caller
in `scripts/` that does.

## 1. Consumer-construction trace (Q1)

The m12 runner **does build the real consumer** — there is no dummy/offline path
for the policy:

- `dml_core/scripts/m12_longhaul/runner.py:1616-1622` — `main()`:
  ```python
  policy = consumer
  owns_consumer = False
  if policy is None:
      policy = control.dev_x86_consumer_factory(
          args.snapshot, development_checkpoint=checkpoint_identity,
          profile=CONSUMER_PROFILE)
      owns_consumer = True
  ```
- `dml_core/scripts/m8_battery/control.py:435-471` — `dev_x86_consumer_factory`
  gates on `DML_DEV_RUNTIME`, then constructs the real
  `LocalQwen3SFTV1ActionInputConsumer(snapshot, development_runtime=...,
  development_checkpoint=...)` (`qwen3_sft_v1_action_input.py:412-502`): full
  manifest admission, tokenizer load + chat-template/control-token pins,
  `_validate_runtime()`, and the nvidia-smi/torch hardware check. The runner's
  `--snapshot` is passed through verbatim; `--development-checkpoint` is validated
  at `runner.py:1507-1520` (label `development-m10-candidate-v5-20261113`, adapter
  sha256 pin) before construction; `--consumer-profile` is a closed value
  (`qwen3` only, `runner.py:1553`). All of this succeeded — admission is *not*
  the defect.

**The dummy-backend line is a red herring, but its exact origin is:**

- `runner.py:555-564` `build_lattice_adapter` constructs `DMLAdapter(...)`
  **without** `runner=`.
- `dml_core/daystrom_dml/dml_adapter.py:249` — `self.runner = runner or
  GPTRunner(self.config["model_name"], ...)`.
- `dml_core/scripts/m11_longhaul/runner.py:283` — `_lattice_config` sets
  `"model_name": "dummy"` deliberately (M11 heritage; the lattice arm's
  summarization is served by the metered station summarizer, never this runner).
- **Exact selection line: `dml_core/daystrom_dml/gpt_runner.py:41`
  (`self._backend = _DummyBackend()`), armed by the `model_name == "dummy"`
  branch at `gpt_runner.py:39-40`, which prints the observed
  `Using deterministic local completion backend.` warning.** (The other print at
  `gpt_runner.py:103` is the transformers-load-failure fallback; not the one that
  fired here.)

So: the print comes from the *lattice adapter's* deliberately-dummy internal
runner — expected in every M11/M12 lattice construction, on the policy path never.
It neither caused nor evidences the zero dispatches.

**The actual defect line is `runner.py:925`:**

```python
        report = run_episode_with_test_dependencies(
            ...
            consumer_profile=CONSUMER_PROFILE,
            tool_top_k_max=PRESENTED_TOP_K_CAP,   # <-- defect
        )
```

with `PRESENTED_TOP_K_CAP = 8` (`runner.py:124`). The comment above it
(`runner.py:120-124`) justifies the cap by "runner_transport_native's
declared-cap mechanism" — but that mechanism never mutates the presented schema:
`runner_transport_native.py`'s episode invocation (`:579-591`) passes **no**
`tool_top_k_max`, and a repo-wide search confirms `runner.py:925` is the only
`tool_top_k_max=` call site in `scripts/`. The header comment in
`runner_transport_native.py:43-47` describing a presentation-layer cap refers to
a mechanism that, as shipped, lives entirely in the toolbox
(`retrieve_top_k_cap`, enforced as a proven no-dispatch validation rejection).

Failure chain from the defect line:

1. `agent_episode.py:172` (`build_episode_request`):
   `episode_tool_definitions(tool_top_k_max)` with 8.
2. `contracts/agent_episode.py:613-617`: when `tool_top_k_max is not None`, the
   retrieve definition's `top_k.maximum` is **overwritten** 10 -> 8 in the
   request tools.
3. `qwen3_sft_v1_action_input.py:229-235` (`source_order_request`): pins
   `by_name` from `episode_tool_definitions()` — **no argument, uncapped
   (maximum 10)** — and raises `ModelInputError("Tool schema differs from
   original DML definition")` on the byte-different capped schema. The llama3
   consumer has the identical pin (`llama3_sft_v3_action_input.py:158-164`), so
   no live run with `tool_top_k_max` set could ever have passed either consumer.
4. The raise happens inside `consumer.compile()` at step 0 of every episode.

`launch.json`'s `"repo_commit": "unknown"` is **non-causal provenance**:
`_repo_commit()` (`runner.py:1344-1351`) shells `git rev-parse HEAD` and returns
`"unknown"` on any failure — the attempt ran from a tree without a readable
`.git`. Nothing in admission consumes it. (It is still a hygiene gap worth
failing closed on; see section 4.)

## 2. Why `model_error` with zero calls instead of raising (Q2)

Two layered swallows, and the first one fired:

- **Fired: the compile-phase catch, `agent_episode.py:210-219`** (inside
  `_run_loop`):
  ```python
  try:
      artifact = consumer.compile(request["messages"], request["tools"],
                                  output_reserved_tokens=limits.output_tokens)
  except Exception as exc:
      emit("model_failed", call_id, {"step": step, "phase": "compile", ...})
      return {"status": "input_limit" if isinstance(exc, ModelInputBudgetError)
              else "model_error", "answer": None, ...}
  ```
  `model_requested` is only emitted at `agent_episode.py:225`, **after** a
  successful compile and admission. A compile failure therefore produces a
  terminal `model_error` with *no* `model_requested`/`model_completed` events.
- `control._fill_from_report` (`control.py:485-529`) builds `record["calls"]`
  exclusively from `model_requested` events and copies
  `record["terminal_status"] = terminal["status"]` (`control.py:531`) — hence
  `calls: []`, `model_calls: 0` (`runner.py:953`), `terminal_status:
  "model_error"`, and (status != completed) `verdict: None`.
- **Not fired: the outer catch, `agent_episode.py:433-436`**, which maps an
  escaped `_run_loop` exception to `runner_error`. `_run_loop` returned normally
  with the `model_error` outcome, so `run_episode_with_test_dependencies`
  returned a well-formed report and `run_policy_episode`'s own
  `except Exception` (`runner.py:930-931`) never engaged either — `failure` is
  `None` in every row. The failure is recorded only implicitly, as the terminal
  status.
- The underlying exception: `ModelInputError("Tool schema differs from original
  DML definition")` from `qwen3_sft_v1_action_input.py:235`, surfaced in the
  event stream only as `model_failed` / `phase: "compile"` /
  `error_code: "ModelInputError"`. The ~0.24s wall is the compile cost (runtime
  revalidation + chat-template render + tokenize) with no `execute()` — no GPU
  work, matching the mid-run observation that only vllm-small was resident.
  Not admission (`repo_commit unknown` is not consumed anywhere), not the
  checkpoint declaration (validated pre-flight at `runner.py:1507-1520`), not a
  constructor arg mismatch (the factory signature is identical to control's).

The scorecard then failed closed over 240 non-valid episodes and `main` returned
`0 if overall == "PASS" else 1` (`runner.py:1661`) — the observed verdict JSON
followed by `ATTEMPT EXIT: 1`.

## 3. Why preflight didn't catch it (Q3)

The runner has two "preflight" surfaces and neither touches the consumer:

- `dry_run()` (`runner.py:1474-1499`): docstring is explicit — *"Validate the
  seal, schemas, and the paired plan; construct nothing."* It validates the
  workload seal, schemas, digests, decisive pins, and prints the plan. It never
  builds the consumer, never builds a request, never compiles.
- `write_preflight()` (`runner.py:1391-1427`): despite the docstring
  *"Everything written before the first model dispatch of either backend"*, it
  only writes `attempt.json`/`launch.json`/`preflight.json`/freeze artifacts and
  the source pack. No construction.

In the live path the consumer is constructed for the first time at
`runner.py:1619`, **after** `write_preflight` (`:1603`) and immediately before
the 240-episode matrix (`:1628`). Nothing anywhere in the file exercises
`consumer.compile()` against the actual request shape — the exact operation that
was guaranteed to fail. The schema mutation happens inside
`build_episode_request`, which no validation path calls with the runner's real
kwargs. A construct-and-compile smoke would have raised `ModelInputError` in
milliseconds, before `attempt.json` ever left the `"planned"` state.

## 4. Fix spec (Q4)

### 4.1 Minimal code change

Delete the defect argument at `runner.py:925` (the `tool_top_k_max=
PRESENTED_TOP_K_CAP=` kwarg in `run_policy_episode`'s
`run_episode_with_test_dependencies` call). The declared cap 8 is already fully
enforced — and was already enforced in attempt-1 — one layer down, without
schema mutation:

- `runner.py:905` passes `retrieve_top_k_cap=PRESENTED_TOP_K_CAP` to
  `SelectedProfileEpisodeTools`, which validates it against the schema maximum
  (`episode_tools.py:152-156`) and enforces it per-dispatch as a *proven
  no-dispatch validation rejection* (`episode_tools.py:216-218`,
  `RETRIEVE_TOP_K_CAP_MODEL_RESULT`, `contracts/agent_episode.py:73-77`) — model
  feedback, never a silent clamp.
- The row still records `"retrieve_top_k_cap": PRESENTED_TOP_K_CAP`
  (`runner.py:866`).

This is exactly the `runner_transport_native` mechanism the `runner.py:120-124`
comment believed it was invoking; the comment block should be corrected to say
the cap is bridge-enforced and the presented schema is the canonical pinned one.

Defense in depth in `main()` after construction (`runner.py:1622`), fail closed
if the consumer is not the real thing:

```python
identity = getattr(policy, "identity", None)
if type(policy).__name__ != "LocalQwen3SFTV1ActionInputConsumer" or identity is None:
    raise RunnerError("policy consumer is not the admitted qwen3 SFTv1 consumer")
```

### 4.2 Preflight addition (construct-and-dispose smoke, fail-closed)

Insert between checkpoint validation (`runner.py:1560`) and `fresh_out_dir`
(`runner.py:1589`) — i.e. before the evidence dir is engaged and before any
attempt license state is written:

```python
def _preflight_consumer_smoke(snapshot, checkpoint_identity) -> None:
    """Construct the real consumer, compile the exact step-0 request, dispose.

    No execute(): no GPU dispatch, no workload access, nothing written to the
    evidence dir. compile() binds a slot in the consumer's bounded request set
    that only offline consumers may release, so the smoke consumer is a
    throwaway: close it and let main() construct the attempt consumer fresh.
    """
    from daystrom_dml.services.agent_episode import build_episode_request

    smoke = control.dev_x86_consumer_factory(
        snapshot, development_checkpoint=checkpoint_identity, profile=CONSUMER_PROFILE)
    try:
        request = build_episode_request(
            {"id": TASK_ID, "prompt": "preflight-smoke"},
            limits=EpisodeLimits(max_steps=MAX_STEPS, output_tokens=OUTPUT_TOKENS),
            allowed_tools=control.ALLOWED_TOOLS,
            consumer_profile=CONSUMER_PROFILE)  # same kwargs as the episode path
        smoke.compile(request["messages"], request["tools"],
                      output_reserved_tokens=request["output_reserved_tokens"])
    except Exception as exc:
        raise RunnerError(f"preflight consumer smoke failed closed: "
                          f"{type(exc).__name__}: {exc}") from exc
    finally:
        smoke.close()
```

Properties: runs before `write_preflight`; any compile rejection (the attempt-1
defect included) aborts with exit 1 and zero evidence-dir writes; costs one
tokenizer load and one CPU-only compile; dispatches nothing. Additionally, fail
closed on `"repo_commit": "unknown"` in `launch` — an attempt whose provenance
cannot be recorded should not start.

### 4.3 Tests that would have caught it

1. **Schema-parity regression (the direct catch):** build the step-0 request
   with the runner's exact kwargs and assert
   `request["tools"] == [t for t in episode_tool_definitions() if
   t["function"]["name"] in control.ALLOWED_TOOLS]` — i.e. the runner never
   passes `tool_top_k_max`. Equivalently, monkeypatch
   `run_episode_with_test_dependencies` in a `run_policy_episode` test and
   assert `tool_top_k_max is None` while the toolbox still carries
   `retrieve_top_k_cap == 8`.
2. **Pin-integration test:** feed that request through the real
   `source_order_request` (qwen3 module function, no model load) and assert it
   does not raise. With `tool_top_k_max=8` this test fails at
   `ModelInputError("Tool schema differs...")` — the attempt-1 signature.
3. **Fail-closed-consumer test:** `main()` with an injected consumer that is not
   `LocalQwen3SFTV1ActionInputConsumer` (or whose `compile` raises) must return
   1 with zero rows in `episodes.jsonl` and `attempt.json` never reaching
   `"running"` — proving the runner fails closed before dispatch, not after 240
   retained failures.
4. **Dry-run/preflight separation test:** `--dry-run` must never call the
   consumer factory (spy assertion), while the live path must call
   `_preflight_consumer_smoke` (spy assertion) before `fresh_out_dir`.

## 5. Licensing-relevant facts (Q5)

**Attempt-1 produced no policy-behavior information. None.**

- Zero `model_requested` events, zero compiled artifacts admitted, zero
  `execute()` calls, zero tokens generated. The qwen3.5-9b policy weights were
  never loaded onto the GPU (mid-run GPU: only vllm-small resident — consistent,
  since the only GPU-touching stage, `consumer.execute`, was never reached).
- Every episode's `terminal_status: model_error` is **harness state**: the
  harness's own schema-pin rejection of the harness's own mutated tool
  definition, raised inside `consumer.compile()` before the policy saw a single
  prompt. The policy made no retrieval choice, no answer, no abstention, no
  error. `verdict: None` everywhere is the harness reporting its own wiring
  failure, not a policy measurement.
- The `Using deterministic local completion backend.` line concerns only the
  lattice adapter's deliberately-dummy internal runner
  (`"model_name": "dummy"` in `_lattice_config`, M11 heritage). It is not the
  policy backend and carried no policy behavior either; lattice summarization in
  the attempt ran through the metered station summarizer (vllm-small), whose
  lifecycle metering is harness cost accounting, not policy behavior.
- Attempt-1's evidentiary content is exhausted by one fact: *the m12 runner's
  episode invocation was miswired (schema cap mutation) and the preflight had no
  consumer smoke.* For licensing purposes the attempt is void as a policy
  evaluation — it cannot count for or against the candidate — and it
  demonstrates the absence of the fail-closed preflight that section 4.2 adds.

## Appendix: line index

| Fact | File:line |
|---|---|
| Defect kwarg (only `tool_top_k_max=` call site in `scripts/`) | `dml_core/scripts/m12_longhaul/runner.py:925` |
| Cap constant + misreading comment | `dml_core/scripts/m12_longhaul/runner.py:120-124` |
| Schema mutation under `tool_top_k_max` | `dml_core/daystrom_dml/contracts/agent_episode.py:613-617` |
| Capped schema enters the request | `dml_core/daystrom_dml/services/agent_episode.py:172` |
| Consumer schema pin (uncapped) + raise | `dml_core/daystrom_dml/services/qwen3_sft_v1_action_input.py:229-235` (llama3 twin: `llama3_sft_v3_action_input.py:158-164`) |
| Compile-phase catch → `model_error`, pre-`model_requested` | `dml_core/daystrom_dml/services/agent_episode.py:210-219` (emit at :225) |
| Outer swallow → `runner_error` (not fired) | `dml_core/daystrom_dml/services/agent_episode.py:433-436` |
| `calls` from `model_requested` only; `terminal_status` copy | `dml_core/scripts/m8_battery/control.py:485-531` |
| Real consumer construction (working path) | `dml_core/scripts/m12_longhaul/runner.py:1616-1622` → `dml_core/scripts/m8_battery/control.py:435-471` |
| Working battery episode invocation (no `tool_top_k_max`) | `dml_core/scripts/m8_battery/runner_transport_native.py:579-591` |
| Dummy print origin (lattice adapter internal runner) | `dml_core/daystrom_dml/gpt_runner.py:39-41` ← `dml_core/daystrom_dml/dml_adapter.py:249` ← `dml_core/scripts/m11_longhaul/runner.py:283` via `dml_core/scripts/m12_longhaul/runner.py:555-564` |
| Bridge-enforced cap (the intended mechanism) | `dml_core/scripts/m12_longhaul/runner.py:905` → `dml_core/daystrom_dml/services/episode_tools.py:152-156, 216-218` |
| Dry-run constructs nothing | `dml_core/scripts/m12_longhaul/runner.py:1474-1499` |
| `repo_commit: "unknown"` provenance fallback (non-causal) | `dml_core/scripts/m12_longhaul/runner.py:1344-1351` |
| Exit 1 on non-PASS scorecard | `dml_core/scripts/m12_longhaul/runner.py:1661` |
