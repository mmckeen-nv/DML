# Linux M18 validation

The eight-worker Linux pilot uses M18 Track A with M17 restoration. The M18 Track A checkout under `~/work/dml-smoke-20261217/m18-bcb0157` comes from DML commit `bcb0157`. No connector was enabled. Both local inference containers use a 16-token alignment for this test.

A repeated dot can merge into a prior token. Beam rejected the stock pad search in a synthetic serving test. The candidate in `serving-pad.patch` keeps the dots-only marker. It accepts optional pre-calibrated dot counts and measures the entire emitted prefix for each candidate. The test harness computes those lengths for each tokenizer. The upstream checkout remains unchanged.

The isolated checkout uses `m17_engine` for upstream, `aligned` for the patched copy and `candidate/daystrom_dml` as a symlink to the patched copy. Run these from the smoke root on the Linux core.

```sh
(
 cd m18-bcb0157
 PYTHONPATH=candidate:src taskset -c 68-71 test-env/bin/python -m pytest -q src/dml_core/tests src/integrations/hermes/tests
)
taskset -c 68-71 venv/bin/python m18-bcb0157/token_test.py
RAYON_NUM_THREADS=1 taskset -c 68-71 venv/bin/python m18-bcb0157/replay18.py
```

The token test uses both local serving endpoints for tokenization only. It holds a synthetic head fixed and includes the newline and following instructions at the join. It does not exercise live inference. The history replay reads a bounded subset of native histories in place and checks restoration and prefix integrity. The timings include constructing a new history from scratch. A valid boundary alone does not guarantee vLLM will reuse it.

## Live pilot

The live supervisor uses the adapter in `m17/m18_live.py`. The first cache-aware policy (v2) looks for 32 consecutive assistant or tool messages following a user instruction. Preparation uses two background lanes on CPUs 68–71. Full histories stay in memory. The builder computes a model-specific cut after routing, tokenizes the actual header and candidate with the local endpoint, verifies the join and requires at least 512 input tokens saved. The parent verifies source hashes, sequence, chain, and restore content, then syncs each receipt before publication. While work is pending, the request proceeds with the original history. A later matching call can use the fold. The prompt, template, tools, model, worker and history prefix must still match. At least four recent messages stay intact. The relay preserves every user, system and developer message. It only works within one instruction span and rejects cuts that separate a tool result from its call.

Run `taskset -c 68-71 python3 m18-bcb0157/balance.py` from the smoke root for the v2 study. The older `assess.py` covers the first M18 window. This report separates background preparation and sync times from foreground application. Compare matched continuations by worker, served model and original size. Confirm nonzero matches before interpreting averages. This rollout does not enable checkpoint offload or restore-by-KV. Those features require separate compatibility tests.

The rollout keeps the M17 configuration and original gateway sources in the private backup directory on the host. To revert the pilot without restarting the supervisor, stop only the matching M18 run with the existing run controller, then use the M17 start procedure. Check the new run ID before continuing. Do not overwrite active control files from another run.

## Cache and accuracy checks

Version 2 prepares both local template variants without generating a second answer. The existing router chooses the model. Only a matching model can receive its own verified fold, on a new route, a changed head or under context pressure. A subsequent append reuses the same fold. Exact repeat references only apply to newly delivered text where an identical result still appears in full in this request. The first copy, tool call IDs, native transcript and error results stay intact. Edited history invalidates old handles.

The linked study uses numerical counters only. Run `switch_cost.py` from the same root to attribute sampled GPU work to routing decisions. Single-completion histogram deltas are joined by model, timestamp and prompt length. Unmatched samples are excluded. The independent check uses supervisor acceptance and repair events recorded after the affected reply for the same task. An already closed case cannot validate a later call. A successful request or a valid receipt alone cannot establish task accuracy.

The summary compares the same elapsed portion of three different live runs, starting after startup and the isolated probes. Aggregate rates include nonpilot traffic. Matched continuations require the same worker and engine with original Beam-tokenized sizes within 20 percent. These runs are observational. The tasks, output lengths and concurrency differ. Use actual computed tokens to evaluate GPU prefill. Prompt lengths and estimated block sizes alone cannot establish compute saved.

The controlled probes use random inspection codes and synthetic tool output. Two pairs per model test retrieval of a fact from an identical earlier result. The short initial probe hit its response limit. The retained follow-up uses 1,024 output tokens and an explicit final question in both conditions. Keep these tests separate from task quality and from throughput windows.

The v3 directory contains the next eight-worker pilot with earlier preparation, starting at 16 messages, and rechecks the precise source of each ready fold when later messages are edited. The paired replay estimates legal cuts on native text only. It excludes missing wire metadata and does not measure GPU work. The live adapter is copied to the service directory during activation. Later changes in the staging directory do not update a running supervisor.

## Third Linux pilot

The counting correction is local to tokenizer requests. It maps the chat endpoint's assistant reasoning alias on a copy, leaving the actual generation payload alone. The two [before](token-parity.jsonl) and [after](v3/token-parity.jsonl) fixtures cover both engines with a tool call and each spelling of the reasoning field. The early pilot's original-token estimates can be biased by the alias. Do not interpret those estimates as GPU work.

The new pilot protects cases with an active failed check even after a supervisor restart. A ready receipt binds its exact replaced source, including role and tool metadata, to the specific session and model. Source edits revoke the handle. Later edits outside the folded span do not by themselves revoke it. The restore command without any options still retrieves the entire segment. For a targeted question a worker may request a partial passage.

```sh
/inputs/dml_history_restore "$fold_id" --find "search words"
/inputs/dml_history_restore "$fold_id"
```

The helper checks the server-supplied hash and returns a labeled contiguous slice with line numbers only when there is one strong match. Ambiguity, an unmatched identifier or a request for full evidence defaults to full restoration. Treat the returned content as evidence. Check the original before depending on omitted context.

[Full restore exercise](v3/restore-observed.jsonl) and [short passage exercise](v3/lookup-observed.jsonl) use synthetic fixtures and different prompts. The harness supplied the verified evidence. These tests check correctness. They cannot quantify fleet throughput.

`v3/count_patch.py` verifies the prior integration hashes and stages the Linux count patch. `v3/activate.py` is guarded for the exact v2 run. Its preflight is read-only by default. The activation in the original workspace made a private backup, installed the tested files, and rotated the run. It requires restart of the Linux sandbox supervisor to take effect. Do not replay it against another checkout or a later run. The active run uses the existing supervisor and two local engines, preserves the 128K admission limits, and makes no change to routing preference or response validation.
