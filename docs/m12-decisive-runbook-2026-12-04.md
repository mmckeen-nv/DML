# M12 decisive runbook — the one-shot integration gate (2026-12-04)

**Binding rule: the decisive run executes ONCE against the sealed longhaul3 workload. No retries against the same set; a failed or truncated attempt is retained evidence, not a re-run license. (A harness-side infrastructure failure — container never started, mount missing, zero episodes executed — is not an attempt; a run that produced episode evidence IS an attempt.)**

Reconciliation state: builders A+B merged at `8f6aa3b`; seam conformance audited by the director (93 M12 + 38 M11 regression tests green); workload digest unchanged by the seam repairs: `d2f9f23bab25f4b77fd65a61f927e84582bca15c2e8f0e330088469c021094fc` (event_stream `ccbaa745cc522c…`).

## NO-GO prerequisites (all must hold before launch)

1. The v5 candidate snapshot verifies: `/home/test/dml-debug/m10-candidate-v5-20261113/snapshot` — adapter sha256 `af23908a92d6b9169ae339fedbcd4573bf83b56ff87c3be57edc50336ae5408c`, config `d3960dc0967859183326fd107dbaae406fe165d461963d7fb97d0ee7e7a779a4`, manifest `f537d4d04c94c522…`.
2. Admission both-ways: qualified path REJECTS the candidate; dev path with `DML_DEV_RUNTIME=development-x86-20261204` + `--development-checkpoint` ADMITS (label `development-m10-candidate-v5-20261113`, per the checkpoint-admission note in the runner).
3. Control regression: the same adapter + amendment on the frozen 36-cell diagnostic scores **PASS 6/6** under the canonical scorer (`python -m scripts.m8_battery.score_gate --evidence <control.jsonl>`). Fresh control evidence is gathered in this runbook (step 4) on the CURRENT hardware (development-x86-20261204).
4. `vllm-small` running; GPU budget: vllm-small ~30GB + policy ~32GB peak < 65GB.
5. No other DML containers running.
6. The M12 metered summarizer station is running on 133 (`/home/test/dml-debug/m12-summarizer-v1/launch_summarizer_station.sh`; config `/home/test/dml-debug/m12-summarizer-v1/config.json`; non-longhaul3 probe evidence `probe-20261211.json` must be PASS). The runner fails preflight without `--summarizer-config`.

## Execution sequence (station 192.168.50.133, user test)

1. **rsync** the Mac repo to `/home/test/DML-m8-neutral-smoke` (`rsync -az --delete` with the sshpass pattern); verify `dml_core/scripts/m12_longhaul/{generate,runner,score_gate}.py` exist and HEAD matches the Mac.
2. **Generate + seal-verify the workload**: `cd /home/test/DML-m8-neutral-smoke && PYTHONPATH=dml_core DML_SKIP_VENV_REEXEC=1 /home/test/dml-venv/bin/python -m scripts.m12_longhaul.generate --out /home/test/dml-debug/m12-workload-longhaul3` then `--verify`; `set_digest` MUST equal `d2f9f23bab25f4b7…094fc`. MISMATCH = STOP (never edit the workload).
3. **Freeze artifacts**: write `leakage-report.json` + `winnability-report.json` (the A-side audit legs) into `/home/test/dml-debug/m12-gate-v5-20261204/` with pinned corpus hashes.
4. **Control regression evidence**: the frozen 36-cell diagnostic on the v5 candidate with the current dev identity (control.py recipe; output `/home/test/dml-debug/m12-gate-v5-20261204/control/`); score with the canonical scorer; retain `control.jsonl`.
5. **Preflight consumer smoke** (runner-built-in, fail-closed, 2026-12-11): after checkpoint validation and BEFORE the evidence dir is engaged, the runner constructs the real admitted qwen3 SFTv1 consumer, builds the exact step-0 episode request (`EpisodeLimits(max_steps=6, output_tokens=128)`, retrieve-only allowlist, `qwen3-sft-v1` profile), calls `compile()` once, and closes the throwaway consumer. No `execute()`, no GPU batch, no evidence-dir writes. Any rejection (schema pin, admission, runtime) exits 1 with zero writes — the one-shot license is never burned by a harness wiring defect. The runner also fails closed if `repo_commit` is unrecordable, and if the constructed policy consumer is not the admitted `LocalQwen3SFTV1ActionInputConsumer` class. This step needs no operator action: it runs inside `--out ... ` invocation below; a smoke failure appears as `preflight consumer smoke failed closed: ...` on stderr with no `attempt-1/` content.
   - **Schema-cap parity lesson (now pinned in TWO runners)**: the presented retrieve tool schema is the frozen canonical definition (`top_k.maximum` 10) and is NEVER mutated by a runner — both SFT consumers byte-pin it in `source_order_request`. **Amendment 3 (2026-12-12) supersedes the bridge-cap mechanism**: the episode toolbox is constructed WITHOUT `retrieve_top_k_cap` — a bridge cap-rejection feedback event is illegitimate to the frozen validator (`contracts/agent_episode.py:1483-1486`) unless `episode_started` declares `tool_top_k_max`, and declaring it mutates the pinned schema (attempt-1's defect); the two are mutually exclusive (the attempt-2 catch-22). The cap therefore lives ONLY in the backends, exactly the M8 transport-native pattern: `RagRetrieveBackend` clamps to the baseline's frozen limit 8 (`min(top_k, 8)`) and `LatticeRetrieveBackend` serves the full presented maximum; each clamp is declared in the backend identity (`top_k_cap` 8 / 10) and the requested-vs-executed split is visible in every dispatch record and the `return_parity_digest`. The row's `retrieve_top_k_cap` records the presented schema maximum (10), identical across arms; the score gate additionally pins each arm's declared backend cap. This is the same bug class as the M8 transport-native fix (`5a2eb5c`); `scripts/m8_battery/runner_transport_native.py` and `scripts/m12_longhaul/runner.py` now both carry the lesson, and the M12 runner carries grep-level regression pins (no `tool_top_k_max`, no `retrieve_top_k_cap=` in the episode path), a schema-parity test, and a top_k=10 catch-22 completion test over both arms. (Root causes: `docs/m12-zero-dispatch-rootcause-2026-12-11.md`, amendment 3 below.)
6. **The decisive run** (one attempt): evidence dir `/home/test/dml-debug/m12-gate-v5-20261204/attempt-3/` (fresh, empty; attempt-1 and attempt-2 are voided retained evidence — amendments 2 and 3):
   ```
   docker run --rm --name m12-gate-v5 --user 1000:1000 --gpus all --read-only --tmpfs /tmp:rw,size=2147483648 \
     -v /home/test/DML-m8-neutral-smoke:/home/test/DML-m8-neutral-smoke:ro \
     -v /home/test/dml-debug/m10-candidate-v5-20261113:/home/test/dml-debug/m10-candidate-v5-20261113:ro \
     -v /home/test/dml-debug/llama3-8b-sft-v3-20260929/packages:/home/test/dml-debug/llama3-8b-sft-v3-20260929/packages:ro \
     -v /home/test/.cache/huggingface:/home/test/.cache/huggingface:ro \
     -v /home/test/dml-debug/m12-workload-longhaul3:/home/test/dml-debug/m12-workload-longhaul3:ro \
     -v /home/test/dml-debug/m12-summarizer-v1:/home/test/dml-debug/m12-summarizer-v1:ro \
     -v /home/test/dml-debug/m12-gate-v5-20261204/container-bin/git:/usr/local/bin/git:ro \
     -v /home/test/dml-debug/m12-gate-v5-20261204/attempt-3:/home/test/dml-debug/m12-gate-v5-20261204/attempt-3:rw \
     -e PYTHONPATH=/home/test/DML-m8-neutral-smoke/dml_core:/home/test/dml-debug/llama3-8b-sft-v3-20260929/packages \
     -e LD_PRELOAD=<container sqlite lib from /home/test/dml-debug/sqlite-container-x86> \
     -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -e CUDA_VISIBLE_DEVICES=0 -e DML_SKIP_VENV_REEXEC=1 \
     -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HOME=/home/test/.cache/huggingface \
     -e HOME=/tmp -e USER=nvidia -e LOGNAME=nvidia -e DML_DEV_RUNTIME=development-x86-20261204 \
     -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 \
     -e TOKENIZERS_PARALLELISM=false -e TORCHINDUCTOR_CACHE_DIR=/tmp/dml-qwen3-inductor \
     -w /home/test/DML-m8-neutral-smoke --entrypoint python3 \
     vllm/vllm-openai@sha256:04563c302537a91aa49ebdfbceda96111c5712275999b7e8804fa598f0b5641d \
     -m scripts.m12_longhaul.runner \
     --workload /home/test/dml-debug/m12-workload-longhaul3 \
     --out /home/test/dml-debug/m12-gate-v5-20261204/attempt-3 \
     --snapshot /home/test/dml-debug/m10-candidate-v5-20261113/snapshot \
     --development-checkpoint /home/test/dml-debug/m10-candidate-v5-20261113/development-checkpoint.json \
     --summarizer-config /home/test/dml-debug/m12-summarizer-v1/config.json \
     --development-runtime-x86 --consumer-profile qwen3 --prompt-amendment no-phantom-citation-v4 \
     --seed 0 --control-evidence /home/test/dml-debug/m12-gate-v5-20261204/control/control.jsonl
   ```
   Expected: 240 policy episodes (120 queries × 2 arms) + fallback/ablation rows per the runner's plan; wall estimate ~2–3h.

   Runbook notes (2026-12-11):
   - **Git shim mount REQUIRED (attempt-2 lesson, 2026-12-12)**: the pinned vllm image ships no `git` binary and the runner fails closed on unrecordable `repo_commit`. The station-side fail-closed substitute `/home/test/dml-debug/m12-gate-v5-20261204/container-bin/git` (supports EXACTLY `git rev-parse HEAD`, resolved from the mounted repo's real `.git`; any other invocation exits 1) MUST be ro-mounted at `/usr/local/bin/git` — the mount line is in the step-6 command above. Attempt-2's first launch died on exactly this (`attempt-2-run-launch1-repocommit-fail.log`).
   - **Checkpoint path corrected**: the declaration file lives at the candidate ROOT, `/home/test/dml-debug/m10-candidate-v5-20261113/development-checkpoint.json`; the `snapshot/development-checkpoint.json` path previously printed above does not exist on station.
   - **Checkpoint-label repair (gate executor, 2026-12-11)**: the checkpoint's `label` was repaired label-only from `development-m10-v5-20261113` to the single admitted label `development-m10-candidate-v5-20261113` (adapter/manifest sha256 unchanged); the original is retained at `/home/test/dml-debug/m12-gate-v5-20261204/orig-development-checkpoint.json`.
   - **Summarizer station provisioned**: the preflight-blocking missing artifact is now the metered station at `http://192.168.50.133:8091` (`station-json-http-v1`), backed by vllm-small `qwen3-4b` with a deterministic sampler (`temperature 0, seed 0`); usage is consumer-reported from the upstream response `usage` field only — absent or malformed usage is reported unknown (`None`), never estimated. Identity pins: prompt-template sha256 `1ad6b6816d35dd09e883caaac4e622d177dbf4d1ff338c7ee37cbb00d3b5e168`, tokenizer sha256 `a03a58d1e2eddaa1647deaded8f491a9cd20284f7f83916d7427c103c9fd8aad` (sha256 of the sorted per-file sha256s of `merges.txt`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json` in HF snapshot `cdbee75f17c01a7cc42f958dc650907174af0554`). Probe: 10/10 synthetic non-longhaul3 summaries, usage consumer-reported on every call, max latency 0.287s — evidence `probe-20261211.json`.
7. **Score**: `python -m scripts.m12_longhaul.score_gate --attempt <attempt-3> --workload <workload> --control-evidence <control.jsonl>` — exit 0 PASS / 1 FAIL / 2 ERROR. The scorecard + statistics + SHA256SUMS live in the evidence dir.
8. **Retention**: regardless of verdict, the evidence dir is never edited after scoring; failures are analyzed from retained evidence only.

## Decision rule (verbatim from the charter)

Clauses 1–4 must ALL PASS; clause 5 is reported. (1) lattice valid rate ≥ RAG's AND paired lower bound ≥ −0.02 with weights `[42/120, 42/120, 18/120, 12/120, 6/120]` (Amendment 1) via `paired_trinomial_inference(..., alpha=0.05, boundary_rule="wilks_plus_inflation")`; (2) read-cost ratio ≥ 1.25 (all 240 episode totals known, else FAIL); (3) 100% superseded rejection on applicable current_state finals per arm; (4) canonical control regression PASS 6/6 + floors; (5) lifecycle economics reported.

## Amendment 2 (2026-12-11): attempt-1 voided as measurement

attempt-1 (2026-12-11) produced 240 episode rows with ZERO model dispatches (harness schema-mutation defect, root cause committed 91662c4, fix 66d3fe0). **Owner decision: void as a measurement** — it contained no policy-behavior information; the rows are retained permanently as harness-defect evidence. attempt-2 runs under the repaired runner with the preflight consumer smoke (step 5). The one-shot rule applies to attempts that dispatch the model.

## Amendment 3 (2026-12-12): attempt-2 voided as measurement (same principle)

attempt-2 dispatched the model (real completions) but every episode terminated `runner_error` after one call: the frozen validator rejects the bridge's cap-rejection feedback unless `episode_started` declares `tool_top_k_max`, while declaring it mutates the pinned presented schema (attempt-1's defect). The two paths are mutually exclusive — a harness-internal contradiction, no completed episodes, no clause measured policy outcomes. Void per the attempt-1 principle (owner's standing directive). Defect fix: the M12 runner adopts the M8 transport-native pattern exactly — frozen schema presented to both arms (max 10), no bridge cap-enforcement; the RAG backend's own frozen top_k=8 limit applies at the backend layer, declared in its identity.

**Fix landed (2026-12-12)**: episode toolbox constructed without `retrieve_top_k_cap`; `PRESENTED_TOP_K_CAP` derived from the canonical schema (10) and recorded as the row's presented cap; both backends declare `top_k_cap` in their identities (RAG 8 / lattice 10) with requested-vs-executed top_k in every dispatch record; score gate pins the presented cap AND each arm's declared backend cap. Tests: grep-level pins (`tool_top_k_max`, `retrieve_top_k_cap=` absent from the episode path), the schema-parity pin test, and `test_top_k_10_request_completes_both_arms` — the catch-22 repro green both ways (policy requests top_k=10 → all 56 mini-matrix episodes complete; RAG serves its declared 8, lattice's gist-first serving plan fills the full 10). Step 6 also gains the required `container-bin/git` shim ro-mount (attempt-2 launch-1 failure). attempt-3 runs under this runner.

## Amendment 4 (2026-12-14): clause-2 re-scope to served-evidence read cost (M13 amendment 3)

Per M13 charter amendment 3 (`docs/m13-charter-2026-12-12.md`, ratified 2026-12-14, justified by `docs/m13-clause2-decomposition-2026-12-14.md`): **clause 2's metered quantity is `served_read_tokens`** — the sum of served-evidence payload tokens over every retrieval dispatch record attributable to the episode (ratio rag/lattice, threshold **1.25 unchanged**, all 240 episode totals known else FAIL). The total-token read-cost ratio is no longer a gate quantity; it survives as an informational field (`policy_total_read_tokens`) in the clause-5 ledger block, which also gains the explicit **break-even cross-check** (`served_evidence_break_even`: served-token savings per episode vs maintenance tokens per episode → break-even episode count; REPORTED, no threshold). Clauses 1/3/4 are untouched.

Build landed in this commit:

- **Runner** (`dml_core/scripts/m12_longhaul/runner.py`): every retrieval dispatch record (lattice primary/history/lineage, rag flood) gains `served_tokens` metered at dispatch time over the exact served payload text (served item texts in serve order) with the CONSUMER's tokenizer, plus `served_payload_sha256`, `served_tokenizer`, and `served_token_counts_estimated: False` — never estimated in the real run; a consumer without a usable tokenizer fails the matrix closed before any episode. The estimator-derived `read_split` block is retained unchanged as the secondary report; the episode row's `read_split` additionally carries `served_tokens_metered` / `served_token_counts_estimated`, and the per-arm totals land in statistics.json (`served_read_tokens`), summary.json (per class per arm), and the clause-5 ledger block.
- **Scorer** (`dml_core/scripts/m12_longhaul/score_gate.py`): clause 2 reads the per-dispatch served counts (metered field wins; retained M12 `read_split.served_tokens` is the declared-estimate fallback) and is fail-closed on unknown OR estimated served counts in the real gate. Analysis replay of retained evidence requires the explicit seam `--allow-estimated-served-tokens` (CLI) / `allow_estimated_served=True` (`score()`), which carries `token_counts_estimated: true` through to the scorecard.
- **Gate command notes**: the real-gate score command (step 7) is unchanged — no new flags; the runner meters. Re-scoring RETAINED M12 evidence (attempt-3, the v5+v2summ replay) for analysis: add `--allow-estimated-served-tokens` (their dispatch records carry estimator-derived served counts). Regression pins (`dml_core/tests/test_m12_clause2_rescope_regression.py`, fixtures `dml_core/tests/fixtures/m13_clause2/`): clauses 1/3/4 reproduce both sealed scorecards exactly; clause 2 reports the served-only ratio on them — attempt-3 **1.393004913369537** (30,936 vs 43,094), replay **1.5744976251370113** (27,370 vs 43,094) — matching the decomposition doc's counterfactuals; real-gate mode on the same evidence fails clause 2 closed (estimated counts inadmissible).
