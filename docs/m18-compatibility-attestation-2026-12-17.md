# M18 Track D — vLLM compatibility attestation (2026-12-17)

Read-only recon. No remote state changed. Evidence commands and outputs are verbatim (whitespace-trimmed only).

**Headline correction to the charter's gap statement:** the swarm engines do **not** run 8,960-token cache blocks and do **not** run speculative decode. Both attest `kv lcm block sizes 16` and `speculative_config=None`. The recurring `8960.x` figure in prior fleet reads is *Avg prompt throughput (tokens/s)*, not block geometry. Track A must design against 16-token blocks; the Track D soak baseline rationale (spec-decode recompute of matched blocks) has no live-config basis and must be re-based.

## Version matrix

| Engine | Image | vLLM version | Block size | Spec decode | Prefix caching | Bridge import surface (8 modules / 13 names) | Connector loaded now |
|---|---|---|---|---|---|---|---|
| swarm muse-glimmer-nvfp4 (tp1) | `swarm/flint-vllm:ptx92-20261027` (`72890be9458b`) | `0.32.0rc1.dev348+ge7c846767` | 16 | None | ON (explicit) | **ALL_IMPORTS_OK: True** | No (`kv_transfer_config` unset) |
| swarm beam-nvfp4-tp2 | `vllm/vllm-openai@7fc940745c38` (custom dev build) | `0.1.dev23042+g8e0922e88` | 16 | None | ON (explicit) | **ALL_IMPORTS_OK: True** | No |
| 133 vllm-small | `vllm/vllm-openai:v0.20.0` | `0.20.0` (exact slice target) | 16 (0.20 default; not separately logged) | None | default-on (no explicit flag) | **ALL_IMPORTS_OK: True** | No |
| Mac (local, dml-m8-venv) | n/a | **vllm/torch NOT INSTALLED** | n/a | n/a | n/a | tests stub vLLM 0.20 modules in `sys.modules` | n/a |

## Per-engine evidence

### 1. gb300-swarm1 — muse-glimmer-nvfp4-tp1-kv40-20261029

Version:
```
$ docker exec muse-glimmer-nvfp4-tp1-kv40-20261029 python3 -c "import vllm; print(vllm.__version__)"
0.32.0rc1.dev348+ge7c846767
$ docker inspect ... --format "{{.Config.Image}}"  →  sha256:72890be9458b...
$ docker image inspect 72890be9458b --format "{{json .RepoTags}}"  →  ["swarm/flint-vllm:ptx92-20261027"]
```

Startup Cmd (docker inspect, abridged): `vllm serve /model --served-model-name muse-glimmer-nvfp4 flint-nvfp4 --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 131072 --max-num-seqs 30 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.12 --kv-cache-memory-bytes 34359738368 --kv-cache-dtype auto --enable-prefix-caching --enable-chunked-prefill --mamba-cache-mode align ...` — **no `--kv-transfer-config`, no `--block-size`, no speculative flags.**

Engine config from logs:
```
Initializing a V1 LLM engine (v0.32.0rc1.dev348+ge7c846767) with config: ... speculative_config=None ...
(EngineCore) [kv_cache_utils.py:866] kv lcm block sizes 16
(EngineCore) GPU KV cache size: 2,090,400 tokens
```

Model (`/model/config.json`): `MuseGlimmerForConditionalGeneration` (VLM; text_config hidden 6656, head_dim 128, `final_logit_softcapping: 20.0`, hybrid `layer_types` = 3× sliding_attention + 1× full_attention repeating, bos 200000 / eos 200001; `tokenizer.json` present). Hybrid (mamba-align) cache mode is active, so `--no-disable-hybrid-kv-cache-manager` will be required at connector integration per the connector doc.

Bridge import-surface probe (inside the container, against the installed vLLM):
```
OK vllm.config ['VllmConfig']
OK vllm.distributed.kv_transfer.kv_connector.v1.base ['KVConnectorMetadata','KVConnectorRole','KVConnectorWorkerMetadata','SupportsHMA']
OK vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector ['SimpleCPUOffloadConnector']
OK vllm.v1.core.sched.output ['SchedulerOutput']
OK vllm.v1.outputs ['KVConnectorOutput']
OK vllm.v1.simple_kv_offload.metadata ['SimpleCPUOffloadMetadata','SimpleCPUOffloadWorkerMetadata']
OK vllm.v1.core.kv_cache_utils ['make_block_hash_with_group_id','get_block_hash']
ALL_IMPORTS_OK: True
```

### 2. gb300-swarm1 — beam-nvfp4-tp2-20261027

Version:
```
$ docker exec beam-nvfp4-tp2-20261027 python3 -c "import vllm; print(vllm.__version__)"
0.1.dev23042+g8e0922e88     # custom dev build off vllm-openai, image 7fc940745c38
```

Startup Cmd (abridged): `vllm serve /model --served-model-name reflection/Beam-1.0-501B-A23B-NVFP4 --nnodes 2 --tensor-parallel-size 2 --distributed-executor-backend mp --dtype bfloat16 --max-model-len 131072 --max-num-seqs 10 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.60 --kv-cache-memory-bytes 8589934592 --kv-cache-dtype fp8 --enable-prefix-caching --disable-custom-all-reduce ...` — **no `--kv-transfer-config`, no speculative flags.**

Engine config from logs:
```
speculative_config=None  (400 occurrences)
(EngineCore) [kv_cache_utils.py:832] kv lcm block sizes 16
GPU KV cache size: 566,555 tokens
```

Model (`/model/config.json`): `BeamForCausalLM` 501B-A23B MoE NVFP4, hidden 5120, head_dim 128, hybrid sliding/full attention (5:1), `max_position_embeddings: 1048576`.

Bridge import-surface probe: **ALL_IMPORTS_OK: True** (same 8-module/13-name list as muse).

### 3. 133 — vllm-small

```
$ docker image inspect 04563c302537 --format "{{json .RepoTags}}"
["vllm/vllm-openai:v0.20.0"]
$ docker exec vllm-small python3 -c "import vllm; print(vllm.__version__)"
0.20.0
$ docker inspect vllm-small --format "{{json .Config.Cmd}}"
["--model","Qwen/Qwen3-4B-Instruct-2507","--gpu-memory-utilization","0.30","--max-model-len","8192","--served-model-name","qwen3-4b"]
```
No `--kv-transfer-config`; no explicit `--enable-prefix-caching` (V1 default-on in 0.20). Engine init log: `Initializing a V1 LLM engine (v0.20.0) ... speculative_config=None ...`

Bridge import-surface probe inside vllm-small: **ALL_IMPORTS_OK: True** on the exact target version.

**Driver mismatch (blocks any new on-133 GPU work):**
```
$ nvidia-smi
Failed to initialize NVML: Driver/library version mismatch
NVML library version: 595.112
$ docker exec vllm-small python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
2.11.0+cu130 False     # fresh exec: "Can't initialize NVML", "No CUDA runtime is found"
```
The running vllm-small engine (up 6 days) survives, but no new container or engine restart can acquire the GPU until the 133 host reboots. Any on-133 connector test plan is gated on that reboot.

## Repo side

- **Slice target:** `docs/vllm-cooperative-kv-connector.md` line 3: "This vertical slice targets **vLLM 0.20.x**"; deploy default `VLLM_IMAGE=vllm/vllm-openai:v0.20.0` (`deploy/vllm-cooperative/tests/test_deploy_sh.py`). Bridge dir last commit `25cf49e 2026-08-23 "Fix DML isolation and durability review findings"`; lineage includes #110 (controller-gated save/restore/purge), #114 (GPU-first routing), `3843c57` (chained native transitions).
- **Test state (run live, this machine):**
  ```
  PYTHONPATH=dml_core DML_SKIP_VENV_REEXEC=1 DYLD_LIBRARY_PATH=~/Library/Caches/dml-test-sqlite \
    ~/Library/Caches/dml-m8-venv/bin/python -m pytest \
    tests/context/test_vllm_cooperative_kv_connector.py \
    tests/context/test_vllm_cooperative_kv_purge.py \
    tests/context/test_vllm_cooperative_kv_purge_runtime.py -q
  → 90 collected (74 + 6 + 10), all passed, exit 0
  ```
- **Integration surface (what a gateway/engine must implement):** launch vLLM with `--enable-prefix-caching`, `--no-disable-hybrid-kv-cache-manager`, and `--kv-transfer-config` naming `kv_connector: DaystromCooperativeKVConnector`, `kv_role: kv_both`, `kv_connector_module_path: daystrom_dml.context.vllm_bridge.connector`, plus `kv_connector_extra_config` (`cpu_bytes_to_use`, `daystrom_secret_path`, `daystrom_max_ttl_seconds`, `daystrom_max_records`); `dml_core` mounted read-only on `PYTHONPATH`; control key in an owner-only runtime-mounted file. Requests carry `kv_transfer_params.daystrom` HMAC-SHA256 envelopes (`daystrom-vllm-kv-v1` save/restore/purge/status; `daystrom-vllm-kv-transition-v1` for parent→child). Evidence returns payload-free in `kv_transfer_params.daystrom`. Fail-closed limits: no generic `delete_checkpoint`/erase, process-local state, purge only in eager-offload with full inventory.

## Local Mac

No vLLM or torch in `dml-m8-venv` (`ModuleNotFoundError` for both). The bridge test suite **stubs the exact vLLM 0.20 connector modules** via `monkeypatch.setitem(sys.modules, ...)` (`_install_vllm_stubs`, test file line 884) — the engine is fully mocked. The Mac supports offline unit development only; no real-engine offline connector testing is possible locally.

## GO / NO-GO per track

| Engine | Track A (fold/KV alignment) | Track B (freeze-and-hoist) | Track C (restore-by-reload) |
|---|---|---|---|
| swarm muse-glimmer | **GO** — block geometry attested (16, not 8960); design against 16 | **CONDITIONAL GO** — full import surface present, but engine is 0.32.0rc1.dev, not the 0.20.x the slice was built/tested against; requires a live connector smoke on this build before any KV claim | **CONDITIONAL GO** — same gate as B; prefix caching ON and hybrid manager requirement documented |
| swarm beam-tp2 | **GO** — geometry attested (16) | **CONDITIONAL GO** — import surface present on a `0.1.dev23042` custom build; same live-smoke gate; multi-node TP2 adds worker-ack surface to purge | **CONDITIONAL GO** — as B; note KV dtype fp8 (reload identity must account for dtype) |
| 133 vllm-small | **GO** (exact 0.20.0 target) | **NO-GO until host reboot** — NVML 595.112 mismatch: new containers/engine restarts cannot init CUDA; version itself is ideal once GPU is back | **NO-GO until host reboot** — same GPU gate |
| Mac offline | **GO** (unit-level) | **GO (stubs only)** — 90/90 pass against mocked 0.20 surface; no real-engine evidence possible | **GO (stubs only)** — same |

**Track D standing:** per the charter, the connector claims nothing on an unattested engine. Import-surface attestation is now complete on all three engines; *runtime* attestation (connector loaded, save/restore smoke) exists on none. Next Track D actions: (1) re-baseline the soak gate without the 8960-block/spec-decode premise; (2) schedule a live connector smoke on muse (single-node, cheapest) under change control; (3) reboot 133 to restore GPU for the exact-0.20.0 reference engine.
