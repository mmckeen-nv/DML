# Deployment documentation — consolidated

Everything about running DML in the field, in one place. The research/measurement history lives in the sibling `docs/` charters and gate reports; this directory holds the operational side as it was actually run on the swarm.

## Index

### The swarm deployment
- **`../swarm-deployment-brief-2026-12-17.md`** — the canonical brief: the 32-agent topology (Hermes + OpenClaw + OpenCode), the two-model split (qwen3-4b janitor vs the v5 policy lane), the single-writer store rule, the canary→soak→rollout sequence, and the measurement plan. Start here.
- **`GPU_SMOKE-2026-12-18.md`** — the live operational runbook as maintained on gb300-swarm1: the service topology (`dml-cookbook`, `dml-policy-link`, `dml-distiller-gpu`, `dml-observer`), read-only monitoring commands, how to read the results, and the operator notes (phase controls, rollout journal, how to stop DML cleanly).

### M17 — the gateway retest rig
- **`m17-gateway-retest-README.md`** — the gateway harness that runs the fold engine against real agent traffic: the linked engine checkout, the `dml_history_restore` terminal helper, the read-only monitoring contract, and the `activate.py`/`run.py` operator surface.

### KV telemetry and cache pressure
- **`kv-telemetry/KV-operations.md`** — the `kv_metrics.py` collector (2s polling, rolling windows), what each metric means, and the admission-policy design (soft in-flight gate with history-sharing priority credit).
- **`kv-telemetry/KV-pressure.md`** — the Windows GLM 5.3 Flash station trial (full 30-worker swarm, DML on): the 21-soft-slot admission gate took **engine preemptions 8→1**, completions/min 46.6→57.5, decode throughput +26.2%, prompt-token reuse 3.8%→24.0% — at a cost of ~4s median first-token admission wait.
- **`kv-telemetry/KV-pressure.json` / `KV-followup.json`** — the raw measurements behind the above.

### M18 — the KV-plane live trials
- **`m18-live/README.md`** — the M18 pilot harness: precompute off the request thread, publish verified append-only snapshots.
- **`m18-live/gate_report-final.json`**, **`production-report.json`**, **`trial-report.json`**, **`release-report.json`**, **`decode_pressure.json`**, **`long-report.json`** — the live trial evidence for the KV freeze/restore plane.

## Conventions

- All measurements are **sealed** (sha256 manifests) where the harness produced them; nothing here is asserted on an unattested engine.
- No secrets, model weights, or store keys live in this tree (verified at consolidation time).
- The authoritative code and the `docs/` milestone charters remain the source of truth for *what* was built; this directory is the record of *how it ran*.