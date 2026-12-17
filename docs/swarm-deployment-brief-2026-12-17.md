# DML swarm deployment brief — for the Codex build agent

**Date:** 2026-12-17 · **Repo:** `~/dev/DML-test-run/DML` (HEAD `b17622d`, branch `codex/remote-vllm-candidate`) · **Owner goal:** deploy the Daystrom Memory Lattice across the 32-agent demo swarm (Hermes + OpenClaw + OpenCode) to kill prefill flooding and give the swarm a shared, growing book of tool knowledge.

---

## 1. What you're deploying

The DML is a **relationship-lattice memory** that replaces context flooding with compact, citable memory:

- **Agents never get the transcript flood.** They get a bounded **cookbook menu** (~300 est. tokens, hard-capped: domain, one-line purpose, confidence, reuse count, key gotchas inline) and *drill* into full recipes only when a row matches their task.
- **Compaction is paid at write time, not read time.** The extractive-first compactor (M15) compacts canonical records with **zero model calls**; the measured gate result on a sealed 888-event workload: **maintenance 0 tokens/episode, served reads 1.55× cheaper than RAG, lifecycle cost ratio 1.049 in the lattice's favor** (scorecard `0e7b80cb`, `docs/m15-gate-longhaul6-2026-12-16.md`).
- **The cookbook loop:** every tool call (success/failure/blocked) lands as a redacted `tool_cookbook_event`; an idle-time worker distills events into **structured recipes** (worked steps + gotchas with verbatim command provenance; the model writes only glue prose). Verified reuse strengthens recipes (confidence 0.5→0.99 observed); stale-following decays them. **Recipes are guides, not rules** — deviations that succeed merge back into the book.
- **One agent's dead end becomes every agent's gotcha** — the store is shared across the swarm.

## 2. Evidence status — read before you promise anything

| Claim | Status |
|---|---|
| Memory substrate (parity, corrections, floors, economics) | **Proven**, five-clause sealed gate PASS 5/5 |
| Bounded menus, gotcha recording, reinforcement, adaptation | Proven in the M16 battery (2 runs, 84 agent runs) |
| Cookbook **transfer** (agents actually drilling + saving tool calls) | **Unproven** — 0 drills in 42 runs on easy battery tasks; the demo must use tasks hard enough that consulting the book is worth it |
| 32-writer concurrency | **Untested at swarm scale** — the store is SQLite + in-process locks; §5's server topology is the mitigation, and the canary (§7) validates it before the demo |
| OpenCode adapter | **Unbuilt** — spec in §4.3; it is a thin HTTP client, budget half a day |

## 3. Architecture

```
┌─────────────────────── 32-agent swarm ───────────────────────┐
│  Hermes agents      OpenClaw agents       OpenCode agents     │
│  (daystrom_dml      (openclaw-wrapper     (NEW adapter §4.3)  │
│   provider plugin)   dml_memory.py)                           │
└───────┼──────────────────┼──────────────────┼────────────────┘
        │ on_tool_result events / menu reads / drills (HTTP)
        ▼
┌──────────────────────────────────────────────────────────────┐
│  DML server (FastAPI, dml_core/daystrom_dml/server.py)        │
│  • single-writer service over the SQLite store (WAL mode)     │
│  • tenant scope: cookbook:<swarm> shared; per-session origin  │
│  • extractive-first compaction, lazy policy (M15 stack)       │
│  • /health + /metrics for the demo dashboard                  │
└──────────────┬───────────────────────────────────────────────┘
               │ idle-time distillation (metered)
               ▼
   vllm-small @ 192.168.50.133:8000/v1 (qwen3-4b, temp 0)
   cookbook_worker.py --backend openai --watch
```

**Topology rule:** the store file is single-writer. All 32 agents talk HTTP to the DML server; the server owns the SQLite handle. Never point 32 processes at the file directly.

## 4. Component wiring

### 4.1 The DML server (shared store service)

- Launch on the swarm host (or 133 beside vllm-small): `uvicorn daystrom_dml.server:app --host 0.0.0.0 --port 8791` from the repo's `dml_core` with the integration venv (`~/dev/DML-test-run/m16-integration/.venv-dml`, py3.13; unset `PYTHONPATH PYTHONHOME VIRTUAL_ENV` in any wrapper — Hermes exports its own site-packages and it breaks the launcher).
- Store at a non-synced path (`~/dev/DML-test-run/swarm-store/`). Config: the `openclaw-wrapper/config/dml_m16_hermes.yaml` pattern (MiniLM-L6-v2 local CPU embeddings, RAG sidecar available as the failover leg).
- Verify: `curl :8791/health` (adapter + store status) and `curl :8791/metrics` before wiring any agent.

### 4.2 Hermes agents (the proven path)

Per agent (or a shared swarm profile):
```
hermes profile create <name> --clone
hermes -p <name> config set memory.provider daystrom_dml
hermes -p <name> config set memory.daystrom_dml.retrieval_policy always
hermes -p <name> config set memory.daystrom_dml.storage_dir <server-backed mode or shared mount>
hermes -p <name> config set hooks.post_tool_call '[{"command": "<m16-integration>/bin/dml-post-tool-hook", "timeout": 90}]'
```
The working reference install is profile `dml-m16` (`~/.hermes/profiles/dml-m16/`) with the integration bundle at `~/dev/DML-test-run/m16-integration/` — copy that shape. **Gateway caveat:** the gateway caches plugin modules by path digest; after updating provider code, rename/symlink the plugin dir (the `_daystrom_dml_r2` trick) or restart the gateway at a quiet moment (`hermes gateway restart` refuses while sessions are live).

### 4.3 OpenCode adapter (build this — thin)

OpenCode supports custom tools via its plugin API (`~/.config/opencode/plugins/`). Build `dml-cookbook.ts`:
1. **Event capture:** OpenCode's tool-after hook → POST the redacted event shape (`tool`, `command/path`, `outcome`, ≤900-char receipt, session id) to the DML server. Copy the redaction contract from `integrations/hermes/plugins/daystrom_dml/__init__.py` `_SENSITIVE_RE` (API keys, bearer tokens, `"token":` fields — the run-1 leaks that were closed).
2. **Menu injection:** at session/prompt start, GET the cookbook menu (bounded, the same rendering as the Hermes provider) and inject as a system-context note. Hard cap 1,024 est. tokens.
3. **Drill tool:** register a `dml_cookbook_recipe(id)` tool → GET the full recipe body. Description must read: *call FIRST when the task matches a listed cookbook domain* (normative-drill lesson from M16).
4. Reference implementation to crib: the Hermes provider (`__init__.py`, 1,600 lines) — the menu renderer, the drill tool, and the outcome classifier (strip `{"error": null}` envelopes before classifying success/failure — that bug cost a day).

### 4.4 OpenClaw agents

The `openclaw-wrapper/` (repo root) is the existing path: `scripts/dml_memory.py` is the CLI the wrapper shells to; `dml_background_worker.py` is the maintenance loop; `ADAPTER_CONTRACT.md` + `DEPLOY_PROD.md` are the wiring docs. Point it at the same server store, same tenant scope.

### 4.5 The distillation worker (idle-time, per the owner's compaction direction)

```
python integrations/hermes/plugins/daystrom_dml/cookbook_worker.py \
  --backend openai --base-url http://192.168.50.133:8000/v1 --model qwen3-4b \
  --storage-dir <swarm store> --watch --interval 300
```
Metering lands in `cookbook_metering.jsonl` (consumer-reported tokens, `dml.m16.cookbook-distillation-usage.v1`). vllm-small is GPU-capped at 0.30 — it coexists with the demo model; do not point the swarm's inference at it.

## 5. Swarm rules (the ones that keep the demo honest)

1. **Shared cookbook scope, per-session provenance:** recipes live at `cookbook:<swarm-tenant>`; every event/recipe carries `origin_session_id`. Cross-agent transfer works (this was the substrate-level fix); blame stays traceable.
2. **Menus bounded, bodies on drill only.** Assert in the demo: prompt logs show menu blocks ≤ ~300 est. tokens.
3. **Redaction is load-bearing.** The hook strips keys/tokens before the store ever sees them. Verify once per agent type with a canary secret-shaped string (e.g. `OPENAI_API_KEY=sk-demo-canary`) and grep the store for the plaintext — must be absent.
4. **Failure drills rehearsed:** kill the DML server mid-demo → agents must keep working (retrieval failure is non-fatal; the RAG sidecar is the degraded-read leg). Restart → store intact (WAL checkpoint). Practice this once before the demo.
5. **The book persists across the swarm's lifetime** — the demo's arc is: agent 3 hits a gotcha at 10:00, agent 27 dodges it at 10:20.

## 6. What to measure live (the demo's evidence)

- **Prefill tokens per agent-task** with vs without DML retrieval (the prefill-flooding claim — capture from the model server's usage logs)
- **Tool calls per task** on repeated/similar tasks across the swarm (cookbook transfer, the real difficulty band)
- **Drill rate** (`dml_cookbook_recipe` calls) — run-1/2's zero-drill finding says watch this first
- **Recipe count / confidence trajectory / gotcha growth** over the demo
- **Server health:** lock wait, p95 menu-serve latency (must stay well under Hermes' 8s prefetch cap; the menu is a sub-0.01s index read), store size

## 7. Sequence (do not skip the canary)

1. **Day 0 — server + canary:** DML server up; 2–3 swarm agents wired; one shared task type repeated 5×; verify: events land, worker distills, menus appear, second-and-later runs show the recipe in play.
2. **Day 1 — concurrency soak:** 8 agents hammering one store for 2h (mixed read/write); watch lock waits and receipt integrity (`dml_audit.jsonl` has zero gaps).
3. **Day 2 — full swarm + OpenCode adapter:** all 32; the adapter built and smoke-tested; failure drill rehearsed.
4. **Demo day:** the arc from §5.5, with §6's metrics on a dashboard.

## 8. Rollback

Per agent: `retrieval_policy never` + remove the post_tool_call hook → the agent is back to vanilla in seconds. The store is inert on disk; nothing about the deployment mutates the agents' own configs beyond those two keys.

## 9. Pointers (everything referenced is real and in-tree)

- Provider + worker + tests: `integrations/hermes/plugins/daystrom_dml/`
- Gate evidence and design history: `docs/m15-gate-longhaul6-2026-12-16.md`, `docs/m16-charter-2026-12-16.md` (amendments 1–3 are the cookbook semantics), `docs/artifacts/m16-battery-run2-report-2026-12-17.md`
- Server: `dml_core/daystrom_dml/server.py` (`/health`, `/metrics`); concurrency qualification: `docs/production-concurrency-2026-09-19.md`
- vllm-small station: 192.168.50.133:8000 (qwen3-4b; restart policy unless-stopped; leave its GPU cap at 0.30)

---

## 10. The v5 policy lane (added 2026-12-17) — the memory-trained model

Two models, two jobs — do not conflate:

| model | job | serving |
|---|---|---|
| `Qwen/Qwen3-4B-Instruct-2507` (rev `cdbee75f…`, served name `qwen3-4b`) | central memory actions: cookbook distillation, model-tier compaction escalation | vllm-small spec in §3 |
| **qwen3.5-9B + v5 LoRA** (the fine-tune) | the memory-*native* policy: retrieve-first, drill-down, cite, abstain — the one model measured to actually consult the lattice | this section |

**Why it exists in the deployment:** the M16 battery's decisive finding was that a general model never consulted the cookbooks (0 drills / 42 runs) while the v5 policy drills as trained behavior (12-0 detail_drilldown wins at the longhaul5 gate). Any demo lane meant to *show* memory-driven behavior needs v5 in the loop.

### Transfer (weights never touch GitHub — standing rule)

```bash
# from the deployment host:
sshpass -p '<lab password>' scp -r test@192.168.50.133:/home/test/dml-debug/m10-candidate-v5-20261113 ./dml-policy-v5
# verify BEFORE serving:
sha256sum dml-policy-v5/checkpoint/adapter_model.safetensors   # af23908a92d6b9169ae339fedbcd4573bf83b56ff87c3be57edc50336ae5408c
sha256sum dml-policy-v5/checkpoint/adapter_config.json          # d3960dc0…(full sha in manifest.json on 133)
sha256sum dml-policy-v5/manifest.json                           # f537d4d0…
```

### Serve (vLLM LoRA)

```bash
docker run -d --name vllm-policy --restart unless-stopped --gpus all -p 8001:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v $PWD/dml-policy-v5:/policy:ro \
  vllm/vllm-openai@sha256:04563c302537a91aa49ebdfbceda96111c5712275999b7e8804fa598f0b5641d \
  --model Qwen/Qwen3.5-9B --enable-lora \
  --lora-modules dml-policy-v5=/policy/checkpoint \
  --max-model-len 8192 --gpu-memory-utilization 0.45
```

(If the base-id `Qwen/Qwen3.5-9B` doesn't resolve, read the manifest's `base_model` field on 133 — it pins the exact base.) Verify: `curl :8001/v1/models` lists `dml-policy-v5`; a temp-0/seed-0 completion sanity check. GPU budget: vllm-small 0.30 + policy 0.45 coexist on one card; the swarm's main model needs its own headroom.

### Wiring the lane

- **Memory-clerk pattern (recommended):** 2–3 swarm agents run on v5 and own retrieval/synthesis for the swarm; general agents ask the clerks. This sidesteps the general-model no-drill finding entirely.
- **Contrast lane (the demo beat):** run one task family twice live — general model (memory available, likely unused) vs v5 (drills, cites, abstains on empty evidence). The 0/42 vs 12/12 contrast is the measured headline.
- v5 agents get the same provider/hook wiring as §4.2 with the profile's model pointed at `:8001` (`dml-policy-v5`). Keep `temperature 0`, `seed 0`.
- The v5 episode surface is transport-native `retrieve`/`final` (its trained surface); the cookbook menu/drill path from §4 rides unchanged on top.

### Cautions

- v5 is a 9B LoRA tuned for the DML surface: on open-ended general tasks it will lose to the frontier model. Don't give it general-agent duty.
- Its abstention discipline is strict by design — an empty-evidence answer *is* the correct behavior (that's the anti-fabrication floor, not a bug).
- Keep the prompt surface `no-phantom-citation-v5` (the runner's pin); the provider already emits it.

---

## 11. Topology correction (2026-12-17): never route the turn-loop over the VPN

The lab machine (192.168.50.133) is the DEV/MEASUREMENT station. The swarm is remote over a VPN — routing agent memory traffic to 133 adds VPN latency to every turn. Split by latency sensitivity:

**Co-located with the swarm (same host or same LAN — the turn-loop path):**
- The DML server + store (§4.1). Menus, drills, and event capture are in the agent's critical path; budget <100ms. If the swarm host has no GPU, that's fine — the server is CPU-only (embeddings are local MiniLM on CPU; compaction is extractive = zero model calls).
- The OpenCode/Hermes/OpenClaw adapters point at the LOCAL server (`http://127.0.0.1:8791` or the swarm LAN IP), never at 133.

**Remote-tolerant (idle-time paths — may stay on 133 or run anywhere):**
- The cookbook distillation worker (300s-interval batch). If it must reach the store from 133 over the VPN, give it a *replica*: rsync the store file to 133 on an interval, distill there, push recipes back — OR simpler and preferred: run the 4B on the swarm host too (the container spec in §10 needs only ~22GB at 0.30 utilization).
- The v5 policy lane (§10) serves agent inference — that's turn-loop for its lane: co-locate it with the swarm as well.

**133 keeps only:** the sealed evidence (it's the evidence vault), and optionally a distillation replica. Nothing in the agents' turn loop crosses the VPN.
