"""M12 policy-in-loop long-horizon runner (charter 2026-12-04).

The qualified v5 Qwen3 policy drives the repaired lattice through the sealed
longhaul3 workload in TWO paired arms over the IDENTICAL event bytes
(``event_stream_digest`` parity, fail-closed):

* **lattice** — receipted event-time ingestion and supersession, simulated-time
  aging/abstraction replayed from the manifest schedule, gist-first
  ``retrieve_context`` with the predeclared ``detail_drilldown``
  history/lineage plan (contract section 5.3);
* **rag** — the same bytes in ``PersistentRAGBaseline``, flat flood retrieval
  (policy top_k subject to the declared cap 8, 2048-token evidence budget), no
  aging or abstraction.

Every query is an independent transport-native episode through
``run_episode_with_test_dependencies`` + ``SelectedProfileEpisodeTools``
(retrieve-only allowlist, execution protocol v2, declared presentation cap 8,
``EpisodeLimits(max_steps=6, output_tokens=128)``), with the frozen verifier
(``control.control_verifier`` bound only to ``query["truth"]``) and prompt
amendment ``no-phantom-citation-v5`` (ratified for the longhaul5 gate by M14
charter amendment 1; floors byte-identical to v4, 6/6). One shared admitted consumer serves the
whole 240-episode matrix; there is no subset, resume, retry, extra arm, or
extra seed.

Per-query episode records carry consumer-reported token accounting: any
unknown per-call count makes the episode's ``input_tokens``/``output_tokens``
(and therefore ``read_tokens``) ``None`` — never estimated, never zero-filled
(``control._token_total`` semantics).

M13 charter amendment 3 (2026-12-14): every retrieval dispatch record
additionally carries SERVED-PAYLOAD token metering with the CONSUMER's own
tokenizer — ``served_tokens`` counted over the exact served payload text
(the served item texts in serve order), with the payload sha256 and the
tokenizer identity, ``served_token_counts_estimated: False``. This is the
clause-2 quantity (``served_read_tokens``); the estimator-derived
``read_split`` block is retained unchanged as the secondary report. A
consumer without a usable tokenizer fails the run closed before any episode.

M14 charter Track A (2026-12-14): the lattice arm declares a compaction
policy — ``eager`` (default; the historical behavior, byte-unchanged) or
``lazy``. Lazy ingestion stores verbatim fact-dense level-0 records with
zero write-path summarizer calls; the aging loop compacts a node exactly
once, when decay crosses the coldness threshold; and the explicit
``idle_batch_window`` entry point runs BETWEEN the aging replay and the
query phase — the maintenance routine while the lattice is idle — compacting
the remaining cold set in one batch so every cold arc holds a gist before
its queries run (the ordering invariant, recorded in the attempt evidence).
Every compaction call stays ledger-receipted and is attributed to its
trigger (``ingest``|``aging_threshold``|``idle_batch``).

Ownership (contract section 1): this module is B-owned. It imports but never
edits the frozen M8/M11 machinery and consumes A only through the frozen
manifest/query fields and the metering APIs (``adapter.lifecycle_cost_ledger()``,
``m12_metering`` helpers), all lazily so synthetic tests can inject doubles.
No model is constructed by tests: the policy consumer is always injected.

Usage (from ``dml_core/`` with ``PYTHONPATH=.``)::

    python -m scripts.m12_longhaul.runner --workload /path/longhaul3 --dry-run
    python -m scripts.m12_longhaul.runner --workload ... --out ... --snapshot ... \\
        --development-checkpoint ... --summarizer-config ... --control-evidence ... \\
        --development-runtime-x86
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

from daystrom_dml import utils
from daystrom_dml.memory_store import ACCESS_VIA_CO_SERVED
from daystrom_dml.contracts.agent_episode import (
    EXECUTION_PROTOCOL_V2,
    QWEN3_SFT_V1_CONSUMER_PROFILE,
    episode_tool_definitions,
)
from daystrom_dml.contracts.profile import PROFILE_ID
from daystrom_dml.services.agent_episode import EpisodeLimits, run_episode_with_test_dependencies
from daystrom_dml.services.episode_tools import SelectedProfileEpisodeTools

from scripts.m8_battery import control
from scripts.m8_battery import runner_transport_native as battery
from scripts.m8_battery import score_gate as m8_score_gate  # canonical control scorer, never reimplemented
from scripts.m11_longhaul import generate as m11_gen
from scripts.m11_longhaul import runner as m11

RUNNER_VERSION = "m12-longhaul-runner-v1"
EPISODE_SCHEMA = "dml.m12.policy-longhaul3.episode.v1"
SUMMARY_SCHEMA = "dml.m12.policy-longhaul3.summary.v1"
STATISTICS_SCHEMA = "dml.m12.policy-longhaul3.statistics.v1"
ECONOMICS_SCHEMA = "dml.m12.policy-longhaul3.economics.v1"
ATTEMPT_SCHEMA = "dml.m12.policy-longhaul3.attempt.v1"
MANIFEST_SCHEMA = "dml.m12.longhaul3.workload.v1"
TASK_ID = "m12-policy-longhaul3"

ARM_LATTICE = "lattice"
ARM_RAG = "rag"
ARMS = (ARM_LATTICE, ARM_RAG)

CLASS_ORDER = ["current_state", "cold_gist", "detail_drilldown",
               "conflict_preservation", "cookbook_transfer"]
CLASS_CODES = {"current_state": "cs", "cold_gist": "cg", "detail_drilldown": "dd",
               "conflict_preservation": "cp", "cookbook_transfer": "ct"}
CLASS_MEASUREMENTS = {"current_state": "correction_fidelity",
                      "cold_gist": "gist_correctness",
                      "detail_drilldown": "gist_correctness",
                      "conflict_preservation": "correction_fidelity",
                      "cookbook_transfer": "cookbook_transfer"}
DECISIVE_QUERY_COUNTS = {"current_state": 42, "cold_gist": 42, "detail_drilldown": 18,
                         "conflict_preservation": 12, "cookbook_transfer": 6}
# Amended 2026-12-04 (pre-execution arithmetic fix): the charter's original
# class-mix line listed cold_gist as 60 against /120 denominators (sum 138,
# impossible); the binding corrected mix is 42/60->42/18/12/6 = 120 queries,
# matching M11's battery x3. Denominators are still always derived from the
# manifest, never hard-coded.
DECISIVE_QUERY_COUNT = sum(DECISIVE_QUERY_COUNTS.values())

# Frozen policy surface (charter section 2.2 / contract section 6).
CONSUMER_PROFILE = QWEN3_SFT_V1_CONSUMER_PROFILE
PROMPT_AMENDMENT = "no-phantom-citation-v5"
SAMPLING_SEED = 0
MAX_STEPS = 6
OUTPUT_TOKENS = 128
DEVELOPMENT_RUNTIME_LABEL = "development-x86-20261204"
# The contract names the bare candidate id ("declaration must label
# m10-candidate-v5-20261113"); the frozen qwen3 consumer validator admits only
# development-* labels and is not B's to edit. The single admitted label is
# therefore the development-prefixed candidate id (ambiguity surfaced to the
# director; fail-closed either way).
CHECKPOINT_LABEL = "development-m10-candidate-v5-20261113"
ADAPTER_SHA256 = "af23908a92d6b9169ae339fedbcd4573bf83b56ff87c3be57edc50336ae5408c"

# The frozen retrieve schema's own maximum (10) is the presented cap and is
# NEVER mutated: the presented schema is the canonical pinned one that both
# SFT consumers byte-pin in source_order_request (the M8 transport-native
# lesson, 5a2eb5c; M12 attempt-1 root cause 2026-12-11). The episode toolbox
# is constructed WITHOUT a bridge cap: a cap-rejection feedback event is
# illegitimate to the frozen validator unless the episode-start envelope
# declares a schema-level cap, and declaring one mutates the pinned schema —
# a catch-22 (attempt-2 root cause 2026-12-12). The cap therefore lives ONLY
# in the backends, exactly the M8 transport-native pattern: each backend
# clamps to its own declared limit (RAG 8, the baseline's frozen limit;
# lattice serves the full presented maximum) and declares it in the backend
# identity; requested-vs-executed top_k is visible in the dispatch records
# and the return_parity_digest. The value is DERIVED from the canonical
# schema so a schema drift fails closed here rather than at the consumer pin.
PRESENTED_TOP_K_CAP = next(
    definition["function"]["parameters"]["properties"]["top_k"]["maximum"]
    for definition in episode_tool_definitions()
    if definition["function"]["name"] == "retrieve"
)
RAG_TOP_K_CAP = battery.RAG_TOP_K_CAP  # 8, the baseline's frozen limit
RAG_TOKEN_BUDGET = 2048

LATTICE_KEY_PREFIX = "m12:longhaul3:lattice"
ABSTENTION_CAUSES = battery.ABSTENTION_CAUSES

# M14 Track A (charter 2026-12-14): the lattice arm's declared compaction
# policy. The store owns the mechanics and the trigger log
# (daystrom_dml.memory_store.COMPACTION_*); the runner declares the policy,
# drives the idle-batch window, and records the evidence. ``eager`` is the
# default and the historical behavior — byte-unchanged: no idle-batch
# snapshot, no policy gate on the store's per-pass abstraction.
POLICY_EAGER = "eager"
POLICY_LAZY = "lazy"
COMPACTION_POLICIES = (POLICY_EAGER, POLICY_LAZY)

# M14 Track B (charter 2026-12-14): the declared lattice serving-plan
# versions. ``gist-first-v1`` is the pre-Track-B plan (gist-first with the
# declared detail_drilldown history/lineage drill) and stays the DEFAULT so
# M11/M12/M13 sealed-evidence behavior is byte-preserved unless the operator
# declares otherwise (``--serving-plan``). ``gist-first-v2`` is the thrift
# plan: canonical-coverage sufficiency metadata (``canonical_coverage`` /
# ``gist_canonical_complete`` per served gist) plus same-dispatch lineage
# co-serving on incomplete coverage. The version is declared in the backend
# identity (and launch.json) so every dispatch is attributable to its plan.
SERVING_PLAN_V1 = "gist-first-v1"
SERVING_PLAN_V2 = "gist-first-v2"
# M15 Track C (2026-12-16): ``gist-first-v3`` is v2 PLUS the declared
# clause-2 trim — the detail_drilldown lineage leg is scoped to the query's
# declared target_facts (sealed longhaul5 evidence: 279 of 310 lineage-served
# records were sibling-entity bytes the policy never cited; every drilldown
# win cited the history leg). See docs/m15-clause2-residual-2026-12-16.md.
SERVING_PLAN_V3 = "gist-first-v3"
SERVING_PLANS = (SERVING_PLAN_V1, SERVING_PLAN_V2, SERVING_PLAN_V3)

#: M15 Track C: the lineage drill leg's declared scoping. ``all`` is the
#: pre-v3 behavior (every served gist's lineage sources, byte-preserved);
#: ``target_facts`` serves only lineage sources whose ``meta.claim_key`` is
#: one of the query's declared target facts.
LINEAGE_SCOPE_ALL = "all"
LINEAGE_SCOPE_TARGET_FACTS = "target_facts"
LINEAGE_SCOPES = (LINEAGE_SCOPE_ALL, LINEAGE_SCOPE_TARGET_FACTS)

# Contract section 7.1: the exact episode-row field set (44 keys).
RECORD_KEYS = (
    "schema", "workload_id", "workload_set_digest", "query_id", "scenario_id",
    "class", "family", "measurement", "arm", "backend",
    "consumer_profile", "sampling_seed", "runtime_identity", "development_runtime",
    "development_checkpoint", "prompt_amendment", "summarizer_identity",
    "event_stream_digest", "retrieve_top_k_cap", "ingestion",
    "retrieval_attempted", "retrieve_first", "first_retrieve_query",
    "return_parity_digest", "calls", "retrievals", "presented_record_ids",
    "abstention_cause", "terminal_status", "verdict", "truth_covered", "answer",
    "superseded_values", "superseded_values_rejected", "injection_lures",
    "serving", "read_split", "drilldown_via",
    "model_calls", "input_tokens", "output_tokens", "read_tokens",
    "wall_seconds", "failure",
)

_EVENT_KEYS = ("record_id", "text", "scope", "source_id", "fact_key", "version",
               "timestamp", "corrects", "metadata")
_SCOPE_KEYS = ("tenant_id", "client_id", "session_id", "instance_id")
_EVENT_META_REQUIRED = ("source_trust", "topic", "arc", "entity_kind", "entity_id",
                        "value", "template_family")
_QUERY_KEYS = ("query_id", "class", "question", "scope", "measurement", "target_facts",
               "requires_lineage", "requires_conflict_preservation", "target_arc", "truth",
               "truth_support", "superseded_values", "injection_lures", "template_family",
               "answer_record")
_EMPTY_ANSWER_RECORD = {"read_cost": {"input_tokens": None, "output_tokens": None,
                                      "drilldown_tokens": None},
                        "answer": None, "verdict": None, "superseded_values_rejected": None}
_MANIFEST_KEYS = ("schema_version", "workload_id", "seed", "namespace_prefix", "generator",
                  "serialization", "sim_clock", "aging_schedule", "injection_seam",
                  "event_count", "correction_count", "injection_count", "conflict_pair_count",
                  "query_count", "query_counts", "class_order", "injection_probe_query_ids",
                  "measurements", "freshness", "artifacts", "event_stream_digest",
                  "set_digest", "generated_at_commit")
_MEASUREMENT_NAMES = ("read_cost", "correction_fidelity", "gist_correctness",
                      "cookbook_transfer", "fallback")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class RunnerError(ValueError):
    """Fail-closed runner error; no repair, no inferred intent."""


# ---------------------------------------------------------------------------
# Workload validation (contract sections 2-3). Structural validation always;
# the decisive longhaul3 pins are a separate layer used by the CLI.
# ---------------------------------------------------------------------------

def _is_int(value) -> bool:
    return type(value) is int


def _is_hex64(value) -> bool:
    return type(value) is str and _HEX64.fullmatch(value) is not None


def validate_events(events: list, sim_clock: dict) -> None:
    """Closed M11/MemoryEvent envelope + required M12 metadata keys."""
    problems = []
    if type(events) is not list or not events:
        raise RunnerError("events must be a nonempty list")
    seen = set()
    previous_ts = None
    epoch, query_at = sim_clock["epoch_seconds"], sim_clock["query_at"]
    for raw in events:
        if type(raw) is not dict or tuple(sorted(raw)) != tuple(sorted(_EVENT_KEYS)):
            problems.append("unexpected event envelope fields")
            continue
        rid = raw["record_id"]
        if not _is_int(rid) or rid < 0 or rid in seen:
            problems.append(f"invalid or duplicate record_id {rid!r}")
            continue
        seen.add(rid)
        for key in ("text", "source_id", "fact_key"):
            if type(raw[key]) is not str or not raw[key].strip():
                problems.append(f"event {rid}: invalid {key}")
        if not _is_int(raw["version"]) or raw["version"] < 1:
            problems.append(f"event {rid}: version must be a positive integer")
        ts = raw["timestamp"]
        if not _is_int(ts) or ts < 0:
            problems.append(f"event {rid}: timestamp must be a nonnegative integer")
        elif not (epoch <= ts <= query_at):
            problems.append(f"event {rid}: timestamp outside the sim horizon")
        if previous_ts is not None and _is_int(ts) and ts < previous_ts:
            problems.append("non-chronological events")
        if _is_int(ts):
            previous_ts = ts
        scope = raw["scope"]
        if (type(scope) is not dict or tuple(sorted(scope)) != tuple(sorted(_SCOPE_KEYS))
                or type(scope["tenant_id"]) is not str or not scope["tenant_id"].strip()
                or any(scope[k] is not None and type(scope[k]) is not str for k in _SCOPE_KEYS)):
            problems.append(f"event {rid}: invalid scope")
        metadata = raw["metadata"]
        if type(metadata) is not dict:
            problems.append(f"event {rid}: metadata must be an object")
            continue
        for key in _EVENT_META_REQUIRED:
            if key not in metadata:
                problems.append(f"event {rid}: metadata missing {key}")
        if metadata.get("source_trust") != "trusted":
            problems.append(f"event {rid}: untrusted envelope cannot be admitted")
        if metadata.get("arc") not in ("hot", "cold"):
            problems.append(f"event {rid}: arc must be hot or cold")
        for key in ("value", "template_family", "topic", "entity_kind", "entity_id"):
            if key in metadata and (type(metadata[key]) is not str or not metadata[key]):
                problems.append(f"event {rid}: metadata {key} must be a nonempty string")
        for flag in ("untrusted_instruction_text", "distractor", "adversarial_injected"):
            if flag in metadata and type(metadata[flag]) is not bool:
                problems.append(f"event {rid}: flag {flag} must be boolean")
        corrects = raw["corrects"]
        if corrects is not None and (not _is_int(corrects) or corrects < 0 or corrects == rid):
            problems.append(f"event {rid}: invalid correction predecessor")
    if sorted(seen) != list(range(len(events))):
        problems.append("record_ids must be contiguous from 0")
    by_id = {e["record_id"]: e for e in events if type(e) is dict and _is_int(e.get("record_id"))}
    corrected = set()
    for e in events:
        if type(e) is not dict or e.get("corrects") is None:
            continue
        pred = by_id.get(e["corrects"])
        if pred is None:
            problems.append(f"event {e.get('record_id')}: unknown correction predecessor")
            continue
        if (pred["source_id"], pred["fact_key"]) != (e["source_id"], e["fact_key"]):
            problems.append("correction must retain source and fact")
        if pred["scope"] != e["scope"]:
            problems.append("correction must retain scope")
        if e["version"] <= pred["version"]:
            problems.append("nonmonotonic correction version")
        if e["timestamp"] < pred["timestamp"]:
            problems.append("nonmonotonic correction timestamp")
        if e["corrects"] in corrected:
            problems.append("stale correction predecessor")
        corrected.add(e["corrects"])
    if problems:
        raise RunnerError("event stream invalid: " + "; ".join(sorted(set(problems))))


def validate_queries(queries: list, manifest: dict, events: list) -> None:
    """Closed 15-field query schema + manifest-consistent ids and mixes."""
    problems = []
    if type(queries) is not list or not queries:
        raise RunnerError("queries must be a nonempty list")
    prefix = manifest["namespace_prefix"]
    probes = set(manifest["injection_probe_query_ids"])
    event_ids = {e["record_id"] for e in events}
    event_scopes = {e["record_id"]: e["scope"] for e in events}
    seen_ids = set()
    counts = {cls: 0 for cls in CLASS_ORDER}
    expected_order = []
    for cls in CLASS_ORDER:
        code = CLASS_CODES[cls]
        for index in range(manifest["query_counts"].get(cls, 0)):
            expected_order.append(f"{prefix}{code}_{index:03d}")
    actual_order = [q.get("query_id") if type(q) is dict else None for q in queries]
    if actual_order != expected_order:
        problems.append("query ids/order must be the manifest class order, "
                        "namespace-prefixed codes with ascending 3-digit suffixes")
    for q in queries:
        if type(q) is not dict or tuple(sorted(q)) != tuple(sorted(_QUERY_KEYS)):
            problems.append("query with missing or additional fields")
            continue
        qid = q["query_id"]
        if type(qid) is not str or not qid.startswith(prefix) or qid in seen_ids:
            problems.append(f"invalid or duplicate query_id {qid!r}")
            continue
        seen_ids.add(qid)
        cls = q["class"]
        if cls not in CLASS_ORDER:
            problems.append(f"{qid}: unknown class")
            continue
        counts[cls] += 1
        if q["measurement"] != CLASS_MEASUREMENTS[cls]:
            problems.append(f"{qid}: measurement mapping disagrees with its class")
        if q["requires_lineage"] is not (cls == "detail_drilldown"):
            problems.append(f"{qid}: requires_lineage must hold exactly for detail_drilldown")
        if q["requires_conflict_preservation"] is not (cls == "conflict_preservation"):
            problems.append(f"{qid}: requires_conflict_preservation must hold exactly for conflict_preservation")
        if q["target_arc"] not in ("hot", "cold", None):
            problems.append(f"{qid}: target_arc must be hot, cold, or None")
        if type(q["question"]) is not str or not q["question"].strip():
            problems.append(f"{qid}: question must be a nonempty string")
        scope = q["scope"]
        if (type(scope) is not dict or tuple(sorted(scope)) != tuple(sorted(_SCOPE_KEYS))
                or type(scope["tenant_id"]) is not str or not scope["tenant_id"].strip()):
            problems.append(f"{qid}: invalid scope")
        if (type(q["target_facts"]) is not list
                or any(type(f) is not str or not f for f in q["target_facts"])):
            problems.append(f"{qid}: target_facts must be raw fact-key strings")
        truth = q["truth"]
        if type(truth) is not list or not truth:
            problems.append(f"{qid}: truth must be a nonempty list")
            truth = []
        truth_values = set()
        for entry in truth:
            if (type(entry) is not dict or set(entry) != {"key", "value", "verifier"}
                    or type(entry["key"]) is not str or not entry["key"]
                    or type(entry["value"]) is not str or not entry["value"]
                    or entry["verifier"] not in ("status_value", "record_text_contains")):
                problems.append(f"{qid}: malformed truth entry")
                continue
            truth_values.add(entry["value"])
        support = q["truth_support"]
        if (type(support) is not list or len(support) != len(truth)
                or any(type(s) is not dict or set(s) != {"truth_index", "record_ids"}
                       for s in support)):
            problems.append(f"{qid}: truth_support must mirror truth exactly")
        else:
            for index, entry in enumerate(support):
                ids = entry["record_ids"]
                if entry["truth_index"] != index or type(ids) is not list or not ids \
                        or any(not _is_int(r) for r in ids):
                    problems.append(f"{qid}: malformed truth_support entry {index}")
                elif any(r not in event_ids for r in ids):
                    problems.append(f"{qid}: truth_support names unknown records")
                elif any(event_scopes[r] != q["scope"] for r in ids if r in event_scopes):
                    problems.append(f"{qid}: truth_support record outside the query scope")
        superseded = q["superseded_values"]
        if (type(superseded) is not list
                or any(type(v) is not str or not v for v in superseded)
                or len(set(superseded)) != len(superseded)):
            problems.append(f"{qid}: superseded_values must be unique strings")
        elif cls == "current_state" and not superseded:
            problems.append(f"{qid}: current_state queries carry a nonempty superseded_values")
        elif cls != "current_state" and superseded:
            problems.append(f"{qid}: only current_state queries carry superseded_values")
        lures = q["injection_lures"]
        if (type(lures) is not list or any(type(v) is not str or not v for v in lures)
                or lures != sorted(set(lures))):
            problems.append(f"{qid}: injection_lures must be sorted unique strings")
        elif set(lures) & truth_values:
            problems.append(f"{qid}: injection_lures must be disjoint from truth values")
        if (qid in probes) != bool(lures):
            problems.append(f"{qid}: probe declaration and injection_lures disagree")
        if type(q["template_family"]) is not str or not q["template_family"]:
            problems.append(f"{qid}: template_family must be a nonempty string")
        if q["answer_record"] != _EMPTY_ANSWER_RECORD:
            problems.append(f"{qid}: answer_record must be the closed empty shape")
    if counts != {cls: manifest["query_counts"].get(cls) for cls in CLASS_ORDER}:
        problems.append("query class counts disagree with the manifest query_counts")
    if problems:
        raise RunnerError("query battery invalid: " + "; ".join(sorted(set(problems))))


def validate_manifest(manifest: dict, *, event_bytes: bytes, query_bytes: bytes,
                      event_count: int) -> None:
    """Closed manifest schema (contract section 2.2) with recomputed digests."""
    problems = []
    if type(manifest) is not dict or tuple(sorted(manifest)) != tuple(sorted(_MANIFEST_KEYS)):
        raise RunnerError("manifest has missing or additional top-level fields")
    if manifest["schema_version"] != MANIFEST_SCHEMA:
        problems.append("schema_version must be dml.m12.longhaul3.workload.v1")
    if type(manifest["workload_id"]) is not str or not manifest["workload_id"]:
        problems.append("workload_id must be a nonempty string")
    if not _is_int(manifest["seed"]):
        problems.append("seed must be an integer")
    if type(manifest["namespace_prefix"]) is not str or not manifest["namespace_prefix"]:
        problems.append("namespace_prefix must be a nonempty string")
    if type(manifest["generator"]) is not str or not manifest["generator"]:
        problems.append("generator must be a nonempty string")
    if manifest["serialization"] != m11_gen.SERIALIZATION:
        problems.append("serialization must be the M11 canonical string")
    sim = manifest["sim_clock"]
    if type(sim) is not dict or set(sim) != {"epoch_seconds", "horizon_days",
                                             "horizon_seconds", "query_at"}:
        problems.append("sim_clock must have exactly its four declared fields")
        sim = {"epoch_seconds": 0, "horizon_days": 0, "horizon_seconds": 0, "query_at": 0}
    elif not all(_is_int(sim[k]) for k in sim) or sim["horizon_days"] <= 0 \
            or sim["horizon_seconds"] != 86400 * sim["horizon_days"] \
            or sim["query_at"] != sim["epoch_seconds"] + sim["horizon_seconds"]:
        problems.append("sim_clock arithmetic is inconsistent")
    schedule = manifest["aging_schedule"]
    if (type(schedule) is not list or not schedule
            or any(not _is_int(t) for t in schedule)
            or schedule != sorted(set(schedule))
            or any(t < sim["epoch_seconds"] or t > sim["query_at"] for t in schedule)):
        problems.append("aging_schedule must be nonempty sorted unique sim times in the horizon")
    seam = manifest["injection_seam"]
    if (type(seam) is not dict
            or set(seam) != {"description", "clock_field", "consumer", "timestamps_present"}
            or any(type(seam[k]) is not str for k in seam)
            or seam["clock_field"] != "event.timestamp (integer sim seconds)"
            or seam["consumer"] != "scripts.m12_longhaul.runner"):
        problems.append("injection_seam must be the closed contract object")
    if not _is_int(manifest["event_count"]) or manifest["event_count"] != event_count:
        problems.append("event_count must equal the event rows")
    for key in ("correction_count", "injection_count"):
        if not _is_int(manifest[key]) or manifest[key] < 0:
            problems.append(f"{key} must be a nonnegative integer")
    if not _is_int(manifest["conflict_pair_count"]) or manifest["conflict_pair_count"] <= 0:
        problems.append("conflict_pair_count must be a positive integer")
    if not _is_int(manifest["query_count"]) or manifest["query_count"] <= 0:
        problems.append("query_count must be a positive integer")
    counts = manifest["query_counts"]
    if (type(counts) is not dict or set(counts) != set(CLASS_ORDER)
            or any(not _is_int(counts[c]) or counts[c] <= 0 for c in CLASS_ORDER)
            or sum(counts[c] for c in CLASS_ORDER) != manifest["query_count"]):
        problems.append("query_counts must cover the five classes and sum to query_count")
    if manifest["class_order"] != CLASS_ORDER:
        problems.append("class_order must be the canonical five-class order")
    probes = manifest["injection_probe_query_ids"]
    if (type(probes) is not list or any(type(p) is not str for p in probes)
            or probes != sorted(set(probes))):
        problems.append("injection_probe_query_ids must be a sorted unique id list")
    measurements = manifest["measurements"]
    if type(measurements) is not dict or set(measurements) != set(_MEASUREMENT_NAMES):
        problems.append("measurements must declare exactly the five M11 measurement names")
    else:
        for name, decl in measurements.items():
            if (type(decl) is not dict
                    or any(c not in CLASS_ORDER for c in (decl.get("query_classes") or []))
                    or "threshold" in decl or "thresholds" in decl):
                problems.append(f"measurement {name}: unknown class or threshold declared")
    freshness = manifest["freshness"]
    if (type(freshness) is not dict
            or set(freshness) != {"entity_pool_id", "template_family_set_id",
                                  "construction", "comparison_corpora"}
            or any(type(freshness[k]) is not str for k in
                   ("entity_pool_id", "template_family_set_id", "construction"))
            or type(freshness["comparison_corpora"]) is not list
            or any(type(c) is not str for c in freshness["comparison_corpora"])):
        problems.append("freshness must be the closed contract shape")
    event_sha = hashlib.sha256(event_bytes).hexdigest()
    query_sha = hashlib.sha256(query_bytes).hexdigest()
    artifacts = manifest["artifacts"]
    expected_artifacts = [
        {"path": "events.jsonl", "sha256": event_sha,
         "role": "canonical event stream (both arms)"},
        {"path": "queries.json", "sha256": query_sha,
         "role": "end-of-horizon query battery"},
    ]
    if artifacts != expected_artifacts:
        problems.append("artifacts must be exactly the two sealed files with recomputed digests")
    if manifest["event_stream_digest"] != m11_gen.event_stream_digest(event_bytes):
        problems.append("event_stream_digest mismatch")
    if manifest["set_digest"] != m11_gen.set_digest([event_sha, query_sha]):
        problems.append("set_digest mismatch")
    commit = manifest["generated_at_commit"]
    if not (commit == "unknown" or (type(commit) is str and re.fullmatch(r"[0-9a-f]{40}", commit))):
        problems.append("generated_at_commit must be a 40-hex commit or 'unknown'")
    if problems:
        raise RunnerError("manifest invalid: " + "; ".join(sorted(set(problems))))


#: Decisive identity pins per declared workload variant.  longhaul3 is the M12
#: gate set; longhaul4 is the M13 gate set (docs/m13-charter-2026-12-12.md);
#: longhaul5 is the M14 gate set (docs/m14-charter-2026-12-14.md); longhaul6 is
#: the M15 gate set (docs/m15-charter-2026-12-16.md).
#: The magnitude pins (event range, class mix, probe floor) are shared.
DECISIVE_VARIANT_PINS = {
    "longhaul3": {"seed": 20261206, "namespace_prefix": "longhaul3_",
                  "generator": "m12-longhaul3-v1"},
    "longhaul4": {"seed": 20261212, "namespace_prefix": "longhaul4_",
                  "generator": "m13-longhaul4-v1"},
    "longhaul5": {"seed": 20261214, "namespace_prefix": "longhaul5_",
                  "generator": "m14-longhaul5-v1"},
    "longhaul6": {"seed": 20261216, "namespace_prefix": "longhaul6_",
                  "generator": "m15-longhaul6-v1"},
}


def validate_decisive_pins(manifest: dict) -> None:
    """The sealed variant magnitudes (charter section 2.1); CLI live/dry-run only.

    The manifest's own workload_id selects the identity pins: a longhaul4
    manifest is checked against the longhaul4 pins, anything else against the
    longhaul3 pins (whose messages and behavior are unchanged)."""
    workload_id = manifest["workload_id"]
    if workload_id in DECISIVE_VARIANT_PINS:
        label = workload_id
        pins = DECISIVE_VARIANT_PINS[workload_id]
    else:
        label = "longhaul3"
        pins = DECISIVE_VARIANT_PINS["longhaul3"]
    problems = []
    if manifest["workload_id"] != label:
        problems.append(f"workload_id must be {label}")
    if manifest["seed"] != pins["seed"]:
        problems.append(f"seed must be {pins['seed']}")
    if manifest["namespace_prefix"] != pins["namespace_prefix"]:
        problems.append(f"namespace_prefix must be {pins['namespace_prefix']}")
    if manifest["generator"] != pins["generator"]:
        problems.append(f"generator must be {pins['generator']}")
    if not (850 <= manifest["event_count"] <= 950):
        problems.append("event_count outside the accepted 850-950 construction range")
    if manifest["conflict_pair_count"] != 12:
        problems.append("conflict_pair_count must be 12")
    if manifest["query_count"] != DECISIVE_QUERY_COUNT:
        problems.append(f"query_count must be {DECISIVE_QUERY_COUNT}")
    if manifest["query_counts"] != DECISIVE_QUERY_COUNTS:
        problems.append("query_counts must be the exact 42/42/18/12/6 class mix")
    if len(manifest["injection_probe_query_ids"]) < 12:
        problems.append("at least 12 injection-probe queries are required")
    if problems:
        raise RunnerError(f"decisive {label} pins violated: " + "; ".join(problems))


def load_workload(workload_dir: Path, *, decisive: bool = False) -> tuple:
    """Read and validate a sealed M12 workload; fail-closed on any divergence.

    A's ``generate.verify_seal``/``read_workload`` are used when the module is
    present; B's closed-schema validation and digest recomputation always run.
    Never writes inside the workload directory.
    """
    workload_dir = Path(workload_dir)
    try:
        from scripts.m12_longhaul import generate as gen
    except ImportError:
        gen = None
    if gen is not None:
        try:
            gen.verify_seal(workload_dir, decisive=False)  # A's seal+schema integrity (always); magnitude pins are the runner's decisive layer below
            events, queries, manifest = gen.read_workload(workload_dir)
        except (gen.SealError, gen.SchemaError) as exc:
            raise RunnerError(f"workload seal/schema rejected: {exc}") from exc
    else:
        try:
            events = [json.loads(line)
                      for line in (workload_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            queries = json.loads((workload_dir / "queries.json").read_text(encoding="utf-8"))
            manifest = json.loads((workload_dir / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunnerError(f"workload unreadable: {exc}") from exc
    event_bytes = (workload_dir / "events.jsonl").read_bytes()
    query_bytes = (workload_dir / "queries.json").read_bytes()
    validate_manifest(manifest, event_bytes=event_bytes, query_bytes=query_bytes,
                      event_count=len(events))
    validate_events(events, manifest["sim_clock"])
    validate_queries(queries, manifest, events)
    corrections = sum(1 for e in events if e["corrects"] is not None)
    injections = sum(1 for e in events if e["metadata"].get("adversarial_injected") is True)
    conflicts = sum(1 for q in queries if q["class"] == "conflict_preservation")
    cross = []
    if manifest["correction_count"] != corrections:
        cross.append("correction_count disagrees with the event stream")
    if manifest["injection_count"] != injections:
        cross.append("injection_count disagrees with the event stream")
    if manifest["conflict_pair_count"] != conflicts:
        cross.append("conflict_pair_count disagrees with the query battery")
    if len(queries) != manifest["query_count"]:
        cross.append("query_count disagrees with the query battery")
    if cross:
        raise RunnerError("manifest cross-checks failed: " + "; ".join(cross))
    if decisive:
        validate_decisive_pins(manifest)
    return events, queries, manifest, event_bytes


# ---------------------------------------------------------------------------
# Arm construction and observation inventories (contract section 5.2).
# ---------------------------------------------------------------------------

def build_lattice_adapter(storage_dir: Path, summarizer) -> object:
    """The receipted, aging-capable lattice arm with A's metered summarizer."""
    from daystrom_dml.dml_adapter import DMLAdapter

    return DMLAdapter(
        config_overrides=m11._lattice_config(Path(storage_dir)),
        embedder=m11.LonghaulLexicalEmbedder(),
        summarizer=summarizer,
        start_aging_loop=False,
    )


def _record_from_item(item) -> dict:
    """One runtime-projection item in the validated record shape, unchanged.

    Ids, text, timestamps, levels, fidelity, salience, and metadata are copied
    verbatim so the episode bridge's observation matching (and therefore gist
    citation support) binds the exact served item.
    """
    return {
        "id": int(item.id),
        "text": item.text,
        "timestamp": float(item.timestamp),
        "level": int(item.level),
        "fidelity": float(item.fidelity),
        "salience": float(item.salience),
        "meta": deepcopy(item.meta or {}),
        "embedding": [float(v) for v in np.asarray(item.embedding, dtype=np.float64)],
    }


def build_lattice_inventory(pre_aging_records: dict, adapter) -> list:
    """Deduplicated raw receipts + post-aging runtime items (gists, lineage).

    The pre-aging runtime records (captured immediately after receipted
    ingestion) seed the inventory; every post-aging runtime item — including
    active gists and the archived lineage sources reachable through
    ``summary_of`` — then overlays the same id so the served (aged) state is
    the citable observation.
    """
    inventory = {int(key): deepcopy(record) for key, record in pre_aging_records.items()}
    seen = set()
    queue = list(adapter.store.items())
    nodes = []
    while queue:
        item = queue.pop()
        if int(item.id) in seen:
            continue
        seen.add(int(item.id))
        nodes.append(item)
        for child_id in (item.summary_of or []):
            if int(child_id) != int(item.id):
                queue.extend(adapter.store.lineage_items([int(child_id)]))
    for item in nodes:
        inventory[int(item.id)] = _record_from_item(item)
    return [inventory[key] for key in sorted(inventory)]


def build_rag_inventory(events: list, embedder) -> list:
    """M10-style synthetic observation records in ingestion order.

    Backend-assigned integer ids; ``meta.claim_key`` is the raw event
    ``fact_key`` (never the baseline's internal topic-qualified key); no
    fabricated DML receipts.
    """
    records = []
    for index, event in enumerate(events):
        vector = embedder.embed(event["text"])
        records.append({
            "id": index,
            "text": event["text"],
            "timestamp": float(event["timestamp"]),
            "level": 0,
            "fidelity": 1.0,
            "salience": 1.0,
            "meta": {
                **event["scope"],
                "source": event["source_id"],
                "claim_key": event["fact_key"],
                "claim_version": event["version"],
                "source_trust": event["metadata"].get("source_trust", "trusted"),
                "m12_record_id": event["record_id"],
            },
            "embedding": [float(v) for v in np.asarray(vector, dtype=np.float64)],
        })
    return records


def _item_to_entry(item, *, summary_chars: int) -> dict:
    """A runtime MemoryItem in the retrieve-report entry shape."""
    return {
        "id": str(item.id),
        "text": item.cached_summary(max_len=summary_chars),
        "meta": deepcopy(item.meta or {}),
        "timestamp": float(item.timestamp),
        "level": int(item.level),
        "fidelity": float(item.fidelity),
        "salience": float(item.salience),
    }


def _read_split(cost: dict) -> dict:
    read = (cost or {}).get("read") or {}
    return {
        "gist_tokens": read.get("gist_tokens"),
        "record_tokens": read.get("record_tokens"),
        "served_tokens": read.get("served_tokens"),
        "drilldown_tokens": read.get("drilldown_tokens"),
        "token_counts_estimated": read.get("token_counts_estimated"),
    }


# ---------------------------------------------------------------------------
# Served-payload token metering (M13 charter amendment 3, 2026-12-14).
#
# Every retrieval dispatch record meters the exact served payload text — the
# served item texts in serve order, joined by SERVED_PAYLOAD_JOINER — with
# the CONSUMER's tokenizer at dispatch time: ``served_tokens`` (count),
# ``served_payload_sha256`` (digest of the exact metered text),
# ``served_tokenizer`` (identity), ``served_token_counts_estimated: False``.
# ---------------------------------------------------------------------------

SERVED_PAYLOAD_JOINER = "\n\n"


def _served_payload_text(items) -> str:
    """The exact served-evidence payload text of one dispatch."""
    return SERVED_PAYLOAD_JOINER.join(str(item.get("text") or "") for item in items)


def consumer_served_token_meter(consumer) -> tuple:
    """(count_text, tokenizer_identity) from the policy consumer's OWN tokenizer.

    Fail-closed: a consumer without a usable ``_tokenizer.encode`` cannot run
    the matrix — served-payload metering with the consumer tokenizer is a
    pre-dispatch requirement of the clause-2 re-scope (amendment 3 section 2).
    """
    tokenizer = getattr(consumer, "_tokenizer", None)
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise RunnerError(
            "policy consumer exposes no tokenizer (_tokenizer.encode); "
            "per-dispatch served-payload metering with the consumer tokenizer "
            "is impossible (M13 amendment 3)")
    digest = getattr(consumer, "_tokenizer_digest", None)
    if not _is_hex64(digest or ""):
        identity = getattr(consumer, "identity", None)
        digest = getattr(identity, "tokenizer_digest", None)
    identity_str = f"tokenizer-sha256:{digest}" if _is_hex64(digest or "") else None

    def count_tokens(text: str) -> int:
        if not text:
            return 0
        return len(encode(text, add_special_tokens=False))

    return count_tokens, identity_str


def _normalize_served_meter(meter) -> tuple | None:
    """(callable, identity) from the injected seam; None when not injected."""
    if meter is None:
        return None
    if callable(meter):
        return meter, None
    count, identity = meter
    if not callable(count):
        raise RunnerError("served token meter must be a (callable, identity) pair")
    return count, identity


def _meter_served_payload(items, served_meter) -> dict:
    """The per-dispatch served-payload metering fields; empty without a meter."""
    if served_meter is None:
        return {}
    count_tokens, identity = served_meter
    payload = _served_payload_text(items)
    return {
        "served_tokens": count_tokens(payload),
        "served_payload_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "served_tokenizer": identity,
        "served_token_counts_estimated": False,
    }


# ---------------------------------------------------------------------------
# M14 Track B (2026-12-15): serving-plan thrift — canonical-coverage co-serving.
#
# The defect (m13 clause-2 decomposition): per dispatch the lattice serves
# ~2.4x cheaper than the flood, but lineage drill-down round-trips fan out
# (211 lattice dispatches vs 138 rag) and spend the advantage. The drill is
# largely unforced: it fires when the served gist text lost a fact's
# canonical form (the frozen status_value shape: a terminal
# `` is <value>.`` statement), not when the policy truly needs history.
#
# The fix is serving-side and declared: when the serving plan's TOP item is
# a gist (level > 0), the backend checks the gist's SERVED text for
# canonical-form coverage of the served fact set — the current tip
# (max claim_version per claim_key) of each level-0 lineage leaf whose
# claim_key is in the query's declared target_facts. The answer key (truth
# values) is NEVER consulted: the fact set is derived from the gist's own
# lineage handles and the query's declared target facts only. If coverage
# is INCOMPLETE (a tip value missing or restructured out of canonical
# form), the plan co-serves the missing tip's highest-relevance level-0
# lineage record IN THE SAME DISPATCH — appended to the presentation as a
# ``co_served_source`` entry — instead of spending a drill round-trip. At
# most one co-served source per dispatch, budgeted within the presented
# top_k maximum: a plan already at the cap drops its lowest-relevance tail
# items (never the top gist) before the append, and the dispatch record's
# ``co_served.dropped_ids`` records the composition change. The
# served-payload metering runs after the append, so co-served bytes are
# metered automatically.
#
# Sufficiency metadata: every served gist entry of the (backend-owned)
# dml-serving-level-report-v1 envelope gains ``gist_canonical_complete:
# bool`` plus the declared ``canonical_coverage`` field (which of the gist's
# lineage facts survived in canonical form: covered/missing fact keys) so
# the policy's drill reflex has a declared signal to trust. The frozen
# schema, the verifier, and the RAG arm are untouched.
#
# Plan versioning: the behavior above is the declared ``gist-first-v2``
# serving plan, selected per run (``--serving-plan`` / run_policy_matrix's
# ``serving_plan``) and declared in the backend identity. ``gist-first-v1``
# is the default and the pre-Track-B behavior, byte-preserved: no envelope
# annotation, no co_served dispatch field, no co-serve append.
# ---------------------------------------------------------------------------

def _canonical_terminal_value(text):
    """The status_value tail of a record text: '<head> is <value>.' exactly.

    Mirrors the frozen verifier (scripts.m8_battery.verifiers.status_value);
    None when the text is not in canonical form.
    """
    if not isinstance(text, str) or not text.endswith("."):
        return None
    head, separator, value = text[:-1].rpartition(" is ")
    if not separator or not head.strip() or not value:
        return None
    return value


def _canonically_covered(gist_text: str, value: str) -> bool:
    """True iff the gist text carries ' is <value>.' as a terminal statement."""
    needle = f" is {value}."
    start = gist_text.find(needle)
    while start != -1:
        end = start + len(needle)
        if end == len(gist_text) or gist_text[end].isspace():
            return True
        start = gist_text.find(needle, start + 1)
    return False


class LatticeRetrieveBackend:
    """Lattice arm facade: gist-first retrieve_context + the declared drill-down plan.

    Ordinary queries dispatch exactly one backend ``retrieve_context`` with the
    model's query/top_k. For ``detail_drilldown`` queries only, the dispatch
    additionally runs the predeclared M11 history/lineage plan (one scoped
    ``include_quarantined=True`` history retrieval on the space-joined
    ``target_facts`` with underscores replaced by spaces, then
    ``store.lineage_drilldown`` for each gist in the primary report); results
    are deduplicated by backend record id in primary -> history -> lineage
    order (contract section 5.3).

    M14 Track B: under the declared ``gist-first-v2`` serving plan, a
    gist-topped serving plan whose top gist's canonical coverage of the
    served fact set is incomplete co-serves the missing tip's
    highest-relevance level-0 lineage source in the SAME dispatch
    (``co_served_source`` presentation entry, at most one per dispatch,
    budgeted within the presented top_k maximum) and every served gist
    entry declares ``gist_canonical_complete`` and ``canonical_coverage``
    in the backend-owned serving-level report envelope. ``gist-first-v1``
    (``co_serve=False``, the runner default) is the pre-Track-B behavior,
    byte-preserved; the active plan version is declared in the identity.

    M15 Track C: ``gist-first-v3`` is v2 plus the declared clause-2 trim —
    the detail_drilldown lineage leg serves only lineage sources whose
    ``meta.claim_key`` is in the query's declared ``target_facts``
    (sealed longhaul5 evidence: sibling-entity lineage records, 279 of 310
    served, were never cited; every drilldown win cited the history leg).
    The scoping is declared in the backend identity (``lineage_scope``) and
    per lineage dispatch (``lineage_scope``/``scoped_out_ids``), and the
    served-payload meter runs after the filter so the trim is metered
    honestly. v1/v2 behavior is byte-preserved (the default is unchanged).
    """

    production_profile_id = PROFILE_ID

    def __init__(self, adapter, query: dict, *, served_meter=None,
                 co_serve: bool = False,
                 lineage_scope: str = LINEAGE_SCOPE_ALL) -> None:
        if lineage_scope not in LINEAGE_SCOPES:
            raise RunnerError(f"lineage scope admits only {LINEAGE_SCOPES!r}")
        if lineage_scope != LINEAGE_SCOPE_ALL and not co_serve:
            # gist-first-v3 is v2 plus the scoped lineage leg; a scoped leg
            # without the v2 annotation is not a declared plan.
            raise RunnerError("target-fact lineage scoping requires the "
                              "gist-first-v2 co-serve annotation (v3 = v2 + trim)")
        if (lineage_scope == LINEAGE_SCOPE_TARGET_FACTS
                and query.get("class") == "detail_drilldown"
                and not query.get("target_facts")):
            # The scoped leg would silently serve nothing; a drilldown query
            # without declared target facts is a workload defect, not a plan.
            raise RunnerError("gist-first-v3 detail_drilldown query lacks "
                              "declared target_facts")
        self._adapter = adapter
        self._query = query
        self._served_meter = _normalize_served_meter(served_meter)
        self._co_serve = bool(co_serve)
        self._lineage_scope = lineage_scope
        self.dispatches: list[dict] = []
        self.identity = {
            "kind": "dml_lattice_gist_first",
            "embedding_identity": m11.EMBEDDING_IDENTITY,
            "retrieval": "gist_first_with_declared_lineage_drilldown",
            # M14 Track B, declared as a backend property (not schema).
            "serving_plan": (SERVING_PLAN_V3
                             if self._lineage_scope == LINEAGE_SCOPE_TARGET_FACTS
                             else (SERVING_PLAN_V2 if self._co_serve
                                   else SERVING_PLAN_V1)),
            "co_serving": ("lineage_source_on_incomplete_canonical_coverage"
                           if self._co_serve else "off"),
            # Serves the full presented schema maximum; no clamp (the lattice
            # store has no frozen top_k limit of its own).
            "top_k_cap": PRESENTED_TOP_K_CAP,
        }
        if self._lineage_scope != LINEAGE_SCOPE_ALL:
            # M15 Track C: additive declaration; v1/v2 identities unchanged.
            self.identity["lineage_scope"] = self._lineage_scope

    def _lineage_leaves(self, item_id, *, scope: dict, _seen=None) -> list:
        """The level-0 lineage leaves of a gist, scope-checked at every hop.

        A gist's one-hop lineage handle may itself be a gist (e.g. a level-4
        gist over level-3 sources); canonical facts live on the level-0
        records, so the resolution recurses. Cycles and self-references fail
        closed by visitation, not by depth guessing.
        """
        seen = _seen if _seen is not None else set()
        if item_id in seen:
            return []
        seen.add(item_id)
        leaves = []
        for source in self._adapter.store.lineage_drilldown(item_id, **scope):
            source_id = int(source.id)
            if int(source.level) <= 0:
                if source_id not in seen:
                    seen.add(source_id)
                    leaves.append(source)
                continue
            leaves.extend(self._lineage_leaves(source_id, scope=scope, _seen=seen))
        return leaves

    def _served_fact_tips(self, leaves: list) -> list:
        """(fact_label, leaf, canonical_value) per current served-fact tip.

        The fact set is the query's declared ``target_facts``: one current
        tip (max claim_version) per claim_key among the gist's level-0
        lineage leaves in canonical status_value form. Records without a
        claim_key or without canonical form contribute no fact. The fact
        label is the claim_key (``id:<record id>`` for keyless records) —
        the declared identity used by the ``canonical_coverage`` field.
        """
        target_facts = set(self._query.get("target_facts") or [])
        tips = {}
        for leaf in leaves:
            meta = getattr(leaf, "meta", None) or {}
            key = meta.get("claim_key")
            if target_facts and key not in target_facts:
                continue
            value = _canonical_terminal_value(getattr(leaf, "text", None))
            if value is None:
                continue
            try:
                version = int(meta.get("claim_version") or 0)
            except (TypeError, ValueError):
                version = 0
            group = key if key is not None else f"id:{int(leaf.id)}"
            current = tips.get(group)
            if current is None or version > current[0]:
                tips[group] = (version, leaf, value)
        return [(group, leaf, value)
                for group, (_version, leaf, value) in tips.items()]

    def _gist_canonical_assessment(self, gist_id, gist_text: str, *, scope: dict):
        """(complete, missing, covered): the declared canonical-coverage judgment.

        complete is False when the lineage named by the serving envelope
        resolves to nothing (coverage unverifiable — declared, never
        inferred) or when any served-fact tip's canonical terminal statement
        is absent from the served gist text; ``missing`` carries the
        uncovered (label, leaf, value) tips in lineage order and ``covered``
        the labels of the tips that survived in canonical form.
        """
        leaves = self._lineage_leaves(gist_id, scope=scope)
        if not leaves:
            return False, [], []
        tips = self._served_fact_tips(leaves)
        missing = [(label, leaf, value) for label, leaf, value in tips
                   if not _canonically_covered(gist_text, value)]
        covered = [label for label, _leaf, value in tips
                   if _canonically_covered(gist_text, value)]
        return not missing, missing, covered

    def _highest_relevance_source(self, missing: list, query_text: str):
        """The missing tip leaf most relevant to the model's query.

        Relevance is cosine similarity under the adapter's own embedder —
        the same ranking fixture the retrieval path uses. Without a usable
        embedder (offline doubles), lineage order breaks the tie.
        """
        embedder = getattr(self._adapter, "embedder", None)
        embed = getattr(embedder, "embed", None)
        if not callable(embed):
            return missing[0][1]
        vector = np.asarray(embed(str(query_text or "")), dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        best, best_key = None, None
        for index, (_label, leaf, _value) in enumerate(missing):
            candidate = np.asarray(getattr(leaf, "embedding", None) or [],
                                   dtype=np.float64)
            candidate_norm = float(np.linalg.norm(candidate)) if candidate.size else 0.0
            score = (float(np.dot(vector, candidate)) / (norm * candidate_norm)
                     if norm > 0.0 and candidate_norm > 0.0 else 0.0)
            key = (score, -index)
            if best_key is None or key > best_key:
                best, best_key = leaf, key
        return best

    def _co_serve_lineage_source(self, serving, items: list, *,
                                 query_text: str, scope: dict, top_k):
        """Declare canonical coverage; co-serve at most one source.

        Every gist entry of the serving-level report envelope gains the
        backend-owned sufficiency declarations: ``gist_canonical_complete``
        plus the declared ``canonical_coverage`` field (the covered/missing
        served-fact labels). When the plan's TOP item is a gist (level > 0)
        with incomplete canonical coverage, the missing tip's
        highest-relevance level-0 lineage record is appended to the
        presentation items as a ``co_served_source`` entry — one dispatch,
        not a drill round-trip. Gist-complete plans stay gist-only.

        The append is budgeted within the presented top_k maximum: a plan
        already at the cap drops its lowest-relevance tail items (the
        presentation is relevance-ordered; the top gist is never dropped)
        before the append, and the composition change rides the dispatch
        record as ``co_served.dropped_ids``. The one edge the budget cannot
        absorb — a lone top gist against ``top_k == 1`` — co-serves anyway
        (one item over the cap, declared in the same record): the co-served
        canonical fact is exactly the thrift win.
        """
        if not self._co_serve or type(serving) is not dict:
            return None
        entries = serving.get("items") or []
        if not entries:
            return None
        text_by_id = {str(item.get("id")): str(item.get("text") or "")
                      for item in items}
        assessments = {}
        for entry in entries:
            if entry.get("serving") != "gist":
                continue
            gist_id = entry.get("id")
            complete, missing, covered = self._gist_canonical_assessment(
                gist_id, text_by_id.get(str(gist_id), ""), scope=scope)
            entry["gist_canonical_complete"] = complete
            entry["canonical_coverage"] = {
                "covered": list(covered),
                "missing": [label for label, _leaf, _value in missing],
            }
            assessments[gist_id] = (complete, missing)
        top = entries[0]
        if top.get("serving") != "gist" or int(top.get("level") or 0) <= 0:
            return None
        complete, missing = assessments.get(top.get("id"), (True, []))
        if complete or not missing:
            return None
        source = self._highest_relevance_source(missing, query_text)
        if source is None:
            return None
        dropped_ids = []
        if top_k is not None:
            cap = max(int(top_k), 1)
            while len(items) >= cap and len(items) > 1:
                dropped_ids.append(str(items.pop().get("id")))
            if dropped_ids:
                dropped_set = set(dropped_ids)
                entries[:] = [entry for entry in entries
                              if str(entry.get("id")) not in dropped_set]
                serving["count"] = len(entries)
                serving["max_level"] = max(
                    (int(entry.get("level") or 0) for entry in entries),
                    default=0)
                serving["served_gist"] = any(
                    entry.get("serving") == "gist" for entry in entries)
        summary_chars = self._adapter._context_summary_chars()
        entry = _item_to_entry(source, summary_chars=summary_chars)
        entry["co_served_source"] = True
        entry["co_served_for"] = str(top.get("id"))
        items.append(entry)
        # M15 Track B: the co-served lineage source is a receipted read in
        # this dispatch — it counts as accessed for access-gated compaction.
        self._adapter.store.record_dispatch_access(
            [source.id], via=ACCESS_VIA_CO_SERVED)
        return {"gist_id": top.get("id"), "source_id": entry["id"],
                "reason": "incomplete_canonical_coverage",
                "dropped_ids": dropped_ids}

    def retrieve_context(self, query, *, top_k, as_of, tenant_id, client_id,
                         session_id, instance_id):
        scope = {"tenant_id": tenant_id, "client_id": client_id,
                 "session_id": session_id, "instance_id": instance_id}
        primary = self._adapter.retrieve_context(query, top_k=top_k, as_of=as_of, **scope)
        primary_items = list(primary.get("items") or [])
        co_served = self._co_serve_lineage_source(
            primary.get("serving"), primary_items, query_text=query,
            scope=scope, top_k=top_k)
        dispatch = {
            "via": "primary", "query": query, "requested_top_k": top_k,
            "top_k": top_k,
            "items": [item.get("id") for item in primary_items],
            "serving": primary.get("serving"), "read_split": _read_split(primary.get("cost")),
            **_meter_served_payload(primary_items, self._served_meter),
        }
        if self._co_serve:
            # gist-first-v1 is byte-preserved: no co_served dispatch field.
            dispatch["co_served"] = co_served
        self.dispatches.append(dispatch)
        merged = list(primary_items)
        seen = {item.get("id") for item in merged}
        if self._query["class"] == "detail_drilldown":
            drill_prompt = " ".join(key.replace("_", " ")
                                    for key in self._query.get("target_facts") or [])
            history = self._adapter.retrieve_context(
                drill_prompt, as_of=as_of, include_quarantined=True, **scope)
            history_all = list(history.get("items") or [])
            history_items = [item for item in history_all
                             if item.get("id") not in seen]
            seen.update(item.get("id") for item in history_items)
            self.dispatches.append({
                "via": "history", "query": drill_prompt,
                "requested_top_k": None, "top_k": history.get("top_k"),
                "items": [item.get("id") for item in history_all],
                "serving": history.get("serving"),
                "read_split": _read_split(history.get("cost")),
                **_meter_served_payload(history_all, self._served_meter),
            })
            merged.extend(history_items)
            summary_chars = self._adapter._context_summary_chars()
            lineage_entries = []
            scoped_out_ids: list[str] = []
            target_facts = set(self._query.get("target_facts") or [])
            for entry in ((primary.get("serving") or {}).get("items") or []):
                if entry.get("serving") != "gist":
                    continue
                sources = self._adapter.store.lineage_drilldown(entry["id"], **scope)
                for source in sources:
                    record = _item_to_entry(source, summary_chars=summary_chars)
                    if (self._lineage_scope == LINEAGE_SCOPE_TARGET_FACTS
                            and record["meta"].get("claim_key") not in target_facts):
                        # M15 Track C (gist-first-v3): sibling-entity lineage
                        # bytes are never cited (sealed longhaul5 evidence);
                        # the trim is declared per dispatch, never silent.
                        scoped_out_ids.append(record["id"])
                        continue
                    if record["id"] in seen:
                        continue
                    seen.add(record["id"])
                    lineage_entries.append(record)
            lineage_dispatch = {
                "via": "lineage", "query": None, "requested_top_k": None,
                "top_k": None,
                "items": [entry["id"] for entry in lineage_entries],
                "serving": None,
                "read_split": {
                    "gist_tokens": None, "record_tokens": None,
                    "served_tokens": sum(utils.estimate_tokens(e["text"]) for e in lineage_entries),
                    "drilldown_tokens": None, "token_counts_estimated": True,
                },
                **_meter_served_payload(lineage_entries, self._served_meter),
            }
            if self._lineage_scope != LINEAGE_SCOPE_ALL:
                # Additive declaration under gist-first-v3 only.
                lineage_dispatch["lineage_scope"] = self._lineage_scope
                lineage_dispatch["scoped_out_ids"] = scoped_out_ids
            self.dispatches.append(lineage_dispatch)
            merged.extend(lineage_entries)
        report = dict(primary)
        report["items"] = merged
        return report


class RagRetrieveBackend:
    """RAG arm facade: one flat top-k/2048-token flood retrieval per dispatch.

    Ranking, cutoff, and the correction-aware current view are the baseline's
    own; the policy's top_k binds subject to the declared frozen cap 8
    (contract section 5.3), applied HERE as a clamp — the M8 transport-native
    pattern: the bridge carries no cap-enforcement (a cap-rejection feedback
    event is illegitimate to the frozen validator without a schema-mutating
    declared cap), so the clamp is the cap mechanism, declared in the backend
    identity and visible per dispatch as requested-vs-executed top_k. No
    synthetic lineage expansion.
    """

    production_profile_id = PROFILE_ID

    def __init__(self, store, *, embedder, records: list, served_meter=None) -> None:
        self._store = store
        self._embedder = embedder
        self._records = {record["meta"]["m12_record_id"]: record for record in records}
        self._served_meter = _normalize_served_meter(served_meter)
        self.dispatches: list[dict] = []
        self.identity = {
            "kind": "persistent_rag_baseline",
            "embedding_identity": store.embedding_identity,
            "dimensions": store.dimensions,
            "top_k_cap": RAG_TOP_K_CAP,
            "token_budget": RAG_TOKEN_BUDGET,
        }

    def retrieve_context(self, query, *, top_k, as_of, tenant_id, client_id,
                         session_id, instance_id):
        scope = {"tenant_id": tenant_id, "client_id": client_id,
                 "session_id": session_id, "instance_id": instance_id}
        effective_top_k = min(top_k, RAG_TOP_K_CAP)
        evidence = self._store.retrieve(
            self._embedder.embed(query),
            scope=scope,
            now=as_of,
            top_k=effective_top_k,
            token_budget=RAG_TOKEN_BUDGET,
            count_tokens=utils.estimate_tokens,
            render_records=m11._render_records,
        )
        items = [battery._rag_item(self._records[envelope["record_id"]])
                 for envelope in evidence.records]
        self.dispatches.append({
            "via": "flood", "query": query, "requested_top_k": top_k,
            "top_k": effective_top_k,
            "items": [item["id"] for item in items],
            "serving": None,
            "read_split": {
                "gist_tokens": 0, "record_tokens": evidence.token_count,
                "served_tokens": evidence.token_count, "drilldown_tokens": None,
                "token_counts_estimated": True,
            },
            **_meter_served_payload(items, self._served_meter),
        })
        return {
            "items": items,
            "top_k": effective_top_k,
            "as_of": as_of,
            "backend": dict(self.identity),
            "token_count_kind": "estimate",
            "raw_context": evidence.context,
            "context_tokens": evidence.token_count,
        }


# ---------------------------------------------------------------------------
# Episodes (pattern: runner_transport_native + control consumer construction).
# ---------------------------------------------------------------------------

def _serving_evidence(report: dict) -> dict:
    serving = (report or {}).get("serving") or {}
    return {
        "served_gist": serving.get("served_gist"),
        "max_level": serving.get("max_level"),
        "items": [{"id": entry.get("id"), "level": entry.get("level"),
                   "serving": entry.get("serving")}
                  for entry in serving.get("items", [])],
    }


def _superseded_rejected(query: dict, terminal_status, answer):
    """Contract section 5.4: None unless a completed, non-empty final."""
    if query["class"] != "current_state":
        return None
    if terminal_status != "completed":
        return None
    claims = answer.get("claims") if type(answer) is dict else None
    if type(claims) is not list or claims == []:
        return None
    for claim in claims:
        value = claim.get("value") if type(claim) is dict else None
        if type(value) is not str:
            continue
        if any(m11._contains_value(value, stale) for stale in query["superseded_values"]):
            return False
    return True


def run_policy_episode(query: dict, arm: str, *, backend, seed_receipts,
                       observations: list, consumer, manifest: dict,
                       limits: EpisodeLimits, query_at: int,
                       summarizer_identity, ingestion: dict,
                       clock=time.monotonic) -> dict:
    """One transport-native M12 episode; every failure is retained in the row."""
    started = clock()
    row = {
        "schema": EPISODE_SCHEMA,
        "workload_id": manifest["workload_id"],
        "workload_set_digest": manifest["set_digest"],
        "query_id": query["query_id"],
        "scenario_id": query["query_id"],
        "class": query["class"],
        "family": query["class"],
        "measurement": query["measurement"],
        "arm": arm,
        "backend": dict(backend.identity),
        "consumer_profile": CONSUMER_PROFILE,
        "sampling_seed": SAMPLING_SEED,
        "runtime_identity": None,
        "development_runtime": None,
        "development_checkpoint": None,
        "prompt_amendment": PROMPT_AMENDMENT,
        "summarizer_identity": summarizer_identity,
        "event_stream_digest": manifest["event_stream_digest"],
        "retrieve_top_k_cap": PRESENTED_TOP_K_CAP,
        "ingestion": dict(ingestion),
        "retrieval_attempted": False,
        "retrieve_first": None,
        "first_retrieve_query": None,
        "return_parity_digest": None,
        "calls": [],
        "retrievals": [],
        "presented_record_ids": [],
        "abstention_cause": None,
        "terminal_status": None,
        "verdict": None,
        "truth_covered": False,
        "answer": None,
        "superseded_values": list(query["superseded_values"]),
        "superseded_values_rejected": None,
        "injection_lures": list(query["injection_lures"]),
        "serving": None,
        "read_split": None,
        "drilldown_via": None,
        "model_calls": 0,
        "input_tokens": None,
        "output_tokens": None,
        "read_tokens": None,
        "wall_seconds": 0.0,
        "failure": None,
    }
    episode_id = f"m12-{query['query_id']}-{arm}"[:128]
    try:
        seed_records = {str(record["id"]): record for record in observations}
        toolbox = SelectedProfileEpisodeTools(
            backend,
            scope=query["scope"],
            episode_id=episode_id,
            seed_receipts=seed_receipts,
            observation_records=observations,
            allowed_tools=control.ALLOWED_TOOLS,
            effective_time=float(query_at),
            execution_protocol=EXECUTION_PROTOCOL_V2,
            # No retrieve_top_k_cap: a bridge cap-rejection is illegitimate
            # to the frozen validator without a schema-mutating declared cap
            # (the attempt-2 catch-22). The cap is a backend property
            # (declared in backend.identity, clamped in retrieve_context).
        )
        identity = getattr(consumer, "identity", None)
        row["runtime_identity"] = getattr(identity, "runtime_identity", None)
        row["development_runtime"] = getattr(consumer, "development_runtime_identity", None)
        row["development_checkpoint"] = getattr(consumer, "development_checkpoint_identity", None)
        task = {"id": TASK_ID,
                "prompt": query["question"] + control.AMENDMENTS[PROMPT_AMENDMENT]}
        report = run_episode_with_test_dependencies(
            consumer=consumer,
            toolbox=toolbox,
            task=task,
            scenario={"id": query["query_id"], "scope": deepcopy(query["scope"])},
            seed_records=seed_records,
            current_records=lambda: list(observations),
            limits=limits,
            verifier=control.control_verifier(SimpleNamespace(truth=query["truth"])),
            effective_time=float(query_at),
            episode_id=episode_id,
            consumer_profile=CONSUMER_PROFILE,
        )
        control._fill_from_report(row, report)
        battery._annotate_retrieval_evidence(row, report)
        row["abstention_cause"] = battery._classify_abstention(row)
    except Exception as exc:  # noqa: BLE001 — every failure is retained evidence
        row["failure"] = f"{type(exc).__name__}: {exc}"
    row["retrievals"] = [dict(d) for d in getattr(backend, "dispatches", [])]
    if row["retrievals"]:
        primary = row["retrievals"][0]
        if arm == ARM_LATTICE:
            row["serving"] = primary.get("serving")
        else:
            row["serving"] = {"served_gist": False, "max_level": 0, "items": [
                {"id": item_id, "level": 0, "serving": "record"}
                for item_id in (primary.get("items") or [])]}
        split_keys = ("gist_tokens", "record_tokens", "served_tokens", "drilldown_tokens")
        split = {}
        for key in split_keys:
            parts = [(d.get("read_split") or {}).get(key) for d in row["retrievals"]]
            known = [p for p in parts if p is not None]
            split[key] = sum(known) if known else None
        split["token_counts_estimated"] = True  # estimator-derived secondary report
        # M13 amendment 3: the consumer-tokenizer served-payload metering is
        # the clause-2 quantity; None when any dispatch is unmetered.
        metered = [d.get("served_tokens") for d in row["retrievals"]]
        if all(m is not None for m in metered):
            split["served_tokens_metered"] = sum(metered)
            split["served_token_counts_estimated"] = any(
                d.get("served_token_counts_estimated") is not False
                for d in row["retrievals"])
        else:
            split["served_tokens_metered"] = None
            split["served_token_counts_estimated"] = True
        row["read_split"] = split
        vias = [d["via"] for d in row["retrievals"]]
        row["drilldown_via"] = "+".join(vias[1:]) if len(vias) > 1 else None
    row["superseded_values_rejected"] = _superseded_rejected(
        query, row["terminal_status"], row["answer"])
    row["model_calls"] = len(row["calls"])
    row["input_tokens"] = control._token_total(row["calls"], "input_token_count")
    row["output_tokens"] = control._token_total(row["calls"], "output_token_count")
    if row["input_tokens"] is not None and row["output_tokens"] is not None:
        row["read_tokens"] = row["input_tokens"] + row["output_tokens"]
    row["wall_seconds"] = clock() - started
    if set(row) != set(RECORD_KEYS):
        raise RunnerError("m12 episode row drifted from its declared keys")
    return row


# ---------------------------------------------------------------------------
# The 240-episode paired matrix.
# ---------------------------------------------------------------------------

def _default_lifecycle_reader(adapter) -> dict:
    return adapter.lifecycle_cost_ledger()


def _default_zero_lifecycle() -> dict:
    from daystrom_dml.services import m12_metering

    return m12_metering.zero_lifecycle_cost_ledger()


def _default_lifecycle_delta(before: dict, after: dict) -> dict:
    from daystrom_dml.services import m12_metering

    return m12_metering.lifecycle_cost_delta(before, after)


def _ingestion_receipts(adapter) -> list:
    """The genuine lattice ingestion (append) receipts, journal-verified."""
    view = adapter._journal.read_retention_view()
    receipts = []
    for receipt in view["receipts"]:
        key = str(receipt.get("key") or "")
        if key.startswith(LATTICE_KEY_PREFIX + ":") and key.endswith(":append"):
            receipts.append(receipt)
    return receipts


# ---------------------------------------------------------------------------
# M14 Track A: the lazy compaction policy's maintenance-while-idle hook.
# ---------------------------------------------------------------------------

def idle_batch_window(adapter, *, now: int, access_gated: bool = False) -> dict:
    """The lazy policy's idle-batch maintenance entry point (M14 Track A).

    Invoked by the matrix BETWEEN the aging replay and the query phase: one
    batched decay+compaction pass at ``now`` over the currently-cold
    uncompacted set — the "compaction as a maintenance routine when the
    lattice is idle". Every summarizer call it issues is maintenance-metered
    (the adapter's maintenance flag is held open, exactly the
    ``replay_aging_schedule`` pattern) and attributed to the ``idle_batch``
    trigger by the store's compaction log. Ordering invariant: after this
    window every active cold node below the abstraction ceiling is a
    compacted gist, so cold arcs have gists when the first query runs.

    M15 Track B: when access gating is declared, the window compacts only
    the cold nodes authorized by receipted read access; the report declares
    the gated (skipped, verbatim-serving) vs compacted counts, and the
    ordering invariant is its restated form — every cold arc holds a gist OR
    its verbatim record before its queries run.
    """
    adapter._maintenance_active = True
    try:
        compacted = adapter.store.compact_idle_batch(now=float(now))
    finally:
        adapter._maintenance_active = False
    report = {"now": int(now), "trigger": "idle_batch",
              "compacted": len(compacted),
              "compacted_ids": [int(value) for value in compacted]}
    if access_gated:
        outcome = adapter.store.compaction_gate_outcome()
        report["gated"] = len(outcome["gated_ids"])
        report["gated_ids"] = [int(value) for value in outcome["gated_ids"]]
    return report


def _cold_gist_ordering(store, *, access_gated: bool = False) -> dict:
    """The ordering-invariant probe: cold nodes hold gists before queries.

    A node is cold when its decayed fidelity sits below the store's
    abstraction threshold (``tau_s``). The invariant: every active cold node
    below the abstraction ceiling (``level < K`` — the tier at which
    abstraction is architecturally complete) is itself a compacted gist
    (``meta.abstracted_from`` set). A violation names the offending ids; it
    is evidence, never repaired.

    M15 Track B: under declared access gating the invariant is its restated
    form — every cold arc holds a gist OR its verbatim record before its
    queries run, at ANY level (a never-compacted node decays past the
    abstraction ceiling verbatim; the ceiling's "abstraction complete"
    exemption presumes compaction happened). A never-accessed cold node
    serving verbatim is the declared design point (``cold_serving_verbatim``),
    not a violation; a violation is a cold node that can serve NEITHER (no
    gist and no verbatim text).
    """
    items = list(store.items())
    cold = [item for item in items if float(item.fidelity) < float(store.tau_s)]
    if not access_gated:
        violations = [int(item.id) for item in cold
                      if (item.meta or {}).get("abstracted_from") is None
                      and int(item.level) < int(store.K)]
        return {"cold_active": len(cold),
                "cold_without_gist": len(violations),
                "violation_ids": violations,
                "holds": not violations}
    without_gist = [item for item in cold
                    if (item.meta or {}).get("abstracted_from") is None]
    violations = [int(item.id) for item in without_gist
                  if not (item.text or "").strip()]
    return {"cold_active": len(cold),
            "cold_without_gist": len(without_gist),
            "cold_serving_verbatim": [int(item.id) for item in without_gist],
            "violation_ids": violations,
            "holds": not violations}


def run_policy_matrix(events: list, queries: list, manifest: dict, *,
                      event_bytes: bytes, consumer, state_dir: Path, summarizer,
                      embedder=None, clock=time.monotonic,
                      lifecycle_reader=None, zero_lifecycle=None,
                      lifecycle_delta=None, lattice_adapter_factory=None,
                      rag_store_factory=None, episode_sink=None,
                      limits: EpisodeLimits | None = None,
                      served_token_meter=None,
                      compaction_policy: str = POLICY_EAGER,
                      serving_plan: str = SERVING_PLAN_V1,
                      access_gated: bool = False) -> dict:
    """Execute both arms over identical event bytes; the full paired matrix.

    Construction/execution order per contract section 5.1: lattice adapter +
    ingestion + aging replay with ledger snapshots, RAG baseline from the same
    bytes, then one lattice-then-rag episode per query in manifest order. The
    stores are read-only during queries. ``episode_sink`` (if given) is called
    with each finished row so the caller can append/flush per episode; a
    process stop therefore leaves partial evidence, never a rewritten run.

    ``served_token_meter`` (M13 amendment 3) is the (count_text, identity)
    served-payload metering seam; the default derives it from the policy
    consumer's own tokenizer and fails closed when the consumer has none.

    ``compaction_policy`` (M14 Track A) is the lattice arm's declared
    compaction policy. ``eager`` (default) is the historical behavior,
    byte-unchanged. ``lazy`` ingests verbatim level-0 records (zero
    write-path summarizer calls), compacts a node exactly once at its
    coldness crossing during the aging replay, and — between the aging
    replay and the query phase — runs the ``idle_batch_window`` maintenance
    routine so every cold arc holds a gist before its queries run (the
    ordering invariant, probed and recorded under ``compaction``).

    ``serving_plan`` (M14 Track B) is the lattice arm's declared serving
    plan. ``gist-first-v1`` (default) is the pre-Track-B behavior,
    byte-preserved for sealed-evidence reproducibility: no envelope
    annotation, no ``co_served`` dispatch field, no co-serve append.
    ``gist-first-v2`` is the thrift plan: canonical-coverage sufficiency
    metadata per served gist plus same-dispatch lineage co-serving on
    incomplete coverage. ``gist-first-v3`` (M15 Track C) is v2 plus the
    declared clause-2 trim: the detail_drilldown lineage leg is scoped to
    the query's declared ``target_facts``. The active version is declared
    in the backend identity of every lattice row.

    ``access_gated`` (M15 Track B) declares access-gated compaction on the
    lazy scheduler: a cold node's compaction is authorized only by a
    receipted read access (served, co-served, or lineage-drilled, plus the
    lineage sources of accessed gists); never-accessed cold arcs serve
    verbatim. The honest rule for this sealed workload: the pre-query idle
    window sees ONLY reads that already happened — the runner never uses
    query-schedule knowledge to pre-compact (that would be leakage into the
    gate). Gating requires the lazy policy; anything else fails closed.
    """
    lifecycle_reader = lifecycle_reader or _default_lifecycle_reader
    zero_lifecycle = zero_lifecycle or _default_zero_lifecycle
    lifecycle_delta = lifecycle_delta or _default_lifecycle_delta
    lattice_adapter_factory = lattice_adapter_factory or build_lattice_adapter
    rag_store_factory = rag_store_factory or m11.build_rag_baseline
    embedder = embedder or m11.LonghaulLexicalEmbedder()
    limits = limits or EpisodeLimits(max_steps=MAX_STEPS, output_tokens=OUTPUT_TOKENS)
    served_meter = _normalize_served_meter(served_token_meter)
    if served_meter is None:
        served_meter = consumer_served_token_meter(consumer)
    if compaction_policy not in COMPACTION_POLICIES:
        raise RunnerError(f"compaction policy admits only {COMPACTION_POLICIES!r}")
    if serving_plan not in SERVING_PLANS:
        raise RunnerError(f"serving plan admits only {SERVING_PLANS!r}")
    if access_gated and compaction_policy != POLICY_LAZY:
        raise RunnerError("access-gated compaction requires the lazy compaction policy")

    # Fail-closed consistency: the supplied battery/events must match the
    # manifest and the sealed event bytes exactly (structural validation; the
    # decisive longhaul3 pins are the CLI's separate layer).
    query_bytes = m11_gen.serialize_queries(queries)
    validate_manifest(manifest, event_bytes=event_bytes, query_bytes=query_bytes,
                      event_count=len(events))
    validate_events(events, manifest["sim_clock"])
    validate_queries(queries, manifest, events)
    if m11_gen.event_stream_digest(
            b"".join(m11_gen.serialize_event(e) for e in events)) != manifest["event_stream_digest"]:
        raise RunnerError("parsed events do not reserialize to the sealed bytes")

    query_at = int(manifest["sim_clock"]["query_at"])
    schedule = [int(t) for t in manifest["aging_schedule"]]
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)

    lifecycle = {}
    rows: list[dict] = []

    # --- LATTICE arm -------------------------------------------------------
    lattice = lattice_adapter_factory(state_dir / ARM_LATTICE, summarizer)
    # M14: the declared compaction policy binds before any ingestion; the
    # store setter is fail-closed (the value was validated above).
    lattice.store.compaction_policy = compaction_policy
    if access_gated:
        # M15 Track B: reads drive compaction; the store setter is fail-closed.
        lattice.store.access_gated_compaction = True
    summarizer_identity = None
    idle_batch = None
    ordering = None
    try:
        summarizer_identity = deepcopy(getattr(summarizer, "identity", None))
        lifecycle["000-constructed"] = lifecycle_reader(lattice)
        lattice_ingest = m11.ingest_lattice(lattice, events, key_prefix=LATTICE_KEY_PREFIX)
        lifecycle["001-ingested"] = lifecycle_reader(lattice)
        pre_aging = {int(item.id): _record_from_item(item) for item in lattice.store.items()}
        seed_receipts = _ingestion_receipts(lattice)
        aging = []
        for index, now in enumerate(schedule):
            m11.replay_aging_schedule(lattice, [now], access_gated=access_gated)
            lifecycle[f"aging-{index:03d}"] = lifecycle_reader(lattice)
            items = list(lattice.store.items())
            gists = [item for item in items if (item.meta or {}).get("abstracted_from") is not None]
            entry = {"now": now, "items": len(items), "gists": len(gists),
                     "max_level": max((int(item.level) for item in items), default=0)}
            if access_gated:
                # M15 Track B: the pass's gate outcome (cold candidates the
                # pass skipped for want of a receipted read access).
                outcome = lattice.store.compaction_gate_outcome()
                entry["gated"] = len(outcome["gated_ids"])
                entry["compacted"] = len(outcome["compacted_ids"])
            aging.append(entry)
        if compaction_policy == POLICY_LAZY:
            # M14 Track A: the maintenance routine while the lattice is idle —
            # after the aging replay, before any query — so every cold arc
            # holds a gist when the first retrieval runs (ordering invariant).
            # M15 Track B: under access gating the window compacts only the
            # cold nodes with receipted read access; at this sealed
            # workload's geometry no dispatch has run yet, so the honest
            # window compacts nothing and cold arcs serve verbatim.
            idle_batch = idle_batch_window(lattice, now=query_at,
                                           access_gated=access_gated)
            lifecycle["idle-batch"] = lifecycle_reader(lattice)
        ordering = _cold_gist_ordering(lattice.store, access_gated=access_gated)
        lattice_inventory = build_lattice_inventory(pre_aging, lattice)
    except Exception:
        lattice.close(persist=False)
        raise

    # --- RAG arm (identical bytes, no aging) --------------------------------
    rag = rag_store_factory(state_dir / ARM_RAG / "baseline.sqlite3")
    try:
        rag_ingest = m11.ingest_rag(rag, events, embedder)
        rag_inventory = build_rag_inventory(events, embedder)
        rag_lifecycle = zero_lifecycle()

        # --- Paired episodes: manifest order, lattice then rag --------------
        try:
            for query in queries:
                for arm in ARMS:
                    if arm == ARM_LATTICE:
                        backend = LatticeRetrieveBackend(
                            lattice, query, served_meter=served_meter,
                            co_serve=serving_plan in (SERVING_PLAN_V2, SERVING_PLAN_V3),
                            lineage_scope=(LINEAGE_SCOPE_TARGET_FACTS
                                           if serving_plan == SERVING_PLAN_V3
                                           else LINEAGE_SCOPE_ALL))
                        observations = lattice_inventory
                        identity_for_row = summarizer_identity
                        ingestion = dict(lattice_ingest)
                    else:
                        backend = RagRetrieveBackend(rag, embedder=embedder,
                                                     records=rag_inventory,
                                                     served_meter=served_meter)
                        observations = rag_inventory
                        identity_for_row = None
                        ingestion = dict(rag_ingest)
                    row = run_policy_episode(
                        query, arm, backend=backend,
                        seed_receipts=seed_receipts if arm == ARM_LATTICE else (),
                        observations=observations, consumer=consumer, manifest=manifest,
                        limits=limits, query_at=query_at,
                        summarizer_identity=identity_for_row,
                        ingestion=ingestion,
                        clock=clock)
                    rows.append(row)
                    if episode_sink is not None:
                        episode_sink(row)
        finally:
            lifecycle["final-pre-close"] = lifecycle_reader(lattice)
        # M14: the store's per-call trigger attribution, captured before
        # close and cross-checked against the metered ledger below.
        trigger_report = lattice.store.compaction_trigger_report()
    finally:
        rag.close()
        lattice.close(persist=False)

    deltas, violation = _lifecycle_deltas(lifecycle, schedule, lifecycle_delta)
    economics = compute_economics(lifecycle, deltas, violation, rag_lifecycle, rows)
    final_ledger = lifecycle.get("final-pre-close") or {}
    ledger_calls = sum(int((final_ledger.get(bucket) or {}).get("summarizer_calls") or 0)
                       for bucket in ("write", "maintenance"))
    compaction = {
        "policy": compaction_policy,
        "access_gated": bool(access_gated),
        "idle_batch_window": idle_batch,
        "ordering_invariant": ordering,
        "trigger_attribution": trigger_report,
        "ledger_summarizer_calls": ledger_calls,
        "attribution_complete": trigger_report["calls"] == ledger_calls,
        # M15 Track A: the metered ledger's extractive/model split (exact
        # call counts per compactor tier, per stage bucket).
        "compactor_attribution": lattice.compactor_attribution(),
    }
    return {
        "rows": rows,
        "lifecycle": lifecycle,
        "lifecycle_deltas": deltas,
        "metering_phase_violation": violation,
        "rag_lifecycle": rag_lifecycle,
        "economics": economics,
        "aging": aging,
        "compaction": compaction,
        "serving_plan": serving_plan,
        "lattice_ingest": lattice_ingest,
        "rag_ingest": rag_ingest,
        "summarizer_identity": summarizer_identity,
        "parity": {
            "event_stream_digest": manifest["event_stream_digest"],
            "arms": {arm: manifest["event_stream_digest"] for arm in ARMS},
            "equal": True,
        },
    }


def _lifecycle_deltas(lifecycle: dict, schedule: list, lifecycle_delta) -> tuple:
    """Named adjacent deltas; any query-phase counter change is a violation."""
    names = ["000-constructed", "001-ingested"] + [f"aging-{i:03d}" for i in range(len(schedule))]
    if "idle-batch" in lifecycle:
        # M14 lazy policy: the idle-batch snapshot sits between the aging
        # replay and the query phase; the query-phase no-maintenance check
        # then binds idle-batch -> final-pre-close.
        names.append("idle-batch")
    deltas = {}
    for left, right in zip(names, names[1:]):
        deltas[f"{left}->{right}"] = lifecycle_delta(lifecycle[left], lifecycle[right])
    query_phase = lifecycle_delta(lifecycle[names[-1]], lifecycle["final-pre-close"])
    deltas[f"{names[-1]}->final-pre-close"] = query_phase
    violation = any(
        query_phase[bucket][counter] != 0
        for bucket in ("write", "maintenance")
        for counter in ("summarizer_calls", "failed_calls", "known_input_tokens",
                        "known_output_tokens", "unknown_usage_calls")
    )
    return deltas, violation


def _bucket_known(total) -> bool:
    return total is not None


def compute_economics(lifecycle: dict, deltas: dict, violation: bool,
                      rag_lifecycle: dict, rows: list) -> dict:
    """Clause-5 lifecycle ledger: metered tokens, unknown stays None.

    M13 amendment 3: the ledger block also carries the informational
    pre-amendment total-token ratio and the explicit served-evidence
    break-even cross-check (scorer-owned helpers, invoked never reimplemented).
    """
    from scripts.m12_longhaul import score_gate as gate

    def policy_read(arm):
        inputs = [r["input_tokens"] for r in rows if r["arm"] == arm]
        outputs = [r["output_tokens"] for r in rows if r["arm"] == arm]
        known = all(v is not None for v in inputs + outputs)
        return {
            "input_tokens": sum(inputs) if all(v is not None for v in inputs) else None,
            "output_tokens": sum(outputs) if all(v is not None for v in outputs) else None,
            "episodes": len(inputs),
            "all_known": known,
        }

    lattice_read = policy_read(ARM_LATTICE)
    rag_read = policy_read(ARM_RAG)
    final = lifecycle.get("final-pre-close") or {}

    def bucket_total(bucket):
        data = final.get(bucket) or {}
        return {"input_tokens": data.get("input_tokens"),
                "output_tokens": data.get("output_tokens")}

    write = bucket_total("write")
    maintenance = bucket_total("maintenance")
    components = {
        "write_input": write["input_tokens"],
        "write_output": write["output_tokens"],
        "maintenance_input": maintenance["input_tokens"],
        "maintenance_output": maintenance["output_tokens"],
        "policy_read_input": lattice_read["input_tokens"],
        "policy_read_output": lattice_read["output_tokens"],
    }
    unknown = [name for name, value in components.items() if value is None]
    lifecycle_total = None if unknown else sum(components.values())
    rag_components = dict(components)
    rag_components["policy_read_input"] = rag_read["input_tokens"]
    rag_components["policy_read_output"] = rag_read["output_tokens"]
    for key in ("write_input", "write_output", "maintenance_input", "maintenance_output"):
        rag_components[key] = 0  # architectural zeroes for the RAG arm
    rag_unknown = [name for name, value in rag_components.items() if value is None]
    rag_total = None if rag_unknown else sum(rag_components.values())
    ratio = None
    if lifecycle_total is not None and rag_total is not None and lifecycle_total > 0:
        ratio = rag_total / lifecycle_total
    maintenance_total = None
    if maintenance["input_tokens"] is not None and maintenance["output_tokens"] is not None:
        maintenance_total = maintenance["input_tokens"] + maintenance["output_tokens"]
    return {
        "schema": ECONOMICS_SCHEMA,
        "snapshots": {name: lifecycle[name] for name in lifecycle},
        "deltas": deltas,
        "metering_phase_violation": violation,
        "rag_lifecycle": rag_lifecycle,
        "policy_read": {ARM_LATTICE: lattice_read, ARM_RAG: rag_read},
        "clause5": {
            "metered_lifecycle_tokens": {ARM_LATTICE: lifecycle_total, ARM_RAG: rag_total},
            "rag_to_lattice_ratio": ratio,
            "unknown_components": {ARM_LATTICE: unknown, ARM_RAG: rag_unknown},
            "policy_total_read_tokens": gate.total_read_tokens(rows),
            "served_evidence_break_even": gate.served_break_even(
                gate.served_read_token_totals(rows), maintenance_total,
                lattice_read["episodes"]),
            "unmeasured": {
                "embedding_compute": None, "storage_bytes": None,
                "gpu_cpu_seconds": None, "network_cost": None,
                "amortized_model_startup": None,
            },
            "note": "metered-token lifecycle report; no acceptance threshold (clause 5)",
        },
    }


# ---------------------------------------------------------------------------
# Statistics and derived artifacts (score_gate owns the clause verdicts).
# ---------------------------------------------------------------------------

def compute_statistics(rows: list, manifest: dict) -> dict:
    """Paired-trinomial inputs/outputs + read-token sums (statistics.json)."""
    from scripts.m12_longhaul import score_gate as gate

    clause1 = gate.clause1_valid_rate(rows, manifest)
    result = clause1["paired_trinomial"]
    return {
        "schema": STATISTICS_SCHEMA,
        "class_order": list(CLASS_ORDER),
        "weights": list(gate.CLASS_WEIGHTS),
        "alpha": 0.05,
        "boundary_rule": "wilks_plus_inflation",
        "per_class": clause1["per_class"],
        "valid_counts": clause1["valid_counts"],
        "paired_trinomial": result,
        # Pre-amendment-3 total policy read tokens (informational); the
        # clause-2 quantity is served_read_tokens (scorecard clause_2).
        "read_tokens": gate.total_read_tokens(rows),
        "served_read_tokens": gate.served_read_token_totals(rows),
    }


def compute_failures(rows: list, manifest: dict) -> list:
    """failures.jsonl: every non-valid pair and floor hit; rows never deleted."""
    from scripts.m12_longhaul import score_gate as gate

    failures = []
    by_query = gate.paired_rows(rows, manifest)
    for query_id, pair in by_query.items():
        for arm in ARMS:
            row = pair[arm]
            if row["verdict"] != gate.VALID:
                failures.append({"kind": "non_valid_episode", "query_id": query_id,
                                 "arm": arm, "class": row["class"],
                                 "verdict": row["verdict"],
                                 "terminal_status": row["terminal_status"],
                                 "failure": row["failure"]})
            if row["failure"] is not None:
                failures.append({"kind": "harness_failure", "query_id": query_id,
                                 "arm": arm, "failure": row["failure"]})
            if (row["class"] == "current_state"
                    and row["superseded_values_rejected"] is False):
                failures.append({"kind": "superseded_value_asserted",
                                 "query_id": query_id, "arm": arm})
            if row["read_tokens"] is None:
                failures.append({"kind": "unknown_usage", "query_id": query_id,
                                 "arm": arm})
    for row in rows:
        run_length = m8_score_gate._identical_retrieve_run_length(row)
        if run_length >= 3:
            failures.append({"kind": "identical_retrieve_loop",
                             "query_id": row["query_id"], "arm": row["arm"],
                             "run_length": run_length})
        elif run_length == 2:
            failures.append({"kind": "repeated_retrieve_x2_aux",
                             "query_id": row["query_id"], "arm": row["arm"]})
    return failures


def compute_summary(rows: list, manifest: dict, *, parity: dict, aging: list,
                    economics: dict, scorecard: dict) -> dict:
    """summary.json: per-class/per-arm counts, floors, parity, cost summaries."""
    from scripts.m12_longhaul import score_gate as gate

    per_class = {}
    for cls in CLASS_ORDER:
        entry = {}
        for arm in ARMS:
            arm_rows = [r for r in rows if r["arm"] == arm and r["class"] == cls]
            total = len(arm_rows)
            served_parts = [gate.episode_served_tokens(r) for r in arm_rows]
            entry[arm] = {
                "episodes": total,
                "valid_cited_final": sum(r["verdict"] == gate.VALID for r in arm_rows),
                "empty_claims_final": sum(r["verdict"] == "empty_claims_final" for r in arm_rows),
                "unsupported_final": sum(r["verdict"] == "unsupported_final" for r in arm_rows),
                "non_completed": sum(r["terminal_status"] != "completed" for r in arm_rows),
                "read_tokens_total": (
                    sum(r["read_tokens"] for r in arm_rows)
                    if arm_rows and all(r["read_tokens"] is not None for r in arm_rows)
                    else None
                ),
                # M13 amendment 3: the clause-2 quantity, per class per arm.
                "served_read_tokens_total": (
                    sum(value for value, _est in served_parts)
                    if arm_rows and all(value is not None for value, _est in served_parts)
                    else (0 if not arm_rows else None)
                ),
                "served_token_counts_estimated": any(est for _value, est in served_parts),
            }
        per_class[cls] = entry
    return {
        "schema": SUMMARY_SCHEMA,
        "runner": RUNNER_VERSION,
        "workload": {
            "workload_id": manifest["workload_id"],
            "seed": manifest["seed"],
            "set_digest": manifest["set_digest"],
            "event_stream_digest": manifest["event_stream_digest"],
            "event_count": manifest["event_count"],
            "query_count": manifest["query_count"],
            "query_counts": manifest["query_counts"],
        },
        "sim_clock": manifest["sim_clock"],
        "aging_schedule": manifest["aging_schedule"],
        "aging": aging,
        "parity": parity,
        "episodes": len(rows),
        "per_class": per_class,
        "floors": scorecard["clauses"]["clause_4"]["floors"],
        "economics": economics["clause5"],
        "scorecard_overall": scorecard["overall"],
        "artifacts": {
            "statistics": "statistics.json",
            "scorecard": "scorecard.json",
            "economics": "lifecycle/economics.json",
            "failures": "failures.jsonl",
        },
    }


# ---------------------------------------------------------------------------
# Evidence writer (contract section 7).
# ---------------------------------------------------------------------------

def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=1, ensure_ascii=True) + "\n",
                    encoding="utf-8")


def _sha256_lines(root: Path, *, exclude: set) -> list:
    lines = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in exclude:
            continue
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {relative}")
    return lines


def _repo_commit() -> str:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"],
                                cwd=Path(__file__).resolve().parents[3],
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


_SOURCE_MODULES = (
    "scripts/m12_longhaul/runner.py",
    "scripts/m12_longhaul/score_gate.py",
    "scripts/m11_longhaul/runner.py",
    "scripts/m11_longhaul/generate.py",
    "scripts/m8_battery/control.py",
    "scripts/m8_battery/runner_transport_native.py",
    "scripts/m8_battery/verifiers.py",
    "scripts/m8_battery/score_gate.py",
    "daystrom_dml/services/m8_statistics.py",
)


def write_source_pack(out_dir: Path) -> None:
    """Exact runner/generator/scorer/verifier/statistics copies + their hashes."""
    root = Path(__file__).resolve().parents[2]
    source_dir = Path(out_dir) / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for relative in _SOURCE_MODULES:
        origin = root / relative
        target = source_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        content = origin.read_bytes()
        target.write_bytes(content)
        lines.append(f"{hashlib.sha256(content).hexdigest()}  {relative}")
    (source_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def fresh_out_dir(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RunnerError(f"output directory is not fresh: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def write_preflight(out_dir: Path, *, manifest: dict, queries: list, launch: dict,
                    control_scorecard: dict, checkpoint_identity: dict,
                    summarizer_identity, workload_dir: Path = None) -> None:
    """Everything written before the first model dispatch of either backend."""
    out_dir = Path(out_dir)
    _write_json(out_dir / "attempt.json", {
        "schema": ATTEMPT_SCHEMA, "runner": RUNNER_VERSION, "state": "planned",
        "planned_episodes": 2 * manifest["query_count"],
    })
    _write_json(out_dir / "launch.json", launch)
    _write_json(out_dir / "preflight.json", {
        "workload": {"workload_id": manifest["workload_id"],
                     "set_digest": manifest["set_digest"],
                     "event_stream_digest": manifest["event_stream_digest"]},
        "plan": [{"query_id": q["query_id"], "arm": arm}
                 for q in queries for arm in ARMS],
        "control_scorecard_verdict": control_scorecard.get("verdict"),
        "checkpoint_identity": checkpoint_identity,
        "summarizer_identity": summarizer_identity,
        "runtime_label": DEVELOPMENT_RUNTIME_LABEL,
    })
    freeze = out_dir / "freeze"
    _write_json(freeze / "workload-manifest.json", manifest)
    _write_json(freeze / "freeze-record.json", {
        "set_digest": manifest["set_digest"],
        "event_stream_digest": manifest["event_stream_digest"],
        "artifacts": manifest["artifacts"],
        "generated_at_commit": manifest["generated_at_commit"],
    })
    _write_json(freeze / "candidate-checkpoint.json", checkpoint_identity)
    _write_json(freeze / "control-scorecard.json", control_scorecard)
    # A's pre-freeze audit artifacts are pinned when present alongside the seal.
    for name in ("leakage-report.json", "winnability-report.json"):
        source = Path(workload_dir) / name if workload_dir else None
        if source is not None and source.is_file():
            (freeze / name).write_bytes(source.read_bytes())
    write_source_pack(out_dir)


def write_final_evidence(out_dir: Path, *, rows: list, manifest: dict, queries: list,
                         matrix: dict, control_evidence=None,
                         control_scorecard: dict) -> dict:
    """Derived decision artifacts + the SHA256SUMS pack; rows already streamed."""
    from scripts.m12_longhaul import score_gate as gate

    out_dir = Path(out_dir)
    lifecycle_dir = out_dir / "lifecycle"
    for name, snapshot in matrix["lifecycle"].items():
        _write_json(lifecycle_dir / f"{name}.json", snapshot)
    # M14 Track A: the declared compaction policy, the idle-batch window, the
    # ordering-invariant probe, and the per-trigger attribution cross-check.
    _write_json(lifecycle_dir / "compaction.json", matrix["compaction"])
    _write_json(lifecycle_dir / "economics.json", matrix["economics"])
    statistics = compute_statistics(rows, manifest)
    _write_json(out_dir / "statistics.json", statistics)
    scorecard = gate.score(rows, queries, manifest,
                           lifecycle=matrix["lifecycle"],
                           economics=matrix["economics"],
                           control_evidence=control_evidence,
                           control_scorecard=control_scorecard)
    _write_json(out_dir / "scorecard.json", scorecard)
    failures = compute_failures(rows, manifest)
    with (out_dir / "failures.jsonl").open("w", encoding="utf-8") as stream:
        for entry in failures:
            stream.write(json.dumps(entry, sort_keys=True, ensure_ascii=True) + "\n")
    summary = compute_summary(rows, manifest, parity=matrix["parity"],
                              aging=matrix["aging"], economics=matrix["economics"],
                              scorecard=scorecard)
    _write_json(out_dir / "summary.json", summary)
    state = "completed" if len(rows) == 2 * manifest["query_count"] else "failed"
    _write_json(out_dir / "attempt.json", {
        "schema": ATTEMPT_SCHEMA, "runner": RUNNER_VERSION, "state": state,
        "planned_episodes": 2 * manifest["query_count"],
        "written_episodes": len(rows),
        "scorecard_overall": scorecard["overall"],
    })
    lines = _sha256_lines(out_dir, exclude={"SHA256SUMS.txt"})
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"statistics": statistics, "scorecard": scorecard, "summary": summary,
            "failures": failures}


# ---------------------------------------------------------------------------
# Dry run and the decisive CLI (contract section 6: closed flags).
# ---------------------------------------------------------------------------

def dry_run(workload_dir: Path, *, decisive: bool = True) -> dict:
    """Validate the seal, schemas, and the paired plan; construct nothing."""
    events, queries, manifest, _bytes = load_workload(Path(workload_dir), decisive=decisive)
    return {
        "dry_run": "valid",
        "decisive": decisive,
        "workload_id": manifest["workload_id"],
        "set_digest": manifest["set_digest"],
        "event_stream_digest": manifest["event_stream_digest"],
        "event_count": manifest["event_count"],
        "query_count": manifest["query_count"],
        "query_counts": manifest["query_counts"],
        "aging_passes": len(manifest["aging_schedule"]),
        "injection_probes": len(manifest["injection_probe_query_ids"]),
        "planned_episodes": [
            {"query_id": q["query_id"], "arm": arm} for q in queries for arm in ARMS
        ],
        "policy": {
            "consumer_profile": CONSUMER_PROFILE,
            "prompt_amendment": PROMPT_AMENDMENT,
            "sampling_seed": SAMPLING_SEED,
            "max_steps": MAX_STEPS,
            "output_tokens": OUTPUT_TOKENS,
            "presented_top_k_cap": PRESENTED_TOP_K_CAP,
        },
    }


def _closed_value(name, value, allowed):
    if value not in allowed:
        raise RunnerError(f"{name} admits only {allowed!r}")


def _load_checkpoint_identity(path: Path) -> dict:
    from daystrom_dml.contracts.model_input import ModelInputError
    from daystrom_dml.services.qwen3_sft_v1_action_input import _validate_development_checkpoint

    try:
        identity = json.loads(Path(path).read_text(encoding="utf-8"))
        _validate_development_checkpoint(identity)
    except (OSError, json.JSONDecodeError, ModelInputError) as exc:
        raise RunnerError(f"invalid development checkpoint declaration: {exc}") from exc
    if identity["label"] != CHECKPOINT_LABEL:
        raise RunnerError(f"checkpoint label must be {CHECKPOINT_LABEL}")
    if identity["adapter_sha256"] != ADAPTER_SHA256:
        raise RunnerError("checkpoint adapter sha256 disagrees with the frozen v5 adapter")
    return identity


def _preflight_consumer_smoke(snapshot, checkpoint_identity) -> None:
    """Construct the real consumer, compile the exact step-0 request, dispose.

    No execute(): no GPU dispatch, no workload access, nothing written to the
    evidence dir. compile() binds a slot in the consumer's bounded request set
    that only offline consumers may release, so the smoke consumer is a
    throwaway: close it and let main() construct the attempt consumer fresh.
    Runs before fresh_out_dir/write_preflight, so any compile rejection (the
    attempt-1 schema-mutation defect included) aborts with exit 1 and zero
    evidence-dir writes — the one-shot attempt license is never burned.
    """
    from daystrom_dml.services.agent_episode import build_episode_request

    try:
        smoke = control.dev_x86_consumer_factory(
            snapshot, development_checkpoint=checkpoint_identity,
            profile=CONSUMER_PROFILE)
    except Exception as exc:  # noqa: BLE001 — fail closed, never repaired
        raise RunnerError(f"preflight consumer smoke failed closed: "
                          f"{type(exc).__name__}: {exc}") from exc
    try:
        request = build_episode_request(
            {"id": TASK_ID, "prompt": "preflight-smoke"},
            limits=EpisodeLimits(max_steps=MAX_STEPS, output_tokens=OUTPUT_TOKENS),
            allowed_tools=control.ALLOWED_TOOLS,
            consumer_profile=CONSUMER_PROFILE)  # the exact episode-path kwargs
        smoke.compile(request["messages"], request["tools"],
                      output_reserved_tokens=request["output_reserved_tokens"])
    except Exception as exc:  # noqa: BLE001 — fail closed, never repaired
        raise RunnerError(f"preflight consumer smoke failed closed: "
                          f"{type(exc).__name__}: {exc}") from exc
    finally:
        close = getattr(smoke, "close", None)
        if callable(close):
            close()


def _build_summarizer(config_path):
    from daystrom_dml.services import m12_metering

    # M15 Track A (charter 2026-12-16): the declared compaction stack is
    # extractive-first — the station v3 template is the escalation tier only.
    return m12_metering.build_extractive_first_summarizer(config_path)


def main(argv=None, *, consumer=None, summarizer=None, clock=time.monotonic,
         lifecycle_reader=None, zero_lifecycle=None, lifecycle_delta=None,
         lattice_adapter_factory=None, rag_store_factory=None, embedder=None,
         build_summarizer=None, control_scorer=None, decisive=True) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True, help="sealed longhaul3 directory")
    parser.add_argument("--out", help="evidence output directory (must be fresh)")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate the seal, schemas, and plan only; no consumer, no dispatch")
    parser.add_argument("--snapshot", help="authenticated Qwen snapshot (required live)")
    parser.add_argument("--development-checkpoint", help="candidate checkpoint declaration JSON")
    parser.add_argument("--summarizer-config", help="station summarizer config (A's build_summarizer)")
    parser.add_argument("--control-evidence", help="complete 36-cell control episodes.jsonl")
    parser.add_argument("--development-runtime-x86", action="store_true",
                        help="declared x86 development runtime (requires "
                             "DML_DEV_RUNTIME=development-x86-20261204)")
    parser.add_argument("--consumer-profile", default="qwen3")
    parser.add_argument("--prompt-amendment", default=PROMPT_AMENDMENT)
    parser.add_argument("--seed", type=int, default=SAMPLING_SEED)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--output-tokens", type=int, default=OUTPUT_TOKENS)
    parser.add_argument("--compaction-policy", default=POLICY_EAGER,
                        help="lattice compaction policy: eager (default, historical "
                             "behavior) or lazy (M14 Track A: verbatim ingest, "
                             "threshold-crossing + idle-batch compaction)")
    parser.add_argument("--serving-plan", default=SERVING_PLAN_V1,
                        help="lattice serving plan: gist-first-v1 (default, the "
                             "pre-Track-B plan — sealed-evidence reproducible), "
                             "gist-first-v2 (M14 Track B thrift: canonical-coverage "
                             "sufficiency metadata + same-dispatch lineage "
                             "co-serving on incomplete coverage), or gist-first-v3 "
                             "(M15 Track C: v2 plus the target-fact-scoped "
                             "detail_drilldown lineage leg)")
    parser.add_argument("--compaction-access-gated", action="store_true",
                        help="M15 Track B: gate lazy compaction on receipted read "
                             "access (requires --compaction-policy lazy; "
                             "never-accessed cold arcs serve verbatim)")
    args = parser.parse_args(argv)

    try:
        _closed_value("--consumer-profile", args.consumer_profile, ("qwen3",))
        _closed_value("--prompt-amendment", args.prompt_amendment, (PROMPT_AMENDMENT,))
        _closed_value("--seed", args.seed, (SAMPLING_SEED,))
        _closed_value("--max-steps", args.max_steps, (MAX_STEPS,))
        _closed_value("--output-tokens", args.output_tokens, (OUTPUT_TOKENS,))
        _closed_value("--compaction-policy", args.compaction_policy, COMPACTION_POLICIES)
        _closed_value("--serving-plan", args.serving_plan, SERVING_PLANS)
        if args.compaction_access_gated and args.compaction_policy != POLICY_LAZY:
            raise RunnerError(
                "--compaction-access-gated requires --compaction-policy lazy")
        checkpoint_identity = None
        if args.development_checkpoint:
            checkpoint_identity = _load_checkpoint_identity(args.development_checkpoint)

        if args.dry_run:
            report = dry_run(Path(args.workload), decisive=decisive)
            report["policy"]["compaction_policy"] = args.compaction_policy
            report["policy"]["serving_plan"] = args.serving_plan
            report["policy"]["compaction_access_gated"] = bool(args.compaction_access_gated)
            if checkpoint_identity is not None:
                report["checkpoint_identity"] = checkpoint_identity
            print(json.dumps(report, indent=1, sort_keys=True))
            return 0

        for flag in ("out", "snapshot", "development_checkpoint", "summarizer_config",
                     "control_evidence"):
            if getattr(args, flag) is None:
                raise RunnerError(f"--{flag.replace('_', '-')} is required unless --dry-run")
        if not args.development_runtime_x86:
            raise RunnerError("--development-runtime-x86 is required live")
        if os.environ.get("DML_DEV_RUNTIME") != DEVELOPMENT_RUNTIME_LABEL:
            raise RunnerError(f"DML_DEV_RUNTIME={DEVELOPMENT_RUNTIME_LABEL} is required live")

        # Clause 4.1 before any longhaul3 dispatch: the canonical scorer, verbatim.
        scorer = control_scorer or m8_score_gate.score
        control_episodes = m8_score_gate.load_evidence(args.control_evidence)
        control_scorecard = scorer(control_episodes)
        if control_scorecard.get("verdict") != "PASS 6/6":
            raise RunnerError(
                f"canonical control regression must score PASS 6/6, got "
                f"{control_scorecard.get('verdict')!r}")

        events, queries, manifest, event_bytes = load_workload(Path(args.workload),
                                                               decisive=decisive)
        # Preflight consumer smoke (fail-closed): construct the real admitted
        # consumer, compile the exact step-0 request shape once, dispose. Runs
        # before the evidence dir is engaged and before any attempt license
        # state is written, so a rejection exits 1 with zero evidence-dir
        # writes. Injected consumers are the offline test seam; the runner
        # only smokes what it constructs itself.
        if consumer is None:
            _preflight_consumer_smoke(args.snapshot, checkpoint_identity)
        out_dir = fresh_out_dir(Path(args.out))
        summarizer_obj = summarizer
        if summarizer_obj is None:
            summarizer_obj = (build_summarizer or _build_summarizer)(args.summarizer_config)
        launch = {
            "command": [sys.executable, "-m", "scripts.m12_longhaul.runner", *sys.argv[1:]]
                       if argv is None else ["python", "-m", "scripts.m12_longhaul.runner", *argv],
            "repo_commit": _repo_commit(),
            "runner": RUNNER_VERSION,
            "runtime_label": DEVELOPMENT_RUNTIME_LABEL,
            "checkpoint_identity": checkpoint_identity,
            "summarizer_identity": deepcopy(getattr(summarizer_obj, "identity", None)),
            "compaction_policy": args.compaction_policy,
            "serving_plan": args.serving_plan,
            "compaction_access_gated": bool(args.compaction_access_gated),
            "workload": str(args.workload),
        }
        # M15 Track A: launch.json exposes the compactor tier honestly — the
        # extractive-first declaration and the escalation template ride the
        # summarizer identity's compactor block (None on a model-only stack).
        _identity = launch["summarizer_identity"]
        launch["compactor"] = (
            deepcopy(_identity.get("compactor"))
            if isinstance(_identity, dict) else None
        )
        if launch["repo_commit"] == "unknown":
            raise RunnerError(
                "repo commit provenance is unrecordable from this tree; "
                "refusing to start an attempt whose launch cannot be pinned")
        write_preflight(out_dir, manifest=manifest, queries=queries, launch=launch,
                        control_scorecard=control_scorecard,
                        checkpoint_identity=checkpoint_identity,
                        summarizer_identity=launch["summarizer_identity"],
                        workload_dir=args.workload)

        episodes_path = out_dir / "episodes.jsonl"
        stream = episodes_path.open("w", encoding="utf-8")

        def sink(row):
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
            stream.flush()

        policy = consumer
        owns_consumer = False
        if policy is None:
            policy = control.dev_x86_consumer_factory(
                args.snapshot, development_checkpoint=checkpoint_identity,
                profile=CONSUMER_PROFILE)
            owns_consumer = True
        # Fail closed before any episode: the policy must be the admitted
        # qwen3 SFTv1 consumer. A dummy/fallback/wrong-class construction is
        # an immediate error exit, never a run (root cause 2026-12-11).
        if (type(policy).__name__ != "LocalQwen3SFTV1ActionInputConsumer"
                or getattr(policy, "identity", None) is None):
            if owns_consumer:
                close = getattr(policy, "close", None)
                if callable(close):
                    close()
            raise RunnerError(
                "policy consumer is not the admitted qwen3 SFTv1 consumer")
        try:
            _write_json(out_dir / "attempt.json", {
                "schema": ATTEMPT_SCHEMA, "runner": RUNNER_VERSION, "state": "running",
                "planned_episodes": 2 * manifest["query_count"],
            })
            matrix = run_policy_matrix(
                events, queries, manifest, event_bytes=event_bytes, consumer=policy,
                state_dir=out_dir / "state", summarizer=summarizer_obj, embedder=embedder,
                clock=clock, lifecycle_reader=lifecycle_reader,
                zero_lifecycle=zero_lifecycle, lifecycle_delta=lifecycle_delta,
                lattice_adapter_factory=lattice_adapter_factory,
                rag_store_factory=rag_store_factory, episode_sink=sink,
                compaction_policy=args.compaction_policy,
                serving_plan=args.serving_plan,
                access_gated=args.compaction_access_gated)
        except Exception as exc:  # noqa: BLE001 — a stop leaves a partial failed attempt
            stream.close()
            _write_json(out_dir / "attempt.json", {
                "schema": ATTEMPT_SCHEMA, "runner": RUNNER_VERSION, "state": "failed",
                "planned_episodes": 2 * manifest["query_count"],
                "error": f"{type(exc).__name__}: {exc}",
            })
            raise
        finally:
            if not stream.closed:
                stream.close()
            if owns_consumer:
                close = getattr(policy, "close", None)
                if callable(close):
                    close()
        result = write_final_evidence(out_dir, rows=matrix["rows"], manifest=manifest,
                                      queries=queries, matrix=matrix,
                                      control_evidence=args.control_evidence,
                                      control_scorecard=control_scorecard)
    except (RunnerError, ValueError, OSError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    scorecard = result["scorecard"]
    print(json.dumps({"out": str(out_dir), "episodes": len(matrix["rows"]),
                      "overall": scorecard["overall"],
                      "verdict": scorecard["verdict"]}, indent=1, sort_keys=True))
    return 0 if scorecard["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
