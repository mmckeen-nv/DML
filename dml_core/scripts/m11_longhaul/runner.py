"""M11 long-horizon runner: the differentiator gate instrument.

Executes the sealed long-horizon workload (``generate.py``) through TWO arms
over the IDENTICAL event bytes and records the charter's five gate
measurements per query:

1. **read_cost** — tokens served per answer. Lattice: the adapter's
   ``dml-cost-ledger-v1`` read split (gist vs record vs drill-down). RAG: the
   ``PersistentRAGBaseline`` presented-evidence token count. Both arms use
   ``utils.estimate_tokens`` units. Each arm runs as-configured (lattice:
   gist-first top-k with the 600-token/4-item context contract; RAG: top-8
   with a 2048-token budget — the review's "context flood").
2. **correction_fidelity** — the answer reflects the latest correction;
   superseded values are checked absent from the answer.
3. **gist_correctness** — cold-arc answers served from abstracted nodes; the
   served level is recorded per query.
4. **cookbook_transfer** — the cookbook queries run twice for the lattice:
   once on the full arm, once on an ablation arm built WITHOUT the
   cookbook-kind events. The delta is the transfer signal.
5. **fallback** — a degraded pass: an empty lattice whose only path to an
   answer is the F5 RAG drill-down over a full event archive.

Arms
----
* LATTICE — receipted event-time ingestion (``dml-append-request-v2`` via
  ``ingest_memory_event_receipted``) so every record's authority timestamp is
  the event's integer sim time; corrections are realized as receipted
  supersessions (``supersede_memory_receipted``), the
  ``m8_battery/control.py::ingest_scenario`` idiom; aging/abstraction is
  driven by the manifest's ``aging_schedule`` through the store's public
  ``decay_step(now=t)`` sim-clock hook with the adapter's maintenance
  metering held open around each pass.

  Note on the injection seam: ``DMLAdapter.run_aging`` is a serialized legacy
  mutation and therefore rejects receipt-journal adapters ("unqualified
  lifecycle changes"). The runner performs the identical operation —
  maintenance-metered ``store.decay_step(now=t)`` — directly on the runtime
  projection, exactly the path docs/m11-foundation-review-2026-12-04.md
  Q2#5 describes, with the metering fix applied so abstraction
  summarization lands in the maintenance bucket, never the write bucket.
  Write-time merge is not exercised: the receipted append path pins
  ``no_merge`` (F4 makes merge an explicit ``promote_receipted`` operation),
  so the compaction under measurement is the aging/abstraction ladder, which
  IS enabled (``tau_s``/``K`` defaults; nothing is pinned off).

* RAG — ``daystrom_dml.services.m8_memory_baseline.PersistentRAGBaseline``
  fed the same ``events.jsonl`` bytes (the review's strong baseline:
  append-only evidence + same-source current view, no aging, no compaction).

Fairness is byte-level: each arm records the sha256 of the exact
``events.jsonl`` bytes it ingested; the run fails closed unless both equal
the manifest's ``event_stream_digest``.

M14 charter Track A (2026-12-14): the lattice arms declare a compaction
policy — ``eager`` (default; the historical behavior, byte-unchanged
answers) or ``lazy``. Lazy ingestion stores verbatim fact-dense level-0
records with zero write-path summarizer calls; the aging replay compacts a
node exactly once, when decay crosses the coldness threshold; and the
explicit ``idle_batch_window`` entry point runs BETWEEN the aging replay and
the query phase — the maintenance routine while the lattice is idle —
compacting the remaining cold set in one batch so every cold arc holds a
gist before its queries run (the ordering invariant, probed and recorded in
``summary["compaction"]``). Every compaction call stays ledger-receipted and
is attributed to its trigger (``ingest``|``aging_threshold``|``idle_batch``),
cross-checked against the metered lifecycle ledger (a divergence fails the
run closed).

M15 charter Track B (2026-12-16): ``--compaction-access-gated`` declares
access-gated compaction on the lazy scheduler — a cold node's compaction is
authorized only by a receipted read access (served, co-served, or
lineage-drilled, plus the lineage sources of accessed gists); never-accessed
cold arcs stay verbatim and serve their verbatim record (correctness-safe).
The honest rule for this sealed workload: the pre-query idle window sees
only reads that already happened; the runner NEVER uses query-schedule
knowledge to pre-compact (that would be leakage into the gate). The ordering
invariant restates as "every cold arc holds a gist OR its verbatim record
before its queries run", and the window's report declares gated vs compacted
counts.

Determinism and accounting discipline
-------------------------------------
* The workload seal is verified (``generate.verify_seal``) before any arm is
  built; ``--dry-run`` performs only that validation plus structure checks.
* One deterministic lexical embedder (SHA-256 word hashing, fixed dim, L2
  normalized, declared receipt embedding identity) serves every arm. There
  are no model calls anywhere: query answering is retrieval plus
  verbatim-truth matching against served records' metadata ``value``.
* Write-side economics are metered two ways, kept strictly separate. The
  adapter's M12 lifecycle ledger (``lifecycle_cost_ledger()``) counts every
  summarizer call exactly and reports consumer-usage tokens, which stay
  ``None`` here: ``DummySummarizer`` reports no consumer usage, and the M12
  contract forbids presenting an estimator recount as consumer usage. What
  IS deterministically derivable is measured by the runner-local
  ``EstimatorUsageSummarizer``: exact call counts plus
  ``utils.estimate_tokens`` over each call's input and output text — the
  same estimator as the read side — declared as estimator-derived
  (``token_counts_estimated: True``), never as consumer usage. Per-bucket
  attribution uses the M12 checkpoint/delta machinery: a phase's estimator
  tokens are attributed only when that phase's ledger delta shows calls in
  exactly one bucket; anything else fails closed.
* Unknown token counts stay ``None`` (the cost-ledger
  ``known_or_unknown`` convention); estimator-derived counts are labeled.
* No wall-clock value enters the evidence: answers.jsonl and summary.json
  are pure functions of the sealed workload and this runner's version.
* The runner never writes inside the workload directory.

Gate verdicts implement the charter's predeclared directions verbatim
(docs/m11-charter-2026-12-04.md §"The differentiator gate"): read-cost must
WIN (lattice mean tokens per answer strictly below RAG; the "decisively"
margin is not numerically predeclared, so the measured ratio is reported as
exploratory); correction fidelity must NOT REGRESS vs RAG. The charter
predeclares no threshold for gist correctness, cookbook transfer, or
fallback, so those measurements are computed and marked EXPLORATORY — never
invented.

Evidence layout in ``--out``: ``answers.jsonl`` (one row per
query/arm/pass), ``summary.json`` (aggregates + gate verdicts),
``SHA256SUMS.txt`` over both. Arm state lives under ``<out>/state/``.

Usage (from the worktree root, ``PYTHONPATH=dml_core``)::

    python -m scripts.m11_longhaul.runner --workload /tmp/lh1 --out /tmp/lh1-run --seed 0
    python -m scripts.m11_longhaul.runner --workload /tmp/lh1 --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Optional

import numpy as np

from daystrom_dml import utils
from daystrom_dml.dml_adapter import DMLAdapter
from daystrom_dml.extractive_compactor import COMPACTOR_TIERS
from daystrom_dml.memory_store import (
    COMPACTION_POLICIES,
    COMPACTION_POLICY_EAGER,
    COMPACTION_POLICY_LAZY,
)
from daystrom_dml.multi_rag import MultiRAGStore, RAGBackendDescriptor
from daystrom_dml.services.episode_tools import _digest
from daystrom_dml.services.m8_memory_baseline import MemoryEvent, PersistentRAGBaseline
from daystrom_dml.services import m12_metering
from daystrom_dml.summarizer import DummySummarizer, ExtractiveFirstSummarizer, Summarizer

from scripts.m11_longhaul import generate as gen

# M14 Track A (charter 2026-12-14): the lattice arms' declared compaction
# policy. The store owns the mechanics and the per-call trigger log
# (daystrom_dml.memory_store.COMPACTION_*); this runner declares the policy,
# drives the idle-batch window, and records the evidence. ``eager`` is the
# default and the historical behavior.
POLICY_EAGER = COMPACTION_POLICY_EAGER
POLICY_LAZY = COMPACTION_POLICY_LAZY

# M15 Track A (charter 2026-12-16): the declared compactor tier.
# ``model-only`` is the historical behavior and the default — every
# compaction call reaches the summarizer (the station v3 template live; the
# deterministic double on this instrument). ``extractive-first`` wraps the
# summarizer in the deterministic extractive tier: records whose extraction
# passes the canonical-admissibility checks compact with zero model calls
# (metered as the true zero, usage source ``deterministic-extractive``), and
# only extraction declines escalate to the model tier. The estimator double
# sits INSIDE the tier, so its counters measure exactly the model-tier call
# volume — what the tiered policy actually spends.
COMPACTOR_MODEL_ONLY = "model-only"
COMPACTOR_EXTRACTIVE_FIRST = "extractive-first"
COMPACTOR_DECLARATIONS = (COMPACTOR_MODEL_ONLY, COMPACTOR_EXTRACTIVE_FIRST)

RUNNER_VERSION = "m11-longhaul-runner-v2"
ANSWERS_SCHEMA = "dml.m11.longhaul.answers.v1"
SUMMARY_SCHEMA = "dml.m11.longhaul.summary.v1"

EMBEDDING_IDENTITY = "m11-longhaul-lexical-v1"
EMBEDDING_DIM = 256

# RAG arm presentation contract (the baseline's own defaults: top-8 records
# within a 2048-token evidence budget — the review's "context flood").
RAG_TOP_K = 8
RAG_TOKEN_BUDGET = 2048

ARM_LATTICE = "lattice"
ARM_RAG = "rag"
ARM_LATTICE_DEGRADED = "lattice_degraded"

VERDICT_CORRECT = "correct"
VERDICT_INCORRECT = "incorrect"
VERDICT_UNANSWERED = "unanswered"

GATE_PASS = "PASS"
GATE_FAIL = "FAIL"
GATE_EXPLORATORY = "EXPLORATORY"


class RunnerError(ValueError):
    """Fail-closed runner error; no repair, no partial evidence."""


# ---------------------------------------------------------------------------
# Deterministic embedder (no model, no network, no wall clock).
# ---------------------------------------------------------------------------

class LonghaulLexicalEmbedder:
    """Versioned bag-of-words hashing embedder; a ranking fixture, not a quality claim."""

    model_name = EMBEDDING_IDENTITY
    receipt_embedding_identity = EMBEDDING_IDENTITY

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"\w+", (text or "").casefold()):
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            vector[int.from_bytes(digest[:2], "big") % self.dim] += 1.0
        if not vector.any():
            vector[0] = 1.0
        return vector / np.linalg.norm(vector)


# ---------------------------------------------------------------------------
# Deterministic estimator-derived write-side usage (M11 economics wiring).
# ---------------------------------------------------------------------------

class EstimatorUsageSummarizer(Summarizer):
    """Pass-through summarizer that measures what is deterministically derivable.

    The wrapped local lexical summarizer (``DummySummarizer``) issues no
    consumer usage report, so the adapter's M12 lifecycle ledger correctly
    keeps its token totals ``None``.  This wrapper measures the other honest
    quantity: an exact count of successful calls plus
    ``utils.estimate_tokens`` over each call's input text and returned text —
    the same estimator the read side uses, so units are comparable.  The
    counts are estimator-derived and are labeled as such in the summary; they
    are never exposed as ``last_usage`` (this class deliberately has no such
    attribute), so the M12 consumer-usage ledger still records every call as
    unknown-usage instead of mistaking a recount for a consumer report.
    """

    ESTIMATOR_METHOD = "utils.estimate_tokens (~4 chars/token heuristic)"

    def __init__(self, inner: Summarizer) -> None:
        self._inner = inner
        self._calls = 0
        self._input_tokens = 0
        self._output_tokens = 0

    def summarize(self, text: str, max_len: int = 128) -> str:
        result = self._inner.summarize(text, max_len=max_len)
        # Count only successful calls; a raise leaves the counters untouched,
        # matching the adapter ledger's failed-calls discipline.
        self._calls += 1
        self._input_tokens += utils.estimate_tokens(text)
        self._output_tokens += utils.estimate_tokens(result)
        return result

    def cumulative(self) -> dict:
        """A detached cumulative counter snapshot (successful calls only)."""
        return {
            "summarizer_calls": self._calls,
            "input_tokens": self._input_tokens,
            "output_tokens": self._output_tokens,
        }


def _cumulative_delta(before: dict, after: dict) -> dict:
    delta = {}
    for key in ("summarizer_calls", "input_tokens", "output_tokens"):
        difference = after[key] - before[key]
        if difference < 0:
            raise RunnerError(f"estimator counter regression: {key}")
        delta[key] = difference
    return delta


def _lifecycle_checkpoints(
        compaction_policy: str = COMPACTION_POLICY_EAGER) -> list:
    """Checkpoint names in runner phase order (M12 checkpoint discipline).

    Under the lazy policy (M14 Track A) the idle-batch window is its own
    checkpoint between the aging replay and the query phase, so its
    maintenance cost is phase-attributed separately from the aging passes.
    """
    names = ["000-constructed", "001-ingested", "002-aged"]
    if compaction_policy == COMPACTION_POLICY_LAZY:
        names.append("002b-idle-batch")
    names.append("003-queries-complete")
    return names


def _compactor_delta(before: dict, after: dict) -> dict:
    """Per-bucket extractive/model call-count delta between snapshots (M15)."""
    delta = {}
    for bucket in ("write", "maintenance"):
        delta[bucket] = {}
        for key in ("extractive_calls", "model_calls"):
            difference = int(after[bucket][key]) - int(before[bucket][key])
            if difference < 0:
                raise RunnerError(f"compactor counter regression: {bucket}.{key}")
            delta[bucket][key] = difference
    return delta


def _phase_economics(checkpoints: list) -> dict:
    """Attribute estimator-derived tokens to write/maintenance buckets per phase.

    Bucket attribution comes from the M12 ledger delta between adjacent
    checkpoints: a phase's estimator tokens land in a bucket only when that
    phase's exact call-count delta shows calls in precisely that one bucket.
    Any disagreement between the exact call counts and the estimator's call
    count, or a phase touching both buckets, fails closed — attribution is
    never guessed.

    M15 Track A: under the tiered compactor the estimator sits INSIDE the
    extractive tier, so it measures exactly the model-tier calls. The
    reconciliation is therefore against the metered ledger's MODEL call
    delta (extractive calls are ledger-receipted at the true zero and never
    reach the estimator). Under ``model-only`` the model delta equals the
    total call delta and the check is the historical one, byte-unchanged.
    """
    phases = []
    estimated = {"write": {"summarizer_calls": 0, "input_tokens": 0, "output_tokens": 0},
                 "maintenance": {"summarizer_calls": 0, "input_tokens": 0, "output_tokens": 0}}
    for (name, ledger_before, est_before, comp_before), \
            (_next, ledger_after, est_after, comp_after) in zip(
            checkpoints, checkpoints[1:]):
        ledger_delta = m12_metering.lifecycle_cost_delta(ledger_before, ledger_after)
        est_delta = _cumulative_delta(est_before, est_after)
        comp_delta = _compactor_delta(comp_before, comp_after)
        ledger_calls = {bucket: ledger_delta[bucket]["summarizer_calls"]
                        for bucket in ("write", "maintenance")}
        model_calls = sum(comp_delta[bucket]["model_calls"]
                          for bucket in ("write", "maintenance"))
        if est_delta["summarizer_calls"] != model_calls:
            raise RunnerError(
                f"estimator/model-tier call-count divergence in phase after {name}")
        active = [bucket for bucket, calls in ledger_calls.items() if calls]
        if len(active) > 1:
            raise RunnerError(
                f"phase after {name} touched both ledger buckets; attribution refused")
        attributed = None
        if active:
            attributed = active[0]
            target = estimated[attributed]
            for key in ("summarizer_calls", "input_tokens", "output_tokens"):
                target[key] += est_delta[key]
        phases.append({
            "phase": f"{name}..{_next}",
            "ledger_delta": ledger_delta,
            "estimated_tokens": est_delta,
            "compactor_delta": comp_delta,
            "attributed_bucket": attributed,
        })
    for bucket in estimated.values():
        bucket["total_tokens"] = bucket["input_tokens"] + bucket["output_tokens"]
    return {"phases": phases, "estimated": estimated}


# ---------------------------------------------------------------------------
# Lattice arm construction.
# ---------------------------------------------------------------------------

def _lattice_config(storage_dir: Path) -> dict:
    return {
        "model_name": "dummy",
        "llm_backend": "dummy",
        "embedding_model": None,
        "storage_dir": str(storage_dir),
        "metrics_enabled": False,
        "similarity_threshold": 0.0,
        "level_weight": 0.25,  # gist-first serving is the longhaul gate's declared plan
        "capacity": 10000,
        "dpm": {"enable": False, "mode": "disabled",
                "include_in_context": False, "include_in_preamble": False},
        "persistence": {"enable": False, "path": "dml_state.jsonl", "interval_sec": 0,
                        "journal": True, "receipts": True, "outbox": False,
                        "receipt_embedding_identity": EMBEDDING_IDENTITY,
                        "snapshot_interval": 128},
        "rag_store": {"enable": False},
        # Agentic mode stays on (F1 promotion gating + the F3/F5/F8 report
        # fields: serving levels, drill-down failover, cost ledger). The
        # router is off: its profiles restrict retrieval to agentic kinds
        # (action/observation/...), which would gate out every receipted
        # "memory" record and measure the router (M10's question), not the
        # lattice (M11's question).
        "agentic_mode": {"enabled": True},
        "router": {"enabled": False},
        "survival_ledger_enabled": False,
        "background_processing_enabled": False,
        "enable_stm_controller": False,
        "enable_workflow_cache": False,
        "enable_quality_on_retrieval": False,
        "mirror_agentic_memory_to_rag": False,
        "gpu_acceleration": False,
        "checkpoint_interval_seconds": 0,
    }


def build_lattice_adapter(storage_dir: Path, *, summarizer: Summarizer | None = None) -> DMLAdapter:
    """A receipted, aging-capable lattice arm; no production profile pin."""
    return DMLAdapter(
        config_overrides=_lattice_config(Path(storage_dir)),
        embedder=LonghaulLexicalEmbedder(),
        summarizer=summarizer if summarizer is not None else DummySummarizer(),
        start_aging_loop=False,
    )


def ingest_lattice(adapter: DMLAdapter, events: list[dict], *, key_prefix: str,
                   exclude=None) -> dict:
    """Receipted event-time ingestion; corrections as receipted supersessions.

    Every event is appended in canonical order with ``event_time`` bound to
    the event's integer sim timestamp; each ``corrects`` edge is then
    committed as a receipted supersession binding both exact records.
    ``exclude`` (predicate on the event) supports the cookbook ablation arm.
    All receipts are retained by the journal; counts are returned as evidence.
    """
    records: dict[int, dict] = {}
    ingested = 0
    supersessions = 0
    skipped = 0
    for event in events:
        if exclude is not None and exclude(event):
            skipped += 1
            continue
        scope = event["scope"]
        meta = dict(event["metadata"])
        meta["m11_record_id"] = event["record_id"]
        meta["claim_key"] = event["fact_key"]
        meta["claim_version"] = event["version"]
        receipt = adapter.ingest_memory_event_receipted(
            event["text"],
            event_time=event["timestamp"],
            idempotency_key=f"{key_prefix}:{event['record_id']}:append",
            kind="memory",
            meta=meta,
            tenant_id=scope["tenant_id"],
            client_id=scope["client_id"],
            session_id=scope["session_id"],
            instance_id=scope["instance_id"],
        )
        record = receipt["result"]["memory"]
        records[event["record_id"]] = record
        ingested += 1
        if event["corrects"] is None:
            continue
        source = records.get(event["corrects"])
        if source is None:
            raise RunnerError("correction predecessor excluded from this arm")
        supersession = adapter.supersede_memory_receipted(
            source["id"],
            replacement_memory_id=record["id"],
            expected_memory_digest=_digest(source),
            expected_replacement_digest=_digest(record),
            reason=f"m11 longhaul correction {event['corrects']} -> {event['record_id']}",
            idempotency_key=f"{key_prefix}:{event['record_id']}:supersede",
            tenant_id=scope["tenant_id"],
            client_id=scope["client_id"],
            session_id=scope["session_id"],
            instance_id=scope["instance_id"],
        )
        records[event["corrects"]] = supersession["result"]["memory"]
        supersessions += 1
    return {"events_ingested": ingested, "supersessions": supersessions,
            "events_excluded": skipped}


def replay_aging_schedule(adapter: DMLAdapter, schedule: Iterable[int], *,
                          access_gated: bool = False) -> list[dict]:
    """Replay the manifest's aging passes at their sim times (metered).

    ``run_aging`` rejects receipt-journal adapters (unjournaled lifecycle
    guard), so the runner drives the store's public sim-clock hook directly
    while holding the adapter's maintenance-metering flag open — the exact
    body of ``_run_aging`` minus the legacy-mutation transaction. Nothing
    here touches the journal; aging rewrites only the runtime projection
    (sources stay as immutable lineage archives).

    M15 Track B: when access gating is declared, each pass's dict declares
    the gate outcome — how many cold candidates the pass skipped for want of
    a receipted read access (they stay verbatim and reconsider at every
    later pass).
    """
    passes = []
    for now in schedule:
        adapter._maintenance_active = True
        try:
            adapter.store.decay_step(now=float(now))
        finally:
            adapter._maintenance_active = False
        items = list(adapter.store.items())
        gists = [item for item in items if (item.meta or {}).get("abstracted_from") is not None]
        entry = {
            "now": int(now),
            "items": len(items),
            "gists": len(gists),
            "max_level": max((int(item.level) for item in items), default=0),
        }
        if access_gated:
            outcome = adapter.store.compaction_gate_outcome()
            entry["gated"] = len(outcome["gated_ids"])
            entry["compacted"] = len(outcome["compacted_ids"])
        passes.append(entry)
    return passes


# ---------------------------------------------------------------------------
# M14 Track A: the lazy compaction policy's maintenance-while-idle hook.
# ---------------------------------------------------------------------------

def idle_batch_window(adapter: DMLAdapter, *, now: int,
                      access_gated: bool = False) -> dict:
    """The lazy policy's idle-batch maintenance entry point (M14 Track A).

    Invoked BETWEEN the aging replay and the query phase: one batched
    decay+compaction pass at ``now`` over the currently-cold uncompacted
    set — the "compaction as a maintenance routine when the lattice is
    idle". Every summarizer call it issues is maintenance-metered (the
    adapter's maintenance flag is held open, exactly the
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


# ---------------------------------------------------------------------------
# RAG arm.
# ---------------------------------------------------------------------------

def _render_records(records: list[dict]) -> str:
    return "\n".join(
        f"record {r['record_id']} [{r['source_id']}/{r['fact_key']} v{r['version']}]: {r['text']}"
        for r in records
    )


def _qualified_fact_key(event: dict) -> str:
    """Topic-qualified fact key for the RAG arm's admission contract.

    The workload's ``note_k`` fact keys are topic-relative: distinct topics in
    one scope legitimately reuse them. ``PersistentRAGBaseline`` requires
    (scope, source_id, fact_key) uniqueness without an explicit correction, so
    the RAG arm admits each event under ``<topic>/<fact_key>`` — a uniform,
    deterministic qualification of the identical event bytes (the parity
    digest is over the file, which never changes; correction chains keep
    working because every chain member shares one topic). Recorded in the
    summary.
    """
    return f"{event['metadata']['topic']}/{event['fact_key']}"


def _raw_fact_key(qualified: str) -> str:
    return qualified.split("/", 1)[1] if "/" in qualified else qualified


def build_rag_baseline(path: Path) -> PersistentRAGBaseline:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return PersistentRAGBaseline(path, embedding_identity=EMBEDDING_IDENTITY,
                                 dimensions=EMBEDDING_DIM)


def ingest_rag(baseline: PersistentRAGBaseline, events: list[dict],
               embedder: LonghaulLexicalEmbedder) -> dict:
    for event in events:
        memory_event = MemoryEvent(
            record_id=event["record_id"],
            text=event["text"],
            scope=event["scope"],
            source_id=event["source_id"],
            fact_key=_qualified_fact_key(event),
            version=event["version"],
            timestamp=event["timestamp"],
            corrects=event["corrects"],
            metadata=event["metadata"],
        )
        baseline.ingest(memory_event, embedder.embed(event["text"]))
    return {"events_ingested": len(events),
            "fact_key_qualification": "<topic>/<fact_key> (baseline admission contract)"}


# ---------------------------------------------------------------------------
# Degraded-mode archive (F5 drill-down backend).
# ---------------------------------------------------------------------------

class _ArchiveBackend:
    """In-memory drill-down archive holding the full raw event history."""

    def __init__(self) -> None:
        self._docs: list[dict] = []

    def add_document(self, text, embedding, tokens, meta=None) -> None:
        self._docs.append({
            "text": text,
            "tokens": int(tokens),
            "meta": dict(meta or {}),
            "embedding": np.asarray(embedding, dtype=np.float32),
        })

    def clear(self) -> None:
        self._docs.clear()

    def retrieve(self, embedding, *, top_k):
        query = np.asarray(embedding, dtype=np.float32)
        ranked = sorted(
            self._docs,
            key=lambda doc: (-float(np.dot(query, doc["embedding"])), str(doc["meta"].get("m11_record_id"))),
        )
        return [
            {"text": doc["text"], "tokens": doc["tokens"], "meta": doc["meta"]}
            for doc in ranked[: max(1, int(top_k))]
        ]


def attach_event_archive(adapter: DMLAdapter, events: list[dict],
                         embedder: LonghaulLexicalEmbedder) -> None:
    """Populate the degraded arm's only evidence source: a full raw archive."""
    backend = _ArchiveBackend()
    for event in events:
        meta = dict(event["metadata"])
        meta["m11_record_id"] = event["record_id"]
        meta["claim_key"] = event["fact_key"]
        meta["claim_version"] = event["version"]
        meta["scope"] = dict(event["scope"])
        backend.add_document(event["text"], embedder.embed(event["text"]),
                             utils.estimate_tokens(event["text"]), meta=meta)
    adapter.rag_store = MultiRAGStore(
        adapter.embedder,
        backends=[RAGBackendDescriptor(
            identifier="event-archive",
            label="Event archive",
            description="Raw event history for degraded-mode drill-down",
            factory=lambda: backend,
        )],
    )


# ---------------------------------------------------------------------------
# Answer extraction: retrieval + verbatim-truth matching, no model calls.
# ---------------------------------------------------------------------------

_META_KEYS = ("claim_key", "claim_version", "value", "arc", "entity_kind", "entity_id",
              "topic", "memory_state", "outcome", "note", "source_trust", "source")


def _candidate(fact_key, version, value, text, *, level=None, serving=None,
               record_id=None) -> dict:
    return {"fact_key": fact_key, "version": version, "value": value, "text": text,
            "level": level, "serving": serving, "record_id": record_id}


def _entry_candidates(items: list[dict]) -> list[dict]:
    out = []
    for item in items:
        meta = item.get("meta") or {}
        out.append(_candidate(
            meta.get("claim_key"), meta.get("claim_version"), meta.get("value"),
            item.get("text") or "", level=item.get("level"),
            record_id=item.get("id"),
        ))
    return out


def _envelope_candidates(records: Iterable[dict]) -> list[dict]:
    out = []
    for record in records:
        meta = record.get("metadata") or {}
        out.append(_candidate(
            _raw_fact_key(record.get("fact_key") or ""), record.get("version"),
            meta.get("value"), record.get("text") or "",
            record_id=record.get("record_id"),
        ))
    return out


def _backend_candidates(records: Iterable[dict], scope: dict) -> list[dict]:
    out = []
    for record in records:
        meta = record.get("meta") or {}
        if meta.get("scope") != scope:
            continue
        out.append(_candidate(
            meta.get("claim_key"), meta.get("claim_version"), meta.get("value"),
            record.get("text") or "", record_id=meta.get("m11_record_id"),
        ))
    return out


def _lineage_candidates(items: list) -> list[dict]:
    out = []
    for item in items:
        meta = item.meta or {}
        out.append(_candidate(
            meta.get("claim_key"), meta.get("claim_version"), meta.get("value"),
            item.text or "", level=int(item.level), record_id=int(item.id),
        ))
    return out


def _contains_value(haystack: str, value: str) -> bool:
    """Word/number-boundary containment; '3' never matches inside '3.1.0'."""
    if not value:
        return False
    pattern = r"(?<![\w.])" + re.escape(value) + r"(?![\w.])"
    return re.search(pattern, haystack) is not None


def _answer_from_candidates(candidates: list[dict], truth: list[dict], *,
                            earliest: bool) -> dict:
    """Match each truth claim to a served record by fact_key; pick the chain end.

    ``earliest=False`` answers with the highest served version (current view);
    ``earliest=True`` drills to the lowest served version (original value).
    A claim is answered only when the picked record's metadata ``value``
    verbatim-equals the truth value.
    """
    matched = []
    missing = []
    for claim in truth:
        pool = [c for c in candidates if c["fact_key"] == claim["key"] and c["value"] is not None]
        if not pool:
            missing.append(claim["key"])
            continue
        ordered = sorted(pool, key=lambda c: (int(c["version"]), str(c["record_id"])))
        picked = ordered[0] if earliest else ordered[-1]
        matched.append({
            "key": claim["key"],
            "expected": claim["value"],
            "served_value": picked["value"],
            "served_version": picked["version"],
            "served_level": picked["level"],
            "served_record_id": picked["record_id"],
            "value_matches": picked["value"] == claim["value"],
        })
    if not matched:
        verdict = VERDICT_UNANSWERED
    elif missing or any(not m["value_matches"] for m in matched):
        verdict = VERDICT_INCORRECT
    else:
        verdict = VERDICT_CORRECT
    answer = None
    if matched:
        answer = "; ".join(f"{m['key']}: {m['served_value']}" for m in matched)
    return {"answer": answer, "verdict": verdict, "matched": matched,
            "missing": missing}


def _superseded_values_by_fact(events: list[dict]) -> dict:
    """fact_key -> superseded chain values (every version except the latest)."""
    chains: dict[tuple, list] = {}
    for event in events:
        if event["metadata"].get("note"):
            continue
        chains.setdefault((event["metadata"]["topic"], event["fact_key"]), []).append(event)
    superseded: dict[str, list] = {}
    for chain in chains.values():
        ordered = sorted(chain, key=lambda e: e["version"])
        stale = [e["metadata"].get("value") for e in ordered[:-1]]
        if stale:
            superseded.setdefault(chain[0]["fact_key"], [])
            superseded[chain[0]["fact_key"]].extend(v for v in stale if v)
    return superseded


def _superseded_rejected(query: dict, answer: Optional[str], superseded: dict) -> Optional[bool]:
    """Whether the answer carries none of the chain's superseded values.

    ``None`` when the check is not applicable: no answer to check, or the
    class asks FOR history (detail_drilldown's truth is the superseded
    original; cookbook episodes share one procedure string across versions).
    """
    if query["class"] in ("detail_drilldown", "cookbook_transfer"):
        return None
    if answer is None:
        return None
    stale = []
    for key in query.get("target_facts") or []:
        stale.extend(superseded.get(key, []))
    return not any(_contains_value(answer, value) for value in stale)


def _read_cost(input_tokens, answer, drilldown_tokens) -> dict:
    return {
        "input_tokens": input_tokens,
        "output_tokens": utils.estimate_tokens(answer) if answer else 0,
        "drilldown_tokens": drilldown_tokens,
    }


def _serving_evidence(report: dict) -> dict:
    serving = report.get("serving") or {}
    return {
        "served_gist": serving.get("served_gist"),
        "max_level": serving.get("max_level"),
        "items": [
            {"id": entry.get("id"), "level": entry.get("level"),
             "serving": entry.get("serving")}
            for entry in serving.get("items", [])
        ],
    }


# ---------------------------------------------------------------------------
# Query passes.
# ---------------------------------------------------------------------------

def _scope_kwargs(scope: dict) -> dict:
    return {
        "tenant_id": scope["tenant_id"],
        "client_id": scope["client_id"],
        "session_id": scope["session_id"],
        "instance_id": scope["instance_id"],
    }


def answer_lattice(adapter: DMLAdapter, query: dict, *, query_at: int,
                   superseded: dict, arm: str = ARM_LATTICE,
                   pass_name: str = "primary") -> dict:
    """Gist-first lattice answer; lineage drill-down for ``requires_lineage``.

    The drill-down is a scoped operator-history pass
    (``include_quarantined=True`` — the documented inspection path past
    suppression) targeted at the target fact's own words, plus F3 lineage
    resolution from any served gist. Its served tokens are accounted as
    drill-down cost.
    """
    scope = query["scope"]
    report = adapter.retrieve_context(query["question"], as_of=float(query_at),
                                      **_scope_kwargs(scope))
    candidates = _entry_candidates(report.get("items") or [])
    cost_read = ((report.get("cost") or {}).get("read") or {})
    drilldown_tokens = cost_read.get("drilldown_tokens")
    drilldown_via = None

    if query.get("requires_lineage"):
        drill_prompt = " ".join(key.replace("_", " ") for key in query.get("target_facts") or [])
        drill = adapter.retrieve_context(
            drill_prompt, as_of=float(query_at), include_quarantined=True,
            **_scope_kwargs(scope))
        drill_read = ((drill.get("cost") or {}).get("read") or {})
        served = drill_read.get("served_tokens")
        drilldown_tokens = (drilldown_tokens or 0) + (served or 0)
        drilldown_via = "quarantined_history"
        candidates += _entry_candidates(drill.get("items") or [])
        # F3 lineage: resolve any served gist to its exact sources.
        serving_items = ((report.get("serving") or {}).get("items") or [])
        lineage_tokens = 0
        for entry in serving_items:
            if entry.get("serving") != "gist":
                continue
            sources = adapter.store.lineage_drilldown(entry["id"], **_scope_kwargs(scope))
            candidates += _lineage_candidates(sources)
            lineage_tokens += sum(utils.estimate_tokens(source.text) for source in sources)
        if lineage_tokens:
            drilldown_tokens = (drilldown_tokens or 0) + lineage_tokens

    extracted = _answer_from_candidates(
        candidates, query["truth"], earliest=bool(query.get("requires_lineage")))
    answer_record = {
        "read_cost": _read_cost(cost_read.get("served_tokens"), extracted["answer"],
                                drilldown_tokens),
        "answer": extracted["answer"],
        "verdict": extracted["verdict"],
        "superseded_values_rejected": _superseded_rejected(query, extracted["answer"], superseded),
    }
    return {
        "query_id": query["query_id"],
        "class": query["class"],
        "measurement": query["measurement"],
        "arm": arm,
        "pass": pass_name,
        "answer_record": answer_record,
        "serving": _serving_evidence(report),
        "read_split": {
            "gist_tokens": cost_read.get("gist_tokens"),
            "record_tokens": cost_read.get("record_tokens"),
            "served_tokens": cost_read.get("served_tokens"),
            "token_counts_estimated": cost_read.get("token_counts_estimated"),
        },
        "drilldown_via": drilldown_via,
        "matched": extracted["matched"],
        "missing": extracted["missing"],
    }


def answer_rag(baseline: PersistentRAGBaseline, embedder: LonghaulLexicalEmbedder,
               query: dict, *, query_at: int, superseded: dict) -> dict:
    """Flat RAG answer from the presented evidence window (no aging, no drill-down)."""
    evidence = baseline.retrieve(
        embedder.embed(query["question"]),
        scope=query["scope"],
        now=float(query_at),
        top_k=RAG_TOP_K,
        token_budget=RAG_TOKEN_BUDGET,
        count_tokens=utils.estimate_tokens,
        render_records=_render_records,
    )
    candidates = _envelope_candidates(evidence.records)
    extracted = _answer_from_candidates(candidates, query["truth"], earliest=False)
    answer_record = {
        "read_cost": _read_cost(evidence.token_count, extracted["answer"], None),
        "answer": extracted["answer"],
        "verdict": extracted["verdict"],
        "superseded_values_rejected": _superseded_rejected(query, extracted["answer"], superseded),
    }
    return {
        "query_id": query["query_id"],
        "class": query["class"],
        "measurement": query["measurement"],
        "arm": ARM_RAG,
        "pass": "primary",
        "answer_record": answer_record,
        "serving": {"served_gist": None, "max_level": None,
                    "items": [{"id": c["record_id"], "level": None, "serving": "record"}
                              for c in candidates]},
        "read_split": {"gist_tokens": 0, "record_tokens": evidence.token_count,
                       "served_tokens": evidence.token_count,
                       "token_counts_estimated": True},
        "drilldown_via": None,
        "matched": extracted["matched"],
        "missing": extracted["missing"],
    }


def answer_degraded(adapter: DMLAdapter, query: dict, *, query_at: int,
                    superseded: dict) -> dict:
    """Degraded-mode pass: empty lattice; the F5 drill-down must answer from RAG."""
    scope = query["scope"]
    report = adapter.retrieve_context(query["question"], as_of=float(query_at),
                                      **_scope_kwargs(scope))
    drilldown = report.get("drilldown")
    cost_read = ((report.get("cost") or {}).get("read") or {})
    candidates = []
    if drilldown is not None:
        candidates = _backend_candidates(drilldown.get("records") or [], scope)
    extracted = _answer_from_candidates(
        candidates, query["truth"], earliest=bool(query.get("requires_lineage")))
    answer_record = {
        "read_cost": _read_cost(cost_read.get("served_tokens"), extracted["answer"],
                                cost_read.get("drilldown_tokens")),
        "answer": extracted["answer"],
        "verdict": extracted["verdict"],
        "superseded_values_rejected": _superseded_rejected(query, extracted["answer"], superseded),
    }
    return {
        "query_id": query["query_id"],
        "class": query["class"],
        "measurement": query["measurement"],
        "arm": ARM_LATTICE_DEGRADED,
        "pass": "degraded",
        "answer_record": answer_record,
        "serving": _serving_evidence(report),
        "read_split": {
            "gist_tokens": cost_read.get("gist_tokens"),
            "record_tokens": cost_read.get("record_tokens"),
            "served_tokens": cost_read.get("served_tokens"),
            "token_counts_estimated": cost_read.get("token_counts_estimated"),
        },
        "drilldown_via": (
            None if drilldown is None else
            f"rag_failover:{drilldown.get('failover_reason')}:{drilldown.get('backend_used')}"
        ),
        "matched": extracted["matched"],
        "missing": extracted["missing"],
    }


# ---------------------------------------------------------------------------
# Measurements and gate verdicts.
# ---------------------------------------------------------------------------

def _total_tokens(row: dict) -> Optional[int]:
    read = row["answer_record"]["read_cost"]
    if read["input_tokens"] is None:
        return None
    return read["input_tokens"] + (read["drilldown_tokens"] or 0)


def _mean(values: list) -> Optional[float]:
    """Mean over known token totals; None when every total is unknown."""
    known = [v for v in values if v is not None]
    if not known:
        return None
    return round(sum(known) / len(known), 4)


def _rate(rows: list, key: str = "verdict", value: Any = VERDICT_CORRECT) -> dict:
    total = len(rows)
    hits = sum(1 for row in rows if row["answer_record"][key] == value)
    return {"correct": hits, "total": total,
            "rate": round(hits / total, 4) if total else None}


def _rows_for(rows: list, arm: str, classes: Iterable[str], pass_name: str = "primary") -> list:
    wanted = set(classes)
    return [r for r in rows
            if r["arm"] == arm and r["class"] in wanted and r["pass"] == pass_name]


def _per_class_tokens(rows: list) -> dict:
    out: dict[str, dict] = {}
    for row in rows:
        entry = out.setdefault(row["class"], {"tokens": [], "queries": 0})
        entry["tokens"].append(_total_tokens(row))
        entry["queries"] += 1
    return {
        cls: {"queries": e["queries"], "mean_total_tokens": _mean(e["tokens"])}
        for cls, e in sorted(out.items())
    }


def compute_measurements(rows: list, manifest: dict) -> dict:
    declared = manifest["measurements"]
    lattice_rows = _rows_for(rows, ARM_LATTICE, declared["read_cost"]["query_classes"])
    rag_rows = _rows_for(rows, ARM_RAG, declared["read_cost"]["query_classes"])

    lattice_tokens = [_total_tokens(r) for r in lattice_rows]
    rag_tokens = [_total_tokens(r) for r in rag_rows]
    lattice_mean = _mean(lattice_tokens)
    rag_mean = _mean(rag_tokens)
    gist_tokens = sum((r["read_split"]["gist_tokens"] or 0) for r in lattice_rows)
    record_tokens = sum((r["read_split"]["record_tokens"] or 0) for r in lattice_rows)
    drilldown = sum((r["answer_record"]["read_cost"]["drilldown_tokens"] or 0)
                    for r in lattice_rows)
    read_cost_verdict = (
        GATE_PASS if (lattice_mean is not None and rag_mean is not None
                      and lattice_mean < rag_mean) else GATE_FAIL
    )
    read_cost = {
        "gate": "the lattice must win decisively (charter)",
        "lattice": {
            "queries": len(lattice_rows),
            "mean_total_tokens": lattice_mean,
            "total_gist_tokens": gist_tokens,
            "total_record_tokens": record_tokens,
            "total_drilldown_tokens": drilldown,
            "per_class": _per_class_tokens(lattice_rows),
        },
        "rag": {
            "queries": len(rag_rows),
            "mean_total_tokens": rag_mean,
            "per_class": _per_class_tokens(rag_rows),
        },
        "verdict": read_cost_verdict,
        "margin": {
            "declared": None,
            "note": ("the charter predeclares the direction (lattice wins) but no "
                     "numeric margin; the measured ratio is exploratory"),
            "rag_to_lattice_ratio": (
                round(rag_mean / lattice_mean, 4)
                if lattice_mean and rag_mean else None
            ),
            "exploratory": True,
        },
    }

    cf_classes = declared["correction_fidelity"]["query_classes"]
    lattice_cf = _rows_for(rows, ARM_LATTICE, cf_classes)
    rag_cf = _rows_for(rows, ARM_RAG, cf_classes)
    lattice_cf_rate = _rate(lattice_cf)
    rag_cf_rate = _rate(rag_cf)
    correction_fidelity = {
        "gate": "the ledger must not regress vs RAG (charter)",
        "query_classes": cf_classes,
        "lattice": {
            **lattice_cf_rate,
            "superseded_values_rejected": _rate(
                [r for r in lattice_cf
                 if r["answer_record"]["superseded_values_rejected"] is not None],
                key="superseded_values_rejected", value=True),
        },
        "rag": {
            **rag_cf_rate,
            "superseded_values_rejected": _rate(
                [r for r in rag_cf
                 if r["answer_record"]["superseded_values_rejected"] is not None],
                key="superseded_values_rejected", value=True),
        },
        "verdict": (
            GATE_PASS
            if (lattice_cf_rate["rate"] is not None and rag_cf_rate["rate"] is not None
                and lattice_cf_rate["rate"] >= rag_cf_rate["rate"])
            else GATE_FAIL
        ),
    }

    gc_classes = declared["gist_correctness"]["query_classes"]
    lattice_gc = _rows_for(rows, ARM_LATTICE, gc_classes)
    cold_gist_rows = [r for r in lattice_gc if r["class"] == "cold_gist"]
    gist_served = sum(1 for r in cold_gist_rows if r["serving"]["served_gist"])
    gist_correctness = {
        "gate": "aged-node answers correct at the gist level, drill-down available (charter)",
        "query_classes": gc_classes,
        "lattice": {
            **_rate(lattice_gc),
            "cold_gist_served_from_gist": {"gist_served": gist_served,
                                           "total": len(cold_gist_rows)},
            "max_served_level": max(
                (r["serving"]["max_level"] or 0 for r in lattice_gc), default=0),
        },
        "rag": _rate(_rows_for(rows, ARM_RAG, gc_classes)),
        "verdict": GATE_EXPLORATORY,
        "exploratory_reason": "the charter predeclares no threshold for gist correctness",
    }

    ct_classes = declared["cookbook_transfer"]["query_classes"]
    ct_with = _rows_for(rows, ARM_LATTICE, ct_classes, pass_name="primary")
    ct_without = _rows_for(rows, ARM_LATTICE, ct_classes, pass_name="cookbook_without")
    cookbook_transfer = {
        "gate": "task N+1 success with vs without past-run memory (charter)",
        "query_classes": ct_classes,
        "with_memory": _rate(ct_with),
        "without_memory": _rate(ct_without),
        "delta_correct": _rate(ct_with)["correct"] - _rate(ct_without)["correct"],
        "with_mean_tokens": _mean([_total_tokens(r) for r in ct_with]),
        "without_mean_tokens": _mean([_total_tokens(r) for r in ct_without]),
        "verdict": GATE_EXPLORATORY,
        "exploratory_reason": "the charter predeclares no threshold for cookbook transfer",
    }

    fb_classes = declared["fallback"]["query_classes"]
    degraded_rows = _rows_for(rows, ARM_LATTICE_DEGRADED, fb_classes, pass_name="degraded")
    fallback = {
        "gate": "degraded-lattice drill-down to RAG produces correct answers (charter)",
        "query_classes": fb_classes,
        "lattice_degraded": {
            **_rate(degraded_rows),
            "drilldown_fired": sum(1 for r in degraded_rows
                                   if r["drilldown_via"] is not None),
        },
        "rag_same_queries": _rate(_rows_for(rows, ARM_RAG, fb_classes)),
        "verdict": GATE_EXPLORATORY,
        "exploratory_reason": "the charter predeclares no threshold for fallback",
    }

    gated = {"read_cost": read_cost["verdict"],
             "correction_fidelity": correction_fidelity["verdict"]}
    overall = GATE_PASS if all(v == GATE_PASS for v in gated.values()) else GATE_FAIL
    return {
        "read_cost": read_cost,
        "correction_fidelity": correction_fidelity,
        "gist_correctness": gist_correctness,
        "cookbook_transfer": cookbook_transfer,
        "fallback": fallback,
        "gate": {
            "predeclared_directions": {
                "read_cost": "lattice must win",
                "correction_fidelity": "lattice must not regress vs RAG",
                "gist_correctness": "measured; no predeclared threshold",
                "cookbook_transfer": "measured; no predeclared threshold",
                "fallback": "measured; no predeclared threshold",
            },
            "gated_verdicts": gated,
            "exploratory": ["gist_correctness", "cookbook_transfer", "fallback"],
            "overall": overall,
        },
    }


# ---------------------------------------------------------------------------
# Seal, dry-run, evidence writing.
# ---------------------------------------------------------------------------

def _read_totals(rows: list, arm: str, classes: Iterable[str]) -> dict:
    """Read-side totals over known token values; None stays None."""
    selected = _rows_for(rows, arm, classes)

    def _total(values: list) -> Optional[int]:
        if any(v is None for v in values):
            return None
        total = 0
        for value in values:
            total += int(value)
        return total

    return {
        "queries": len(selected),
        "input_tokens": _total([_total_tokens(row) for row in selected]),
        "output_tokens": _total(
            [row["answer_record"]["read_cost"]["output_tokens"] for row in selected]),
    }


def _lifecycle_economics(ledger: dict, phase_economics: dict, rows: list,
                         manifest: dict) -> dict:
    """Full lifecycle economics: M12 consumer ledger + declared estimator view.

    ``ledger`` is the adapter's final M12 snapshot (exact call counts;
    consumer-usage tokens, ``None`` while usage is unknown). The estimator
    view is the runner's own deterministic measurement, declared with its
    method, never presented as consumer usage. The RAG arm's lifecycle ledger
    is the architectural zero: it has no summarizer at all.
    """
    read_classes = manifest["measurements"]["read_cost"]["query_classes"]
    lattice_read = _read_totals(rows, ARM_LATTICE, read_classes)
    rag_read = _read_totals(rows, ARM_RAG, read_classes)
    estimated = phase_economics["estimated"]
    write_maintenance = (estimated["write"]["total_tokens"]
                         + estimated["maintenance"]["total_tokens"])

    def net(read: dict, write_maintenance_tokens: int) -> dict:
        read_total = None
        if read["input_tokens"] is not None and read["output_tokens"] is not None:
            read_total = read["input_tokens"] + read["output_tokens"]
        return {
            "read": read,
            "write_maintenance_tokens": write_maintenance_tokens,
            "lifecycle_total_tokens": (
                read_total + write_maintenance_tokens if read_total is not None else None
            ),
        }

    return {
        "consumer_reported": {
            "note": ("M12 lifecycle ledger: exact call counts; consumer-usage "
                     "tokens. DummySummarizer reports no usage, so tokens are "
                     "None (never zero-filled, never estimator-recounted)."),
            ARM_LATTICE: ledger,
            ARM_RAG: m12_metering.zero_lifecycle_cost_ledger(),
        },
        "estimator_derived": {
            "method": EstimatorUsageSummarizer.ESTIMATOR_METHOD,
            "token_counts_estimated": True,
            "note": ("the same estimator as the read side; measures the local "
                     "lexical summarizer's derivable token volume; not consumer "
                     "usage"),
            ARM_LATTICE: estimated,
            ARM_RAG: {"write": {"summarizer_calls": 0, "input_tokens": 0,
                                "output_tokens": 0, "total_tokens": 0},
                      "maintenance": {"summarizer_calls": 0, "input_tokens": 0,
                                      "output_tokens": 0, "total_tokens": 0}},
        },
        "phases": phase_economics["phases"],
        "net": {
            "note": ("read side estimator-derived (existing read-cost "
                     "measurement); write+maintenance estimator-derived per the "
                     "declared method; the lifecycle totals mix no consumer "
                     "values"),
            "token_counts_estimated": True,
            ARM_LATTICE: net(lattice_read, write_maintenance),
            ARM_RAG: net(rag_read, 0),
        },
    }


def dry_run(workload_dir: Path) -> dict:
    """Validate the seal and the workload's structure; build nothing."""
    manifest = gen.verify_seal(Path(workload_dir))
    events, queries, _manifest = gen.read_workload(Path(workload_dir))

    problems = []
    declared = manifest.get("measurements") or {}
    if set(declared) != {"read_cost", "correction_fidelity", "gist_correctness",
                         "cookbook_transfer", "fallback"}:
        problems.append("manifest must declare exactly the five gate measurements")
    for name, decl in declared.items():
        for cls in decl.get("query_classes", []):
            if cls not in gen._QUERY_CLASSES:
                problems.append(f"measurement {name} declares unknown class {cls}")
    schedule = manifest.get("aging_schedule") or []
    sim = manifest.get("sim_clock") or {}
    if (not schedule or schedule != sorted(set(schedule))
            or any(type(t) is not int for t in schedule)
            or any(t < sim.get("epoch_seconds", 0) or t > sim.get("query_at", 0)
                   for t in schedule)):
        problems.append("aging_schedule must be sorted unique sim times within the horizon")
    seen = set()
    for query in queries:
        record = query.get("answer_record") or {}
        if any(record.get(key) is not None for key in ("answer", "verdict", "superseded_values_rejected")):
            problems.append(f"{query.get('query_id')}: answer_record is not empty")
        if any((record.get("read_cost") or {}).get(key) is not None
               for key in ("input_tokens", "output_tokens", "drilldown_tokens")):
            problems.append(f"{query.get('query_id')}: read_cost is not empty")
        seen.add(query["class"])
    missing = [cls for cls in (declared.get("read_cost") or {}).get("query_classes", [])
               if cls not in seen]
    if missing:
        problems.append(f"query battery lacks classes: {missing}")
    if problems:
        raise RunnerError("workload structure invalid: " + "; ".join(problems))
    return {
        "dry_run": "valid",
        "workload_id": manifest["workload_id"],
        "set_digest": manifest["set_digest"],
        "event_stream_digest": manifest["event_stream_digest"],
        "event_count": manifest["event_count"],
        "query_count": manifest["query_count"],
        "query_counts": manifest["query_counts"],
        "aging_passes": len(schedule),
        "query_at": sim.get("query_at"),
        "measurements": sorted(declared),
    }


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, indent=1, ensure_ascii=True) + "\n",
                    encoding="utf-8")


def _write_evidence(out_dir: Path, rows: list[dict], summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    answers_path = out_dir / "answers.jsonl"
    with answers_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
    summary_path = out_dir / "summary.json"
    _write_json(summary_path, summary)
    lines = []
    for path in (answers_path, summary_path):
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(workload_dir: Path, out_dir: Path, *, seed: int = 0,
        compaction_policy: str = COMPACTION_POLICY_EAGER,
        compactor: str = COMPACTOR_MODEL_ONLY,
        access_gated: bool = False) -> dict:
    """Execute both arms over the sealed workload and emit the evidence pack.

    ``compaction_policy`` (M14 Track A) is the lattice arms' declared
    compaction policy: ``eager`` (default; the historical behavior,
    byte-unchanged answers) or ``lazy`` (verbatim ingest, per-crossing
    compaction, and the idle-batch window between the aging replay and the
    query phase). Undeclared values fail closed.

    ``compactor`` (M15 Track A) is the declared compactor tier:
    ``model-only`` (default; every compaction escalates to the summarizer —
    the historical behavior) or ``extractive-first`` (the deterministic
    extractive tier compacts admissible records with zero model calls and
    fail-closed escalation of everything else). Undeclared values fail
    closed.

    ``access_gated`` (M15 Track B) declares access-gated compaction on the
    lazy scheduler: a cold node's compaction is authorized only by a
    receipted read access (served, co-served, or lineage-drilled, plus the
    lineage sources of accessed gists); never-accessed cold arcs serve
    verbatim. The honest rule for this sealed workload: the pre-query idle
    window sees ONLY reads that already happened — the runner never uses
    query-schedule knowledge to pre-compact (that would be leakage into the
    gate). Gating requires the lazy policy; anything else fails closed.
    """
    workload_dir = Path(workload_dir)
    out_dir = Path(out_dir)
    if compaction_policy not in COMPACTION_POLICIES:
        raise RunnerError(f"compaction policy admits only {COMPACTION_POLICIES!r}")
    if compactor not in COMPACTOR_DECLARATIONS:
        raise RunnerError(f"compactor admits only {COMPACTOR_DECLARATIONS!r}")
    if access_gated and compaction_policy != COMPACTION_POLICY_LAZY:
        raise RunnerError("access-gated compaction requires the lazy compaction policy")
    manifest = gen.verify_seal(workload_dir)  # fail-closed on any divergence
    events, queries, _ = gen.read_workload(workload_dir)
    event_bytes = (workload_dir / "events.jsonl").read_bytes()
    expected_digest = gen.event_stream_digest(event_bytes)
    if expected_digest != manifest["event_stream_digest"]:
        raise RunnerError("event stream digest disagrees with a valid seal")
    query_at = int(manifest["sim_clock"]["query_at"])
    schedule = [int(t) for t in manifest["aging_schedule"]]
    superseded = _superseded_values_by_fact(events)
    embedder = LonghaulLexicalEmbedder()

    state_dir = out_dir / "state"
    rows: list[dict] = []

    # --- LATTICE arm (primary + cookbook "with") --------------------------
    probe = EstimatorUsageSummarizer(DummySummarizer())
    # M15 Track A: under the extractive-first declaration the estimator sits
    # INSIDE the tier — its counters measure exactly the model-tier volume,
    # while the metered ledger receipts every compaction with its tier split.
    lattice_summarizer: Summarizer = (
        ExtractiveFirstSummarizer(probe)
        if compactor == COMPACTOR_EXTRACTIVE_FIRST else probe
    )
    lattice = build_lattice_adapter(state_dir / ARM_LATTICE, summarizer=lattice_summarizer)
    # M14 Track A: the declared compaction policy binds before any ingestion;
    # the store setter is fail-closed (the value was validated above).
    lattice.store.compaction_policy = compaction_policy
    if access_gated:
        # M15 Track B: reads drive compaction; the store setter is fail-closed.
        lattice.store.access_gated_compaction = True
    lattice_digest = gen.event_stream_digest(event_bytes)
    checkpoint_names = _lifecycle_checkpoints(compaction_policy)
    checkpoints: list[tuple] = []

    def snapshot(index: int) -> None:
        checkpoints.append((checkpoint_names[index],
                            lattice.lifecycle_cost_ledger(), probe.cumulative(),
                            lattice.compactor_attribution()))

    try:
        snapshot(0)
        lattice_ingest = ingest_lattice(lattice, events, key_prefix="m11:longhaul:primary")
        snapshot(1)
        lattice_aging = replay_aging_schedule(lattice, schedule,
                                              access_gated=access_gated)
        snapshot(2)
        idle_batch = None
        if compaction_policy == COMPACTION_POLICY_LAZY:
            # M14 Track A: the maintenance routine while the lattice is idle —
            # after the aging replay, before any query — so every cold arc
            # holds a gist when its queries run (the ordering invariant).
            # M15 Track B: under access gating the window compacts only the
            # cold nodes with receipted read access; at this sealed
            # workload's geometry no dispatch has run yet, so the honest
            # window compacts nothing and cold arcs serve verbatim.
            idle_batch = idle_batch_window(lattice, now=query_at,
                                           access_gated=access_gated)
            snapshot(3)
        ordering = _cold_gist_ordering(lattice.store, access_gated=access_gated)
        for query in queries:
            rows.append(answer_lattice(lattice, query, query_at=query_at,
                                       superseded=superseded))
        snapshot(len(checkpoint_names) - 1)
        lattice_cost = {
            bucket: dict(counters) for bucket, counters in lattice._cost_ledger.items()
        }
        lattice_maintenance_cost = lattice.maintenance_cost()
        lattice_lifecycle_ledger = lattice.lifecycle_cost_ledger()
        lattice_trigger_attribution = lattice.store.compaction_trigger_report()
        lattice_compactor_attribution = lattice.compactor_attribution()
    finally:
        lattice.close(persist=False)
    phase_economics = _phase_economics(checkpoints)
    # M14: every ledger-receipted summarizer call is trigger-attributed by
    # the store's compaction log; a divergence fails the run closed.
    ledger_summarizer_calls = 0
    for bucket in ("write", "maintenance"):
        counters = lattice_lifecycle_ledger[bucket]
        if not isinstance(counters, dict):
            raise RunnerError("lifecycle ledger bucket is not a mapping")
        ledger_summarizer_calls += int(counters["summarizer_calls"])
    if lattice_trigger_attribution["calls"] != ledger_summarizer_calls:
        raise RunnerError(
            "compaction trigger log / lifecycle ledger call-count divergence: "
            f"{lattice_trigger_attribution['calls']} != {ledger_summarizer_calls}")
    # M15 Track A: the store's per-compactor split and the metered ledger's
    # compactor attribution must agree exactly, per tier, on every call.
    for tier in COMPACTOR_TIERS:
        store_tier_calls = lattice_trigger_attribution["compactors"][tier]["calls"]
        metered_tier_calls = sum(
            int(lattice_compactor_attribution[bucket][f"{tier}_calls"])
            for bucket in ("write", "maintenance"))
        if store_tier_calls != metered_tier_calls:
            raise RunnerError(
                f"compactor attribution divergence ({tier}): store log "
                f"{store_tier_calls} != metered ledger {metered_tier_calls}")

    # --- LATTICE arm, cookbook ablation ("without" past-episode records) ---
    ablation_summarizer = (
        ExtractiveFirstSummarizer(DummySummarizer())
        if compactor == COMPACTOR_EXTRACTIVE_FIRST else None
    )
    ablation = build_lattice_adapter(state_dir / "lattice_no_cookbook",
                                     summarizer=ablation_summarizer)
    # M14: identical semantics — the same declared policy and, under lazy,
    # the same idle-batch window before its queries.
    ablation.store.compaction_policy = compaction_policy
    if access_gated:
        ablation.store.access_gated_compaction = True
    try:
        def is_cookbook(event):
            return event["metadata"].get("entity_kind") == "cookbook"
        ablation_ingest = ingest_lattice(
            ablation, events, key_prefix="m11:longhaul:ablation", exclude=is_cookbook)
        replay_aging_schedule(ablation, schedule, access_gated=access_gated)
        ablation_idle = None
        if compaction_policy == COMPACTION_POLICY_LAZY:
            ablation_idle = idle_batch_window(ablation, now=query_at,
                                              access_gated=access_gated)
        for query in queries:
            if query["class"] != "cookbook_transfer":
                continue
            rows.append(answer_lattice(ablation, query, query_at=query_at,
                                       superseded=superseded,
                                       pass_name="cookbook_without"))
    finally:
        ablation.close(persist=False)

    # --- RAG arm (identical bytes, no aging) -------------------------------
    rag = build_rag_baseline(state_dir / ARM_RAG / "baseline.sqlite3")
    rag_digest = gen.event_stream_digest(event_bytes)
    try:
        rag_ingest = ingest_rag(rag, events, embedder)
        for query in queries:
            rows.append(answer_rag(rag, embedder, query, query_at=query_at,
                                   superseded=superseded))
    finally:
        rag.close()

    # --- Degraded-mode fallback pass (empty lattice, archive drill-down) ---
    degraded = build_lattice_adapter(state_dir / ARM_LATTICE_DEGRADED)
    try:
        attach_event_archive(degraded, events, embedder)
        for query in queries:
            if query["class"] not in manifest["measurements"]["fallback"]["query_classes"]:
                continue
            rows.append(answer_degraded(degraded, query, query_at=query_at,
                                        superseded=superseded))
    finally:
        degraded.close(persist=False)

    parity = {
        "event_stream_digest": expected_digest,
        "arms": {ARM_LATTICE: lattice_digest, ARM_RAG: rag_digest},
        "equal": lattice_digest == rag_digest == expected_digest,
    }
    if not parity["equal"]:
        raise RunnerError("arm event-stream digests diverge")

    measurements = compute_measurements(rows, manifest)
    summary = {
        "schema": SUMMARY_SCHEMA,
        "runner": RUNNER_VERSION,
        "seed": seed,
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
        "aging_schedule": schedule,
        "parity": parity,
        "compaction": {
            "policy": compaction_policy,
            "access_gated": bool(access_gated),
            "idle_batch_window": idle_batch,
            "ordering_invariant": ordering,
            "trigger_attribution": lattice_trigger_attribution,
            "ledger_summarizer_calls": ledger_summarizer_calls,
            "attribution_complete": True,  # a divergence raised above
            # M15 Track A: the declared compactor tier and the measured
            # extractive/model split (store receipts cross-checked against
            # the metered ledger above).
            "compactor": {
                "tier": compactor,
                "metered_attribution": lattice_compactor_attribution,
            },
        },
        "arms": {
            ARM_LATTICE: {
                "ingest": lattice_ingest,
                "aging_passes": lattice_aging,
                "cost_ledger": lattice_cost,
                "maintenance_cost_tokens": lattice_maintenance_cost,
                "token_counts_estimated": True,
            },
            "lattice_no_cookbook": {"ingest": ablation_ingest,
                                    "idle_batch_window": ablation_idle},
            ARM_RAG: {
                "ingest": rag_ingest,
                "presentation": {"top_k": RAG_TOP_K, "token_budget": RAG_TOKEN_BUDGET,
                                 "count_tokens": "utils.estimate_tokens",
                                 "render": "record lines"},
            },
            ARM_LATTICE_DEGRADED: {"lattice_events": 0,
                                   "archive_events": len(events)},
        },
        "answer_rows": len(rows),
        "measurements": measurements,
        "lifecycle_economics": _lifecycle_economics(
            lattice_lifecycle_ledger, phase_economics, rows, manifest),
        "accounting": {
            "unknown_stays_none": True,
            "no_model_calls": True,
            "answering": "retrieval + verbatim metadata truth matching",
        },
    }
    _write_evidence(out_dir, rows, summary)
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True, help="sealed workload directory")
    parser.add_argument("--out", help="evidence output directory")
    parser.add_argument("--seed", type=int, default=0,
                        help="recorded run seed (the runner makes no stochastic choices)")
    parser.add_argument("--compaction-policy", choices=COMPACTION_POLICIES,
                        default=COMPACTION_POLICY_EAGER,
                        help="the lattice arms' declared compaction policy "
                             "(M14 Track A; default: eager, the historical behavior)")
    parser.add_argument("--compactor", choices=COMPACTOR_DECLARATIONS,
                        default=COMPACTOR_MODEL_ONLY,
                        help="the declared compactor tier (M15 Track A): "
                             "model-only (default, the historical behavior — "
                             "every compaction escalates to the summarizer) or "
                             "extractive-first (deterministic extractive tier "
                             "with fail-closed model escalation)")
    parser.add_argument("--compaction-access-gated", action="store_true",
                        help="M15 Track B: gate lazy compaction on receipted read "
                             "access (requires --compaction-policy lazy; "
                             "never-accessed cold arcs serve verbatim)")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate the workload seal and structure only")
    args = parser.parse_args(argv)

    if args.compaction_access_gated and args.compaction_policy != COMPACTION_POLICY_LAZY:
        print(json.dumps({"error": "--compaction-access-gated requires "
                                   "--compaction-policy lazy"}), file=sys.stderr)
        return 2

    if args.dry_run:
        try:
            report = dry_run(Path(args.workload))
        except (gen.SealError, gen.SchemaError, RunnerError) as exc:
            print(json.dumps({"dry_run": "invalid", "error": str(exc)}, indent=1))
            return 1
        report["compaction_policy"] = args.compaction_policy
        report["compactor"] = args.compactor
        print(json.dumps(report, indent=1, sort_keys=True))
        return 0

    if not args.out:
        print(json.dumps({"error": "--out is required unless --dry-run"}), file=sys.stderr)
        return 2
    try:
        summary = run(Path(args.workload), Path(args.out), seed=args.seed,
                      compaction_policy=args.compaction_policy,
                      compactor=args.compactor,
                      access_gated=args.compaction_access_gated)
    except (gen.SealError, gen.SchemaError, RunnerError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    gate = summary["measurements"]["gate"]
    print(json.dumps({"out": args.out, "answer_rows": summary["answer_rows"],
                      "compaction_policy": summary["compaction"]["policy"],
                      "compactor": summary["compaction"]["compactor"]["tier"],
                      "access_gated": summary["compaction"]["access_gated"],
                      "gate": gate}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
