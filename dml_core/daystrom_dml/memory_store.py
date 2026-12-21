"""Core Daystrom Memory Lattice implementation."""
from __future__ import annotations

import heapq
import copy
import hashlib
import logging
import math
import random
import threading
import time
from dataclasses import dataclass, field
from collections import OrderedDict
from typing import Callable, Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import utils
from .extractive_compactor import (
    COMPACTOR_EXTRACTIVE,
    COMPACTOR_MODEL,
    COMPACTOR_TIERS,
    USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE,
)
from .vector_backend import VectorBackend, get_vector_backend
from .summarizer import Summarizer


LOGGER = logging.getLogger(__name__)
LATTICE_PLACEMENT_POLICY = "semantic-topic-time-v1"
MERGE_SCOPE_KEYS = (
    "tenant_id", "client_id", "session_id", "instance_id", "thread_id",
    "project_id", "relationship_id", "kind", "phase",
    "source_trust", "memory_state", "claim_key", "expires_at",
)

# M14 Track A (charter 2026-12-14): the declared compaction policy.
# ``eager`` is the historical behavior and the default — byte-unchanged:
# write paths cache a generated summary at ingest/merge, and every aging pass
# compacts every sub-threshold active node, re-compacting earlier gists up
# the abstraction ladder. ``lazy`` stores verbatim level-0 records (no
# write-path summarizer call at all) and compacts a node exactly once — when
# decay first crosses the coldness threshold — with any crossing the aging
# schedule never witnessed deferred to the explicit idle-batch window
# (``compact_idle_batch``). Every summarizer call the store issues is
# attributed to its trigger in the store's compaction log.
COMPACTION_POLICY_EAGER = "eager"
COMPACTION_POLICY_LAZY = "lazy"
COMPACTION_POLICIES = (COMPACTION_POLICY_EAGER, COMPACTION_POLICY_LAZY)
TRIGGER_INGEST = "ingest"
TRIGGER_AGING_THRESHOLD = "aging_threshold"
TRIGGER_IDLE_BATCH = "idle_batch"
COMPACTION_TRIGGERS = (TRIGGER_INGEST, TRIGGER_AGING_THRESHOLD, TRIGGER_IDLE_BATCH)

# M15 Track B (charter 2026-12-16): access-gated compaction. Under the lazy
# policy a deployment may declare gating: a cold node's compaction is
# authorized only by observed reads — receipted retrieval dispatches that
# served it (verbatim record or gist), co-served it as a lineage source, or
# lineage-drilled it — plus the lineage sources of any accessed gist. A
# never-accessed cold node stays verbatim and serves its verbatim record
# (the cached_summary text fallback; correctness-safe — the verbatim record
# is an information superset of its gist). Gating reflects a real
# deployment: reads drive compaction. Decay derives candidacy, never
# authorization; the access journal below is the only authorization input,
# and it is fed exclusively by receipted dispatch records — never
# heuristics.
ACCESS_VIA_SERVED = "served"
ACCESS_VIA_CO_SERVED = "co_served"
ACCESS_VIA_LINEAGE_DRILL = "lineage_drilldown"
ACCESS_VIAS = (ACCESS_VIA_SERVED, ACCESS_VIA_CO_SERVED, ACCESS_VIA_LINEAGE_DRILL)


def _merge_disabled(meta: Dict) -> bool:
    return (
        str(meta.get("no_merge") or "").strip().lower() in {"1", "true", "yes", "on"}
        or str(meta.get("merge_policy") or "").strip().lower() == "never"
    )


def _text_digest(text: str) -> str:
    """Content binding for derived-node staleness checks (F2)."""

    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


@dataclass
class MemoryItem:
    """Container for a single memory element."""

    id: int
    text: str
    embedding: np.ndarray
    timestamp: float
    salience: float
    fidelity: float
    level: int
    meta: Optional[Dict] = field(default_factory=dict)
    summary_of: List[int] = field(default_factory=list)

    @property
    def children(self) -> List[int]:
        if self.summary_of:
            return list(self.summary_of)
        return [self.id]

    def cached_summary(self, max_len: int = 256) -> str:
        if self.meta and self.meta.get("summary_stale"):
            return ""
        summary = ""
        if self.meta is not None:
            decision = self.meta.get("content_update_decision")
            updated = (isinstance(decision, dict)
                       and decision.get("schema_version") == "dml-content-update-decision-v1")
            # A receipted edit retains old metadata as provenance. Its cached
            # summary predates the corrected text and cannot ground a response.
            if not updated:
                summary = str(self.meta.get("summary") or "").strip()
        if summary:
            if len(summary) > max_len:
                return summary[: max_len - 3] + "..."
            return summary
        text = (self.text or "").strip()
        if len(text) <= max_len:
            return text
        return text[: max_len - 3] + "..."

    def to_dict(self) -> Dict:
        return {
            "schema_version": 1,
            "id": self.id,
            "text": self.text,
            "timestamp": self.timestamp,
            "salience": self.salience,
            "fidelity": self.fidelity,
            "level": self.level,
            "meta": self.meta,
            "summary_of": self.summary_of,
            "embedding": utils.ensure_serializable(self.embedding),
            "children": self.children,
        }


class MemoryStore:
    """Implements storage, retrieval and ageing for the DML."""

    def __init__(
        self,
        summarizer: Summarizer,
        *,
        beta_a: float,
        beta_r: float,
        eta: float,
        gamma: float,
        kappa: float,
        tau_s: float,
        theta_merge: float,
        K: int,
        capacity: int,
        start_aging_loop: bool = True,
        enable_quality_on_retrieval: bool = False,
        similarity_threshold: float = 0.0,
        level_weight: float = 0.25,
        ann_min_items: int = 0,
        ann_candidate_multiplier: int = 8,
        scope_cache_bytes: int = 64 * 1024 * 1024,
        aging_callback: Optional[Callable[[], None]] = None,
        vector_backend: VectorBackend | None = None,
        compaction_policy: str = COMPACTION_POLICY_EAGER,
    ) -> None:
        self.summarizer = summarizer
        self.beta_a = beta_a
        self.beta_r = beta_r
        self.eta = eta
        self.gamma = gamma
        self.kappa = kappa
        self.tau_s = tau_s
        self.theta_merge = theta_merge
        self.K = max(1, K)
        self.capacity = max(1, capacity)
        self._items: List[MemoryItem] = []
        self._id = 0
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._lineage: Dict[int, MemoryItem] = {}
        self._repair_queue: List[int] = []
        self._cache_version = 0
        self._embedding_cache_version = -1
        self._embedding_cache_dim = 0
        self._embedding_cache_items: List[MemoryItem] = []
        self._embedding_cache_matrix: Optional[np.ndarray] = None
        self._scope_buckets = None
        self._scope_matrices = OrderedDict()
        self._scope_cache_bytes = max(0, scope_cache_bytes)
        self._ann_indexes = {}
        self._ann_min_items = max(0, ann_min_items)
        self._ann_candidate_multiplier = max(1, ann_candidate_multiplier)
        self.quality_threshold = -0.1
        self.similarity_threshold = float(max(-1.0, min(1.0, similarity_threshold)))
        # Gist-first ranking (F3): abstraction level is a load-bearing score term,
        # so a gist outranks an equally similar raw record.
        self.level_weight = float(max(0.0, level_weight))
        # Expensive quality/repair checks can be deferred to a maintenance pass.
        self.enable_quality_on_retrieval = bool(enable_quality_on_retrieval)
        self._vector_backend = vector_backend if vector_backend is not None else get_vector_backend()
        self._aging_thread: Optional[threading.Thread] = None
        self._aging_callback = aging_callback
        self._compaction_log: List[Dict] = []
        # M15 Track B: the receipted access journal and its lineage-closed
        # set — the only authorization input to access-gated compaction.
        self._access_log: List[Dict] = []
        self._accessed_ids: set = set()
        self._access_gated = False
        # The most recent abstraction pass's gate outcome (gated = cold,
        # uncompacted, candidacy confirmed by decay, but no receipted read
        # access — skipped and left verbatim). Ungated passes report an
        # empty gated set.
        self._last_gate_outcome: Dict = {
            "trigger": None, "compacted_ids": [], "gated_ids": []}
        self.compaction_policy = compaction_policy  # the setter is the fail-closed check
        if start_aging_loop:
            self.start_aging()

    @property
    def compaction_policy(self) -> str:
        """The declared compaction policy (M14): ``eager`` or ``lazy``."""
        return self._compaction_policy

    @compaction_policy.setter
    def compaction_policy(self, value: str) -> None:
        if value not in COMPACTION_POLICIES:
            raise ValueError(f"compaction policy must be one of {COMPACTION_POLICIES!r}")
        self._compaction_policy = value

    @property
    def access_gated_compaction(self) -> bool:
        """Whether lazy compaction is gated on receipted read access (M15 Track B)."""
        return self._access_gated

    @access_gated_compaction.setter
    def access_gated_compaction(self, value: bool) -> None:
        value = bool(value)
        if value and self._compaction_policy != COMPACTION_POLICY_LAZY:
            # Gating is a lazy-scheduler property: eager's write-path and
            # ladder compaction semantics are byte-frozen historical
            # behavior and admit no access condition.
            raise ValueError(
                "access-gated compaction requires the lazy compaction policy")
        self._access_gated = value

    def start_aging(self) -> None:
        if not (self._aging_thread and self._aging_thread.is_alive()):
            self._aging_thread = threading.Thread(
                target=self._aging_loop, name="dml-aging", daemon=True
            )
            self._aging_thread.start()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def close(self) -> None:
        self._stop_event.set()
        if self._aging_thread and self._aging_thread.is_alive():
            self._aging_thread.join(timeout=1.0)

    def ingest(
        self,
        text: str,
        embedding: np.ndarray,
        *,
        salience: float = 1.0,
        fidelity: float = 1.0,
        level: int = 0,
        meta: Optional[Dict] = None,
    ) -> Tuple[MemoryItem, bool]:
        now = time.time()
        enriched_meta = dict(meta or {})
        with self._lock:
            merged = None
            if not _merge_disabled(enriched_meta):
                merged = self._try_merge(
                    text,
                    embedding,
                    salience,
                    meta=enriched_meta,
                )
            if merged:
                return merged, True
            item = MemoryItem(
                id=self._next_id(),
                text=text,
                embedding=np.asarray(embedding, dtype=np.float32),
                timestamp=now,
                salience=float(salience),
                fidelity=float(max(0.0, min(1.0, fidelity))),
                level=int(level),
                meta=enriched_meta,
            )
            self._cache_summary(item, text)
            item.summary_of = [item.id]
            self._assign_lattice_placement(item)
            self._register_lineage(item)
            self._items.append(item)
            self._invalidate_embedding_cache()
            self._enforce_capacity()
            return item, False

    def retrieve(
        self,
        query_embedding: np.ndarray,
        top_k: Optional[int] = 6,
        *,
        similarity_threshold: Optional[float] = None,
    ) -> List[MemoryItem]:
        with self._lock:
            now = time.time()
            if not self._items:
                return []
            query_vec = np.asarray(query_embedding, dtype=np.float32)
            candidates, key_matrix = self._embedding_snapshot(query_vec.size)
            candidates = [item for item in candidates if not self._derived_summary_stale(item)]
            if not candidates:
                return []
            if key_matrix is not None:
                key_matrix = np.stack([item.embedding for item in candidates]).astype(np.float32)
            scores, similarities = self._score_candidates(
                candidates, query_vec, now, key_matrix=key_matrix
            )
            return self._select_top_items(
                candidates, query_vec, top_k, now, scores, similarities,
                similarity_threshold=similarity_threshold,
            )

    def retrieve_filtered(
        self,
        query_embedding: np.ndarray,
        *,
        tenant_id: str,
        client_id: Optional[str] = None,
        session_id: Optional[str] = None,
        instance_id: Optional[str] = None,
        kinds: Optional[Iterable[str]] = None,
        top_k: Optional[int] = 6,
        strict_scope: bool = False,
        as_of: Optional[float] = None,
        eligible: Optional[Callable[[MemoryItem], bool]] = None,
        similarity_threshold: Optional[float] = None,
    ) -> List[MemoryItem]:
        """Retrieve memories scoped by tenant/client/session/instance/kind.

        ``similarity_threshold`` overrides the store's default for this call only;
        it is applied inside the lock and never mutates the store attribute, so
        concurrent per-request thresholds cannot race (F7).
        """

        with self._lock:
            query_vec = np.asarray(query_embedding, dtype=np.float32)
            allowed_kinds = None if kinds is None else frozenset(kinds)
            if strict_scope:
                scope = (tenant_id, client_id, session_id, instance_id)
                cache_key = (scope, query_vec.size, allowed_kinds)
                source, matrix = self._scoped_embedding_snapshot(cache_key)
                if matrix is not None and top_k is not None:
                    source, matrix = self._ann_candidates(cache_key, source, matrix, query_vec, top_k)
            else:
                source, matrix = self._items, None
            candidates = [
                item
                for item in source
                if not self._derived_summary_stale(item)
                and self._matches_filters(
                    item,
                    tenant_id=tenant_id,
                    client_id=client_id,
                    session_id=session_id,
                    instance_id=instance_id,
                    kinds=allowed_kinds,
                    strict_scope=strict_scope,
                ) and (eligible is None or eligible(item))
            ]
            if not candidates:
                return []
            now = time.time() if as_of is None else as_of
            candidates = self._filter_dimension_compatible(candidates, query_vec.size)
            if not candidates:
                return []
            if matrix is not None and len(candidates) != len(source):
                # Revalidate mutable metadata before using cached scope membership.
                matrix = None
            scores, similarities = self._score_candidates(candidates, query_vec, now, key_matrix=matrix)
            return self._select_top_items(
                candidates, query_vec, top_k, now, scores, similarities,
                similarity_threshold=similarity_threshold,
            )

    def retrieve_filtered_for_catalog(
        self,
        query_embedding: np.ndarray,
        *,
        tenant_id: str,
        client_id: Optional[str] = None,
        session_id: Optional[str] = None,
        instance_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        project_id: Optional[str] = None,
        relationship_id: Optional[str] = None,
        top_k: int = 6,
    ) -> List[MemoryItem]:
        """Bounded strict-scope retrieval without quality-repair mutations."""

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            return []
        query_vec = np.asarray(query_embedding, dtype=np.float32)
        if query_vec.ndim != 1 or query_vec.size < 1 or not np.all(np.isfinite(query_vec)):
            return []
        now = time.time()
        selected: List[Tuple[float, int, int, MemoryItem]] = []
        with self._lock:
            for ordinal, item in enumerate(self._items):
                meta = item.meta or {}
                if self._derived_summary_stale(item):
                    continue
                if not self._matches_filters(
                    item,
                    tenant_id=tenant_id,
                    client_id=client_id,
                    session_id=session_id,
                    instance_id=instance_id,
                    kinds=None,
                    strict_scope=True,
                ):
                    continue
                if any(
                    meta.get(name) != expected
                    for name, expected in (
                        ("thread_id", thread_id),
                        ("project_id", project_id),
                        ("relationship_id", relationship_id),
                    )
                ):
                    continue
                embedding = np.asarray(item.embedding, dtype=np.float32)
                if embedding.ndim != 1 or embedding.size != query_vec.size or not np.all(np.isfinite(embedding)):
                    continue
                similarity = float(utils.cosine_similarity(embedding, query_vec))
                if not math.isfinite(similarity) or similarity < self.similarity_threshold:
                    continue
                score = float(self._score_item(item, query_vec, now, similarity=similarity))
                if not math.isfinite(score):
                    continue
                entry = (score, -int(item.id), -ordinal, item)
                if len(selected) < top_k:
                    heapq.heappush(selected, entry)
                elif entry[:3] > selected[0][:3]:
                    heapq.heapreplace(selected, entry)
        selected.sort(key=lambda entry: (-entry[0], -entry[1], -entry[2]))
        return [entry[3] for entry in selected]

    def items(self) -> Sequence[MemoryItem]:
        with self._lock:
            return list(self._items)

    def servable_items(self) -> List[MemoryItem]:
        """Active items that pass the stale-derived-summary filter (F2).

        The semantic retrieval paths apply ``_derived_summary_stale``
        internally, so callers that scan ``items()`` directly (the literal
        retriever and recent-context fallback) must opt in here to avoid
        surfacing a corrected source's stale gist.
        """
        with self._lock:
            return [item for item in self._items if not self._derived_summary_stale(item)]

    def find_filtered_by_handles(
        self,
        *,
        handles: Iterable[str],
        tenant_id: str,
        client_id: Optional[str] = None,
        session_id: Optional[str] = None,
        instance_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        project_id: Optional[str] = None,
        relationship_id: Optional[str] = None,
        limit: int = 1,
    ) -> List[MemoryItem]:
        """Resolve a bounded set of exact context-page handles in strict scope.

        This deliberately scans under the store lock without copying the whole
        lattice into an intermediate list. Returned objects are read-only by
        contract; page-catalog adapters must copy selected payload metadata.
        """

        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            return []
        ordered_handles = []
        for index, value in enumerate(handles):
            if index >= limit:
                return []
            handle = str(value).strip()
            if len(handle) > 1024:
                return []
            if handle and handle not in ordered_handles:
                ordered_handles.append(handle)
        if not ordered_handles:
            return []
        handle_set = set(ordered_handles)
        found: Dict[str, MemoryItem] = {}
        with self._lock:
            for item in self._items:
                meta = item.meta or {}
                if not self._matches_filters(
                    item,
                    tenant_id=tenant_id,
                    client_id=client_id,
                    session_id=session_id,
                    instance_id=instance_id,
                    kinds=None,
                    strict_scope=True,
                ):
                    continue
                if any(
                    meta.get(name) != expected
                    for name, expected in (
                        ("thread_id", thread_id),
                        ("project_id", project_id),
                        ("relationship_id", relationship_id),
                    )
                ):
                    continue
                candidates = {
                    str(meta.get(key)).strip()
                    for key in ("context_page_id", "page_id", "handle_id")
                    if meta.get(key) is not None and str(meta.get(key)).strip()
                }
                candidates.add(f"dml:{item.id}")
                for handle in candidates.intersection(handle_set):
                    previous = found.get(handle)
                    if previous is None or item.id < previous.id:
                        found[handle] = item
        return [found[handle] for handle in ordered_handles if handle in found][:limit]

    def add(
        self,
        text: str,
        embedding: np.ndarray,
        *,
        salience: float = 1.0,
        fidelity: float = 1.0,
        level: int = 0,
        meta: Optional[Dict] = None,
    ) -> MemoryItem:
        """Convenience wrapper around :meth:`ingest` that ignores merge output."""

        item, _ = self.ingest(
            text,
            embedding,
            salience=salience,
            fidelity=fidelity,
            level=level,
            meta=meta,
        )
        return item

    def retrieve_by_kind(
        self, query_embedding: np.ndarray, kind: str, top_k: Optional[int] = None
    ) -> List[MemoryItem]:
        """Retrieve nodes matching a specific ``meta['kind']`` value."""

        with self._lock:
            candidates = [
                item
                for item in self._items
                if (item.meta or {}).get("kind") == kind
            ]
            if not candidates:
                return []
            now = time.time()
            query_vec = np.asarray(query_embedding, dtype=np.float32)
            candidates = self._filter_dimension_compatible(candidates, query_vec.size)
            if not candidates:
                return []
            scores, similarities = self._score_candidates(candidates, query_vec, now)
            return self._select_top_items(
                candidates, query_vec, top_k, now, scores, similarities
            )

    def export_state(self) -> Dict[str, Any]:
        """Return a JSON serialisable snapshot of the memory lattice."""

        with self._lock:
            return {
                "schema_version": 1,
                "items": [item.to_dict() for item in self._items],
                "lineage": [item.to_dict() for item in self._lineage.values()],
                "repair_queue": list(self._repair_queue),
                "next_id": self._id,
            }

    def snapshot_state(self) -> Dict[str, Any]:
        """Copy rollback state with native arrays, without JSON float expansion."""
        with self._lock:
            return copy.deepcopy({
                "items": [vars(item) for item in self._items],
                "lineage": [vars(item) for item in self._lineage.values()],
                "repair_queue": self._repair_queue, "next_id": self._id,
            })

    def import_state(self, payload: Optional[Dict[str, Any]]) -> None:
        """Restore the lattice from ``payload`` if provided."""

        if not payload:
            return

        items_data = payload.get("items") or []
        reconstructed: List[MemoryItem] = []
        lineage_entries = payload.get("lineage") or []
        lineage_map: Dict[int, MemoryItem] = {}
        for entry in lineage_entries:
            item = self._reconstruct_item(entry)
            if item is not None:
                lineage_map[item.id] = item
        for entry in items_data:
            item = self._reconstruct_item(entry)
            if item is None:
                continue
            reconstructed.append(item)
            lineage_map[item.id] = item

        with self._lock:
            self._items = reconstructed
            self._lineage = lineage_map
            self._ensure_lattice_integrity()
            self._invalidate_embedding_cache()
            # Never reuse IDs belonging to archived lineage or an earlier
            # acknowledged operation after live records have been removed.
            self._id = max(int(payload.get("next_id") or 0),
                           max(self._lineage, default=-1) + 1,
                           max((item.id for item in self._items), default=-1) + 1)
            existing_queue = payload.get("repair_queue") or []
            self._repair_queue = [
                int(val) for val in existing_queue if int(val) in self._lineage
            ]

    def list_scratch(
        self,
        tenant_id: str,
        client_id: Optional[str],
        session_id: Optional[str],
        instance_id: Optional[str],
    ) -> List[MemoryItem]:
        """Return scratch memories for an instance within a tenant."""

        with self._lock:
            return [
                item
                for item in self._items
                if self._matches_filters(
                    item,
                    tenant_id=tenant_id,
                    client_id=client_id,
                    session_id=session_id,
                    instance_id=instance_id,
                    kinds={"scratch"},
                )
            ]

    def decay_step(self, now: Optional[float] = None, *,
                   compaction_trigger: str = TRIGGER_AGING_THRESHOLD) -> None:
        """Public hook used in tests to simulate ageing.

        One pass at one effective time: decay, then abstraction. Repeating a
        pass at the same effective time changes no records and makes no model
        calls (F2 idempotence). ``compaction_trigger`` names the ledger
        attribution for any summarizer calls this pass issues (M14); the
        aging loop's default is ``aging_threshold``.
        """

        now = time.time() if now is None else now
        with self._lock:
            self._apply_decay(now=now)
            self._abstract_low_fidelity(now=now, trigger=compaction_trigger)

    def compact_idle_batch(self, now: Optional[float] = None) -> List[int]:
        """M14 lazy policy: the idle maintenance window, one batched pass.

        Decays the lattice to ``now`` and compacts every currently-cold
        uncompacted node in a single batch, attributing each summarizer call
        to the ``idle_batch`` trigger. This is the entry point a runner
        invokes between the ingestion/aging phases and the query phase — the
        "maintenance routine while idle". Ordering invariant: after it
        returns, every active cold node below the abstraction ceiling
        (``level < K``) is a compacted gist, so cold arcs serve gists when
        the first query runs. Returns the compacted source ids; a replay at
        the same ``now`` compacts nothing (the decay/abstraction idempotence
        markers still bind).

        M15 Track B: under declared access gating the window compacts only
        the cold nodes authorized by receipted read access; never-accessed
        cold nodes stay verbatim (they serve their verbatim record) and are
        declared in the pass's gate outcome (``compaction_gate_outcome``).
        The restated ordering invariant: every cold arc holds a gist OR its
        verbatim record before its queries run.
        """

        now = time.time() if now is None else now
        with self._lock:
            self._apply_decay(now=now)
            return self._abstract_low_fidelity(now=now, trigger=TRIGGER_IDLE_BATCH)

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    def _next_id(self) -> int:
        value = self._id
        self._id += 1
        return value

    def _is_int_like(self, value: Any) -> bool:
        try:
            int(value)
            return True
        except (TypeError, ValueError):
            return False

    def _has_lattice_placement(self, item: MemoryItem) -> bool:
        meta = item.meta or {}
        return all(
            self._is_int_like(meta.get(key))
            for key in ("lattice_row", "lattice_col", "lattice_layer")
        )

    def _grid_width(self, count: Optional[int] = None) -> int:
        item_count = len(self._items) if count is None else max(0, int(count))
        return max(6, int(math.ceil(math.sqrt(max(1, item_count + 1)))))

    def _semantic_neighbors(self, item: MemoryItem, *, limit: int = 4) -> List[MemoryItem]:
        candidates, matrix = self._embedding_snapshot(self._embedding_dim(item.embedding))
        if not candidates:
            return []
        backend = self._vector_backend
        similarities = backend.cosine_sim_matrix(np.asarray(item.embedding, dtype=np.float32), matrix)[0]
        ordered = heapq.nlargest(
            max(0, limit),
            zip(candidates, similarities),
            key=lambda row: float(row[1]),
        )
        return [candidate for candidate, _ in ordered]

    def _assign_lattice_placement(self, item: MemoryItem) -> None:
        """Attach first-class lattice coordinates and neighbor edges to a memory."""

        item.meta = dict(item.meta or {})
        meta = item.meta
        neighbors = self._semantic_neighbors(item)
        neighbor_ids = [neighbor.id for neighbor in neighbors if neighbor.id != item.id]
        width = self._grid_width(len(self._items))

        if not self._has_lattice_placement(item):
            if neighbor_ids:
                rows = [
                    int((neighbor.meta or {}).get("lattice_row") or 0)
                    for neighbor in neighbors
                ]
                cols = [
                    int((neighbor.meta or {}).get("lattice_col") or 0)
                    for neighbor in neighbors
                ]
                offsets = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
                d_row, d_col = offsets[item.id % len(offsets)]
                row = max(0, int(round(sum(rows) / len(rows))) + d_row)
                col = max(0, int(round(sum(cols) / len(cols))) + d_col)
            else:
                index = len(self._items)
                row = index // width
                col = index % width
            meta["lattice_row"] = int(row)
            meta["lattice_col"] = int(col)

        explicit_layer = meta.get("lattice_layer", meta.get("layer", meta.get("level")))
        try:
            layer = int(explicit_layer)
        except (TypeError, ValueError):
            layer = int(item.level)
        meta["lattice_layer"] = max(0, layer)
        meta.setdefault("lattice_id", "default")
        meta["lattice_policy"] = LATTICE_PLACEMENT_POLICY
        meta["lattice_index"] = int(item.id)
        meta["lattice_size_hint"] = int(width)
        existing = [int(value) for value in meta.get("lattice_neighbors") or [] if self._is_int_like(value)]
        merged = []
        for value in [*existing, *neighbor_ids]:
            if value != item.id and value not in merged:
                merged.append(value)
        meta["lattice_neighbors"] = merged[:8]
        meta["lattice_degree"] = len(meta["lattice_neighbors"])

        for neighbor in neighbors:
            neighbor.meta = dict(neighbor.meta or {})
            neighbor_meta = neighbor.meta
            if not self._has_lattice_placement(neighbor):
                try:
                    index = self._items.index(neighbor)
                except ValueError:
                    index = int(neighbor.id)
                neighbor_meta.setdefault("lattice_row", int(index // width))
                neighbor_meta.setdefault("lattice_col", int(index % width))
                neighbor_meta.setdefault("lattice_layer", max(0, int(neighbor.level)))
            links = [int(value) for value in neighbor_meta.get("lattice_neighbors") or [] if self._is_int_like(value)]
            if item.id not in links:
                links.append(item.id)
            neighbor_meta["lattice_neighbors"] = [value for value in links if value != neighbor.id][:8]
            neighbor_meta["lattice_degree"] = len(neighbor_meta["lattice_neighbors"])
            neighbor_meta.setdefault("lattice_policy", LATTICE_PLACEMENT_POLICY)

    def _ensure_lattice_integrity(self) -> None:
        """Repair loaded legacy stores so every active item has lattice metadata."""

        for item in list(self._items):
            if not self._has_lattice_placement(item) or not (item.meta or {}).get("lattice_neighbors"):
                self._assign_lattice_placement(item)

    def _embedding_dim(self, embedding: np.ndarray) -> int:
        try:
            return int(np.asarray(embedding, dtype=np.float32).size)
        except Exception:
            return 0

    def _filter_dimension_compatible(
        self, items: Sequence[MemoryItem], target_dim: int
    ) -> List[MemoryItem]:
        if target_dim <= 0:
            return []
        compatible: List[MemoryItem] = []
        skipped = 0
        for item in items:
            if self._embedding_dim(item.embedding) == target_dim:
                compatible.append(item)
            else:
                skipped += 1
        if skipped:
            LOGGER.warning(
                "Skipping %s DML memory items with embedding shape mismatch (target_dim=%s).",
                skipped,
                target_dim,
            )
        return compatible

    def _invalidate_embedding_cache(self) -> None:
        self._cache_version += 1
        self._embedding_cache_version = -1
        self._embedding_cache_dim = 0
        self._embedding_cache_items = []
        self._embedding_cache_matrix = None
        self._scope_buckets = None
        self._scope_matrices.clear()
        self._ann_indexes.clear()

    def _scoped_embedding_snapshot(self, cache_key):
        scope, target_dim, kinds = cache_key
        cached = self._scope_matrices.pop(cache_key, None)
        if cached is not None:
            self._scope_matrices[cache_key] = cached
            return cached
        if self._scope_buckets is None:
            self._scope_buckets = {}
            for item in self._items:
                meta = item.meta or {}
                key = tuple(meta.get(name) for name in MERGE_SCOPE_KEYS[:4])
                try:
                    self._scope_buckets.setdefault(key, []).append(item)
                except TypeError:
                    # Invalid, non-scalar scope metadata cannot match API scope IDs.
                    continue
        candidates = self._filter_dimension_compatible(
            [item for item in self._scope_buckets.get(scope, [])
             if kinds is None or (item.meta or {}).get("kind") in kinds], target_dim
        )
        matrix = np.stack([item.embedding for item in candidates]).astype(np.float32) if candidates else None
        if matrix is not None and matrix.nbytes <= self._scope_cache_bytes:
            self._scope_matrices[cache_key] = (candidates, matrix)
            while (len(self._scope_matrices) > 64 or
                   sum(value[1].nbytes for value in self._scope_matrices.values()) > self._scope_cache_bytes):
                evicted, _ = self._scope_matrices.popitem(last=False)
                self._ann_indexes.pop(evicted, None)
        return candidates, matrix

    def _ann_candidates(self, cache_key, candidates, matrix, query, top_k):
        """Optional per-scope HNSW shortlist, followed by normal exact scoring."""
        limit = min(len(candidates), max(64, int(top_k) * self._ann_candidate_multiplier))
        if (not self._ann_min_items or len(candidates) < self._ann_min_items
                or limit >= len(candidates) or cache_key not in self._scope_matrices
                or not np.all(np.isfinite(query))):
            return candidates, matrix
        try:
            import faiss
        except ImportError:
            return candidates, matrix
        index = self._ann_indexes.get(cache_key)
        if index is None:
            if not np.all(np.isfinite(matrix)):
                return candidates, matrix
            normalized = matrix.copy()
            faiss.normalize_L2(normalized)
            index = faiss.IndexHNSWFlat(matrix.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 128
            index.hnsw.efSearch = max(128, limit)
            index.add(normalized)
            self._ann_indexes[cache_key] = index
        index.hnsw.efSearch = max(128, limit)
        normalized_query = query.reshape(1, -1).copy()
        faiss.normalize_L2(normalized_query)
        _, indices = index.search(normalized_query, limit)
        rows = sorted({int(row) for row in indices[0] if row >= 0})
        return [candidates[row] for row in rows], matrix[rows]

    def _embedding_snapshot(self, target_dim: int) -> tuple[List[MemoryItem], Optional[np.ndarray]]:
        if target_dim <= 0:
            return [], None
        if (
            self._embedding_cache_version == self._cache_version
            and self._embedding_cache_dim == target_dim
            and self._embedding_cache_matrix is not None
        ):
            return self._embedding_cache_items, self._embedding_cache_matrix
        compatible = self._filter_dimension_compatible(self._items, target_dim)
        matrix = (
            np.stack([item.embedding for item in compatible]).astype(np.float32)
            if compatible
            else None
        )
        self._embedding_cache_version = self._cache_version
        self._embedding_cache_dim = target_dim
        self._embedding_cache_items = compatible
        self._embedding_cache_matrix = matrix
        return compatible, matrix

    def _best_match(self, embedding: np.ndarray, meta: Optional[Dict] = None) -> Tuple[Optional[MemoryItem], float]:
        """Find the nearest merge-eligible item within the exact write scope."""

        if not self._items:
            return None, 0.0
        backend = self._vector_backend
        candidate = np.asarray(embedding, dtype=np.float32)
        incoming = meta or {}
        scope = tuple(incoming.get(key) for key in MERGE_SCOPE_KEYS[:4])
        try:
            hash(scope)
        except TypeError:
            return None, 0.0
        source, matrix = self._scoped_embedding_snapshot((scope, candidate.size, None))
        eligible = [
            item for item in source
            if not _merge_disabled(item.meta or {})
            and all((item.meta or {}).get(key) == incoming.get(key) for key in MERGE_SCOPE_KEYS)
            and (not incoming.get("claim_key") or (item.meta or {}).get("claim_value") == incoming.get("claim_value"))
        ]
        compatible = self._filter_dimension_compatible(eligible, candidate.size)
        if not compatible:
            return None, 0.0
        key_matrix = matrix if len(compatible) == len(source) else np.stack([item.embedding for item in compatible]).astype(np.float32)
        similarities = backend.cosine_sim_matrix(candidate, key_matrix)[0]
        best_idx = int(np.argmax(similarities)) if similarities.size else -1
        if best_idx < 0:
            return None, 0.0
        return compatible[best_idx], float(similarities[best_idx])

    def _try_merge(
        self,
        text: str,
        embedding: np.ndarray,
        salience: float,
        meta: Optional[Dict],
    ) -> Optional[MemoryItem]:
        if not self._items:
            return None
        best, best_sim = self._best_match(embedding, meta)
        if best and best_sim >= self.theta_merge:
            source_ids = set(str(value) for value in best.meta.get("source_ids", []) if value)
            for metadata in (best.meta, meta or {}):
                if metadata.get("source"):
                    source_ids.add(str(metadata["source"]))
            best.meta["source_ids"] = sorted(source_ids)
            combined_text = f"{best.text}\n{text}".strip()
            best_meta = best.meta if best.meta is not None else {}
            best.meta = best_meta
            if self._compaction_policy == COMPACTION_POLICY_LAZY:
                # Lazy write path (M14): no merge compaction call; the merged
                # node serves its verbatim combined text until a maintenance
                # trigger compacts it.
                best_meta.pop("summary", None)
            else:
                summary = self._summarize_and_log(combined_text, max_len=256,
                                                  trigger=TRIGGER_INGEST,
                                                  item_id=best.id)
                summary = summary or combined_text[:253] + "..."
                best_meta["summary"] = summary
            best.text = combined_text
            best.embedding = (best.embedding + embedding) / 2.0
            best.timestamp = time.time()
            best.salience = max(best.salience, salience)
            best.meta.setdefault("merges", 0)
            best.meta["merges"] += 1
            if not best.summary_of:
                best.summary_of = [best.id]
            child = MemoryItem(
                id=self._next_id(),
                text=text,
                embedding=np.asarray(embedding, dtype=np.float32),
                timestamp=time.time(),
                salience=float(salience),
                fidelity=1.0,
                level=0,
                meta=dict(meta or {}),
            )
            self._cache_summary(child, text)
            child.summary_of = [child.id]
            self._assign_lattice_placement(child)
            self._register_lineage(child)
            for child_id in child.summary_of:
                if child_id not in best.summary_of:
                    best.summary_of.append(child_id)
            self._register_lineage(best)
            self._invalidate_embedding_cache()
            return best
        return None

    def _score_item(
        self,
        item: MemoryItem,
        query_embedding: np.ndarray,
        now: float,
        *,
        similarity: Optional[float] = None,
    ) -> float:
        if similarity is None:
            similarity = utils.cosine_similarity(item.embedding, query_embedding)
        age = utils.age_in_hours(item.timestamp, now)
        recency = 1.0 / (1.0 + age)
        # F3 (bounded): the abstraction-level bonus is scaled by the positive
        # similarity so a weak-similarity gist can never outrank a semantically
        # strong current record purely on level. At similarity 1.0 the bonus is
        # unchanged (load-bearing for gist-first ties), and it vanishes as
        # similarity shrinks to zero.
        similarity_factor = max(0.0, min(1.0, float(similarity)))
        return (
            similarity
            + self.eta * recency
            + self.gamma * item.salience
            + self.kappa * item.fidelity
            + self.level_weight * item.level * similarity_factor
        )

    def _enforce_capacity(self) -> None:
        if len(self._items) <= self.capacity:
            return
        now = time.time()
        self._items.sort(
            key=lambda item: (
                item.fidelity
                + 0.1 * item.salience
                - 0.01 * utils.age_in_hours(item.timestamp, now)
            )
        )
        while len(self._items) > self.capacity:
            self._items.pop(0)
            self._invalidate_embedding_cache()

    def _aging_loop(self) -> None:  # pragma: no cover - background thread
        while not self._stop_event.is_set():
            try:
                if self._aging_callback is not None:
                    self._aging_callback()
                else:
                    self.decay_step()
            except Exception:
                LOGGER.exception("Memory aging failed")
            self._stop_event.wait(5.0)

    def _apply_decay(self, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        for item in self._items:
            meta = item.meta if item.meta is not None else {}
            item.meta = meta
            if meta.get("_aged_at") == now:
                # Idempotent replay of a pass at the same effective time.
                continue
            age = utils.age_in_hours(item.timestamp, now)
            recency = 1.0 / (1.0 + age)
            lambda_star = utils.sigmoid(self.beta_r * recency - self.beta_a * age)
            fidelity = float(max(0.0, min(1.0, lambda_star)))
            # F2 invariant: decay never raises fidelity...
            item.fidelity = min(float(item.fidelity), fidelity)
            level = min(self.K, max(0, int((1.0 - item.fidelity) * self.K)))
            # ...and never regresses abstraction level.
            item.level = max(int(item.level), level)
            meta["_aged_at"] = now

    def _abstract_low_fidelity(self, now: Optional[float] = None, *,
                               trigger: str = TRIGGER_AGING_THRESHOLD) -> List[int]:
        """One abstraction pass; returns the compacted source ids (M14).

        Eager policy (default, unchanged): every sub-threshold active node
        below the abstraction ceiling is compacted, including gists created
        by earlier passes — the ladder climbs one rung per pass. Lazy policy:
        a node compacts exactly once, at the pass or idle window that first
        witnesses its coldness crossing; an already-compacted gist
        (``meta.abstracted_from`` set) is never re-compacted.
        """
        if trigger not in COMPACTION_TRIGGERS:
            raise ValueError(f"compaction trigger must be one of {COMPACTION_TRIGGERS!r}")
        now = time.time() if now is None else now
        gists: Dict[int, MemoryItem] = {}
        archived: Dict[int, MemoryItem] = {}
        compacted: List[int] = []
        gated: List[int] = []
        for item in list(self._items):
            meta = item.meta if item.meta is not None else {}
            item.meta = meta
            if meta.get("_abstracted_at") == now:
                # Already abstracted by this effective-time pass; a replay must
                # not add duplicate active nodes.
                continue
            if item.fidelity >= self.tau_s or item.level >= self.K:
                continue
            if (self._compaction_policy == COMPACTION_POLICY_LAZY
                    and meta.get("abstracted_from") is not None):
                # Lazy: this node already compacted at its crossing; later
                # passes and idle windows never re-compact the gist.
                continue
            if (self._compaction_policy == COMPACTION_POLICY_LAZY
                    and self._access_gated
                    and item.id not in self._accessed_ids):
                # M15 Track B: decay derives candidacy, never authorization.
                # A cold node with no receipted read access stays verbatim —
                # it serves its verbatim record (correctness-safe) and is
                # reconsidered at every later pass or idle window.
                gated.append(item.id)
                continue
            summary_text = self._generate_summary(item.text, max_len=256,
                                                  trigger=trigger, item_id=item.id)
            if not summary_text:
                summary_text = item.text[:253] + "..."
            source_ids = list(dict.fromkeys([item.id, *item.summary_of]))
            source_digests = {}
            for source_id in source_ids:
                source = item if source_id == item.id else self._lineage.get(source_id)
                if source is not None:
                    source_digests[str(source_id)] = _text_digest(source.text)
            # The gist inherits the source's full authority metadata (scope,
            # trust, kind, lifecycle, expiry, provenance); only derivation
            # fields change.
            gist_meta = copy.deepcopy(meta)
            gist_meta.update({
                "abstracted_from": item.id,
                "summary": summary_text,
                "source_digests": source_digests,
                "_aged_at": now,
                "_abstracted_at": now,
            })
            gist_meta.pop("summary_stale", None)
            gist = MemoryItem(
                id=self._next_id(),
                text=summary_text,
                embedding=item.embedding.copy(),
                # Never refresh recency or boost authority through abstraction.
                timestamp=item.timestamp,
                salience=item.salience,
                fidelity=float(item.fidelity),
                level=min(self.K, int(item.level) + 1),
                meta=gist_meta,
                summary_of=source_ids,
            )
            gists[item.id] = gist
            archived[item.id] = copy.deepcopy(item)
            compacted.append(item.id)
        self._last_gate_outcome = {
            "trigger": trigger,
            "compacted_ids": [int(value) for value in compacted],
            "gated_ids": [int(value) for value in gated],
        }
        if not gists:
            return compacted
        # Replace each abstracted source in the active projection with its
        # gist; the source survives only as an immutable lineage archive.
        self._items = [gists.get(item.id, item) for item in self._items]
        for source_id, snapshot in archived.items():
            self._lineage[source_id] = snapshot
        for gist in gists.values():
            self._assign_lattice_placement(gist)
            self._register_lineage(gist)
        self._invalidate_embedding_cache()
        self._enforce_capacity()
        return compacted

    # ------------------------------------------------------------------
    # lineage and quality helpers
    # ------------------------------------------------------------------
    def _register_lineage(self, item: MemoryItem) -> None:
        self._lineage[item.id] = item

    def _derived_summary_stale(self, item: MemoryItem) -> bool:
        """A derived node is unservable when marked stale or when a bound
        source's current text no longer matches the digest recorded at
        derivation time (F2: corrections invalidate summaries up the ladder).
        """

        meta = item.meta or {}
        if meta.get("summary_stale"):
            return True
        digests = meta.get("source_digests")
        if not isinstance(digests, dict) or not digests:
            return False
        for raw_id, expected in digests.items():
            try:
                source = self._lineage.get(int(raw_id))
            except (TypeError, ValueError):
                continue
            if source is None:
                continue
            if _text_digest(source.text) != expected:
                return True
        return False

    def correct_node(
        self, item_id: int, *, text: str, embedding: np.ndarray
    ) -> bool:
        """Rewrite a node's text (legacy correction) and invalidate every
        derivation built on it, so stale gists can no longer be served.

        The corrected node's timestamp is preserved: a correction is not a
        recency refresh.
        """

        with self._lock:
            target = next((it for it in self._items if it.id == item_id), None)
            if target is None:
                target = self._lineage.get(item_id)
            if target is None:
                return False
            target.text = str(text)
            target.embedding = np.asarray(embedding, dtype=np.float32)
            meta = target.meta if target.meta is not None else {}
            target.meta = meta
            meta.pop("summary", None)
            self._cache_summary(target, target.text)
            self._register_lineage(target)
            # Mark the whole derivation ladder stale, transitively.
            stale_ids = {int(item_id)}
            changed = True
            while changed:
                changed = False
                for node in list(self._items) + list(self._lineage.values()):
                    if node.id in stale_ids:
                        continue
                    if stale_ids.intersection(int(sid) for sid in (node.summary_of or [])):
                        node.meta = node.meta if node.meta is not None else {}
                        node.meta["summary_stale"] = True
                        stale_ids.add(node.id)
                        changed = True
            self._invalidate_embedding_cache()
            return True

    def _reconstruct_item(self, entry: Dict[str, Any]) -> Optional[MemoryItem]:
        try:
            raw_embedding = entry.get("embedding")
            embedding = np.asarray([] if raw_embedding is None else raw_embedding, dtype=np.float32)
            item = MemoryItem(
                id=int(entry.get("id", 0)),
                text=str(entry.get("text") or ""),
                embedding=embedding,
                timestamp=float(entry.get("timestamp") or 0.0),
                salience=float(entry.get("salience") or 0.0),
                fidelity=float(entry.get("fidelity") or 0.0),
                level=int(entry.get("level") or 0),
                meta=entry.get("meta") or {},
                summary_of=list(entry.get("summary_of") or []),
            )
            return item
        except Exception:
            return None

    def _cache_summary(self, item: MemoryItem, text: str) -> None:
        meta = item.meta or {}
        override = meta.get("summary")
        if override is not None:
            override_text = str(override).strip()
            if override_text:
                item.meta["summary"] = override_text
                return
        if meta.get("skip_summary"):
            return
        if self._compaction_policy == COMPACTION_POLICY_LAZY:
            # Lazy ingest (M14): the node stores its verbatim event text and
            # serves it (via the cached_summary text fallback) until a
            # compaction trigger fires. No summarizer call on the write path.
            return
        summary = self._summarize_and_log(text, max_len=256,
                                          trigger=TRIGGER_INGEST,
                                          item_id=item.id)
        if not summary:
            summary = text[:253] + "..."
        item.meta["summary"] = summary

    def _summarize_and_log(self, text: str, *, max_len: int, trigger: str,
                           item_id: Optional[int] = None) -> str:
        """Issue one summarizer call and attribute it to its trigger (M14)."""
        if trigger not in COMPACTION_TRIGGERS:
            raise ValueError(f"compaction trigger must be one of {COMPACTION_TRIGGERS!r}")
        summary = self.summarizer.summarize(text, max_len=max_len)
        self._record_summarizer_call(trigger, item_id)
        return summary

    def _record_summarizer_call(self, trigger: str, item_id: Optional[int]) -> None:
        """Append one compaction-log entry for the call just issued.

        Token counts are copied only from consumer-reported usage; a call
        without reported usage is logged with ``usage_known: False`` and is
        never estimated (the adapter's metering ledger holds the authoritative
        known/unknown accounting; this log is the per-call trigger
        attribution cross-checked against it).

        M15 Track A: every receipt also attributes the compactor tier —
        ``compactor: extractive|model`` — and its usage provenance. An
        extractive receipt is the true zero (0/0 tokens, usage source
        ``deterministic-extractive``): the deterministic tier dispatched no
        model call. A summarizer that declares no tier attributes as
        ``model`` (fail-closed: undeclared is never credited as extractive).
        """
        usage = getattr(self.summarizer, "last_usage", None)
        if usage is None:
            runner = getattr(self.summarizer, "runner", None)
            usage = getattr(runner, "last_usage", None)
        compactor = getattr(self.summarizer, "last_compactor", None)
        if compactor not in COMPACTOR_TIERS:
            compactor = COMPACTOR_MODEL
        entry: Dict[str, Any] = {"trigger": trigger, "item_id": item_id,
                                 "usage_known": False,
                                 "compactor": compactor,
                                 "usage_source": "unknown"}
        if isinstance(usage, dict):
            input_tokens = usage.get("input_tokens")
            output_tokens = usage.get("output_tokens")
            if type(input_tokens) is int and input_tokens >= 0 \
                    and type(output_tokens) is int and output_tokens >= 0:
                entry["input_tokens"] = input_tokens
                entry["output_tokens"] = output_tokens
                entry["usage_known"] = True
                entry["usage_source"] = (
                    USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE
                    if compactor == COMPACTOR_EXTRACTIVE else "consumer")
        self._compaction_log.append(entry)

    def compaction_trigger_log(self) -> List[Dict]:
        """A detached copy of the per-call compaction trigger log (M14)."""
        with self._lock:
            return copy.deepcopy(self._compaction_log)

    def compaction_trigger_report(self) -> Dict:
        """Per-trigger call/token attribution over the compaction log (M14).

        Mirrors the metering ledger's known/unknown convention: a trigger's
        token totals are None whenever any of its calls has unknown usage.

        M15 Track A: the report also carries the per-compactor split
        (``compactors``) with the same known/unknown convention, so the
        extractive/model division of every compaction is auditable.
        """
        with self._lock:
            log = copy.deepcopy(self._compaction_log)

        def _bucketize(key_values, key_name):
            buckets = {}
            for value in key_values:
                entries = [entry for entry in log if entry[key_name] == value]
                unknown = sum(1 for entry in entries if not entry["usage_known"])
                buckets[value] = {
                    "calls": len(entries),
                    "unknown_usage_calls": unknown,
                    "input_tokens": (None if unknown else
                                     sum(entry["input_tokens"] for entry in entries)),
                    "output_tokens": (None if unknown else
                                      sum(entry["output_tokens"] for entry in entries)),
                }
            return buckets

        return {
            "calls": len(log),
            "triggers": _bucketize(COMPACTION_TRIGGERS, "trigger"),
            "compactors": _bucketize(COMPACTOR_TIERS, "compactor"),
        }

    # ------------------------------------------------------------------
    # M15 Track B: the receipted access journal (access-gated compaction).
    # ------------------------------------------------------------------
    def _node_by_id(self, node_id: int) -> Optional[MemoryItem]:
        """Resolve a node id across the active projection and lineage archive."""
        for item in self._items:
            if item.id == node_id:
                return item
        return self._lineage.get(node_id)

    def record_dispatch_access(self, item_ids: Iterable[int], *, via: str) -> int:
        """Receipt one retrieval dispatch's accessed set into the access journal.

        ``item_ids`` are the node ids a dispatch actually served (verbatim
        record or gist), co-served as a lineage source, or lineage-drilled;
        ``via`` names the receipted access kind (``ACCESS_VIAS``). The access
        set closes over lineage: every source of an accessed gist counts as
        accessed — a served gist authorizes the compaction of the sources it
        stands for. This journal is the ONLY authorization input to
        access-gated compaction; it is fed by receipted dispatch records,
        never heuristics. Fail-closed: an undeclared ``via``, a
        non-integer id, or an id no node carries raises. Returns the number
        of newly accessed node ids (the journal itself is idempotent — a
        re-served node adds nothing).
        """
        if via not in ACCESS_VIAS:
            raise ValueError(f"access via must be one of {ACCESS_VIAS!r}")
        with self._lock:
            added = 0
            for raw in item_ids:
                if not self._is_int_like(raw):
                    raise ValueError(f"access receipt id is not an integer: {raw!r}")
                node_id = int(raw)
                node = self._node_by_id(node_id)
                if node is None:
                    raise ValueError(f"access receipt names an unknown node: {node_id}")
                self._access_log.append({"item_id": node_id, "via": via})
                stack = [node]
                while stack:
                    current = stack.pop()
                    if current.id in self._accessed_ids:
                        continue
                    self._accessed_ids.add(current.id)
                    added += 1
                    for source_id in (current.summary_of or []):
                        if not self._is_int_like(source_id):
                            continue
                        source_id = int(source_id)
                        if source_id == current.id:
                            continue
                        source = self._node_by_id(source_id)
                        if source is not None:
                            stack.append(source)
                        else:
                            # An evicted/truncated lineage member still counts
                            # as accessed by id; there is nothing to recurse.
                            self._accessed_ids.add(source_id)
            return added

    def accessed_node_ids(self) -> frozenset:
        """The lineage-closed set of receipted accessed node ids (M15 Track B)."""
        with self._lock:
            return frozenset(self._accessed_ids)

    def access_dispatch_log(self) -> List[Dict]:
        """A detached copy of the receipted per-dispatch access journal."""
        with self._lock:
            return copy.deepcopy(self._access_log)

    def compaction_gate_outcome(self) -> Dict:
        """The most recent abstraction pass's gate outcome (M15 Track B).

        ``compacted_ids`` are the sources the pass compacted; ``gated_ids``
        are the cold uncompacted nodes the pass SKIPPED because no receipted
        read access authorized their compaction (empty when gating is not
        declared). An idle-batch window's report declares both counts.
        """
        with self._lock:
            return copy.deepcopy(self._last_gate_outcome)

    def _generate_summary(self, text: str, *, max_len: int,
                          trigger: str = TRIGGER_AGING_THRESHOLD,
                          item_id: Optional[int] = None) -> str:
        summary = self._summarize_and_log(text, max_len=max_len, trigger=trigger,
                                          item_id=item_id)
        if summary:
            return summary
        if len(text) <= max_len:
            return text
        return text[: max_len - 3] + "..."

    def _score_candidates(
        self,
        items: Sequence[MemoryItem],
        query_vec: np.ndarray,
        now: float,
        *,
        key_matrix: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if key_matrix is None:
            key_matrix = np.stack([item.embedding for item in items]).astype(np.float32)
        backend = self._vector_backend
        similarities = backend.cosine_sim_matrix(query_vec, key_matrix)[0]
        ages = np.array(
            [utils.age_in_hours(item.timestamp, now) for item in items], dtype=np.float32
        )
        recency = 1.0 / (1.0 + ages)
        salience = np.array([item.salience for item in items], dtype=np.float32)
        fidelity = np.array([item.fidelity for item in items], dtype=np.float32)
        levels = np.array([item.level for item in items], dtype=np.float32)
        similarity_factor = np.clip(similarities, 0.0, 1.0)
        scores = (
            similarities
            + self.eta * recency
            + self.gamma * salience
            + self.kappa * fidelity
            + self.level_weight * levels * similarity_factor
        )
        if self.enable_quality_on_retrieval:
            for item, similarity in zip(items, similarities):
                self._assess_quality(item, query_vec, now, similarity=float(similarity))
        return scores, similarities

    def _select_top_items(
        self,
        candidates: Sequence[MemoryItem],
        query_vec: np.ndarray,
        top_k: Optional[int],
        now: float,
        scores: Optional[np.ndarray] = None,
        similarities: Optional[np.ndarray] = None,
        similarity_threshold: Optional[float] = None,
    ) -> List[MemoryItem]:
        """Rank candidates and return the highest scoring items above the similarity floor."""

        if not candidates:
            return []

        if scores is None or similarities is None:
            scores, similarities = self._score_candidates(candidates, query_vec, now)

        threshold = (
            self.similarity_threshold
            if similarity_threshold is None
            else float(max(-1.0, min(1.0, similarity_threshold)))
        )
        mask = similarities >= threshold
        if not bool(np.any(mask)):
            return []

        filtered_items = [item for item, keep in zip(candidates, mask) if keep]
        filtered_scores = scores[mask]
        limit = self._resolve_limit(top_k, len(filtered_scores))
        if limit <= 0:
            return []

        top_indices, _ = self._vector_backend.top_k(filtered_scores, limit)
        cutoff = min(float(filtered_scores[int(idx)]) for idx in top_indices[0])
        selected = list(np.flatnonzero(filtered_scores > cutoff))
        tied = np.flatnonzero(filtered_scores == cutoff)
        selected.extend(heapq.nsmallest(limit - len(selected), tied, key=lambda idx: filtered_items[int(idx)].id))
        selected.sort(key=lambda idx: (-float(filtered_scores[int(idx)]), filtered_items[int(idx)].id))
        return [filtered_items[int(idx)] for idx in selected]

    def _resolve_limit(self, top_k: Optional[int], available: int) -> int:
        if available <= 0:
            return 0
        if top_k is None:
            return available
        try:
            limit = int(top_k)
        except (TypeError, ValueError):
            return available
        if limit <= 0:
            return available
        return min(limit, available)

    def _matches_filters(
        self,
        item: MemoryItem,
        *,
        tenant_id: str,
        client_id: Optional[str],
        session_id: Optional[str],
        instance_id: Optional[str],
        kinds: Optional[Iterable[str]],
        strict_scope: bool = False,
    ) -> bool:
        meta = item.meta or {}
        if meta.get("tenant_id") != tenant_id:
            return False
        if kinds is not None:
            allowed = set(kinds)
            if meta.get("kind") not in allowed:
                return False
        if (strict_scope or client_id is not None) and meta.get("client_id") != client_id:
            return False
        if (strict_scope or session_id is not None) and meta.get("session_id") != session_id:
            return False
        if (strict_scope or instance_id is not None) and meta.get("instance_id") != instance_id:
            return False
        return True

    def _assess_quality(
        self,
        item: MemoryItem,
        query_embedding: np.ndarray,
        now: float,
        *,
        similarity: Optional[float] = None,
    ) -> None:
        if similarity is None:
            similarity = utils.cosine_similarity(item.embedding, query_embedding)
        child_embeddings = self._child_embeddings(item.children)
        variance = float(np.var(child_embeddings)) if child_embeddings else 0.0
        age_hours = utils.age_in_hours(item.timestamp, now)
        aging_penalty = age_hours * 0.01
        quality = similarity - variance - aging_penalty
        if quality < self.quality_threshold:
            self._enqueue_repair(item.id)

    def _child_embeddings(self, child_ids: Iterable[int]) -> List[np.ndarray]:
        vectors: List[np.ndarray] = []
        for child_id in child_ids:
            child = self._lineage.get(child_id)
            if child is None:
                continue
            vectors.append(child.embedding)
        return vectors

    def _enqueue_repair(self, item_id: int) -> None:
        if item_id in self._repair_queue:
            return
        self._repair_queue.append(item_id)

    # ------------------------------------------------------------------
    # public maintenance hooks
    # ------------------------------------------------------------------
    def dequeue_repair_batch(self, limit: int = 5) -> List[MemoryItem]:
        with self._lock:
            batch_ids = self._repair_queue[:limit]
            self._repair_queue = self._repair_queue[limit:]
            return [self._lineage.get(idx) for idx in batch_ids if self._lineage.get(idx)]

    def lineage_items(self, ids: Iterable[int]) -> List[MemoryItem]:
        with self._lock:
            return [self._lineage[it] for it in ids if it in self._lineage]

    def lineage_drilldown(
        self,
        item_id: int,
        *,
        tenant_id: Optional[str] = None,
        client_id: Optional[str] = None,
        session_id: Optional[str] = None,
        instance_id: Optional[str] = None,
        limit: int = 32,
    ) -> List[MemoryItem]:
        """Bounded, scope-checked gist → sources resolution (F3 drill-down).

        Returns the exact source records named by the node's ``summary_of``
        lineage, in lineage order. When a tenant scope is supplied, both the
        node and every resolved source must match it strictly; otherwise the
        lookup fails closed.
        """

        if not self._is_int_like(item_id):
            return []
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            return []
        if limit < 1:
            return []
        with self._lock:
            node = self._lineage.get(int(item_id))
            if node is None:
                return []
            scoped = tenant_id is not None
            if scoped and not self._matches_filters(
                node,
                tenant_id=tenant_id,
                client_id=client_id,
                session_id=session_id,
                instance_id=instance_id,
                kinds=None,
                strict_scope=True,
            ):
                return []
            sources: List[MemoryItem] = []
            for source_id in node.summary_of or []:
                if source_id == node.id:
                    continue
                source = self._lineage.get(source_id)
                if source is None:
                    continue
                if scoped and not self._matches_filters(
                    source,
                    tenant_id=tenant_id,
                    client_id=client_id,
                    session_id=session_id,
                    instance_id=instance_id,
                    kinds=None,
                    strict_scope=True,
                ):
                    continue
                sources.append(source)
                if len(sources) >= limit:
                    break
            if sources:
                # M15 Track B: a lineage drill is a receipted read of this
                # node's derivation — the drilled node and (via closure) its
                # sources count as accessed for access-gated compaction.
                self.record_dispatch_access([node.id], via=ACCESS_VIA_LINEAGE_DRILL)
            return sources

    def update_node(self, item_id: int, *, summary: str, embedding: np.ndarray) -> None:
        with self._lock:
            target = next((it for it in self._items if it.id == item_id), None)
            if target is None:
                return
            meta = target.meta if target.meta is not None else {}
            target.meta = meta
            meta["summary"] = summary
            # A regenerated derivation is rebuilt from current sources, so it
            # is no longer stale and rebinds to their current digests (F2).
            meta.pop("summary_stale", None)
            if isinstance(meta.get("source_digests"), dict):
                digests = {}
                for source_id in target.summary_of or []:
                    source = self._lineage.get(source_id)
                    if source is not None:
                        digests[str(source_id)] = _text_digest(source.text)
                meta["source_digests"] = digests
            target.embedding = np.asarray(embedding, dtype=np.float32)
            target.timestamp = time.time()
            self._register_lineage(target)
            self._invalidate_embedding_cache()

    def repair_queue(self) -> List[int]:
        with self._lock:
            return list(self._repair_queue)

    def maintenance_pass(self, sample_ratio: float = 0.1) -> None:
        """Run quality assessment on a sampled subset of items.

        This shifts expensive quality/repair checks out of the retrieval hot path.
        """

        ratio = max(0.0, min(1.0, float(sample_ratio)))
        with self._lock:
            if not self._items or ratio <= 0.0:
                return
            now = time.time()
            for item in self._items:
                if random.random() > ratio:
                    continue
                self._assess_quality(item, item.embedding, now)
