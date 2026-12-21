"""High level adapter orchestrating the Daystrom Memory Lattice."""
from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import os
import re
import threading
import time
from functools import wraps
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, RLock
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from .config import load_config
from .settings import DMLSettings
from .contracts.profile import (
    ProductionProfileError, validate_profile_config, validate_profile_embedding,
    validate_profile_authority, validate_profile_platform,
)
from .checkpoint import CheckpointManager
from .embeddings import Embedder, create_embedder, embed_texts
from .extractive_compactor import COMPACTOR_EXTRACTIVE, COMPACTOR_MODEL
from .gpt_runner import GPTRunner
from .memory_store import ACCESS_VIA_SERVED, MemoryItem, MemoryStore
from .vector_backend import NumpyVectorBackend
from .metrics import (
    record_operation,
    record_retrieval,
    record_source_expansion,
    update_memory_gauge,
)
from .multi_rag import MultiRAGStore, RAGBackendDescriptor
from .persistence import validate_snapshot
from .persistence import load_state as load_persisted_memories
from .persistence import save_state as save_persisted_memories
from .personality_matrix import PersonalityMatrix, overlay_token_count
from .summarizer import DummySummarizer, LLMSummarizer, Summarizer
from .retrievers import LiteralRetriever
from .router import decide_mode
from .rag_store import PersistentRAGStore
from .store_lock import store_write_lock
from .atomic_io import atomic_write_text
from .journal import JournalStateStore
from .services.retrieval import QueryEmbeddingCache
from .services.persistence import LatticePersistence, PersistenceCoordinator, PersistenceState
from .services.profile_runtime import (
    ProfileOperationLifetime, admitted_profile_operation, outside_production_profile,
    preflight_profile_authority, validate_profile_retrieval,
)
from .services.transactions import (
    PersistenceCommitError,
    PersistenceRollbackError,
    TransactionCoordinator,
)
from .services.receipt_ingestion import append_receipted, canonical_event_request, canonical_request, embedding_identity, validate_embedding_contract, ReceiptEmbeddingCompatibilityError
from .services.receipt_lifecycle import canonical_retirement_request, retire_receipted
from .services.receipt_supersession import canonical_supersession_request, supersede_receipted
from .services.receipt_promotion import canonical_promotion_request, promote_receipted
from .services.receipt_update import canonical_update_request, update_receipted
from .services.context import build_context_report, compact_context
from .services.episode_outcomes import outcome_memory_payload
from .services.lifecycle import suppression_reason
from .services.m8_accounting import known_or_unknown
from .services.m12_metering import _lifecycle_snapshot, _usage_counts
from .services.scoped_retrieval import (
    ScopedRetrievalRequest,
    recent_context_items,
    select_scoped_context,
    serving_level_report,
    suppressed_context_items,
    survival_ledger_for_scope,
)
from .stm.controller import STMController
from .stm.policy import LTMWritePolicy, MemoryWrite
from .stm.schema import STMState
from . import utils
from .agent_schema import AgenticMemorySchema, MemoryKind, MemoryPhase
from .promotion_pipeline import PromotionPipeline, MemoryEntry
from .policy_router import PolicyRouter, TaskType

LOGGER = logging.getLogger(__name__)


def _serialized_mutation(method):
    """Run a public mutation as a rollback-capable durable transaction."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        self._require_legacy_mutations()
        with self.transaction_coordinator.mutation(
            method.__name__,
            ownership=lambda: self._mutation_transaction(method.__name__),
        ):
            return method(self, *args, **kwargs)

    return wrapped


class _PersistentRAGBackendAdapter:
    """Adapt PersistentRAGStore to the MultiRAGStore backend protocol."""

    identifier = "persistent-rag"
    label = "Persistent RAG"
    description = "Configured persistent RAG backend"

    def __init__(self, store: PersistentRAGStore) -> None:
        self._store = store

    def add_document(self, text: str, embedding: np.ndarray, tokens: int, meta: Optional[Dict[str, Any]] = None) -> None:
        self._store.add(text, embedding.tolist(), meta=meta)

    def clear(self) -> None:
        return

    def retrieve(self, query_embedding: np.ndarray, *, top_k: int) -> List[Dict[str, Any]]:
        results = self._store.search(query_embedding.tolist(), top_k=top_k)
        for result in results:
            result.setdefault("meta", {})
            result.setdefault("tokens", utils.estimate_tokens(result.get("text", "")))
        return results


DEFAULT_DML_TOP_K = 8
MAX_RETRIEVAL_TOP_K = 10
SURVIVAL_LEDGER_KIND = "survival_ledger"
SURVIVAL_ANCHOR_RE = re.compile(r"\b[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)+\b")

# M15 Track A: compactor tier -> raw ledger counter. A summarizer that
# declares no tier attributes as model (fail-closed, never credited as
# extractive).
_COMPACTOR_COUNTERS = {
    COMPACTOR_EXTRACTIVE: "extractive_calls",
    COMPACTOR_MODEL: "model_calls",
}


class _MeteringSummarizer(Summarizer):
    """Summarizer proxy that records per-call cost into the adapter ledger.

    M11 F8: every summarization is attributed to a stage bucket (``write`` for
    ingest/merge compaction, ``maintenance`` for aging/abstraction/repair).
    Call counts are exact; token totals are accumulated only from usage the
    underlying backend actually reports (``last_usage`` on the summarizer or
    its runner). Calls without reported usage increment
    ``unknown_usage_calls`` so aggregates stay ``None`` rather than fabricated
    (``m8_accounting.known_or_unknown``).

    M15 Track A: each call is also attributed to its compactor tier
    (``extractive_calls``/``model_calls`` per bucket, exposed via
    :meth:`DMLAdapter.compactor_attribution`). A zero-token extractive call is
    handled WITHOUT any station round-trip by the wrapped tier: it reports a
    true-zero usage (0/0) with source ``deterministic-extractive``, so it
    lands in the known-token totals as exactly 0 — never as a fake consumer
    row and never as unknown usage. A summarizer declaring no tier attributes
    as ``model`` (fail-closed).
    """

    def __init__(self, inner: Summarizer, ledger: Dict[str, Dict[str, int]], is_maintenance) -> None:
        self._inner = inner
        self._ledger = ledger
        self._is_maintenance = is_maintenance

    def summarize(self, text: str, max_len: int = 128) -> str:
        bucket = self._ledger["maintenance" if self._is_maintenance() else "write"]
        bucket["summarizer_calls"] += 1
        succeeded = False
        try:
            result = self._inner.summarize(text, max_len=max_len)
            succeeded = True
            return result
        finally:
            if not succeeded:
                bucket["failed_calls"] += 1
            compactor = getattr(self._inner, "last_compactor", None)
            counter = _COMPACTOR_COUNTERS.get(compactor, "model_calls") \
                if isinstance(compactor, str) else "model_calls"
            bucket[counter] += 1
            usage = getattr(self._inner, "last_usage", None)
            if usage is None:
                runner = getattr(self._inner, "runner", None)
                usage = getattr(runner, "last_usage", None)
            counts = _usage_counts(usage)
            if counts is None:
                bucket["unknown_usage_calls"] += 1
            else:
                input_tokens, output_tokens = counts
                bucket["known_input_tokens"] += input_tokens
                bucket["known_output_tokens"] += output_tokens

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# Limit the amount of data returned by the knowledge endpoint to keep the
# payload responsive even when the lattice contains thousands of memories.
KNOWLEDGE_MAX_ENTRIES = 200
KNOWLEDGE_ENTRY_PREVIEW_CHARS = 320

class DMLAdapter:
    """Facade used by the CLI and service to interact with the DML."""

    def __init__(
        self,
        config_path: str | os.PathLike | None = None,
        *,
        config_overrides: Optional[Dict] = None,
        embedder: Optional[Embedder] = None,
        summarizer: Optional[Summarizer] = None,
        runner: Optional[GPTRunner] = None,
        start_aging_loop: bool = True,
        _validated_settings: DMLSettings | None = None,
    ) -> None:
        self._projection_lifecycle_lock = RLock()
        self._projection_workers_closing = False
        self._owned_projection_worker = None
        self._owned_projection_backend = None
        overrides = dict(config_overrides or {})
        if _validated_settings is not None:
            if not isinstance(_validated_settings, DMLSettings) or config_path is not None or overrides:
                raise ValueError("A settings snapshot cannot be combined with configuration inputs")
            self.settings = copy.deepcopy(_validated_settings)
        else:
            self.settings = load_config(config_path, overrides=overrides)
        self.config = self.settings.as_dict()
        self._production_profile = validate_profile_config(self.config)
        self._profile_operation_lifetime = (
            ProfileOperationLifetime() if self._production_profile is not None else None
        )
        self._profile_validation_complete = False
        self._profile_embedding_identity = None
        if self._production_profile is not None:
            validate_profile_platform(self._production_profile)
            if runner is not None or summarizer is not None:
                raise ProductionProfileError("Profile generation and summarizer injection are unsupported")
            preflight_profile_authority(
                self._production_profile, self.settings.storage_dir,
                outbox_enabled=self.settings.persistence.outbox,
            )
            if embedder is not None:
                validate_profile_embedding(self._production_profile, embedder,
                                           self.settings.persistence.receipt_embedding_identity)
        self.config.setdefault("dml_top_k", DEFAULT_DML_TOP_K)
        self.enable_workflow_cache = bool(
            self.config.get("enable_workflow_cache", False)
        )
        self.enable_quality_on_retrieval = bool(
            self.config.get("enable_quality_on_retrieval", False)
        )
        self.mirror_agentic_memory_to_rag = bool(
            self.config.get("mirror_agentic_memory_to_rag", False)
        )
        self.metrics_enabled = bool(self.settings.metrics_enabled)
        self.survival_ledger_enabled = bool(
            self.config.get("survival_ledger_enabled", True)
        )
        self.survival_ledger_max_anchors = max(
            8, int(self.config.get("survival_ledger_max_anchors", 80) or 80)
        )
        self.survival_ledger_summary_chars = max(
            160, int(self.config.get("survival_ledger_summary_chars", 1200) or 1200)
        )
        self.llm_backend = str(self.config.get("llm_backend", "auto"))
        strict_embedding_required = bool(self.config.get("strict_embedding_required", False))
        strict_llm_required = bool(self.config.get("strict_llm_required", False))
        self.runner = runner or GPTRunner(
            self.config["model_name"],
            backend=self.llm_backend,
            device=self.config.get("llm_device"),
            dtype=self.config.get("llm_dtype", "auto"),
            load_in_4bit=bool(self.config.get("load_in_4bit", False)),
            load_in_8bit=bool(self.config.get("load_in_8bit", False)),
            trust_remote_code=bool(self.config.get("trust_remote_code", False)),
            use_fast_tokenizer=bool(self.config.get("use_fast_tokenizer", True)),
            temperature=float(self.config.get("llm_temperature", 0.2)),
            top_p=float(self.config.get("llm_top_p", 1.0)),
        )
        if strict_llm_required and self.runner.is_dummy:
            raise RuntimeError(
                f"Failed to initialize LLM backend for model {self.config['model_name']!r}; local completion fallback is disabled"
            )
        self.embedder = embedder or create_embedder(
            self.config.get("embedding_model"),
            device=self.config.get("embedding_device"),
            allow_random_fallback=not strict_embedding_required,
        )
        if self._production_profile is not None:
            validate_profile_embedding(self._production_profile, self.embedder,
                                       self.settings.persistence.receipt_embedding_identity)
            self._profile_embedding_identity = embedding_identity(
                self.embedder, self.settings.persistence.receipt_embedding_identity)
        self.query_cache = QueryEmbeddingCache(int(self.config.get("query_embedding_cache_size", 64) or 0))
        # Compatibility aliases for existing embedders/integration tests.
        self._query_embedding_cache = self.query_cache.values
        self._query_embedding_cache_lock = self.query_cache.lock
        self._query_embedding_inflight = self.query_cache.pending
        self._query_embedding_cache_size = self.query_cache.capacity
        if summarizer is not None:
            self.summarizer = summarizer
        elif self.runner.is_dummy:
            self.summarizer = DummySummarizer()
        else:
            self.summarizer = LLMSummarizer(self.runner)
        # M11 F8 cost ledger: exact call counts plus consumer-reported token
        # usage per stage. Token totals stay None whenever any call's usage
        # is unknown; they are never zero-filled. M15 Track A: the raw
        # buckets also carry the compactor-tier split (extractive/model);
        # those counters feed ``compactor_attribution()`` only — the M12
        # lifecycle ledger snapshot keeps its frozen v1 shape exactly.
        self._cost_ledger: Dict[str, Dict[str, int]] = {
            stage: {
                "summarizer_calls": 0,
                "failed_calls": 0,
                "known_input_tokens": 0,
                "known_output_tokens": 0,
                "unknown_usage_calls": 0,
                "extractive_calls": 0,
                "model_calls": 0,
            }
            for stage in ("write", "maintenance")
        }
        self._maintenance_active = False
        self.summarizer = _MeteringSummarizer(
            self.summarizer, self._cost_ledger, lambda: self._maintenance_active
        )
        self.storage_dir = self.settings.storage_dir.expanduser()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.personality_matrix = None if self._production_profile is not None else PersonalityMatrix(
            getattr(self.settings, "dpm", None),
            storage_dir=self.storage_dir,
        )
        persistence_settings = getattr(self.settings, "persistence", None)
        persistence_path = getattr(persistence_settings, "path", None) if persistence_settings else None
        if persistence_path:
            persistence_path = Path(persistence_path).expanduser()
        else:
            persistence_path = Path("dml_state.jsonl")
        if not persistence_path.is_absolute():
            legacy_path = (self.storage_dir / persistence_path).resolve()
            persistence_path = self._resolve_storage_path(persistence_path).resolve()
            if self._production_profile is None and legacy_path != persistence_path and legacy_path.exists() and not persistence_path.exists():
                persistence_path.parent.mkdir(parents=True, exist_ok=True)
                persistence_path.write_bytes(legacy_path.read_bytes())
                LOGGER.info(
                    "Copied legacy DML persistence state from %s to %s",
                    legacy_path,
                    persistence_path,
                )
        self._persistence_path = persistence_path
        interval_value = getattr(persistence_settings, "interval_sec", 0) if persistence_settings else 0
        try:
            self._persistence_interval = max(0, int(interval_value))
        except (TypeError, ValueError):
            self._persistence_interval = 0
        self._persistence_enabled = bool(persistence_settings and getattr(persistence_settings, "enable", False))
        self._receipts_enabled = bool(persistence_settings and persistence_settings.receipts)
        self._outbox_enabled = bool(persistence_settings and persistence_settings.outbox)
        if self._outbox_enabled and not (self._receipts_enabled and persistence_settings and persistence_settings.journal):
            raise ValueError("Transactional outbox requires persistence.journal=true and persistence.receipts=true")
        self._receipt_embedding_identity = getattr(persistence_settings, "receipt_embedding_identity", None)
        if self._receipts_enabled and (persistence_settings is None or not persistence_settings.journal):
            raise ValueError("Receipt ingestion requires persistence.journal=true")
        self._journal = (
            JournalStateStore(self.storage_dir / "dml_state.sqlite3", snapshot_interval=persistence_settings.snapshot_interval,
                              receipt_mode=self._receipts_enabled, outbox_mode=self._outbox_enabled,
                              require_wal=self._production_profile is not None,
                              allowed_schema_versions=(
                                  frozenset({3, 4} if self._outbox_enabled else {2})
                                  if self._production_profile is not None else None))
            if persistence_settings and persistence_settings.journal else None
        )
        if self._production_profile is not None:
            validate_profile_authority(self._production_profile, self._journal.schema_version, self._outbox_enabled)
        if self._journal is not None and self._journal.schema_version in (2, 3, 4):
            # Receipt stores expose an append-only durable mutation boundary;
            # retrieval must not apply unjournaled quality/lifecycle changes.
            self.enable_quality_on_retrieval = False
        self._persistence_stop_event = Event()
        self._persistence_thread: Optional[threading.Thread] = None
        self.dml_state_path = self.storage_dir / "dml_store.json"
        self.rag_state_path = self.storage_dir / "rag_store.json"
        self.checkpoint_dir = self.storage_dir / "checkpoints"
        self.lattice_persistence = LatticePersistence(
            json_path=self.dml_state_path, jsonl_path=self._persistence_path,
            use_jsonl=self._persistence_enabled, journal=self._journal,
            read_jsonl=lambda path: load_persisted_memories(path),
            write_jsonl=lambda items, path: save_persisted_memories(items, path),
            write_text=lambda path, text: atomic_write_text(path, text),
        )
        self._persistence_state = PersistenceState()
        # Compatibility aliases share the service's ownership and health state.
        self._persist_lock = self._persistence_state.persist_lock
        self._durability_failures = self._persistence_state.failures
        self._refresh_lock = self._persistence_state.refresh_lock
        self.transaction_coordinator = TransactionCoordinator(
            acquire_ownership=lambda operation: store_write_lock(
                self._active_state_path().expanduser().resolve().parent,
                operation=operation, timeout_ms=30000,
            ),
            refresh=lambda: (self._refresh_if_changed() if self._production_profile is not None
                             else self.refresh_if_changed()),
            capture=lambda: self._capture_mutation_snapshot(),
            rollback=lambda snapshot, components: self._rollback_mutation(snapshot, components),
            record_rollback_failure=lambda error: self._record_durability_failure_locked("rollback", error),
        )
        self._mutation_local = self.transaction_coordinator.local
        literal_cfg = getattr(self.settings, "literal", None)
        literal_tokens = 160
        literal_snippets = 8
        if literal_cfg is not None:
            literal_tokens = int(getattr(literal_cfg, "max_snippet_tokens", literal_tokens))
            literal_snippets = int(getattr(literal_cfg, "max_snippets", literal_snippets))
        self.literal_snippet_cap = max(1, literal_snippets)
        self.literal_token_cap = max(16, literal_tokens)
        char_window = max(64, int(self.literal_token_cap * 4))
        self.literal_retriever = LiteralRetriever(
            self.embedder,
            self.summarizer,
            context_window=int(self.config.get("literal_context", 1)),
            max_snippet_chars=char_window,
        )
        rag_settings = getattr(self.settings, "rag_store", None)
        self.persistent_rag_store: Optional[PersistentRAGStore] = None
        self._persistent_rag_loaded = False
        if rag_settings and getattr(rag_settings, "enable", False):
            index_path = Path(rag_settings.path).expanduser()
            meta_path = Path(rag_settings.meta_path).expanduser()
            if not index_path.is_absolute():
                index_path = self._resolve_storage_path(index_path)
            if not meta_path.is_absolute():
                meta_path = self._resolve_storage_path(meta_path)
            try:
                self.persistent_rag_store = PersistentRAGStore(
                    enable=True,
                    index_path=index_path,
                    meta_path=meta_path,
                    dim=int(rag_settings.dim),
                    backend=str(rag_settings.backend),
                )
            except Exception:
                LOGGER.exception("Failed to initialise persistent RAG store.")
                self.persistent_rag_store = None
            else:
                try:
                    self._persistent_rag_loaded = bool(self.persistent_rag_store.load())
                except Exception:
                    LOGGER.exception("Failed to load persistent RAG store.")
                    self._persistent_rag_loaded = False
        else:
            self.persistent_rag_store = None

        # Initialize Agentic Mode components.  Config may arrive from legacy
        # flat-key overrides ("dml.agentic_mode.enabled") or from normal YAML /
        # Pydantic model_dump() nested dictionaries (agentic_mode.enabled).  The
        # nested shape is the portable profile contract; keep flat keys as a
        # compatibility fallback for older harnesses.
        dml_cfg = self.config.get("dml", {})
        if not isinstance(dml_cfg, dict):
            dml_cfg = {}
        agentic_cfg = self.config.get("agentic_mode")
        if not isinstance(agentic_cfg, dict):
            agentic_cfg = dml_cfg.get("agentic_mode", {})
        if isinstance(agentic_cfg, dict):
            self.agentic_mode_enabled = bool(
                agentic_cfg.get("enabled", self.config.get("dml.agentic_mode.enabled", False))
            )
        else:
            self.agentic_mode_enabled = bool(self.config.get("dml.agentic_mode.enabled", False))
        self.agentic_router: Optional[PolicyRouter] = None

        if self.agentic_mode_enabled:
            router_candidates = [self.config.get("router")]
            if isinstance(agentic_cfg, dict):
                router_candidates.append(agentic_cfg.get("router"))
            router_candidates.append(dml_cfg.get("router"))
            dml_agentic_cfg = dml_cfg.get("agentic_mode")
            if isinstance(dml_agentic_cfg, dict):
                router_candidates.append(dml_agentic_cfg.get("router"))
            router_cfg = next((candidate for candidate in router_candidates if isinstance(candidate, dict) and candidate), {})
            router_enabled = bool(router_cfg.get("enabled", self.config.get("dml.router.enabled", True)))
            router_profile = router_cfg.get("profile", self.config.get("dml.router.profile"))
            router_log = router_cfg.get("log_level", self.config.get("dml.router.log_level", "info"))

            self.agentic_router = PolicyRouter(
                enabled=router_enabled,
                profile=router_profile,
                log_level=router_log,
            )

            LOGGER.info("Agentic Mode enabled with router: %s", router_enabled)

            # Initialize promotion pipeline. M11 F1/F7: honor the documented
            # nested agentic_promotion config (fail-closed on unknown keys)
            # and persist promotion state to its own checksummed JSONL
            # authority so gating survives restart. Receipt-journal adapters
            # keep the process-local pipeline: the receipt store is the
            # canonical authority there and agentic ingest is outside that
            # profile.
            promotion_state_path = None
            if self._persistence_enabled and self._journal is None:
                promotion_state_path = self.storage_dir / "agentic_promotion_state.jsonl"
            self.agentic_promotion = PromotionPipeline.from_config(
                self.config,
                state_path=promotion_state_path,
            )

            LOGGER.info("Agentic promotion pipeline initialized")

        backends: List[RAGBackendDescriptor] = []
        if self.persistent_rag_store is not None:
            backends.append(
                RAGBackendDescriptor(
                    identifier="persistent-rag",
                    label="Persistent RAG",
                    description="Configured persistent RAG backend",
                    factory=lambda store=self.persistent_rag_store: _PersistentRAGBackendAdapter(store),
                )
            )
        self.rag_store = MultiRAGStore(self.embedder, backends=backends)
        self.store = MemoryStore(
            self.summarizer,
            beta_a=float(self.config["beta_a"]),
            beta_r=float(self.config["beta_r"]),
            eta=float(self.config["eta"]),
            gamma=float(self.config["gamma"]),
            kappa=float(self.config["kappa"]),
            tau_s=float(self.config["tau_s"]),
            theta_merge=float(self.config["theta_merge"]),
            K=int(self.config["K"]),
            capacity=int(self.config["capacity"]),
            start_aging_loop=False,
            aging_callback=self._run_aging,
            enable_quality_on_retrieval=self.enable_quality_on_retrieval,
            similarity_threshold=float(self.config.get("similarity_threshold", 0.0)),
            # F3 gist-first ranking is a gated feature (M15 gate config:
            # "gist-first-v3" gated). Off by default so the production
            # exact-ranking tie-break (ascending memory ID) holds; the
            # gist-first gate config enables it explicitly.
            level_weight=float(self.config.get("level_weight", 0.0)),
            ann_min_items=self.settings.ann_min_items,
            ann_candidate_multiplier=self.settings.ann_candidate_multiplier,
            scope_cache_bytes=self.settings.scope_cache_bytes,
            vector_backend=NumpyVectorBackend() if self._production_profile is not None else None,
        )
        self.enable_stm_controller = bool(self.config.get("enable_stm_controller", False))
        self.stm_controller: Optional[STMController] = None
        self._stm_states: Dict[str, STMState] = {}
        self._stm_lock = RLock()
        self._dml_queue: List[Dict[str, Any]] = []
        self._idle_threshold = self.config.get("idle_threshold_seconds", 300)  # 5 minutes default
        self._last_activity_time = time.time()
        self._background_processing_enabled = self.config.get("background_processing_enabled", True)

        if self.enable_stm_controller:
            policy = LTMWritePolicy(
                mode=str(self.config.get("ltm_write_policy", "balanced")),
                confidence_threshold=float(self.config.get("commitment_threshold", 0.75)),
            )
            self.stm_controller = STMController(
                policy=policy,
                stm_max_commitments=int(self.config.get("stm_max_commitments", 8)),
                stm_max_entities=int(self.config.get("stm_max_entities", 8)),
                top_k=int(self.config.get("ltm_top_k", self.config.get("dml_top_k", DEFAULT_DML_TOP_K))),
                extract_max_tokens=int(self.config.get("stm_extract_max_tokens", 256)),
            )
        self.persistence_coordinator = PersistenceCoordinator(
            state=self._persistence_state, lattice=self.lattice_persistence,
            runtime=self.store, rag=self.rag_store, rag_path=self.rag_state_path,
            persistent_rag=lambda: self.persistent_rag_store,
            invalidate_cache=lambda: self.query_cache.clear(),
            write_text=lambda path, text: atomic_write_text(path, text),
            mark_committed=lambda component: self._mark_committed_component(component),
            require_legacy=lambda: self._require_legacy_mutations(),
            operation=lambda: getattr(self._mutation_local, "operation", "persist"),
        )
        # Manual checkpoints share the same lifetime and drain boundary even
        # when periodic checkpointing is disabled.
        self.checkpoint_manager = None if self._production_profile is not None else CheckpointManager(
            self.checkpoint_dir,
            self._gather_checkpoint_state,
            interval_seconds=int(self.settings.checkpoint_interval_seconds),
            retention=int(self.settings.checkpoint_retention),
            start=False,
        )
        try:
            self._load_persisted_state()
            observed_state = self._state_stamp()
            if self._journal is not None and observed_state is not None:
                # A peer can commit between load and stat. Pin the revision of
                # the payload actually imported so the next mutation refreshes
                # instead of treating stale memory as that peer's new revision.
                observed_state = (self._journal.revision, observed_state[1])
            self._last_observed_state = observed_state
        except BaseException:
            if self.checkpoint_manager:
                self.checkpoint_manager.close()
            self.store.close()
            raise
        self._last_observed_rag_state = self._path_stamp(self.rag_state_path)
        if self.persistent_rag_store is not None:
            self._last_observed_persistent_rag = self._path_stamp(
                self.persistent_rag_store.manifest_path
            )
        receipt_store = self._journal is not None and self._journal.schema_version in (2, 3, 4)
        if start_aging_loop and not receipt_store:
            self.store.start_aging()
        if self.checkpoint_manager and not receipt_store:
            self.checkpoint_manager.start()
        if self._persistence_enabled and self._persistence_interval > 0 and not receipt_store:
            self._start_persistence_loop()
        if self.metrics_enabled:
            update_memory_gauge(len(self.store.items()))
        self._profile_validation_complete = self._production_profile is not None
        LOGGER.info("Daystrom Memory Lattice initialised with %d capacity", self.store.capacity)

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------
    @property
    def production_profile_id(self) -> str | None:
        return getattr(self, "_production_profile", None)

    def production_profile_status(self) -> Dict[str, Any]:
        """Describe startup admission, not continuous availability or graduation."""
        return {
            "profile_id": self.production_profile_id,
            "status": "candidate" if self.production_profile_id is not None else "unselected",
            "production_ready": False,
            "validated": self._profile_validation_complete,
            "validation_scope": "startup_configuration_and_authority",
            "authority": {
                "journal_schema_version": self._journal.schema_version if self._journal is not None else None,
                "outbox_enabled": self._outbox_enabled,
            },
            "embedding_identity": copy.deepcopy(self._profile_embedding_identity),
        }

    def close(self, persist: bool = True, *, projection_timeout: float = 5.0) -> None:
        """Fence profile calls and drain owned work; retry after a timeout.

        ``projection_timeout`` also bounds selected-profile operation drain.
        Admitted calls may finish after timeout; their dependencies remain live.
        """

        if (type(projection_timeout) not in (int, float)
                or projection_timeout > threading.TIMEOUT_MAX or projection_timeout < 0
                or not math.isfinite(projection_timeout)):
            raise ValueError("Projection close timeout must be finite and nonnegative")
        lifetime = getattr(self, "_profile_operation_lifetime", None)
        if lifetime is None:
            self._close_owned_runtime(persist, projection_timeout=projection_timeout)
            return
        with lifetime.shutdown(timeout=projection_timeout) as cleanup:
            if cleanup:
                self._close_owned_runtime(persist, projection_timeout=projection_timeout)

    def _close_owned_runtime(self, persist: bool, *, projection_timeout: float) -> None:
        with self._projection_lifecycle_lock:
            self._projection_workers_closing = True
            projection_worker = self._owned_projection_worker
        # Never hold this lock while waiting: an admitted backend may call into
        # adapter lifecycle methods. A blocked callback retains its dependencies.
        if projection_worker is not None and not projection_worker.close(timeout=projection_timeout):
            raise TimeoutError("Projection shutdown is incomplete; retry close after the backend drains")
        self._stop_persistence_loop()
        # Checkpoint providers can own the memory transaction. Drain them before
        # final persistence or closing their dependencies, and surface a timeout
        # rather than claiming the adapter has shut down while a provider runs.
        if self.checkpoint_manager and self.checkpoint_manager.close() is False:
            raise TimeoutError("Checkpoint shutdown is incomplete; retry close after the provider drains")
        persistence_error: Optional[Exception] = None
        if persist and not (getattr(self, "_journal", None) is not None and self._journal.schema_version in (2, 3, 4)):
            try:
                with self._mutation_transaction("close"):
                    self._persist_all()
            except Exception as exc:
                persistence_error = exc
        if self.metrics_enabled:
            with contextlib.suppress(Exception):
                update_memory_gauge(len(self.store.items()))
        try:
            self.store.close()
        except Exception as exc:
            if persistence_error is None:
                persistence_error = exc
            else:
                LOGGER.warning("store close failed after persistence error (%s)", type(exc).__name__)
        if persistence_error is not None:
            raise persistence_error

    # ------------------------------------------------------------------
    # Memory operations
    # ------------------------------------------------------------------
    @_serialized_mutation
    @outside_production_profile
    def ingest(
        self,
        text: str,
        meta: Optional[Dict] = None,
        *,
        persist: bool = True,
    ) -> None:
        """Full DML ingest - generates embeddings and adds to all systems"""
        if not text:
            return
        embedding = self.embedder.embed(text)
        salience = self._estimate_salience(text)
        item, merged = self.store.ingest(text, embedding, salience=salience, meta=meta)
        if merged and meta and str(meta.get("conflict_state") or "").strip():
            item.meta.update(
                {
                    key: value
                    for key, value in meta.items()
                    if key.startswith("conflict") or key in {"claim_key", "claim_value"}
                }
            )
        rag_text = item.text if merged else text
        rag_meta: Dict[str, Any] = dict(meta or {})
        rag_meta.setdefault("memory_id", item.id)
        if merged:
            rag_meta["memory_merges"] = int(item.meta.get("merges", 0))
        self.rag_store.add_document(rag_text, meta=rag_meta)
        if self.metrics_enabled:
            record_operation("lattice_write")
            record_operation("rag_write")
        if persist:
            self._persist_all()
        if self.metrics_enabled:
            update_memory_gauge(len(self.store.items()))

    @outside_production_profile
    def ingest_fast(self, text: str, meta: Optional[Dict] = None) -> None:
        """Fast ingest - adds to RAG only, queues for background DML processing"""
        self._require_legacy_mutations()
        if not text:
            return
        rag_meta: Dict[str, Any] = dict(meta or {})
        rag_meta.setdefault("source", "fast_ingest")
        rag_meta.setdefault("queued_for_dml", True)
        self.rag_store.add_document(text, meta=rag_meta)
        # Queue for background DML processing
        self._enqueue_for_dml(text, meta)
        if self.metrics_enabled:
            update_memory_gauge(len(self.store.items()))

    @_serialized_mutation
    @outside_production_profile
    def ingest_agentic(
        self,
        text: str,
        kind: Union[MemoryKind, str],
        meta: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Agentic ingest - validates schema and routes through promotion pipeline.

        Args:
            text: Memory content.
            kind: Type of memory (action, observation, plan, error).
            meta: Optional metadata with phase, tool, provenance, etc.

        Returns:
            An acknowledged write result: ``accepted``, ``memory_id``,
            ``promotion_state``, and ``errors``. Rejections are explicit here
            and never indistinguishable from success.
        """
        rejected: Dict[str, Any] = {
            "accepted": False,
            "memory_id": None,
            "promotion_state": None,
        }
        if not text:
            return {**rejected, "errors": ["Required field 'text' missing or empty"]}

        # Add agentic metadata. Public callers historically pass both
        # MemoryKind enum members and raw string values; normalize once so the
        # validation path, MemoryEntry shape, and promotion routing agree.
        agentic_meta = dict(meta or {})
        kind_value = kind.value if isinstance(kind, MemoryKind) else str(kind)
        try:
            kind_enum: Optional[MemoryKind] = kind if isinstance(kind, MemoryKind) else MemoryKind(kind_value)
        except ValueError:
            kind_enum = None
        agentic_meta["kind"] = kind_value
        agentic_meta = self._apply_procedural_hygiene(text, agentic_meta)

        # Validate schema in agentic mode
        if self.agentic_mode_enabled:
            schema = AgenticMemorySchema(strict=True)
            is_valid, errors = schema.validate(agentic_meta)

            if not is_valid:
                LOGGER.warning(f"Agentic memory rejected: {errors}")
                return {**rejected, "errors": list(errors)}

        # Add to memory store (existing behavior)
        embedding = self.embedder.embed(text)
        salience = self._estimate_salience(text)
        item, merged = self.store.ingest(text, embedding, salience=salience, meta=agentic_meta)
        rag_text = item.text if merged else text
        rag_meta: Dict[str, Any] = dict(agentic_meta)
        rag_meta.setdefault("memory_id", item.id)

        if self.mirror_agentic_memory_to_rag:
            self.rag_store.add_document(rag_text, meta=rag_meta)
            if self.metrics_enabled:
                record_operation("rag_write")
        elif self.metrics_enabled:
            record_operation("rag_mirroring_skipped")

        promotion_state: Optional[str] = None

        # Add to promotion pipeline in agentic mode
        if self.agentic_mode_enabled and self.agentic_router:
            memory_entry = MemoryEntry(
                text=text,
                embedding=embedding,
                timestamp=time.time(),
                meta=agentic_meta,
                kind=kind_value,
                phase=agentic_meta.get("phase"),
                tool=agentic_meta.get("tool"),
                outcome=agentic_meta.get("outcome"),
                # M11 F1 identity repair: the promotion entry shares the
                # canonical store record's identity and authority values so
                # retrieval gating and promotion decisions act on the same
                # record the caller wrote (no more id=0 / fidelity=0.5 drift).
                id=item.id,
                salience=item.salience,
                fidelity=item.fidelity,
                level=item.level,
                summary_of=list(item.summary_of or []),
            )

            # Route through promotion pipeline
            if kind_enum in [MemoryKind.ACTION, MemoryKind.OBSERVATION, MemoryKind.ERROR]:
                self.agentic_promotion.ingest_to_scratch(memory_entry)
                LOGGER.debug(f"Added {kind_value} to scratch store")
            else:
                # Plans and artifacts go directly to verified
                self.agentic_promotion.verified.add(memory_entry)
                LOGGER.debug(f"Added {kind_value} to verified store")
            promotion_state = self.agentic_promotion.promotion_state(item.id)

        self._maybe_update_survival_ledger(text, agentic_meta)
        self._persist_dml_state()
        if self.mirror_agentic_memory_to_rag:
            self._persist_rag_state()
        if self.metrics_enabled:
            record_operation("lattice_write")
            update_memory_gauge(len(self.store.items()))
        return {
            "accepted": True,
            "memory_id": int(item.id),
            "promotion_state": promotion_state,
            "errors": [],
        }

    @outside_production_profile
    def record_outcome(
        self,
        terminal: Dict[str, Any],
        *,
        outcome: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persist a terminal episode outcome as a gated agentic memory (F6).

        The terminal (``episode_outcomes.build_terminal`` shape) is validated,
        mapped to an observation record carrying task/episode provenance and
        outcome typing, and written through :meth:`ingest_agentic`. Terminal
        outcomes land in scratch: they are gated out of default retrieval
        until explicit verification promotes them.

        Returns the acknowledged write result from ``ingest_agentic`` plus the
        resolved outcome and provenance echoed back to the caller.
        """
        payload = outcome_memory_payload(terminal, outcome=outcome)
        result = self.ingest_agentic(payload["text"], payload["kind"], payload["meta"])
        provenance = payload["meta"]["provenance"]
        return {
            **result,
            "outcome": payload["meta"]["outcome"],
            "task_id": provenance["task_id"],
            "episode_id": provenance["episode_id"],
        }

    @outside_production_profile
    def get_context(self, query: str, max_tokens: int = 1000) -> str:
        """Return formatted retrieval context, truncated to an approximate token cap."""
        report = self.retrieve_context(query)
        raw_context = str(report.get("raw_context", ""))
        estimated_tokens = len(raw_context) // 4
        if estimated_tokens > max_tokens:
            return raw_context[: max_tokens * 4]
        return raw_context

    @outside_production_profile
    def memory_count(self) -> int:
        """Return the number of currently stored DML memories.

        Kept as a small compatibility API for legacy scripts and wrappers that
        predate direct access to ``adapter.store.items()``.
        """
        return len(self.store.items())

    def _enqueue_for_dml(self, text: str, meta: Optional[Dict] = None) -> None:
        """Queue documents for background DML processing"""
        self._dml_queue.append({"text": text, "meta": meta})
        self._schedule_idle_processing()

    def _schedule_idle_processing(self) -> None:
        """Schedule background DML queue processing"""
        if self._background_processing_enabled:
            # Simple trigger - check next time _persist_all is called or add timer
            if not hasattr(self, '_background_timer') or not self._background_timer.is_alive():
                self._background_timer = threading.Timer(
                    1.0,  # Check immediately (in real implementation, use idle detection)
                    self._process_dml_queue
                )
                self._background_timer.start()

    def _process_dml_queue(self) -> None:
        """Process queued documents for DML when idle"""
        if not self._dml_queue or not self._background_processing_enabled:
            return

        # Process a batch
        batch_size = self.config.get("dml_batch_size", 10)
        documents = self._dml_queue[:batch_size]
        self._dml_queue = self._dml_queue[batch_size:]

        LOGGER.info(f"Processing {len(documents)} documents from DML queue")

        for doc in documents:
            try:
                self.ingest(doc["text"], meta=doc["meta"])
            except Exception as e:
                LOGGER.error(f"Failed to process DML queue document: {e}")

        # Check if more to process or if we should schedule next run
        if self._dml_queue:
            # Reschedule
            self._schedule_idle_processing()
        else:
            # Clear timer
            if hasattr(self, '_background_timer'):
                self._background_timer.cancel()

    @outside_production_profile
    def build_preamble(self, prompt: str, top_k: Optional[int] = None) -> str:
        items = self._retrieve_items(prompt, top_k)
        _, preamble, _ = self._prepare_context(prompt, items)
        if getattr(self.settings.dpm, "include_in_preamble", True):
            overlay = self.personality_overlay(prompt=prompt)
            block = self.personality_matrix.render_context_block(overlay) if overlay else ""
            if block:
                preamble = f"{block}\n\n{preamble}" if preamble else block
        return preamble

    @outside_production_profile
    def personality_overlay(
        self,
        *,
        prompt: str = "",
        thread_id: Optional[str] = None,
        project_id: Optional[str] = None,
        relationship_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return the active Daystrom Personality Matrix overlay, if enabled."""

        return self.personality_matrix.build_overlay(
            prompt=prompt,
            thread_id=thread_id,
            project_id=project_id,
            relationship_id=relationship_id,
        )

    @outside_production_profile
    def record_personality_preference(
        self,
        text: str,
        *,
        scope: str = "relationship",
        source_id: str = "turn:current",
        explicit: bool = True,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Record an explicit preference into the DPM graph in active-write mode."""

        return self.personality_matrix.record_preference(
            text,
            scope=scope,
            source_id=source_id,
            explicit=explicit,
            meta=meta,
        )

    @outside_production_profile
    def personality_graph(self) -> Optional[Dict[str, Any]]:
        """Return the current DPM preference graph, if one exists."""

        return self.personality_matrix.graph()

    @outside_production_profile
    def record_personality_interaction(
        self,
        prompt: str,
        response: str = "",
        *,
        source_id: str = "turn:current",
        meta: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Record an interaction into the DPM evolution graph in active-write mode."""

        return self.personality_matrix.record_interaction(
            prompt,
            response,
            source_id=source_id,
            meta=meta,
        )

    @outside_production_profile
    def suppress_personality_preference(
        self, node_id: str, *, reason: str = "suppressed_by_user"
    ) -> Optional[Dict[str, Any]]:
        """Suppress a DPM preference node in active-write mode."""

        return self.personality_matrix.suppress_preference(node_id, reason=reason)

    @outside_production_profile
    def delete_personality_preference(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Delete a DPM preference node in active-write mode."""

        return self.personality_matrix.delete_preference(node_id)

    @_serialized_mutation
    @outside_production_profile
    def reinforce(self, prompt: str, response: str, meta: Optional[Dict] = None) -> None:
        prompt_text = (prompt or "").strip()
        response_text = self._clean_context_fragment(response)
        if not response_text:
            return
        response_summary = self.summarizer.summarize(response_text, max_len=220).strip()
        if not response_summary:
            response_summary = response_text[:220].strip()
        lines: List[str] = []
        if prompt_text:
            lines.append(f"Prompt: {prompt_text}")
        else:
            lines.append("Prompt: (empty)")
        lines.append(f"Answer summary: {response_summary}")
        memory_text = "\n".join(lines)
        embedding = self.embedder.embed(memory_text)
        salience = self._estimate_salience(response_summary) + 0.1
        memory_meta = dict(meta or {})
        if prompt_text:
            memory_meta.setdefault("prompt", prompt_text)
        if response_text:
            memory_meta.setdefault("response_excerpt", response_text[:500])
        self.store.ingest(memory_text, embedding, salience=salience, meta=memory_meta)
        explicit_dpm_preference = bool(memory_meta.get("dpm_preference"))
        self.record_personality_preference(
            prompt_text,
            scope=str(memory_meta.get("dpm_scope") or "relationship"),
            source_id=str(memory_meta.get("source") or "turn:current"),
            explicit=explicit_dpm_preference,
            meta=memory_meta,
        )
        self._persist_dml_state()
        if self.metrics_enabled:
            update_memory_gauge(len(self.store.items()))

    @outside_production_profile
    def run_generation(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        session_id: Optional[str] = None,
    ) -> str:
        self._require_legacy_retrieval()
        if self.enable_stm_controller and self.stm_controller:
            result = self._run_generation_with_controller(
                prompt,
                max_new_tokens=max_new_tokens,
                session_id=session_id,
            )
            return result["response"]
        context = self.build_preamble(prompt)
        augmented_prompt = f"{context}\n\n{prompt}"
        response = self.runner.generate(augmented_prompt, max_new_tokens=max_new_tokens)
        self.reinforce(prompt, response)
        return response

    @outside_production_profile
    def generate_with_controller(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._require_legacy_retrieval()
        if not (self.enable_stm_controller and self.stm_controller):
            return {
                "response": self.run_generation(prompt, max_new_tokens=max_new_tokens),
                "context": self.build_preamble(prompt),
                "mode": "semantic",
            }
        return self._run_generation_with_controller(
            prompt,
            max_new_tokens=max_new_tokens,
            session_id=session_id,
        )

    @outside_production_profile
    def get_stm_state(self, session_id: Optional[str] = None) -> STMState:
        if not self.enable_stm_controller:
            raise RuntimeError("STM controller is disabled.")
        session_key = (session_id or "default").strip() or "default"
        return self._get_stm_state(session_key)

    def _run_generation_with_controller(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        session_id: Optional[str],
    ) -> Dict[str, Any]:
        self._require_legacy_retrieval()
        session_key = (session_id or "default").strip() or "default"
        controller = self.stm_controller
        if controller is None:
            raise RuntimeError("STM controller not configured.")
        stm = self._get_stm_state(session_key)
        retrieval_plan = controller.decide_retrieval(stm, prompt)
        ltm_items = []
        if retrieval_plan.use_ltm:
            ltm_items = self._retrieve_ltm_items(prompt, top_k=retrieval_plan.top_k)
        stm_summary = controller.build_stm_summary(stm) if retrieval_plan.use_stm else ""
        ltm_block = self._format_ltm_entries(ltm_items)
        structured_prompt = self._compose_structured_prompt(
            prompt=prompt,
            stm_summary=stm_summary,
            ltm_block=ltm_block,
        )
        response = self.runner.generate(
            structured_prompt,
            max_new_tokens=max_new_tokens,
            temperature=float(self.config.get("llm_temperature", 0.2)),
            top_p=float(self.config.get("llm_top_p", 1.0)),
        )
        extraction = controller.extract_structured_updates(
            user_msg=prompt,
            model_msg=response,
            generator=self.runner.generate,
        )
        contradictions = controller.detect_contradictions(stm, extraction.commitments)
        if contradictions:
            reconcile = controller.slow_path_reconcile(
                contradictions=contradictions, user_msg=prompt
            )
            extraction.commitments = []
            response = reconcile.response
        new_commitments = controller.update_stm_from_turn(
            stm,
            user_msg=prompt,
            model_msg=response,
            extraction=extraction,
        )
        if not contradictions:
            writes = controller.decide_ltm_writes(new_commitments)
            self._apply_ltm_writes(writes)
        context = self._compose_context_summary(stm_summary, ltm_block)
        return {
            "response": response,
            "context": context,
            "mode": retrieval_plan.mode,
        }

    @outside_production_profile
    def retrieval_report(self, prompt: str, *, top_k: Optional[int] = None) -> Dict:
        start = time.perf_counter()
        items = self._retrieve_items(prompt, top_k)
        entries, preamble, tokens_used = self._prepare_context(prompt, items)
        fidelities = [entry["fidelity"] for entry in entries]
        avg_fidelity = float(np.mean(fidelities) if fidelities else 0.0)
        latency_ms = int((time.perf_counter() - start) * 1000.0)
        return {
            "entries": entries,
            "preamble": preamble,
            "tokens": tokens_used,
            "avg_fidelity": avg_fidelity,
            "latency_ms": latency_ms,
        }

    @outside_production_profile
    def compare_responses(
        self,
        prompt: str,
        *,
        top_k: Optional[int] = None,
        max_new_tokens: int = 512,
        allow_reinforce: bool = True,
    ) -> Dict:
        step_counter = 0
        pipeline_trace: List[Dict[str, Any]] = []

        base_response, base_usage, base_latency = self._generate_with_metrics(
            prompt, max_new_tokens=max_new_tokens
        )
        step_counter += 1
        base_sequence = step_counter
        pipeline_trace.append(
            {
                "step": step_counter,
                "stage": "base",
                "label": "Base model",
            }
        )

        dml_report = self.retrieval_report(prompt, top_k=top_k)
        dml_context = self._format_dml_context(dml_report["entries"])
        dml_prompt = self._compose_prompt(prompt, dml_context)
        dml_response, dml_usage, dml_latency = self._generate_with_metrics(
            dml_prompt, max_new_tokens=max_new_tokens
        )
        if allow_reinforce and not self.runner.is_dummy:
            self.reinforce(prompt, dml_response)
        step_counter += 1
        dml_sequence = step_counter
        pipeline_trace.append(
            {
                "step": step_counter,
                "stage": "dml",
                "label": "Daystrom memory lattice",
            }
        )

        dml_reference = dml_response or ""
        evaluations: List[Dict[str, Any]] = []

        reference_available = bool(dml_reference.strip())
        if reference_available:
            dml_grade = {
                "score": 1.0,
                "grade": self._score_to_grade(1.0),
                "explanation": "Reference response for grading.",
            }
            evaluations.append(
                {
                    "backend_id": "dml",
                    "score": 1.0,
                    "grade": dml_grade["grade"],
                }
            )
        else:
            dml_grade = {
                "score": 0.0,
                "grade": "N/A",
                "explanation": "DML response unavailable for comparison.",
            }
            evaluations.append(
                {
                    "backend_id": "dml",
                    "score": 0.0,
                    "grade": dml_grade["grade"],
                }
            )

        answer_key = self._answer_key_for_prompt(prompt)
        base_accuracy = self._evaluate_answer_accuracy(base_response, answer_key)
        dml_accuracy = self._evaluate_answer_accuracy(dml_response, answer_key)

        rag_top_k = self.config.get("top_k", 6) if top_k is None else top_k
        rag_reports = self.rag_store.report_all(prompt, top_k=rag_top_k)

        # Ensure FAISS results are surfaced before Chroma when both are available.
        preferred_order = {"faiss": 0, "chroma": 1}
        indexed_reports = list(enumerate(rag_reports))
        indexed_reports.sort(
            key=lambda item: (
                preferred_order.get(item[1].get("id"), len(preferred_order) + item[0]),
                item[0],
            )
        )

        rag_results: List[Dict[str, Any]] = []
        for original_index, report in indexed_reports:
            if not report.get("available", True):
                entry = {
                    **report,
                    "response": "",
                    "usage": None,
                    "context_tokens": report.get("tokens", 0),
                    "sequence": None,
                    "generation_latency_ms": 0,
                    "retrieval_latency_ms": report.get("latency_ms", 0),
                    "accuracy": self._evaluate_answer_accuracy("", answer_key),
                }
                if reference_available:
                    entry["grade"] = {
                        "score": 0.0,
                        "grade": "N/A",
                        "explanation": report.get("error") or "Backend unavailable",
                    }
                else:
                    entry["grade"] = {
                        "score": 0.0,
                        "grade": "N/A",
                        "explanation": "DML response unavailable for comparison.",
                    }
                rag_results.append(entry)
                continue

            rag_context = self._format_rag_context(report.get("context") or "")
            rag_prompt = self._compose_prompt(prompt, rag_context)
            rag_response, rag_usage, rag_latency = self._generate_with_metrics(
                rag_prompt, max_new_tokens=max_new_tokens
            )
            step_counter += 1
            entry = {
                "id": report.get("id"),
                "label": report.get("label"),
                "strategy": report.get("strategy"),
                "response": rag_response,
                "usage": rag_usage,
                "context": rag_context,
                "context_tokens": report.get("tokens"),
                "documents": report.get("documents"),
                "sequence": step_counter,
                "retrieval_latency_ms": report.get("latency_ms", 0),
                "embedding_latency_ms": report.get("embedding_latency_ms"),
                "index_latency_ms": report.get("index_latency_ms"),
                "generation_latency_ms": rag_latency,
                "available": True,
                "error": report.get("error"),
                "accuracy": self._evaluate_answer_accuracy(rag_response, answer_key),
            }

            if reference_available:
                grade = self._grade_response(rag_response, dml_reference)
                entry["grade"] = grade
                evaluations.append(
                    {
                        "backend_id": entry.get("id"),
                        "score": grade.get("score", 0.0),
                        "grade": grade.get("grade"),
                    }
                )
            else:
                entry["grade"] = {
                    "score": 0.0,
                    "grade": "N/A",
                    "explanation": "DML response unavailable for comparison.",
                }

            rag_results.append(entry)
            pipeline_trace.append(
                {
                    "step": step_counter,
                    "stage": "rag",
                    "id": entry["id"],
                    "label": entry.get("label"),
                }
            )

        return {
            "prompt": prompt,
            "base": {
                "response": base_response,
                "usage": base_usage,
                "sequence": base_sequence,
                "generation_latency_ms": base_latency,
                "accuracy": base_accuracy,
            },
            "rag_backends": rag_results,
            "dml": {
                "response": dml_response,
                "usage": dml_usage,
                "context": dml_context,
                "context_tokens": utils.estimate_tokens(dml_context),
                "avg_fidelity": dml_report["avg_fidelity"],
                "entries": dml_report["entries"],
                "sequence": dml_sequence,
                "retrieval_latency_ms": dml_report.get("latency_ms", 0),
                "generation_latency_ms": dml_latency,
                "grade": dml_grade,
                "accuracy": dml_accuracy,
            },
            "answer_key": self._public_answer_key(answer_key),
            "rag_token_breakdown": [
                {
                    "id": entry.get("id"),
                    "label": entry.get("label"),
                    "strategy": entry.get("strategy"),
                    "tokens": entry.get("context_tokens", 0),
                    "sequence": entry.get("sequence"),
                    "retrieval_latency_ms": entry.get("retrieval_latency_ms", 0),
                }
                for entry in rag_results
                if entry.get("available")
            ],
            "pipeline_trace": pipeline_trace,
            "evaluations": evaluations,
        }

    @outside_production_profile
    def knowledge_report(self) -> Dict:
        """Expose summaries of the RAG corpus and DML memory lattice."""

        rag_summary = self.rag_store.catalog_summary()

        dml_items = []
        dml_total_tokens = 0
        store_items = self.store.items()
        truncated = len(store_items) > KNOWLEDGE_MAX_ENTRIES
        for index, item in enumerate(store_items):
            text = (item.text or "").strip()
            tokens = utils.estimate_tokens(text)
            dml_total_tokens += tokens
            if index < KNOWLEDGE_MAX_ENTRIES:
                dml_items.append(
                    {
                        "id": item.id,
                        "level": item.level,
                        "fidelity": item.fidelity,
                        "tokens": tokens,
                        "summary": self._trim_summary(text),
                        "meta": item.meta or {},
                    }
                )

        return {
            "rag": rag_summary,
            "dml": {
                "entries": dml_items,
                "total_tokens": dml_total_tokens,
                "count": len(store_items),
                "truncated": truncated,
                "display_limit": KNOWLEDGE_MAX_ENTRIES,
            },
        }

    def _generate_with_metrics(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
    ) -> tuple[str, Optional[dict], int]:
        start = time.perf_counter()
        response = self.runner.generate(prompt, max_new_tokens=max_new_tokens)
        usage = self.runner.last_usage
        latency_ms = int((time.perf_counter() - start) * 1000.0)
        return response, usage, latency_ms

    def _grade_response(self, candidate: str, reference: str) -> Dict[str, Any]:
        candidate = (candidate or "").strip()
        reference = (reference or "").strip()
        if not candidate:
            return {
                "score": 0.0,
                "grade": "F",
                "explanation": "No response generated by the backend.",
            }
        if not reference:
            return {
                "score": 0.0,
                "grade": "N/A",
                "explanation": "Reference answer missing for comparison.",
            }
        try:
            cand_vec = np.asarray(self.embedder.embed(candidate), dtype=np.float32)
            ref_vec = np.asarray(self.embedder.embed(reference), dtype=np.float32)
            score = float(utils.cosine_similarity(cand_vec, ref_vec))
        except Exception:
            return {
                "score": 0.0,
                "grade": "N/A",
                "explanation": "Failed to compute similarity for grading.",
            }
        grade = self._score_to_grade(score)
        return {
            "score": score,
            "grade": grade,
            "explanation": f"Cosine similarity to DML response: {score:.2f}",
        }

    def _answer_key_for_prompt(self, prompt: str) -> Optional[Dict[str, Any]]:
        normalized = str(prompt or "").lower()
        keys: List[Dict[str, Any]] = []

        def add_fuel() -> None:
            keys.extend(
                [
                    {"label": "41,200 tonnes deuterium slush", "patterns": [r"41,?200", r"deuterium"]},
                    {"label": "7,900 tonnes helium-3", "patterns": [r"7,?900", r"helium[- ]?3|he[- ]?3"]},
                    {"label": "320 kilograms antimatter catalyst", "patterns": [r"320", r"antimatter"]},
                    {"label": "8,400 tonnes argon", "patterns": [r"8,?400", r"argon"]},
                    {"label": "19,000 tonnes shield ice", "patterns": [r"19,?000", r"shield ice|ice"]},
                ]
            )

        def add_inventory_medical() -> None:
            keys.extend(
                [
                    {"label": "Quartermaster Jun Park controls inventory", "patterns": [r"jun park", r"inventory|quartermaster"]},
                    {"label": "Dr. Mateo Velasquez owns medical stores/care", "patterns": [r"velasquez|velásquez|mateo", r"medical|hibernation|surgical"]},
                    {"label": "1,200 trauma kits", "patterns": [r"1,?200", r"trauma kit"]},
                    {"label": "44 surgical nanofiber packs", "patterns": [r"\b44\b", r"surgical nanofiber"]},
                    {"label": "18 organ scaffold cartridges", "patterns": [r"\b18\b", r"organ scaffold"]},
                    {"label": "900 hibernation stabilizer vials", "patterns": [r"\b900\b", r"hibernation stabilizer"]},
                    {"label": "6,400 antiviral courses", "patterns": [r"6,?400", r"antiviral"]},
                ]
            )

        def add_landing_site() -> None:
            keys.extend(
                [
                    {"label": "Morrow Basin", "patterns": [r"morrow basin"]},
                    {"label": "shelter ceramics", "patterns": [r"shelter ceramic"]},
                    {"label": "landing beacon anchors", "patterns": [r"beacon anchor|landing beacon"]},
                ]
            )

        def add_failure_modes() -> None:
            keys.extend(
                [
                    {"label": "Fusion Injector Flutter", "patterns": [r"fusion injector flutter"]},
                    {"label": "Garden Fungal Bloom", "patterns": [r"garden fungal bloom"]},
                    {"label": "Optical Bus Desync", "patterns": [r"optical bus desync"]},
                    {"label": "Crawler Adhesion Loss", "patterns": [r"crawler adhesion loss"]},
                    {"label": "Hibernation Pod Cascade", "patterns": [r"hibernation pod cascade"]},
                ]
            )

        if "fuel" in normalized or "reserves" in normalized:
            add_fuel()
        if "inventory" in normalized or "medical" in normalized or "stores" in normalized:
            add_inventory_medical()
        if "shelter ceramics" in normalized or "beacon anchors" in normalized or "landing site" in normalized:
            add_landing_site()
        if "failure mode" in normalized or "failure modes" in normalized:
            add_failure_modes()

        if not keys:
            return None
        deduped: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for fact in keys:
            label = str(fact["label"])
            if label in seen:
                continue
            seen.add(label)
            deduped.append(fact)
        return {"name": "Asteria deterministic answer key", "facts": deduped}

    def _public_answer_key(self, answer_key: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not answer_key:
            return None
        return {
            "name": answer_key.get("name"),
            "facts": [fact.get("label") for fact in answer_key.get("facts", [])],
        }

    def _evaluate_answer_accuracy(
        self, response: str, answer_key: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if not answer_key:
            return {
                "scored": False,
                "score": None,
                "grade": "N/A",
                "matched": [],
                "missing": [],
                "explanation": "No deterministic answer key matched this prompt.",
            }
        text = str(response or "").lower()
        matched: List[str] = []
        missing: List[str] = []
        for fact in answer_key.get("facts", []):
            patterns = fact.get("patterns") or []
            found = all(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)
            label = str(fact.get("label") or "")
            if found:
                matched.append(label)
            else:
                missing.append(label)
        total = len(matched) + len(missing)
        score = (len(matched) / total) if total else 0.0
        return {
            "scored": True,
            "score": score,
            "grade": self._score_to_grade(score),
            "matched": matched,
            "missing": missing,
            "required": total,
            "explanation": f"Matched {len(matched)} of {total} required Asteria facts.",
        }

    @staticmethod
    def _score_to_grade(score: float) -> str:
        if score >= 0.9:
            return "A"
        if score >= 0.75:
            return "B"
        if score >= 0.6:
            return "C"
        if score >= 0.45:
            return "D"
        return "F"

    def _trim_summary(self, text: str) -> str:
        if not text:
            return ""
        if len(text) <= KNOWLEDGE_ENTRY_PREVIEW_CHARS:
            return text
        truncated = text[: KNOWLEDGE_ENTRY_PREVIEW_CHARS - 1].rstrip()
        return f"{truncated}…"

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------
    @property
    def _last_observed_state(self) -> Optional[tuple[int, int]]:
        return self._persistence_state.observed_lattice

    @_last_observed_state.setter
    def _last_observed_state(self, value: Optional[tuple[int, int]]) -> None:
        self._persistence_state.observed_lattice = value

    @property
    def _last_observed_rag_state(self) -> Optional[tuple[int, int]]:
        return self._persistence_state.observed_rag

    @_last_observed_rag_state.setter
    def _last_observed_rag_state(self, value: Optional[tuple[int, int]]) -> None:
        self._persistence_state.observed_rag = value

    @property
    def _last_observed_persistent_rag(self) -> Optional[tuple[int, int]]:
        return self._persistence_state.observed_persistent_rag

    @_last_observed_persistent_rag.setter
    def _last_observed_persistent_rag(self, value: Optional[tuple[int, int]]) -> None:
        self._persistence_state.observed_persistent_rag = value

    def _active_state_path(self) -> Path:
        return self.lattice_persistence.path

    @outside_production_profile
    def mutation_transaction(self, operation: str):
        """Expose one nestable durable transaction to trusted batch front ends."""

        return self._mutation_transaction(operation)

    @contextlib.contextmanager
    @outside_production_profile
    def atomic_batch(self, operation: str):
        """Run a trusted legacy batch with rollback and persistence on exit.

        Callers ingest with ``persist=False`` inside the context. The shared
        coordinator owns the same recovery frame used by decorated mutations;
        compensation is not a crash-atomic transaction across separate files.
        """
        self._require_legacy_mutations()
        with self.transaction_coordinator.mutation(
            operation, ownership=lambda: self._mutation_transaction(operation),
            persist=lambda: self._persist_all(),
        ):
            yield

    def _mutation_transaction(self, operation: str):
        """Serialize and refresh through the shared ownership coordinator."""
        return self.transaction_coordinator.transaction(operation)

    def _capture_mutation_snapshot(self) -> Dict[str, Any]:
        """Capture component rollback state under transaction ownership."""
        return self.persistence_coordinator.capture_snapshot()

    def _rollback_mutation(
        self, snapshot: Dict[str, Any], committed_components: set[str],
    ) -> None:
        """Restore runtime and compensate published or uncertain component writes."""
        self.persistence_coordinator.rollback(
            snapshot, committed_components, persist_lattice=lambda: self._persist_dml_state(),
        )

    def _state_stamp(self) -> Optional[tuple[int, int]]:
        return self.lattice_persistence.stamp()

    @staticmethod
    def _path_stamp(path: Path) -> Optional[tuple[int, int]]:
        return PersistenceCoordinator.path_stamp(path)

    @outside_production_profile
    def refresh_if_changed(self) -> bool:
        """Refresh the legacy public facade; selected profiles refresh internally."""
        return self._refresh_if_changed()

    def _refresh_if_changed(self) -> bool:
        """Reload component state through the coordinator and record reload timing."""
        started = time.perf_counter()
        if not self.persistence_coordinator.refresh(
                state_stamp=(lambda: self._state_stamp())
                if self._production_profile is None and self._journal is None else None,
                include_auxiliary=self._production_profile is None):
            return False
        latency_ms = (time.perf_counter() - started) * 1000.0
        LOGGER.info(
            "Reloaded externally changed DML state path=%s latency_ms=%.2f",
            self._active_state_path(), latency_ms,
        )
        if self.metrics_enabled:
            record_operation("state_reload", latency_ms=latency_ms)
        return True

    def _load_persisted_state(self) -> None:
        """Load the selected authority or fail; corruption is never an empty store."""
        payload = self.lattice_persistence.load(startup=True)
        if payload is not None:
            validate_snapshot(payload)
            if self._journal is None or self._journal.schema_version == 1:
                self._ensure_embedding_compatibility(payload)
            if self._production_profile is not None:
                validate_embedding_contract(payload, self._receipt_embedding_space())
            self.store.import_state(payload)
        if self._persistent_rag_loaded:
            if self.metrics_enabled:
                record_operation("legacy_rag_replay_skipped")
        elif not bool(self.config.get("skip_rag_state_import", False)) and self.rag_state_path.exists():
            data = json.loads(self.rag_state_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("documents"), list):
                raise ValueError("Invalid legacy RAG snapshot")
            self.rag_store.import_state(data)

    def _persist_all(self) -> None:
        self.persistence_coordinator.persist_all(
            persist_lattice=lambda: self._persist_dml_state(),
            persist_rag=lambda: self._persist_rag_state(),
        )

    def _start_persistence_loop(self) -> None:
        if self._persistence_thread and self._persistence_thread.is_alive():
            return
        if self._persistence_interval <= 0:
            return
        self._persistence_stop_event.clear()
        self._persistence_thread = threading.Thread(
            target=self._persistence_loop,
            name="dml-persistence",
            daemon=True,
        )
        self._persistence_thread.start()

    def _stop_persistence_loop(self) -> None:
        self._persistence_stop_event.set()
        thread = self._persistence_thread
        if thread and thread.is_alive():
            thread.join(timeout=max(2.0, float(self._persistence_interval)))
        self._persistence_thread = None

    def _persistence_loop(self) -> None:
        while not self._persistence_stop_event.wait(self._persistence_interval):
            try:
                with self._mutation_transaction("background-persistence"):
                    self._persist_dml_state()
            except Exception:
                LOGGER.exception("Failed to persist DML state during background save.")

    def _gather_checkpoint_state(self) -> Dict[str, Any]:
        """Gather under the writer boundary so checkpoint readers see one state."""
        if self._journal is not None and self._journal.schema_version in (2, 3, 4):
            raise ValueError("Receipt journals require a full database backup; lattice-only checkpoints omit receipts")
        with self._mutation_transaction("checkpoint-read"):
            return {
                "schema_version": 1,
                "timestamp": time.time(),
                "dml": self.store.export_state(),
                "rag": self.rag_store.export_state(),
                "stats": self.stats(),
            }

    def _require_legacy_mutations(self) -> None:
        if self._journal is not None and self._journal.schema_version in (2, 3, 4):
            raise ValueError("Receipt-journal adapters support only receipted append, retirement, supersession, content update and promotion mutations; legacy writes and unqualified lifecycle changes are unavailable")

    def _require_legacy_retrieval(self) -> None:
        if self._journal is not None and self._journal.schema_version in (2, 3, 4):
            raise ValueError("Receipt-journal adapters support only tenant-scoped retrieve_context; legacy retrieval and generation are unavailable")

    def _receipt_embedding_space(self) -> dict:
        if self._production_profile is not None:
            validate_profile_embedding(self._production_profile, self.embedder, self._receipt_embedding_identity)
        return embedding_identity(self.embedder, self._receipt_embedding_identity)

    def _validate_receipt_query(self, vector=None, *, identity=None) -> None:
        if self._journal is not None and self._journal.schema_version in (2, 3, 4):
            current_identity = self._receipt_embedding_space()
            if identity is not None and identity != current_identity:
                raise ReceiptEmbeddingCompatibilityError("Embedding identity changed before retrieval ownership")
            _, payload = self._journal.read_snapshot()
            validate_embedding_contract(payload, current_identity, vector)

    def _persist_dml_state(self) -> None:
        self.persistence_coordinator.persist_lattice()

    def _persist_rag_state(self) -> None:
        self.persistence_coordinator.persist_rag()

    def _mark_committed_component(self, component: str) -> None:
        self.transaction_coordinator.mark_committed(component)

    def _record_durability_failure_locked(self, component: str, exc: BaseException) -> None:
        """Record failure through the service's shared reentrant persist lock."""
        self.persistence_coordinator.record_failure(component, exc)

    def _clear_durability_failure_locked(self, component: str) -> None:
        self.persistence_coordinator.clear_failure(component)

    @admitted_profile_operation
    def durability_status(self) -> Dict[str, Any]:
        """Return a detached summary of failed durability writes."""
        return self.persistence_coordinator.durability_status()

    def _embedding_compatibility_report_path(self) -> Path:
        return self.storage_dir / "embedding_compatibility_report.json"

    def _read_embedding_compatibility_report(self) -> Optional[Dict[str, Any]]:
        report_path = self._embedding_compatibility_report_path()
        if not report_path.exists():
            return None
        try:
            return json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            LOGGER.debug("Failed to read embedding compatibility report from %s", report_path, exc_info=True)
            return None

    def _write_embedding_compatibility_report(self, report: Dict[str, Any]) -> None:
        report_path = self.storage_dir / "embedding_compatibility_report.json"
        out_dir = Path(os.environ.get("DAYSTROM_DML_OUT_DIR", str(self.storage_dir.parent / "out")))
        mirror_json = out_dir / "dml-migration-progress.json"
        mirror_md = out_dir / "dml-migration-progress.md"
        tmp_path = report_path.with_suffix(".tmp")
        try:
            tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            tmp_path.replace(report_path)
        except Exception:
            LOGGER.debug("Failed to write embedding compatibility report to %s", report_path, exc_info=True)
        try:
            mirror_json.parent.mkdir(parents=True, exist_ok=True)
            mirror_tmp = mirror_json.with_suffix(".tmp")
            mirror_tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
            mirror_tmp.replace(mirror_json)
        except Exception:
            LOGGER.debug("Failed to mirror embedding compatibility report to %s", mirror_json, exc_info=True)
        try:
            summary = "\n".join([
                "# DML Migration Progress",
                "",
                f"- status: {report.get('status')}",
                f"- phase: {report.get('phase')}",
                f"- detail: {report.get('phase_detail')}",
                f"- total_items: {report.get('total_items')}",
                f"- checked: {report.get('checked')}",
                f"- remaining_items: {report.get('remaining_items')}",
                f"- mismatched: {report.get('mismatched')}",
                f"- reembedded: {report.get('reembedded')}",
                f"- failed: {report.get('failed')}",
                f"- target_dim: {report.get('target_dim')}",
                f"- progress_pct: {report.get('progress_pct')}",
                f"- current_item_index: {report.get('current_item_index')}",
                f"- current_item_preview: {report.get('current_item_preview')}",
                f"- last_completed_item_index: {report.get('last_completed_item_index')}",
                f"- last_completed_item_preview: {report.get('last_completed_item_preview')}",
                f"- started_at: {report.get('started_at')}",
                f"- updated_at: {report.get('updated_at')}",
                f"- elapsed_ms: {report.get('elapsed_ms')}",
                f"- storage_report_path: {report_path}",
            ]) + "\n"
            mirror_md.parent.mkdir(parents=True, exist_ok=True)
            mirror_md_tmp = mirror_md.with_suffix(".tmp")
            mirror_md_tmp.write_text(summary, encoding="utf-8")
            mirror_md_tmp.replace(mirror_md)
        except Exception:
            LOGGER.debug("Failed to mirror embedding compatibility markdown report to %s", mirror_md, exc_info=True)

    def _ensure_embedding_compatibility(self, payload: Dict, *, max_items: Optional[int] = None) -> Dict[str, Any]:
        cached_report = self._read_embedding_compatibility_report()
        items = payload.get("items") if isinstance(payload, dict) else None
        total_items = len(items) if items else 0
        if (
            max_items is None
            and cached_report
            and cached_report.get("status") == "ok"
            and int(cached_report.get("total_items") or 0) == total_items
            and int(cached_report.get("remaining_items") or 0) == 0
            and int(cached_report.get("mismatched") or 0) == 0
            and int(cached_report.get("failed") or 0) == 0
        ):
            LOGGER.info(
                "Skipping embedding compatibility scan for %s persisted memories in %s; cached report already indicates compatibility.",
                total_items,
                self.storage_dir,
            )
            cached_report["phase_detail"] = "reused cached compatibility proof; full scan skipped"
            cached_report["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._write_embedding_compatibility_report(cached_report)
            return cached_report
        started_wall = datetime.now(timezone.utc)
        report: Dict[str, Any] = {
            "status": "skipped",
            "phase": "init",
            "phase_detail": "initializing",
            "total_items": 0,
            "checked": 0,
            "remaining_items": 0,
            "mismatched": 0,
            "reembedded": 0,
            "failed": 0,
            "target_dim": 0,
            "last_checked_index": 0,
            "last_completed_item_index": 0,
            "last_completed_item_preview": None,
            "progress_pct": 0.0,
            "current_item_index": 0,
            "current_item_preview": None,
            "started_at": started_wall.isoformat(),
            "updated_at": started_wall.isoformat(),
            "phase_started_at": started_wall.isoformat(),
            "elapsed_ms": 0.0,
            "report_path": str(self.storage_dir / "embedding_compatibility_report.json"),
            "max_items": max_items,
            "truncated": False,
        }
        started = time.perf_counter()

        def _flush_report(
            status: Optional[str] = None,
            phase: Optional[str] = None,
            phase_detail: Optional[str] = None,
        ) -> None:
            now_iso = datetime.now(timezone.utc).isoformat()
            if status is not None:
                report["status"] = status
            if phase is not None and phase != report.get("phase"):
                report["phase"] = phase
                report["phase_started_at"] = now_iso
            if phase_detail is not None:
                report["phase_detail"] = phase_detail
            total_items = int(report.get("total_items") or 0)
            checked = int(report.get("checked") or 0)
            report["last_checked_index"] = checked
            report["remaining_items"] = max(total_items - checked, 0)
            report["progress_pct"] = round((checked / total_items) * 100.0, 2) if total_items > 0 else 0.0
            report["updated_at"] = now_iso
            report["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
            self._write_embedding_compatibility_report(report)

        items = payload.get("items") if isinstance(payload, dict) else None
        if not items:
            _flush_report(status="no-items", phase="done", phase_detail="no persisted items found")
            return report
        report["total_items"] = len(items)
        try:
            probe = self.embedder.embed("Daystrom persistence probe")
            current_dim = int(np.asarray(probe, dtype=np.float32).size)
        except Exception:
            LOGGER.debug("Unable to determine embedder dimensions for persistence compatibility check.")
            _flush_report(status="probe-failed", phase="probe", phase_detail="failed to determine current embedding dimension")
            return report
        if current_dim == 0:
            _flush_report(status="zero-dimension-probe", phase="probe", phase_detail="embedding probe returned zero dimensions")
            return report

        report["target_dim"] = current_dim
        _flush_report(status="running", phase="scan", phase_detail="scanning persisted memories for incompatible embedding dimensions")
        LOGGER.warning(
            "Starting embedding compatibility migration for %s persisted memories in %s (target_dim=%s).",
            len(items),
            self.storage_dir,
            current_dim,
        )

        mismatched = 0
        reembedded = 0
        failed = 0
        for idx, entry in enumerate(items, start=1):
            if max_items is not None and report["checked"] >= max_items:
                report["truncated"] = True
                _flush_report(
                    status="partial",
                    phase="paused",
                    phase_detail=f"paused after bounded migration chunk of {max_items} items",
                )
                break
            if not isinstance(entry, dict):
                continue
            text = entry.get("text") or ""
            report["checked"] += 1
            report["current_item_index"] = idx
            report["current_item_preview"] = text[:80] if text else None
            stored_embedding = entry.get("embedding")
            try:
                stored_dim = int(np.asarray(stored_embedding, dtype=np.float32).size)
            except Exception:
                stored_dim = 0
            if stored_dim == current_dim:
                report["last_completed_item_index"] = idx
                report["last_completed_item_preview"] = text[:80] if text else None
                _flush_report(
                    status="running",
                    phase="scan",
                    phase_detail=f"scanned item {idx}/{len(items)}; embedding already compatible",
                )
                continue
            mismatched += 1
            report["mismatched"] = mismatched
            _flush_report(
                status="running",
                phase="reembed",
                phase_detail=f"re-embedding item {idx}/{len(items)} due to dimension mismatch ({stored_dim} -> {current_dim})",
            )
            try:
                new_embedding = self.embedder.embed(text)
                new_dim = int(np.asarray(new_embedding, dtype=np.float32).size)
                if new_dim == current_dim:
                    entry["embedding"] = utils.ensure_serializable(new_embedding)
                    reembedded += 1
                    report["reembedded"] = reembedded
                    report["last_completed_item_index"] = idx
                    report["last_completed_item_preview"] = text[:80] if text else None
                    _flush_report(
                        status="running",
                        phase="reembed",
                        phase_detail=f"re-embedded item {idx}/{len(items)} successfully",
                    )
                else:
                    entry["embedding"] = []
                    failed += 1
                    report["failed"] = failed
                    report["last_completed_item_index"] = idx
                    report["last_completed_item_preview"] = text[:80] if text else None
                    _flush_report(
                        status="running",
                        phase="reembed",
                        phase_detail=f"re-embed for item {idx}/{len(items)} returned wrong dimension ({new_dim} != {current_dim})",
                    )
            except Exception:
                entry["embedding"] = []
                failed += 1
                report["failed"] = failed
                report["last_completed_item_index"] = idx
                report["last_completed_item_preview"] = text[:80] if text else None
                _flush_report(
                    status="running",
                    phase="reembed",
                    phase_detail=f"re-embed for item {idx}/{len(items)} failed; stored empty embedding placeholder",
                )

        report["mismatched"] = mismatched
        report["reembedded"] = reembedded
        report["failed"] = failed
        report["current_item_index"] = report["checked"]
        report["current_item_preview"] = None
        _flush_report(
            status="ok" if mismatched == 0 else ("migrated" if failed == 0 else "partial"),
            phase="done",
            phase_detail=(
                f"completed compatibility migration: checked={report['checked']} mismatched={mismatched} reembedded={reembedded} failed={failed}"
            ),
        )

        if mismatched:
            LOGGER.warning(
                "Completed embedding compatibility migration for %s persisted memories in %s: mismatched=%s reembedded=%s failed=%s target_dim=%s elapsed_ms=%s report=%s",
                report["checked"],
                self.storage_dir,
                mismatched,
                reembedded,
                failed,
                current_dim,
                report["elapsed_ms"],
                report["report_path"],
            )
        else:
            LOGGER.info(
                "Embedding compatibility check found no mismatches for %s persisted memories in %s (target_dim=%s, elapsed_ms=%s).",
                report["checked"],
                self.storage_dir,
                current_dim,
                report["elapsed_ms"],
            )
        return report

    @outside_production_profile
    def query_database(self, prompt: str, mode: str = "auto") -> Dict:
        """Retrieve context-aware snippets from the external corpus."""

        self._require_legacy_retrieval()
        if mode not in {"semantic", "literal", "hybrid", "auto"}:
            raise ValueError(f"Unsupported mode: {mode}")
        selected_mode = mode if mode != "auto" else decide_mode(prompt)
        start = time.perf_counter()
        query_embedding = self._embed_query(prompt)
        items = self.store.items()
        dml_limit = self._resolve_dml_top_k(None)
        top_k = min(len(items), dml_limit)
        literal_results: List[Dict[str, Any]] = []
        semantic_results: List[Dict[str, Any]] = []
        if selected_mode in {"literal", "hybrid"}:
            literal_results = self._literal_retrieve(
                prompt, items, query_embedding, top_k=top_k
            )
        if selected_mode in {"semantic", "hybrid"}:
            semantic_results = self._semantic_retrieve(query_embedding, top_k=top_k)
        if selected_mode == "literal" and not literal_results:
            # fall back to semantic snippets if no literal hits
            semantic_results = self._semantic_retrieve(query_embedding, top_k=top_k)
        alpha = self._alpha_for_mode(selected_mode)
        combined = self._blend_results(literal_results, semantic_results, alpha, top_k=top_k)
        context_blocks: List[str] = []
        sources: List[str] = []
        expanded_chars = 0
        max_expanded_chars = 16000
        for entry in combined:
            if expanded_chars >= max_expanded_chars:
                break
            source = str(entry.get("source") or f"memory:{entry.get('id') or 'unknown'}")
            if source not in sources:
                sources.append(source)
            full_text = str(entry.get("full_text") or "").strip()
            if not full_text:
                full_text = "\n".join(str(segment) for segment in entry.get("context", [])).strip()
            remaining = max_expanded_chars - expanded_chars
            selected_text = full_text[: min(8000, remaining)].rstrip()
            if len(full_text) > len(selected_text):
                selected_text += "\n[Source content truncated]"
            block = f"Source: {source}\n{selected_text}".strip()
            context_blocks.append(block)
            expanded_chars += len(block)
        context = "\n\n".join(context_blocks).strip()[:max_expanded_chars]
        expanded_chars = len(context)
        latency = time.perf_counter() - start
        latency_ms = latency * 1000.0
        if self.metrics_enabled:
            record_retrieval(selected_mode, latency_ms)
            record_operation("query", latency_ms=latency_ms)
            record_source_expansion(len(sources), expanded_chars)
        token_count = utils.estimate_tokens(context)
        return {
            "mode": selected_mode,
            "context": context,
            "source_docs": sources,
            "selected_source_count": len(sources),
            "expanded_context_chars": expanded_chars,
            "tokens": token_count,
            "latency_ms": int(latency_ms),
        }

    @outside_production_profile
    def create_checkpoint(self) -> Path:
        """Persist a combined snapshot of the lattice and RAG stores."""
        return self.checkpoint_manager.checkpoint()

    @outside_production_profile
    def stats(self) -> Dict:
        items = self.store.items()
        return {
            "count": len(items),
            "levels": {level: sum(1 for it in items if it.level == level) for level in range(self.store.K + 1)},
            "avg_fidelity": float(np.mean([it.fidelity for it in items]) if items else 0.0),
        }

    @_serialized_mutation
    def _run_aging(self, now: Optional[float] = None) -> None:
        """One aging pass, optionally at an injected effective time.

        ``now`` lets the differentiator gate and tests age the lattice by weeks
        in milliseconds without wall-clock; it is threaded to ``decay_step`` so
        the maintenance bucket still attributes any abstraction summarization to
        maintenance (never to the write path). Omitted, the pass uses real time.
        """
        self._maintenance_active = True
        try:
            self.store.decay_step(now=now)
        finally:
            self._maintenance_active = False
        self._persist_dml_state()

    @outside_production_profile
    def run_aging(self, now: Optional[float] = None) -> None:
        """Public clock-injectable aging pass (F8): age the lattice to ``now``.

        Deterministic long-horizon workloads inject a simulated timestamp here so
        decay/abstraction still runs through the maintenance metering path.
        """
        self._run_aging(now=now)

    def lifecycle_cost_ledger(self) -> Dict[str, object]:
        """Return a detached M12 write/maintenance consumer-usage snapshot.

        Derived token totals are ``None`` for any bucket containing an unknown
        attempt. A bucket with no calls remains an exact architectural zero.
        """
        return _lifecycle_snapshot(self._cost_ledger)

    def compactor_attribution(self) -> Dict[str, Dict[str, int]]:
        """M15 Track A: the metered ledger's compactor-tier split.

        Per stage bucket, the exact count of metered summarizer calls served
        by the deterministic extractive tier (zero model tokens, usage source
        ``deterministic-extractive``) vs the model tier. ``extractive_calls``
        + ``model_calls`` always equals the bucket's ``summarizer_calls``.
        Detached copy; mutating it cannot touch live counters.
        """
        return copy.deepcopy({
            bucket: {
                "extractive_calls": counters["extractive_calls"],
                "model_calls": counters["model_calls"],
            }
            for bucket, counters in self._cost_ledger.items()
        })

    @outside_production_profile
    def maintenance_cost(self) -> Optional[int]:
        """Resolve the metered maintenance summarizer cost for ``build_terminal``.

        Returns the exact input+output token total when every maintenance call
        reported usage, or ``None`` when any call left usage unknown — the same
        convention as the retrieval report's maintenance stage (F8). It is never
        fabricated as zero.
        """
        counters = self._cost_ledger["maintenance"]
        known = counters["known_input_tokens"] + counters["known_output_tokens"]
        return known_or_unknown(known, counters["unknown_usage_calls"])

    @outside_production_profile
    def run_maintenance(self, sample_ratio: float = 0.1) -> None:
        """Run a maintenance pass to assess quality without slowing retrieval."""

        self._require_legacy_mutations()
        self._maintenance_active = True
        try:
            self.store.maintenance_pass(sample_ratio=sample_ratio)
        finally:
            self._maintenance_active = False

    # ------------------------------------------------------------------
    # Multi-tenant helpers used by the DML memory service
    # ------------------------------------------------------------------
    @admitted_profile_operation
    def inspect_memory_retention(self, memory_id: int, *, tenant_id: str,
                                 client_id: Optional[str] = None,
                                 session_id: Optional[str] = None,
                                 instance_id: Optional[str] = None) -> Dict[str, Any]:
        """Count known scoped references at one journal revision without mutation.

        This does not inspect external copies or establish physical erasure. It
        neither embeds nor hydrates runtime memory, and takes no writer lock.
        """
        from .services.retention import canonical_retention_request, inspect_memory_retention

        if not self._receipts_enabled or self._journal is None or self._journal.schema_version not in (2, 3, 4):
            raise ValueError("Retention inspection requires a configured receipt journal")
        request = canonical_retention_request(memory_id, tenant_id=tenant_id,
            client_id=client_id, session_id=session_id, instance_id=instance_id)
        return inspect_memory_retention(self._journal, request=request)

    def _require_projection_source(self) -> None:
        if not self._receipts_enabled or self._journal is None or self._journal.schema_version not in (2, 3, 4):
            raise ValueError("Projection integration requires an opt-in receipt journal")
        if int(getattr(self._mutation_local, "depth", 0)):
            raise ValueError("Projection backend I/O cannot run inside source ownership")

    @outside_production_profile
    def deliver_outbox(self, consumer, *, limit: int = 100) -> Dict[str, Any]:
        """Explicitly deliver a bounded batch; ingestion never calls consumers.

        Consumers must durably deduplicate events. A lost acknowledgement may
        cause redelivery; no source ownership is held during consumer I/O.
        """
        if not self._outbox_enabled or self._journal is None or self._journal.schema_version not in (3, 4):
            raise ValueError("Outbox delivery requires an opt-in schema-3/4 outbox journal")
        if int(getattr(self._mutation_local, "depth", 0)):
            raise ValueError("Outbox consumer I/O cannot run inside source ownership")
        from .services.outbox_delivery import deliver_outbox
        return deliver_outbox(self._journal, consumer, limit=limit)

    @outside_production_profile
    def sync_projection(self, backend) -> Dict[str, Any]:
        """Explicitly deliver a coalesced delta; receipt ingestion never calls this."""
        from .services.projection_delta import reconcile_incremental
        self._require_projection_source()
        return reconcile_incremental(self._journal, backend)

    @outside_production_profile
    def start_projection_worker(self, backend, *, poll_interval: float = 1.0,
                                retry_initial: float = 0.1, retry_max: float = 30.0):
        """Start one opt-in owned worker; repeated starts retain its first settings.

        Backend identity is fixed for this adapter lifetime. Close the adapter
        and create a new one to change backends or restart a terminal worker.
        Receipt ingestion remains independent of this worker and its backend.
        """
        from .services.projection_worker import ProjectionWorker
        self._require_projection_source()
        with self._projection_lifecycle_lock:
            if self._projection_workers_closing:
                raise RuntimeError("Cannot start a projection worker after adapter shutdown begins")
            if self._owned_projection_worker is not None:
                if backend is not self._owned_projection_backend:
                    raise ValueError("An adapter can own only one projection backend")
                self._owned_projection_worker.start()
                return self._owned_projection_worker
            worker = ProjectionWorker(self._journal, backend, poll_interval=poll_interval,
                                      retry_initial=retry_initial, retry_max=retry_max)
            worker.start()
            self._owned_projection_worker = worker
            self._owned_projection_backend = backend
            return worker

    @outside_production_profile
    def projection_status(self, backend) -> Dict[str, Any]:
        """Compare backend state against a pinned authoritative snapshot."""
        from .services.projection import projection_status
        self._require_projection_source()
        return projection_status(self._journal, backend)

    @outside_production_profile
    def query_projection(self, prompt: str, *, backend, tenant_id: str,
                         client_id: Optional[str] = None, session_id: Optional[str] = None,
                         instance_id: Optional[str] = None, top_k: int = 10,
                         as_of: float) -> Dict[str, Any]:
        """Query a matching disposable projection under an explicit scope and clock."""
        from .services.projection import query_projection
        self._require_projection_source()
        identity = self._receipt_embedding_space()
        vector = self._embed_query(prompt)
        if self._receipt_embedding_space() != identity:
            raise ReceiptEmbeddingCompatibilityError("Embedding identity changed during projected query preparation")
        return query_projection(self._journal, backend, vector=vector, embedding_identity=identity,
            scope={"tenant_id": tenant_id, "client_id": client_id, "session_id": session_id,
                   "instance_id": instance_id}, top_k=top_k, as_of=as_of)

    @admitted_profile_operation
    def ingest_memory_receipted(self, text: str, *, idempotency_key: str, tenant_id: str,
                               client_id: Optional[str] = None, session_id: Optional[str] = None,
                               instance_id: Optional[str] = None, kind: Optional[str] = None,
                               meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Append one journal-only memory and return its immutable historical receipt.

        Opt-in API: no merge, promotion, survival ledger or external projection.
        Retrying the same scoped key/request returns the original receipt.
        """
        if int(getattr(self._mutation_local, "depth", 0)):
            raise ValueError("Receipt ingestion cannot be nested in a compensating transaction")
        if not self._receipts_enabled or self._journal is None:
            raise ValueError("Receipt ingestion requires persistence.journal and persistence.receipts")
        if self.mirror_agentic_memory_to_rag:
            raise ValueError("Receipt ingestion does not support external RAG mirroring")
        request, digest = canonical_request(text, tenant_id=tenant_id, client_id=client_id,
            session_id=session_id, instance_id=instance_id, kind=kind, meta=meta)
        def hydrate(revision, payload):
            validate_snapshot(payload)
            self.store.import_state(payload)
            self.query_cache.clear()
            self._last_observed_state = (revision, self._journal.path.stat().st_mtime_ns)
            with self._persist_lock:
                self._clear_durability_failure_locked("receipt_runtime")
        def degraded(exc):
            self._last_observed_state = None
            with self._persist_lock:
                self._durability_failures["receipt_runtime"] = type(exc).__name__
        return append_receipted(self._journal, request=request, request_digest=digest,
            key=idempotency_key, embed=self.embedder.embed, capacity=self.store.capacity,
            embedding_space=self._receipt_embedding_space, hydrate=hydrate, degraded=degraded)

    @admitted_profile_operation
    def ingest_memory_event_receipted(self, text: str, *, event_time, idempotency_key: str,
                               tenant_id: str, client_id: Optional[str] = None,
                               session_id: Optional[str] = None, instance_id: Optional[str] = None,
                               kind: Optional[str] = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Append one journal-only memory whose authority timestamp is event time.

        Separately versioned (dml-append-request-v2): the finite event time is
        bound into the canonical request, its idempotency digest and the stored
        timestamp, while commit time is retained in record metadata. The
        historical commit-time ingestion API above is unchanged. Admission to
        the frozen profile contract remains pending independent API review.
        """
        if int(getattr(self._mutation_local, "depth", 0)):
            raise ValueError("Receipt ingestion cannot be nested in a compensating transaction")
        if not self._receipts_enabled or self._journal is None:
            raise ValueError("Receipt ingestion requires persistence.journal and persistence.receipts")
        if self.mirror_agentic_memory_to_rag:
            raise ValueError("Receipt ingestion does not support external RAG mirroring")
        request, digest = canonical_event_request(text, event_time=event_time, tenant_id=tenant_id,
            client_id=client_id, session_id=session_id, instance_id=instance_id, kind=kind, meta=meta)
        def hydrate(revision, payload):
            validate_snapshot(payload)
            self.store.import_state(payload)
            self.query_cache.clear()
            self._last_observed_state = (revision, self._journal.path.stat().st_mtime_ns)
            with self._persist_lock:
                self._clear_durability_failure_locked("receipt_runtime")
        def degraded(exc):
            self._last_observed_state = None
            with self._persist_lock:
                self._durability_failures["receipt_runtime"] = type(exc).__name__
        return append_receipted(self._journal, request=request, request_digest=digest,
            key=idempotency_key, embed=self.embedder.embed, capacity=self.store.capacity,
            embedding_space=self._receipt_embedding_space, hydrate=hydrate, degraded=degraded,
            event_time=event_time)

    @admitted_profile_operation
    def retire_memory_receipted(self, memory_id: int, *, expected_memory_digest: str,
                               reason: str, idempotency_key: str, tenant_id: str,
                               client_id: Optional[str] = None, session_id: Optional[str] = None,
                               instance_id: Optional[str] = None) -> Dict[str, Any]:
        """Retire one scoped memory with an immutable, safely retryable receipt.

        Retirement retains the stored record and embedding as a tombstone. The
        expected digest binds the caller's decision to the exact current record.
        """
        if int(getattr(self._mutation_local, "depth", 0)):
            raise ValueError("Receipt retirement cannot be nested in a compensating transaction")
        if not self._receipts_enabled or self._journal is None or self._journal.schema_version not in (2, 3, 4):
            raise ValueError("Receipt retirement requires persistence.journal and persistence.receipts")
        if self.mirror_agentic_memory_to_rag:
            raise ValueError("Receipt retirement does not support external RAG mirroring")
        request, digest = canonical_retirement_request(memory_id,
            expected_memory_digest=expected_memory_digest, reason=reason,
            tenant_id=tenant_id, client_id=client_id, session_id=session_id,
            instance_id=instance_id)

        def hydrate(revision, payload):
            validate_snapshot(payload)
            self.store.import_state(payload)
            self.query_cache.clear()
            self._last_observed_state = (revision, self._journal.path.stat().st_mtime_ns)
            with self._persist_lock:
                self._clear_durability_failure_locked("receipt_runtime")

        def degraded(exc):
            self._last_observed_state = None
            with self._persist_lock:
                self._durability_failures["receipt_runtime"] = type(exc).__name__

        return retire_receipted(self._journal, request=request, request_digest=digest,
            key=idempotency_key, hydrate=hydrate, degraded=degraded)

    @admitted_profile_operation
    def supersede_memory_receipted(self, memory_id: int, *, replacement_memory_id: int,
                                  expected_memory_digest: str, expected_replacement_digest: str,
                                  reason: str, idempotency_key: str, tenant_id: str,
                                  client_id: Optional[str] = None, session_id: Optional[str] = None,
                                  instance_id: Optional[str] = None) -> Dict[str, Any]:
        """Supersede a scoped memory with a current, independently ingested record.

        Both digests bind the decision to the exact records. The source remains
        available as history; the replacement is unchanged by this operation.
        """
        if int(getattr(self._mutation_local, "depth", 0)):
            raise ValueError("Receipt supersession cannot be nested in a compensating transaction")
        if not self._receipts_enabled or self._journal is None or self._journal.schema_version not in (2, 3, 4):
            raise ValueError("Receipt supersession requires persistence.journal and persistence.receipts")
        if self.mirror_agentic_memory_to_rag:
            raise ValueError("Receipt supersession does not support external RAG mirroring")
        request, digest = canonical_supersession_request(memory_id,
            replacement_memory_id=replacement_memory_id,
            expected_memory_digest=expected_memory_digest,
            expected_replacement_digest=expected_replacement_digest, reason=reason,
            tenant_id=tenant_id, client_id=client_id, session_id=session_id,
            instance_id=instance_id)

        def hydrate(revision, payload):
            validate_snapshot(payload)
            self.store.import_state(payload)
            self.query_cache.clear()
            self._last_observed_state = (revision, self._journal.path.stat().st_mtime_ns)
            with self._persist_lock:
                self._clear_durability_failure_locked("receipt_runtime")

        def degraded(exc):
            self._last_observed_state = None
            with self._persist_lock:
                self._durability_failures["receipt_runtime"] = type(exc).__name__

        return supersede_receipted(self._journal, request=request, request_digest=digest,
            key=idempotency_key, hydrate=hydrate, degraded=degraded)

    @admitted_profile_operation
    def update_memory_receipted(self, memory_id: int, *, text: str,
                               expected_memory_digest: str, reason: str,
                               idempotency_key: str, tenant_id: str,
                               client_id: Optional[str] = None, session_id: Optional[str] = None,
                               instance_id: Optional[str] = None) -> Dict[str, Any]:
        """Replace one scoped memory's text and compatible vector with a receipt.

        The expected digest binds this edit to the exact current record. Vector
        preparation happens outside mutation ownership, and an identical retry
        returns its historical receipt without contacting the embedding backend.
        """
        if int(getattr(self._mutation_local, "depth", 0)):
            raise ValueError("Receipt content update cannot be nested in a compensating transaction")
        if not self._receipts_enabled or self._journal is None or self._journal.schema_version not in (2, 3, 4):
            raise ValueError("Receipt content update requires persistence.journal and persistence.receipts")
        if self.mirror_agentic_memory_to_rag:
            raise ValueError("Receipt content update does not support external RAG mirroring")
        request, digest = canonical_update_request(memory_id, text=text,
            expected_memory_digest=expected_memory_digest, reason=reason,
            tenant_id=tenant_id, client_id=client_id, session_id=session_id,
            instance_id=instance_id)

        def embed(value):
            # Delay even a custom embed property's resolution until the service
            # has checked whether this request already has a durable receipt.
            return self.embedder.embed(value)

        def hydrate(revision, payload):
            validate_snapshot(payload)
            self.store.import_state(payload)
            self.query_cache.clear()
            self._last_observed_state = (revision, self._journal.path.stat().st_mtime_ns)
            with self._persist_lock:
                self._clear_durability_failure_locked("receipt_runtime")

        def degraded(exc):
            self._last_observed_state = None
            with self._persist_lock:
                self._durability_failures["receipt_runtime"] = type(exc).__name__

        return update_receipted(self._journal, request=request, request_digest=digest,
            key=idempotency_key, embed=embed, embedding_space=self._receipt_embedding_space,
            hydrate=hydrate, degraded=degraded)

    @admitted_profile_operation
    def promote_memories_receipted(self, sources: List[Dict[str, Any]], *, text: str,
                                  reason: str, idempotency_key: str, tenant_id: str,
                                  client_id: Optional[str] = None,
                                  session_id: Optional[str] = None,
                                  instance_id: Optional[str] = None) -> Dict[str, Any]:
        """Derive one level-one memory with exact, immutable source lineage.

        Source digests bind an explicit decision to its original records. The
        source records remain unchanged, and historical retries return before
        contacting the embedding backend or checking current source eligibility.
        """
        if int(getattr(self._mutation_local, "depth", 0)):
            raise ValueError("Receipt promotion cannot be nested in a compensating transaction")
        if not self._receipts_enabled or self._journal is None or self._journal.schema_version not in (2, 3, 4):
            raise ValueError("Receipt promotion requires persistence.journal and persistence.receipts")
        if self.mirror_agentic_memory_to_rag:
            raise ValueError("Receipt promotion does not support external RAG mirroring")
        request, digest = canonical_promotion_request(sources, text=text, reason=reason,
            tenant_id=tenant_id, client_id=client_id, session_id=session_id,
            instance_id=instance_id)

        def embed(value):
            return self.embedder.embed(value)

        def hydrate(revision, payload):
            validate_snapshot(payload)
            self.store.import_state(payload)
            self.query_cache.clear()
            self._last_observed_state = (revision, self._journal.path.stat().st_mtime_ns)
            with self._persist_lock:
                self._clear_durability_failure_locked("receipt_runtime")

        def degraded(exc):
            self._last_observed_state = None
            with self._persist_lock:
                self._durability_failures["receipt_runtime"] = type(exc).__name__

        return promote_receipted(self._journal, request=request, request_digest=digest,
            key=idempotency_key, embed=embed, embedding_space=self._receipt_embedding_space,
            capacity=self.store.capacity, hydrate=hydrate, degraded=degraded)

    @_serialized_mutation
    @outside_production_profile
    def ingest_memory(
        self,
        text: str,
        *,
        tenant_id: str,
        client_id: Optional[str] = None,
        session_id: Optional[str] = None,
        instance_id: Optional[str] = None,
        kind: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> MemoryItem:
        enriched_meta = {**(meta or {}), "tenant_id": tenant_id, "client_id": client_id,
                         "session_id": session_id, "instance_id": instance_id, "kind": kind or "memory"}
        item = self._ingest_memory_embedded(text, self.embedder.embed(text), enriched_meta)
        self._persist_dml_state()
        if self.mirror_agentic_memory_to_rag:
            self._persist_rag_state()
        return item

    @_serialized_mutation
    @outside_production_profile
    def ingest_memory_batch(self, records: List[Dict[str, Any]], *, batch_size: int = 64) -> List[MemoryItem]:
        """Embed and commit a bounded batch under one rollback-capable transaction."""
        if not records:
            return []
        if len(records) > 256:
            raise ValueError("memory batches are limited to 256 records")
        if any(not isinstance(record.get("text"), str) or not record["text"] or
               not isinstance(record.get("tenant_id"), str) or not record["tenant_id"] for record in records):
            raise ValueError("each memory requires text and tenant_id")
        vectors = embed_texts(self.embedder, [record["text"] for record in records], batch_size=batch_size)
        items = []
        for record, vector in zip(records, vectors):
            meta = {**(record.get("meta") or {}),
                    **{key: record.get(key) for key in ("tenant_id", "client_id", "session_id", "instance_id")},
                    "kind": record.get("kind") or "memory"}
            items.append(self._ingest_memory_embedded(record["text"], vector, meta))
        self._persist_dml_state()
        if self.mirror_agentic_memory_to_rag:
            self._persist_rag_state()
        return items

    def _ingest_memory_embedded(self, text: str, embedding: np.ndarray, meta: Dict[str, Any]) -> MemoryItem:
        enriched_meta = self._apply_procedural_hygiene(text, meta)
        salience = self._estimate_salience(text)
        item, merged = self.store.ingest(text, embedding, salience=salience, meta=enriched_meta)
        if self.mirror_agentic_memory_to_rag:
            rag_meta = {**enriched_meta, "memory_id": item.id}
            self.rag_store.add_document(item.text if merged else text, meta=rag_meta,
                                        embedding=None if merged else embedding)
            if self.metrics_enabled:
                record_operation("rag_write")
        elif self.metrics_enabled:
            record_operation("rag_mirroring_skipped")
        self._maybe_update_survival_ledger(text, enriched_meta)
        if self.metrics_enabled:
            record_operation("lattice_write")
            update_memory_gauge(len(self.store.items()))
        return item

    @outside_production_profile
    def collect_instance_scratch(
        self,
        tenant_id: str,
        client_id: Optional[str],
        session_id: Optional[str],
        instance_id: Optional[str],
    ) -> List[MemoryStore.MemoryItem]:
        return self.store.list_scratch(
            tenant_id=tenant_id,
            client_id=client_id,
            session_id=session_id,
            instance_id=instance_id,
        )

    @outside_production_profile
    def record_agent_workflow(
        self, task_description: str, steps: List[str], outcome: str
    ) -> Optional[str]:
        """Optionally store a successful agent workflow as a reusable template."""

        self._require_legacy_mutations()
        if not self.enable_workflow_cache:
            return None

        text = self._format_workflow_text(task_description, steps, outcome)
        embedding = self.embedder.embed(text)
        item = self.store.add(
            text=text,
            embedding=embedding,
            meta={
                "kind": "workflow",
                "task_description": task_description,
                "steps_count": len(steps),
                "outcome": outcome,
            },
        )
        return str(item.id)

    @outside_production_profile
    def suggest_workflows_for_task(
        self, task_description: str, top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Retrieve reusable workflow templates related to a new task."""

        self._require_legacy_retrieval()
        if not self.enable_workflow_cache:
            return []
        try:
            limit = max(1, int(top_k))
        except (TypeError, ValueError):
            limit = 3

        query_embedding = self._embed_query(task_description)
        candidates = self.store.retrieve_by_kind(
            query_embedding=query_embedding, kind="workflow", top_k=limit
        )

        results: List[Dict[str, Any]] = []
        for item in candidates:
            results.append(
                {
                    "id": item.id,
                    "summary": item.cached_summary(max_len=200),
                    "task_description": (item.meta or {}).get("task_description", ""),
                    "outcome": (item.meta or {}).get("outcome", ""),
                }
            )
        return results

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _format_rag_context(self, context: str) -> str:
        if not context:
            return ""
        return "=== RAG Retrieval ===\n" + context.strip()

    def _get_stm_state(self, session_key: str) -> STMState:
        with self._stm_lock:
            state = self._stm_states.get(session_key)
            if state is None:
                state = STMState()
                self._stm_states[session_key] = state
            return state

    def _retrieve_ltm_items(self, prompt: str, top_k: int) -> List[MemoryStore.MemoryItem]:
        self._require_legacy_retrieval()
        items = self._retrieve_items(prompt, top_k)
        filtered: List[MemoryStore.MemoryItem] = []
        for item in items:
            meta = item.meta or {}
            kind = str(meta.get("kind") or "memory")
            if kind in {"scratch", "stm"}:
                continue
            filtered.append(item)
        return filtered

    @admitted_profile_operation
    def retrieve_context(
        self,
        prompt: str,
        tenant_id: Optional[str] = None,
        client_id: Optional[str] = None,
        session_id: Optional[str] = None,
        instance_id: Optional[str] = None,
        kinds: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        phase: Optional[str | MemoryPhase] = None,
        dpm_thread_id: Optional[str] = None,
        dpm_project_id: Optional[str] = None,
        dpm_relationship_id: Optional[str] = None,
        include_quarantined: bool = False,
        as_of: Optional[float] = None,
        include_scratch: bool = False,
        include_failed: bool = False,
    ) -> Dict[str, Any]:
        if self._production_profile is not None:
            validate_profile_retrieval(
                prompt, scope=(tenant_id, client_id, session_id, instance_id), top_k=top_k,
                kinds=kinds, phase=phase.value if isinstance(phase, MemoryPhase) else phase,
                include_quarantined=include_quarantined, as_of=as_of,
                dpm_identifiers=(dpm_thread_id, dpm_project_id, dpm_relationship_id),
            )
        if self._journal is not None and self._journal.schema_version in (2, 3, 4) and (type(tenant_id) is not str or not tenant_id.strip()):
            raise ValueError("Receipt-journal retrieval requires an explicit nonempty tenant_id")
        # Embedding/provider I/O happens before acquiring the store ownership.
        identity = self._receipt_embedding_space() if self._journal is not None and self._journal.schema_version in (2, 3, 4) else None
        query_embedding = self._embed_query(prompt)
        with self._mutation_transaction("retrieve-context"):
            self._validate_receipt_query(query_embedding, identity=identity)
            return self._retrieve_context_owned(prompt, query_embedding=query_embedding,
                tenant_id=tenant_id,
                client_id=client_id,
                session_id=session_id,
                instance_id=instance_id,
                kinds=kinds,
                top_k=top_k,
                phase=phase,
                dpm_thread_id=dpm_thread_id,
                dpm_project_id=dpm_project_id,
                dpm_relationship_id=dpm_relationship_id,
                include_quarantined=include_quarantined,
                as_of=as_of,
                include_scratch=include_scratch,
                include_failed=include_failed,
            )

    def _route_retrieval(
        self, prompt: str, phase_enum: Optional[MemoryPhase]
    ) -> Optional[Dict[str, Any]]:
        """Return the router's decision record for this retrieval (F7).

        The wave-2 ``PolicyRouter.route`` API is preferred: it resolves task
        type from the task text itself (never a silent chat fallback) and
        returns a JSON-safe record. Routers that only expose the legacy
        ``decide`` API (test doubles) keep their exact legacy call shape and
        are normalized into the same record shape.
        """
        router = self.agentic_router
        if router is None:
            return None
        route = getattr(router, "route", None)
        if callable(route):
            return route(prompt, phase_enum, token_pressure=0.0)
        legacy = router.decide(
            meta={"prompt": prompt[:100]},  # Sample for task detection
            phase=phase_enum,
            token_pressure=0.0,
        )
        if legacy is None:
            return None
        return {
            "api": "decide",
            "enabled": True,
            "applied": True,
            "task_type": getattr(getattr(legacy, "task_type", None), "value", None),
            "phase": phase_enum.value if phase_enum else None,
            "profile": getattr(legacy, "selected_profile", None),
            "overrides": dict(vars(getattr(legacy, "overrides", None) or {})),
            "reasons": list(getattr(legacy, "reasons", []) or []),
            "task_text_preview": (prompt or "")[:100],
        }

    def _promotion_gate(
        self, item: "MemoryItem", *, include_scratch: bool, include_failed: bool
    ) -> bool:
        """F1 retrieval gate: promotion state decides default visibility.

        Entries tracked by the promotion pipeline are retrievable only per
        ``PromotionPipeline.is_retrievable`` (verified/durable by default;
        scratch and failed outcomes require explicit opt-in). Untracked
        records (plain ``ingest`` writes, which the pipeline never governed)
        retain legacy visibility, except that an explicit failed outcome is
        excluded by default there as well.
        """
        pipeline = getattr(self, "agentic_promotion", None)
        if pipeline is None:
            return True
        state = pipeline.promotion_state(item.id)
        if state is None:
            if not include_failed:
                outcome = str((item.meta or {}).get("outcome") or "").strip().lower()
                if outcome in {"fail", "failed", "error"}:
                    return False
            return True
        return pipeline.is_retrievable(
            item, include_scratch=include_scratch, include_failed=include_failed
        )

    def _drilldown_eligible(self) -> bool:
        """F5 fail-closed check: drill-down only with a configured RAG store."""
        if not bool(self.config.get("dml.drilldown_enabled", True)):
            return False
        rag_store = getattr(self, "rag_store", None)
        if rag_store is None:
            return False
        try:
            return bool(rag_store.descriptors())
        except Exception:  # pragma: no cover - defensive: never break reads
            LOGGER.exception("Failed to inspect RAG backends for drill-down")
            return False

    def _cost_report(
        self,
        entries: List[Dict[str, Any]],
        items: List["MemoryItem"],
        tokens_used: int,
        drilldown: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Assemble the F8 cost ledger for one retrieval report.

        Read tokens served are split by abstraction level (gist vs full
        record) using the served items' lineage handles; write-side compaction
        and maintenance buckets are the adapter-lifetime metered summarizer
        counters. Read/context token counts are estimator-derived and labeled
        as such; write/maintenance token totals are consumer-reported and stay
        ``None`` whenever any call left usage unknown.
        """
        serving_by_id = {
            entry["id"]: entry for entry in serving_level_report(items)["items"]
        }
        gist_tokens = 0
        record_tokens = 0
        for entry in entries:
            try:
                served = serving_by_id.get(int(entry["id"]))
            except (TypeError, ValueError, KeyError):
                served = None
            tokens = int(entry.get("tokens") or 0)
            if served is not None and served["serving"] == "gist":
                gist_tokens += tokens
            else:
                record_tokens += tokens
        drilldown_tokens = None
        if drilldown is not None:
            drilldown_tokens = int((drilldown.get("cost") or {}).get("record_tokens") or 0)

        def stage(bucket: str) -> Dict[str, Any]:
            counters = self._cost_ledger[bucket]
            return {
                "summarizer_calls": counters["summarizer_calls"],
                "input_tokens": known_or_unknown(
                    counters["known_input_tokens"], counters["unknown_usage_calls"]
                ),
                "output_tokens": known_or_unknown(
                    counters["known_output_tokens"], counters["unknown_usage_calls"]
                ),
                "known_input_tokens": counters["known_input_tokens"],
                "known_output_tokens": counters["known_output_tokens"],
                "unknown_usage_calls": counters["unknown_usage_calls"],
            }

        return {
            "schema_version": "dml-cost-ledger-v1",
            "read": {
                "gist_tokens": gist_tokens,
                "record_tokens": record_tokens,
                "drilldown_tokens": drilldown_tokens,
                "served_tokens": tokens_used,
                "token_counts_estimated": True,
            },
            "write": stage("write"),
            "maintenance": stage("maintenance"),
        }

    def _retrieve_context_owned(
        self,
        prompt: str,
        tenant_id: Optional[str] = None,
        client_id: Optional[str] = None,
        session_id: Optional[str] = None,
        instance_id: Optional[str] = None,
        kinds: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        phase: Optional[str | MemoryPhase] = None,
        dpm_thread_id: Optional[str] = None,
        dpm_project_id: Optional[str] = None,
        dpm_relationship_id: Optional[str] = None,
        include_quarantined: bool = False,
        as_of: Optional[float] = None,
        query_embedding: Optional[np.ndarray] = None,
        include_scratch: bool = False,
        include_failed: bool = False,
    ) -> Dict[str, Any]:
        """
        Retrieve context with agentic-aware routing.

        Returns retrieval report with selected kinds, scores, and tokens.
        """
        start = time.perf_counter()
        effective_time = time.time() if as_of is None else float(as_of)
        if not np.isfinite(effective_time):
            raise ValueError("as_of must be finite")
        decision: Optional[Dict[str, Any]] = None
        phase_enum = self._coerce_memory_phase(phase)
        if self.agentic_mode_enabled and self.agentic_router:
            decision = self._route_retrieval(prompt, phase_enum)
            if decision:
                LOGGER.debug("Router selected: %s", decision.get("profile"))

        overrides = (
            decision.get("overrides")
            if decision and decision.get("applied") and isinstance(decision.get("overrides"), dict)
            else None
        )

        final_top_k = top_k
        if final_top_k is None and overrides and overrides.get("top_k"):
            final_top_k = overrides["top_k"]
        if final_top_k is None:
            final_top_k = self.config.get("dml_top_k", DEFAULT_DML_TOP_K)
        final_top_k = max(1, min(MAX_RETRIEVAL_TOP_K, self._resolve_dml_top_k(final_top_k)))

        final_kinds = kinds
        if final_kinds is None and overrides and overrides.get("allowed_kinds"):
            final_kinds = overrides["allowed_kinds"]
        if final_kinds is None and phase_enum in {MemoryPhase.EXECUTE, MemoryPhase.DEBUG}:
            final_kinds = ["action", "observation", "error"]

        request = ScopedRetrievalRequest(
            scope=(tenant_id, client_id, session_id, instance_id),
            kinds=tuple(final_kinds) if final_kinds is not None else None,
            phase=phase_enum.value if phase_enum else None,
            top_k=final_top_k,
            as_of=effective_time,
            include_quarantined=include_quarantined,
        )
        if query_embedding is None:
            query_embedding = self._embed_query(prompt)
        scoped = any(value is not None for value in request.scope)

        # F7: the router's similarity threshold is applied per-request and passed
        # through as a per-call override. The store attribute is never mutated,
        # so concurrent requests with different router profiles cannot race.
        threshold_override = overrides.get("similarity_threshold") if overrides else None
        if threshold_override is not None:
            threshold_override = float(max(-1.0, min(1.0, threshold_override)))

        # F1: promotion gating runs *before* top-k truncation. When a promotion
        # pipeline governs retrieval, over-fetch every above-threshold candidate
        # (bounded by store capacity and the similarity floor), drop the gated
        # records, then truncate — so a gated scratch record can never consume a
        # slot an eligible verified record should fill.
        gate_active = getattr(self, "agentic_promotion", None) is not None
        if scoped:
            items = select_scoped_context(
                retrieve_filtered=self.store.retrieve_filtered,
                recent_candidates=self.store.items,
                query_embedding=query_embedding,
                request=request,
                similarity_threshold=threshold_override,
                overfetch=gate_active,
            )
        else:
            items = self._retrieve_items(
                prompt,
                final_top_k,
                phase=request.phase,
                kinds=list(request.kinds) if request.kinds is not None else None,
                include_quarantined=include_quarantined,
                similarity_threshold=threshold_override,
                overfetch=gate_active,
            )
            if not items:
                items = self._recent_context_items(
                    tenant_id=None,
                    client_id=None,
                    session_id=None,
                    instance_id=None,
                    kinds=list(request.kinds) if request.kinds is not None else None,
                    phase=phase_enum,
                    top_k=final_top_k,
                    include_quarantined=include_quarantined,
                    as_of=effective_time,
                )

        # F1: promotion-state gating. Unverified scratch and failed-outcome
        # entries are excluded by default; include_scratch/include_failed are
        # operator-inspection opt-ins. Gating precedes truncation, so removed
        # records never starve an eligible lower-ranked candidate.
        gated_ids: List[str] = []
        if gate_active:
            gated: List[MemoryItem] = []
            for item in items:
                if self._promotion_gate(
                    item, include_scratch=include_scratch, include_failed=include_failed
                ):
                    gated.append(item)
                else:
                    gated_ids.append(str(item.id))
            items = gated
            items = items[:final_top_k]

        # F5: degraded lattice results fail over to the RAG archive, but only
        # when a multi_rag store is actually configured (fail-closed default).
        drilldown_report: Optional[Dict[str, Any]] = None
        if self._drilldown_eligible():
            degradation_reason: Optional[str] = None
            if not items:
                degradation_reason = "empty_result"
            else:
                best_fidelity = max(float(item.fidelity) for item in items)
                fidelity_floor = float(self.config.get("dml.drilldown_fidelity_floor", 0.3))
                if best_fidelity < fidelity_floor:
                    degradation_reason = f"low_fidelity:{best_fidelity}"
            if degradation_reason is not None:
                drilldown_scope = {
                    key: value
                    for key, value in {
                        "tenant_id": tenant_id,
                        "client_id": client_id,
                        "session_id": session_id,
                        "instance_id": instance_id,
                    }.items()
                    if value is not None
                }
                drilldown_report = self.rag_store.drill_down(
                    prompt, drilldown_scope, degradation_reason, top_k=final_top_k
                )

        ledger_item = self._survival_ledger_for_scope(
            tenant_id=tenant_id,
            client_id=client_id,
            session_id=session_id,
            instance_id=instance_id,
        )
        ledger_included = False
        if ledger_item is not None and suppression_reason(ledger_item.meta or {}, now=effective_time, include_quarantined=include_quarantined) is None:
            items = [ledger_item] + [item for item in items if item.id != ledger_item.id]
            ledger_included = True

        personality_overlay = None
        personality_block = ""
        if getattr(self.settings.dpm, "include_in_context", True):
            personality_overlay = self.personality_overlay(
                prompt=prompt,
                thread_id=dpm_thread_id or session_id,
                project_id=dpm_project_id,
                relationship_id=dpm_relationship_id or tenant_id,
            )
            personality_block = (
                self.personality_matrix.render_context_block(personality_overlay)
                if personality_overlay
                else ""
            )
        entries, context, tokens_used = self._compact_context_items(items, prefix=personality_block)

        # M15 Track B: receipt this dispatch's served set into the store's
        # access journal — the receipted dispatch record that is the only
        # authorization input to access-gated compaction. Recording is
        # observability; the gate binds only when declared on the store.
        self.store.record_dispatch_access(
            [int(item.id) for item in items], via=ACCESS_VIA_SERVED)

        # F7: the router's token budget binds the actual context returned.
        budget_report: Optional[Dict[str, Any]] = None
        apply_budget = getattr(self.agentic_router, "apply_budget", None)
        if decision is not None and callable(apply_budget):
            budget_report = apply_budget(context, decision)
            if budget_report.get("truncated"):
                context = budget_report["text"]
                tokens_used = int(budget_report["returned_tokens"])

        latency_ms = int((time.perf_counter() - start) * 1000.0)

        scope = {"tenant_id": tenant_id, "client_id": client_id, "session_id": session_id, "instance_id": instance_id}
        suppressed = suppressed_context_items(self.store.items(), request=request)
        report = build_context_report(
            prompt=prompt, scope=scope, revision=self._last_observed_state[0] if self._journal and self._last_observed_state else None,
            as_of=effective_time, entries=entries, context=context, top_k=final_top_k,
            kinds=list(request.kinds) if request.kinds is not None else None,
            embedding=query_embedding, suppressed=suppressed,
            replayable=scoped and not self.settings.ann_min_items and not self.enable_quality_on_retrieval,
            tokens_used=tokens_used, phase=request.phase,
            include_quarantined=include_quarantined,
            survival_ledger_included=ledger_included,
            personality_overlay=personality_overlay, latency_ms=latency_ms,
        )

        # M11 wave-2 report fields: router decision + budget counter (F7),
        # promotion-gate evidence (F1), serving levels (F3), RAG drill-down
        # failover (F5), and the cost ledger (F8). They are attached on the
        # agentic path only; the legacy report shape is unchanged.
        if self.agentic_mode_enabled:
            report["router_decision"] = copy.deepcopy(decision)
            report["budget"] = budget_report
            report["promotion_gate"] = {
                "enabled": getattr(self, "agentic_promotion", None) is not None,
                "include_scratch": include_scratch,
                "include_failed": include_failed,
                "gated_ids": gated_ids,
            }
            report["serving"] = serving_level_report(items)
            report["drilldown"] = drilldown_report
            report["cost"] = self._cost_report(entries, items, tokens_used, drilldown_report)
        elif drilldown_report is not None:
            # Failover evidence is always reported when it fired (F5), even
            # for non-agentic callers whose report shape is otherwise legacy.
            report["drilldown"] = drilldown_report

        if self.metrics_enabled:
            record_retrieval("context", latency_ms=latency_ms)

        return report

    def _maybe_update_survival_ledger(self, text: str, meta: Optional[Dict[str, Any]]) -> None:
        if not self.survival_ledger_enabled or not text:
            return
        metadata = dict(meta or {})
        if metadata.get("kind") == SURVIVAL_LEDGER_KIND:
            return
        tenant_id = metadata.get("tenant_id")
        session_id = metadata.get("session_id")
        if not tenant_id or not session_id:
            return
        if not self._is_survival_ledger_event(text, metadata):
            return
        anchors = self._extract_survival_anchors(text, metadata)
        if not anchors:
            return
        self._upsert_survival_ledger(
            anchors,
            tenant_id=str(tenant_id),
            client_id=metadata.get("client_id"),
            session_id=str(session_id),
            instance_id=metadata.get("instance_id"),
            source_meta=metadata,
        )

    def _is_survival_ledger_event(self, text: str, meta: Dict[str, Any]) -> bool:
        if any(
            key in meta
            for key in (
                "compaction_cycle",
                "virtual_tokens",
                "survival_ledger",
                "long_horizon",
                "continuity_checkpoint",
            )
        ):
            return True
        marker_text = " ".join(
            str(value)
            for key, value in meta.items()
            if key in {"source", "tool", "kind", "phase", "task_id", "episode_id"}
        )
        haystack = f"{text} {marker_text}".lower()
        return any(
            marker in haystack
            for marker in (
                "compaction",
                "compact survival ledger",
                "survival ledger",
                "long-horizon",
                "long horizon",
                "continuity checkpoint",
                "handoff",
            )
        )

    def _extract_survival_anchors(self, text: str, meta: Dict[str, Any]) -> List[str]:
        values: List[str] = []
        values.extend(SURVIVAL_ANCHOR_RE.findall(text or ""))
        for key in (
            "anchor",
            "anchors",
            "decision",
            "blocker",
            "next_step",
            "objective",
            "invariant",
        ):
            value = meta.get(key)
            if isinstance(value, str):
                values.extend(SURVIVAL_ANCHOR_RE.findall(value))
            elif isinstance(value, list):
                for entry in value:
                    values.extend(SURVIVAL_ANCHOR_RE.findall(str(entry)))
        seen = set()
        ordered: List[str] = []
        for value in values:
            if value not in seen:
                seen.add(value)
                ordered.append(value)
        return ordered

    def _survival_scope_key(
        self,
        *,
        tenant_id: Optional[str],
        client_id: Optional[str],
        session_id: Optional[str],
        instance_id: Optional[str],
    ) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
        return (
            str(tenant_id) if tenant_id is not None else None,
            str(client_id) if client_id is not None else None,
            str(session_id) if session_id is not None else None,
            str(instance_id) if instance_id is not None else None,
        )

    def _survival_ledger_for_scope(
        self,
        *,
        tenant_id: Optional[str],
        client_id: Optional[str],
        session_id: Optional[str],
        instance_id: Optional[str],
    ) -> Optional[MemoryItem]:
        if not self.survival_ledger_enabled or not tenant_id or not session_id:
            return None
        return survival_ledger_for_scope(
            self.store.items(),
            scope=(tenant_id, client_id, session_id, instance_id),
            enabled=self.survival_ledger_enabled,
        )

    def _upsert_survival_ledger(
        self,
        anchors: List[str],
        *,
        tenant_id: str,
        client_id: Optional[str],
        session_id: str,
        instance_id: Optional[str],
        source_meta: Dict[str, Any],
    ) -> None:
        existing = self._survival_ledger_for_scope(
            tenant_id=tenant_id,
            client_id=client_id,
            session_id=session_id,
            instance_id=instance_id,
        )
        previous: List[str] = []
        if existing is not None:
            previous = list((existing.meta or {}).get("anchors") or [])
        combined = self._merge_survival_anchors(previous, anchors)
        text = self._render_survival_ledger_text(
            tenant_id=tenant_id,
            session_id=session_id,
            anchors=combined,
            source_meta=source_meta,
        )
        summary = text[: self.survival_ledger_summary_chars].rstrip()
        if len(text) > len(summary):
            summary = summary.rstrip() + "..."
        now = time.time()
        meta: Dict[str, Any] = {
            "kind": SURVIVAL_LEDGER_KIND,
            "source": "dml_survival_ledger",
            "tenant_id": tenant_id,
            "client_id": client_id,
            "session_id": session_id,
            "instance_id": instance_id,
            "anchors": combined,
            "anchor_count": len(combined),
            "summary": summary,
            "survival_ledger": True,
            "updated_at": now,
            "last_step_id": source_meta.get("step_id"),
            "last_task_id": source_meta.get("task_id"),
            "last_virtual_tokens": source_meta.get("virtual_tokens"),
            "last_compaction_cycle": source_meta.get("compaction_cycle"),
            "no_merge": True,
        }
        embedding = self.embedder.embed(text)
        if existing is None:
            self.store.ingest(
                text,
                embedding,
                salience=2.0,
                fidelity=1.0,
                level=0,
                meta=meta,
            )
            return
        with self.store._lock:
            existing.text = text
            existing.embedding = np.asarray(embedding, dtype=np.float32)
            existing.timestamp = now
            existing.salience = max(float(existing.salience), 2.0)
            existing.fidelity = 1.0
            existing.meta = meta
            self.store._cache_summary(existing, text)
            self.store._invalidate_embedding_cache()

    def _merge_survival_anchors(self, previous: List[str], incoming: List[str]) -> List[str]:
        ordered: List[str] = []
        seen = set()
        for value in list(previous) + list(incoming):
            if not value or value in seen:
                continue
            seen.add(value)
            ordered.append(value)
        if len(ordered) > self.survival_ledger_max_anchors:
            ordered = ordered[-self.survival_ledger_max_anchors :]
        return ordered

    def _render_survival_ledger_text(
        self,
        *,
        tenant_id: str,
        session_id: str,
        anchors: List[str],
        source_meta: Dict[str, Any],
    ) -> str:
        anchor_text = " ".join(anchors)
        parts = [
            f"Survival ledger anchors: {anchor_text}.",
            f"Scope tenant={tenant_id} session={session_id}.",
        ]
        if source_meta.get("virtual_tokens") is not None:
            parts.append(f"Last virtual token count: {source_meta.get('virtual_tokens')}.")
        if source_meta.get("compaction_cycle") is not None:
            parts.append(f"Last compaction cycle: {source_meta.get('compaction_cycle')}.")
        parts.append("Use this ledger as high-priority continuity state for long-horizon agent recovery.")
        return " ".join(parts)

    def _coerce_memory_phase(self, phase: Optional[str | MemoryPhase]) -> Optional[MemoryPhase]:
        if phase is None:
            return None
        if isinstance(phase, MemoryPhase):
            return phase
        try:
            return MemoryPhase(str(phase).strip().lower())
        except ValueError:
            LOGGER.debug("Ignoring unknown memory phase %r", phase)
            return None

    def _embed_query(self, prompt: str) -> np.ndarray:
        text = str(prompt or "")
        if self._journal is not None and self._journal.schema_version in (2, 3, 4):
            # Receipt mode deliberately bypasses the legacy text-only cache.
            # Its entries/single-flight futures carry no embedding identity,
            # including entries left behind after a failed runtime hydration.
            identity = self._receipt_embedding_space()
            _, payload = self._journal.read_snapshot()
            validate_embedding_contract(payload, identity)
            vector = np.array(self.embedder.embed(text), dtype=np.float32, copy=True)
            if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
                raise ReceiptEmbeddingCompatibilityError("Query embedding must be a nonempty finite vector")
            if self._receipt_embedding_space() != identity:
                raise ReceiptEmbeddingCompatibilityError("Embedding identity changed while preparing the query")
            _, payload = self._journal.read_snapshot()
            validate_embedding_contract(payload, identity, vector)
            vector.setflags(write=False)
            return vector
        self.query_cache.capacity = max(0, self._query_embedding_cache_size)
        return self.query_cache.get(text, self.embedder.embed)

    def _compact_context_items(self, items: List[MemoryItem], *, prefix: str = "") -> tuple[List[Dict[str, Any]], str, int]:
        return compact_context(
            items, budget=int(self.config.get("token_budget", 600)),
            item_limit=self._context_item_limit(len(items)),
            summary_chars=self._context_summary_chars(),
            ledger_chars=self.survival_ledger_summary_chars,
            count_tokens=utils.estimate_tokens, prefix=prefix,
        )

    @staticmethod
    def _procedural_failure(meta: Dict[str, Any]) -> bool:
        memory_class = str(meta.get("memory_class") or "").strip().lower()
        kind = str(meta.get("kind") or "").strip().lower()
        status = " ".join(
            str(meta.get(key) or "").strip().lower()
            for key in ("procedural_status", "status", "outcome", "result_status")
        )
        procedural = memory_class.startswith("tool_cookbook") or kind in {
            "action", "error", "workflow", "procedure", "tool_call"
        }
        repaired = bool(
            meta.get("verified_repair")
            or meta.get("supersedes")
            or meta.get("verification_passed")
            or "corrected" in status
            or "verified_success" in status
        )
        failed = kind == "error" or any(
            marker in status for marker in ("failed", "failure", "error", "blocked", "unsuccessful")
        )
        return procedural and failed and not repaired

    def _apply_procedural_hygiene(self, text: str, meta: Dict[str, Any]) -> Dict[str, Any]:
        cleaned = dict(meta)
        reasons: List[str] = []
        if self._procedural_failure(cleaned):
            reasons.append("failed_without_verified_repair")
        if "traceback (most recent call last)" in text.lower() and not cleaned.get("verified_repair"):
            reasons.append("traceback_without_verified_repair")
        if len(text) > 16000 and str(cleaned.get("memory_class") or "").startswith("tool_cookbook"):
            reasons.append("oversized_procedural_memory")
        if reasons:
            cleaned["memory_state"] = "quarantined"
            cleaned["procedural_status"] = "failed"
            cleaned["hygiene_reason_codes"] = sorted(set(reasons))
            LOGGER.info("Quarantined procedural memory reasons=%s", cleaned["hygiene_reason_codes"])
            if self.metrics_enabled:
                record_operation("memory_quarantined")
        elif cleaned.get("verified_repair") or cleaned.get("supersedes"):
            cleaned["procedural_status"] = "corrected"
        elif str(cleaned.get("memory_class") or "").startswith("tool_cookbook"):
            cleaned.setdefault("procedural_status", "verified_success")
        return cleaned

    @staticmethod
    def _meta_is_quarantined_or_suppressed(meta: Dict[str, Any]) -> bool:
        return suppression_reason(meta, now=time.time()) is not None

    @classmethod
    def _is_quarantined_or_suppressed(cls, item: MemoryItem) -> bool:
        return cls._meta_is_quarantined_or_suppressed(dict(item.meta or {}))

    def _filter_retrievable_items(
        self, items: List[MemoryItem], *, include_quarantined: bool = False
    ) -> List[MemoryItem]:
        if include_quarantined:
            return list(items)
        return [item for item in items if not self._is_quarantined_or_suppressed(item)]

    def _recent_context_items(
        self,
        *,
        tenant_id: Optional[str],
        client_id: Optional[str],
        session_id: Optional[str],
        instance_id: Optional[str],
        kinds: Optional[List[str]],
        phase: Optional[MemoryPhase],
        top_k: int,
        require_unscoped: bool = False,
        include_quarantined: bool = False,
        as_of: Optional[float] = None,
    ) -> List[MemoryItem]:
        effective_time = time.time() if as_of is None else as_of
        request = ScopedRetrievalRequest(
            scope=(tenant_id, client_id, session_id, instance_id),
            kinds=tuple(kinds) if kinds is not None else None,
            phase=phase.value if phase else None,
            top_k=top_k,
            as_of=effective_time,
            include_quarantined=include_quarantined,
        )
        # F2: the recent-fallback candidate set applies the same stale-summary
        # filter as the semantic paths, so a corrected source's stale gist can
        # never surface through the store.items()-based recent path.
        candidates = self.store.servable_items()
        return recent_context_items(
            candidates, request=request, require_unscoped=require_unscoped,
        )

    def _format_ltm_entries(self, items: List[MemoryStore.MemoryItem]) -> str:
        if not items:
            return ""
        lines: List[str] = ["=== Retrieved Memory ==="]
        for item in items:
            meta = item.meta or {}
            source = meta.get("source", "unknown")
            confidence = meta.get("confidence")
            scope = meta.get("scope", "session")
            timestamp = time.strftime("%Y-%m-%d", time.gmtime(item.timestamp))
            summary = item.cached_summary(max_len=220)
            conf_text = f"{confidence:.2f}" if isinstance(confidence, (int, float)) else "n/a"
            lines.append(
                f"- ({timestamp}) [source={source} | conf={conf_text} | scope={scope}]\n  {summary}"
            )
        return "\n".join(lines)

    def _compose_structured_prompt(
        self,
        *,
        prompt: str,
        stm_summary: str,
        ltm_block: str,
    ) -> str:
        system_rules = "\n".join(
            [
                "=== System Rules ===",
                "- Respect commitments; do not contradict unless you call it out.",
                "- If uncertain, say so and ask questions.",
                "- Use retrieved memory as grounding and cite provenance inline.",
                "- Do NOT invent facts.",
                "- Keep responses concise and helpful.",
            ]
        )
        blocks: List[str] = [system_rules]
        if stm_summary:
            blocks.append("=== STM Summary ===\n" + stm_summary.strip())
        if ltm_block:
            blocks.append(ltm_block.strip())
        blocks.append("=== User ===\n" + prompt.strip())
        return "\n\n".join(blocks)

    def _compose_context_summary(self, stm_summary: str, ltm_block: str) -> str:
        blocks = []
        if stm_summary:
            blocks.append("=== STM Summary ===\n" + stm_summary.strip())
        if ltm_block:
            blocks.append(ltm_block.strip())
        return "\n\n".join(blocks)

    def _apply_ltm_writes(self, writes: List[MemoryWrite]) -> None:
        for write in writes:
            meta = dict(write.meta)
            if write.expires_at is not None:
                meta["expires_at"] = write.expires_at.isoformat()
            self.ingest(write.text, meta=meta)

    def _format_dml_context(self, entries: List[Dict]) -> str:
        if not entries:
            return ""
        lines = ["=== Daystrom Memory Lattice ==="]
        for entry in entries:
            summary = self._clean_context_fragment(entry["summary"])
            lines.append(
                f"- L{entry['level']} (f={entry['fidelity']:.2f}): {summary}"
            )
        return "\n".join(lines)

    @staticmethod
    def _clean_context_fragment(value: object) -> str:
        text = str(value or "").strip()
        text = re.sub(r"\n?\[[^\]]*completion truncated\]", "", text)
        return text.strip()

    @classmethod
    def _clean_meta(cls, meta: Dict[str, Any]) -> Dict[str, Any]:
        cleaned: Dict[str, Any] = {}
        for key, value in meta.items():
            if isinstance(value, str):
                cleaned[key] = cls._clean_context_fragment(value)
            else:
                cleaned[key] = value
        return cleaned

    def _format_workflow_text(
        self, task_description: str, steps: List[str], outcome: str
    ) -> str:
        lines = [
            f"Task: {task_description.strip()}",
            "Steps:",
        ]
        for idx, step in enumerate(steps, start=1):
            lines.append(f"{idx}. {step}")
        lines.append(f"Outcome: {outcome.strip()}")
        return "\n".join(lines)

    def _compose_prompt(self, prompt: str, context: str) -> str:
        blocks: List[str] = []
        if context:
            blocks.append(
                "Answer the user directly and naturally. "
                "Treat the notes below as private grounding, not as something to announce. "
                "Do not mention DML, RAG, retrieved context, background notes, or say "
                "'according to' unless the user explicitly asks for provenance. "
                "Use only the relevant details. "
                "If the context is insufficient, say what is missing."
            )
            blocks.append("=== Private Grounding Notes ===")
            blocks.append(self._silent_context_for_model(context))
        blocks.append("=== User Prompt ===")
        blocks.append(prompt.strip())
        return "\n\n".join(blocks)

    @staticmethod
    def _silent_context_for_model(context: str) -> str:
        """Strip retrieval branding from context before it reaches the generator."""

        text = str(context or "").strip()
        if not text:
            return ""
        text = text.split("=== User Prompt ===", 1)[0].strip()
        replacements = {
            "=== Daystrom Memory Lattice ===": "",
            "=== RAG Retrieval ===": "",
            "=== Retrieved Context ===": "",
            "=== Retrieved Memory ===": "",
        }
        for needle, replacement in replacements.items():
            text = text.replace(needle, replacement)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _resolve_storage_path(self, candidate: Path) -> Path:
        path = candidate.expanduser()
        if path.is_absolute():
            return path
        relative = path
        if relative.parts and relative.parts[0] == self.storage_dir.name:
            if len(relative.parts) > 1:
                relative = Path(*relative.parts[1:])
            else:
                relative = Path(relative.name)
        return (self.storage_dir / relative).expanduser()

    def _estimate_salience(self, text: str) -> float:
        tokens = utils.estimate_tokens(text)
        return float(max(0.1, min(1.0, tokens / 200.0)))

    def _fallback_truncate(self, text: str, *, max_len: int) -> str:
        cleaned = str(text or "").strip()
        if len(cleaned) <= max_len:
            return cleaned
        return cleaned[: max_len - 3].rstrip() + "..."

    def _summary_for_item(self, item: MemoryStore.MemoryItem, *, max_len: int) -> str:
        summary = ""
        if item.meta:
            summary = str(item.meta.get("summary") or "").strip()
        if summary:
            return self._fallback_truncate(summary, max_len=max_len)
        return self._fallback_truncate(item.text, max_len=max_len)

    def _retrieve_items(
        self,
        prompt: str,
        top_k: Optional[int] = None,
        phase: Optional[str] = None,
        kinds: Optional[List[str]] = None,
        include_quarantined: bool = False,
        similarity_threshold: Optional[float] = None,
        overfetch: bool = False,
    ) -> List[MemoryStore.MemoryItem]:
        """Retrieve items with phase-aware filtering.

        ``similarity_threshold`` is passed through to the store as a per-call
        override (never mutating the store attribute), so concurrent requests
        with different router profiles cannot race. When ``overfetch`` is true
        the semantic/literal reads return every above-threshold candidate
        (bounded by store capacity and the similarity floor) so the caller can
        apply promotion gating *before* top-k truncation and re-fill gated slots.
        """
        self._require_legacy_retrieval()
        limit = self._resolve_dml_top_k(top_k)
        fetch_limit: Optional[int] = limit
        if overfetch:
            fetch_limit = None
        prompt_embedding = self._embed_query(prompt)
        semantic_items = self.store.retrieve(
            prompt_embedding, top_k=fetch_limit, similarity_threshold=similarity_threshold
        )
        literal_items: List[MemoryStore.MemoryItem] = []
        with contextlib.suppress(Exception):
            # F2: the literal candidate set applies the same stale-summary
            # filter as the semantic path, so a corrected source's stale gist
            # can never surface through a literal match.
            literal_source = self.store.servable_items()
            literal_items = [
                result.item
                for result in self.literal_retriever.retrieve(
                    prompt,
                    literal_source,
                    prompt_embedding,
                    top_k=fetch_limit,
                )
                if result.literal_score > 0.0
            ]
        items = []
        seen_ids: set[int] = set()
        for item in [*literal_items, *semantic_items]:
            raw_item_id = getattr(item, "id", id(item))
            try:
                item_id = int(raw_item_id)
            except (TypeError, ValueError):
                item_id = id(item)
            if item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            items.append(item)
            if not overfetch and len(items) >= limit:
                break
        items = self._filter_retrievable_items(items, include_quarantined=include_quarantined)

        # Apply phase-aware filtering
        if phase in ["execute", "debug"]:
            filtered = []
            for item in items:
                meta = item.meta or {}
                item_kind = str(meta.get("kind", "memory")).lower()
                item_phase = str(meta.get("phase") or "").strip().lower()
                if item_phase and item_phase != phase:
                    continue
                if item_kind in ["action", "observation", "error"]:
                    filtered.append(item)
            items = filtered

        # Apply kind filtering
        if kinds:
            filtered = []
            for item in items:
                meta = item.meta or {}
                item_kind = str(meta.get("kind", "memory")).lower()
                if any(kind.lower() in item_kind for kind in kinds):
                    filtered.append(item)
            items = filtered

        return items

    def _resolve_dml_top_k(self, requested: Optional[int]) -> int:
        """Resolve a safe retrieval cap.

        Non-positive or invalid values fall back to the configured default to
        avoid unbounded scans of the lattice during retrieval.
        """

        if requested is None:
            raw_value = self.config.get("dml_top_k", DEFAULT_DML_TOP_K)
        else:
            raw_value = requested
        try:
            parsed = int(raw_value)
        except (TypeError, ValueError):
            LOGGER.warning(
                "Invalid dml_top_k value %r; defaulting to %d.",
                raw_value,
                DEFAULT_DML_TOP_K,
            )
            return DEFAULT_DML_TOP_K
        if parsed <= 0:
            return DEFAULT_DML_TOP_K
        return parsed

    def _context_item_limit(self, available: int) -> int:
        if available <= 0:
            return 0
        try:
            configured = int(self.config.get("dml_context_max_items", 4) or 4)
        except (TypeError, ValueError):
            configured = 4
        return max(1, min(available, configured))

    def _context_summary_chars(self) -> int:
        try:
            configured = int(self.config.get("dml_context_summary_chars", 140) or 140)
        except (TypeError, ValueError):
            configured = 140
        return max(64, min(320, configured))

    def _prepare_context(
        self, prompt: str, items: List[MemoryStore.MemoryItem]
    ) -> tuple[List[Dict], str, int]:
        budget = int(self.config.get("token_budget", 600))
        item_limit = self._context_item_limit(len(items))
        summary_chars = self._context_summary_chars()
        consumed = 0
        lines: List[str] = ["=== Daystrom Memory Lattice ==="]
        entries: List[Dict] = []
        for item in items[:item_limit]:
            summary = self._clean_context_fragment(item.cached_summary(max_len=summary_chars))
            tokens = utils.estimate_tokens(summary)
            if consumed + tokens > budget:
                break
            consumed += tokens
            lines.append(f"- L{item.level} (f={item.fidelity:.2f}): {summary}")
            entries.append(
                {
                    "id": item.id,
                    "summary": summary,
                    "level": item.level,
                    "fidelity": float(item.fidelity),
                    "salience": float(item.salience),
                    "meta": self._clean_meta(item.meta or {}),
                    "tokens": tokens,
                }
            )
        lines.append("=== User Prompt ===")
        lines.append(prompt)
        preamble = "\n".join(lines)
        return entries, preamble, consumed

    def _classify_mode(self, prompt: str) -> str:
        """Backward compatible wrapper around the intent router."""
        return decide_mode(prompt)

    def _alpha_for_mode(self, mode: str) -> float:
        if mode == "semantic":
            return 0.8
        if mode == "literal":
            return 0.2
        if mode == "hybrid":
            return 0.5
        return 0.5

    def _semantic_retrieve(self, query_embedding: np.ndarray, *, top_k: int) -> List[Dict]:
        items = self.store.retrieve(query_embedding, top_k=top_k)
        results: List[Dict] = []
        for item in items:
            meta = dict(item.meta or {})
            if self._is_quarantined_or_suppressed(item) or self._procedural_failure(meta):
                continue
            summary = item.cached_summary(max_len=220)
            source = meta.get("doc_path") or meta.get("source") or f"memory:{item.id}"
            similarity = utils.cosine_similarity(item.embedding, query_embedding)
            results.append(
                {
                    "id": str(item.id),
                    "text": summary,
                    "full_text": item.text,
                    "context": [summary],
                    "meta": meta,
                    "semantic_score": similarity,
                    "literal_score": 0.0,
                    "source": source,
                    "origin": "semantic",
                }
            )
        return results

    def _literal_retrieve(
        self,
        prompt: str,
        items: List[Any],
        query_embedding: np.ndarray,
        *,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        store_matches: List[Dict[str, Any]] = []
        if self.persistent_rag_store is not None:
            with contextlib.suppress(Exception):
                store_matches = self.persistent_rag_store.search(query_embedding, top_k=top_k)
        formatted: List[Dict[str, Any]] = []
        formatted.extend(self._format_rag_matches(store_matches))
        fallback = self.literal_retriever.retrieve(prompt, items, query_embedding, top_k=top_k)
        for result in fallback:
            item = getattr(result, "item", None)
            meta = dict(item.meta or {}) if item is not None else {}
            if self._procedural_failure(meta) or (item is not None and self._is_quarantined_or_suppressed(item)):
                continue
            formatted.append(
                {
                    "id": str(getattr(item, "id", "")),
                    "context": list(result.context),
                    "semantic_score": float(result.semantic_score),
                    "literal_score": float(result.literal_score),
                    "source": result.source or meta.get("source") or f"memory:{getattr(item, 'id', '')}",
                    "meta": meta,
                    "text": result.snippet,
                    "full_text": str(getattr(item, "text", result.snippet)),
                    "origin": "literal",
                }
            )
        formatted.sort(
            key=lambda result: (
                float(result.get("literal_score", 0.0)),
                float(result.get("semantic_score", 0.0)),
            ),
            reverse=True,
        )
        deduped: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for result in formatted:
            key = "|".join(str(segment) for segment in result.get("context", []))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(result)
            if len(deduped) >= top_k:
                break
        return deduped

    def _format_rag_matches(self, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        formatted: List[Dict[str, Any]] = []
        max_snippet_chars = getattr(self.literal_retriever, "max_snippet_chars", 320)

        def _clip_segment(value: Any) -> str:
            segment = str(value or "").strip()
            if not segment:
                return ""
            if len(segment) <= max_snippet_chars:
                return segment
            return segment[: max_snippet_chars - 3] + "..."

        for match in matches:
            meta = dict(match.get("meta") or {})
            if self._meta_is_quarantined_or_suppressed(meta) or self._procedural_failure(meta):
                continue
            context_segments: List[str] = []
            raw_context = meta.get("context")
            if isinstance(raw_context, list):
                context_segments.extend(
                    _clip_segment(segment)
                    for segment in raw_context
                    if isinstance(segment, str) and segment.strip()
                )
            for key in ("context_before", "preceding"):
                value = meta.get(key)
                if isinstance(value, str) and value.strip():
                    clipped = _clip_segment(value)
                    if clipped:
                        context_segments.append(clipped)
            text = _clip_segment(match.get("text"))
            if text:
                context_segments.append(text)
            for key in ("context_after", "following"):
                value = meta.get(key)
                if isinstance(value, str) and value.strip():
                    clipped = _clip_segment(value)
                    if clipped:
                        context_segments.append(clipped)
            deduped: List[str] = []
            seen: set[str] = set()
            for segment in context_segments:
                if not segment or segment in seen:
                    continue
                seen.add(segment)
                deduped.append(segment)
            if not deduped and text:
                deduped = [text]
            source = self.literal_retriever._resolve_source(meta) if meta else None
            formatted.append(
                {
                    "id": match.get("id"),
                    "text": text,
                    "full_text": str(match.get("text") or ""),
                    "meta": meta,
                    "literal_score": 0.0,
                    "semantic_score": float(match.get("score", 0.0)),
                    "source": source,
                    "context": deduped,
                    "origin": "semantic",
                }
            )
        return formatted

    def _blend_results(
        self,
        literal_results: List[Dict[str, Any]],
        semantic_results: List[Dict[str, Any]],
        alpha: float,
        *,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        def _normalise(entry: Dict[str, Any]) -> Dict[str, Any]:
            data = dict(entry)
            context_value = data.get("context") or []
            if isinstance(context_value, str):
                context_list = [context_value]
            else:
                context_list = [
                    str(segment).strip()
                    for segment in context_value
                    if isinstance(segment, str) and segment.strip()
                ]
            data["context"] = context_list
            data["semantic_score"] = float(data.get("semantic_score", 0.0))
            data["literal_score"] = float(data.get("literal_score", 0.0))
            origin = str(data.get("origin") or "semantic")
            data["origin"] = origin
            if origin == "literal":
                data["context"] = self._clip_literal_context(data["context"])
            return data

        blended: List[Dict[str, Any]] = []
        blended.extend(_normalise(res) for res in literal_results)
        blended.extend(_normalise(res) for res in semantic_results)
        for entry in blended:
            semantic_score = entry.get("semantic_score", 0.0)
            literal_score = entry.get("literal_score", 0.0)
            blended_score = alpha * semantic_score + (1 - alpha) * literal_score
            if literal_score > 0.0:
                blended_score = max(blended_score, literal_score)
            entry["final_score"] = blended_score
        blended.sort(key=lambda x: x.get("final_score", 0.0), reverse=True)
        seen: set[str] = set()
        deduped: List[Dict[str, Any]] = []
        for entry in blended:
            key = "|".join(entry.get("context", []))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(entry)
            if len(deduped) >= top_k:
                break
        constrained = self._apply_token_budgets(deduped)
        return constrained

    def _clip_literal_context(self, segments: List[str]) -> List[str]:
        if not segments:
            return []
        tokens_used = 0
        clipped: List[str] = []
        for segment in segments[: self.literal_snippet_cap]:
            text = str(segment or "").strip()
            if not text:
                continue
            tokens = max(1, utils.estimate_tokens(text))
            if tokens_used + tokens > self.literal_token_cap:
                remaining = self.literal_token_cap - tokens_used
                if remaining <= 0:
                    break
                approx_chars = max(32, remaining * 4)
                truncated = text[:approx_chars]
                if len(text) > approx_chars:
                    truncated = truncated.rstrip() + "..."
                clipped.append(truncated)
                tokens_used = self.literal_token_cap
                break
            clipped.append(text)
            tokens_used += tokens
        return clipped

    def _apply_token_budgets(self, entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not entries:
            return []
        total_budget = int(self.config.get("token_budget", 600))
        total_budget = max(1, total_budget)
        budgets = self.config.get("budgets", {}) or {}

        def _pct(key: str, default: float) -> float:
            raw = budgets.get(key, default)
            try:
                return float(raw)
            except (TypeError, ValueError):
                return default

        semantic_limit = max(0, int(total_budget * _pct("semantic_pct", 0.7)))
        literal_limit = max(0, int(total_budget * _pct("literal_pct", 0.2)))
        free_limit = max(0, total_budget - semantic_limit - literal_limit)

        consumed = {"semantic": 0, "literal": 0}
        free_used = 0
        total_used = 0
        allowed: List[Dict[str, Any]] = []
        for entry in entries:
            origin = str(entry.get("origin") or "semantic")
            if origin not in consumed:
                origin = "semantic"
            context_segments = entry.get("context") or []
            if not isinstance(context_segments, list):
                context_segments = [str(context_segments)]
            tokens = entry.get("tokens")
            if not isinstance(tokens, (int, float)):
                tokens = sum(max(1, utils.estimate_tokens(seg)) for seg in context_segments)
            tokens = int(max(1, tokens))
            if total_used + tokens > total_budget:
                continue
            limit = semantic_limit if origin == "semantic" else literal_limit
            if consumed[origin] + tokens <= limit:
                consumed[origin] += tokens
                total_used += tokens
                entry["tokens"] = tokens
                allowed.append(entry)
                continue
            if free_used + tokens <= free_limit:
                free_used += tokens
                total_used += tokens
                entry["tokens"] = tokens
                allowed.append(entry)

        if not allowed and entries:
            first = entries[0]
            first_tokens = sum(
                max(1, utils.estimate_tokens(seg)) for seg in first.get("context", [])
            )
            first["tokens"] = int(max(1, first_tokens))
            return [first]
        return allowed

    def __del__(self) -> None:  # pragma: no cover - destructor best effort
        try:
            self.close()
        except Exception:
            pass
