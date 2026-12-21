"""Scratch→verified→durable promotion with optional authoritative persistence.

Pass ``state_path`` for the legacy checksummed JSONL authority or ``journal``
for the SQLite authority. Existing callers that omit both retain the original
process-local behavior. Persisted entries have
one canonical state in ``meta['promotion_state']``; commitment scores and
provenance remain in the same memory metadata rather than a parallel database.

Wave-2 retrieval integration uses two read-only methods::

    pipeline.promotion_state(entry_id) -> "scratch" | "verified" | "durable" | None
    pipeline.is_retrievable(entry_or_id, *, include_scratch=False,
                             include_failed=False) -> bool

Default retrieval eligibility is verified/durable and excludes failed outcomes.
Unknown IDs fail closed. ``include_scratch`` is a diagnostic override only.

Write contract (M11 F7): every promotion rejection is typed and logged. The
boolean return of ``promote_to_verified``/``promote_to_durable`` is unchanged
for callers, but each rejection is also recorded as an
``AgenticMemoryRejected`` in ``pipeline.rejections`` (latest on
``pipeline.last_rejection``) whose ``errors`` name the specific failed field.
Nothing is silently dropped.

Configuration (M11 F7): ``PromotionPipeline.from_config(config, ...)`` is the
config-aware constructor. It honors the documented nested keys
``agentic_promotion.commitment_threshold`` / ``.allow_action_observation`` /
``.strict_mode`` (as a nested mapping or dotted ``dml.agentic_promotion.*``
keys), gives them precedence over the legacy top-level
``commitment_threshold`` / ``dml.commitment_threshold`` keys, and fails closed
on unknown keys or invalid values rather than silently ignoring them.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional

import numpy as np

from .agent_schema import AgenticMemoryRejected, MemoryOutcome
from .journal import RevisionConflict
from .memory_store import MemoryItem
from .persistence import PersistenceFormatError, load_state, save_state, validate_record

LOGGER = logging.getLogger(__name__)
PromotionState = Literal["scratch", "verified", "durable"]


@dataclass
class MemoryEntry:
    """In-memory representation of a memory entry."""

    text: str
    embedding: Any
    timestamp: float
    meta: Dict[str, Any] = field(default_factory=dict)
    level: int = 0
    salience: float = 0.5
    fidelity: float = 0.5
    id: int = 0
    kind: Optional[str] = None
    phase: Optional[str] = None
    tool: Optional[str] = None
    outcome: Optional[str] = None
    promoted: bool = False
    is_durable: bool = False
    summary_of: List[int] = field(default_factory=list)


class ScratchStore:
    """Temporary store for new entries during agentic mode."""

    def __init__(self, on_add=None):
        self.entries: List[MemoryEntry] = []
        self._on_add = on_add

    def add(self, entry: MemoryEntry) -> None:
        """Add entry to scratch store."""
        previous = entry.promoted, entry.is_durable
        entry.promoted = False
        entry.is_durable = False
        try:
            if self._on_add is None:
                self.entries.append(entry)
            else:
                self._on_add(entry, "scratch")
        except Exception:
            entry.promoted, entry.is_durable = previous
            raise
        LOGGER.debug("Added %s to scratch store", entry.kind or "entry")

    def get_by_provenance(self, episode_id: str) -> List[MemoryEntry]:
        """Get all entries for a specific episode."""
        return [
            entry
            for entry in self.entries
            if entry.meta.get("provenance", {}).get("episode_id") == episode_id
        ]

    def clear(self) -> None:
        """Clear all scratch entries."""
        self.entries.clear()


class VerifiedStore:
    """Intermediate store for verified entries ready for durability."""

    def __init__(self, on_add=None):
        self.entries: List[MemoryEntry] = []
        self._on_add = on_add

    def add(self, entry: MemoryEntry) -> None:
        """Add verified entry."""
        previous = entry.promoted, entry.is_durable
        entry.promoted = True
        entry.is_durable = False
        try:
            if self._on_add is None:
                self.entries.append(entry)
            else:
                self._on_add(entry, "verified")
        except Exception:
            entry.promoted, entry.is_durable = previous
            raise
        LOGGER.debug("Promoted %s to verified store", entry.kind or "entry")

    def get_ready_for_durable(self, commitment_threshold: float = 0.75) -> List[MemoryEntry]:
        """Get entries ready for durable promotion."""
        return [
            entry
            for entry in self.entries
            if self._is_ready(entry, commitment_threshold)
        ]

    def _is_ready(self, entry: MemoryEntry, commitment_threshold: float) -> bool:
        """Check if entry is ready for durable promotion."""
        if not entry.promoted:
            return False
        outcome_value = entry.outcome or entry.meta.get("outcome", "")
        outcome_str = str(outcome_value).lower() if outcome_value else ""
        if outcome_str in {"success", "succeeded", "done", "complete"}:
            return True
        if outcome_str in {"partial", "partial_success", "partial-success"}:
            fidelity = entry.fidelity or entry.meta.get("fidelity", 0.5) or 0.5
            try:
                fidelity_float = float(fidelity)
            except (ValueError, TypeError):
                fidelity_float = 0.5
            return fidelity_float >= commitment_threshold
        return False


class DurableStore:
    """Durable LTM store for proven memories."""

    def __init__(self, on_add=None):
        self.entries: List[MemoryEntry] = []
        self._on_add = on_add

    def add(self, entry: MemoryEntry) -> None:
        """Promote to durable store."""
        previous = entry.promoted, entry.is_durable
        entry.promoted = True
        entry.is_durable = True
        try:
            if self._on_add is None:
                self.entries.append(entry)
            else:
                self._on_add(entry, "durable")
        except Exception:
            entry.promoted, entry.is_durable = previous
            raise
        LOGGER.info("Promoted %s to durable LTM", entry.kind or "entry")

    def get(self, limit: int = 10) -> List[MemoryEntry]:
        """Get recent durable entries."""
        return sorted(self.entries, key=lambda entry: entry.timestamp, reverse=True)[:limit]


class PromotionPipeline:
    """Scratch → Verified → Durable promotion pipeline."""

    def __init__(
        self,
        commitment_threshold: float = 0.75,
        allow_action_observation: bool = True,
        strict_mode: bool = True,
        *,
        state_path: str | Path | None = None,
        journal: Any = None,
    ):
        """Initialize promotion policy and optionally load persistent state.

        Args:
            commitment_threshold: Minimum fidelity for partial durable promotion.
            allow_action_observation: Allow action/observation to be verified.
            strict_mode: Fail closed on invalid entries.
            state_path: Existing checksummed JSONL lattice authority.
            journal: Existing ``JournalStateStore`` SQLite authority.
        """
        if state_path is not None and journal is not None:
            raise ValueError("Specify only one promotion authority: state_path or journal")
        self._state_path = Path(state_path).expanduser() if state_path is not None else None
        self._journal = journal
        persistent = self._state_path is not None or self._journal is not None
        on_add = self._persist_transition if persistent else None
        self.scratch = ScratchStore(on_add=on_add)
        self.verified = VerifiedStore(on_add=on_add)
        self.durable = DurableStore(on_add=on_add)
        self.commitment_threshold = commitment_threshold
        self.allow_action_observation = allow_action_observation
        self.strict_mode = strict_mode
        self.rejections: List[AgenticMemoryRejected] = []
        if self._state_path is not None:
            self._replace_entries(load_state(self._state_path))
        elif self._journal is not None:
            _, payload = self._journal.read_snapshot()
            self._replace_records(payload["items"])

    @property
    def last_rejection(self) -> Optional[AgenticMemoryRejected]:
        """The most recent typed rejection, or ``None`` when never rejected."""
        return self.rejections[-1] if self.rejections else None

    def _reject(self, errors: List[str]) -> AgenticMemoryRejected:
        """Record, log, and return a typed rejection; never drop silently."""
        rejection = AgenticMemoryRejected(errors)
        self.rejections.append(rejection)
        LOGGER.warning("Agentic promotion rejected: %s", rejection)
        return rejection

    _CONFIG_KEYS = frozenset(
        {"commitment_threshold", "allow_action_observation", "strict_mode"}
    )

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        state_path: str | Path | None = None,
        journal: Any = None,
    ) -> "PromotionPipeline":
        """Build a pipeline honoring the documented ``agentic_promotion`` config.

        Nested keys are read from a ``config['agentic_promotion']`` or
        ``config['dml']['agentic_promotion']`` mapping and from dotted
        ``agentic_promotion.<key>`` / ``dml.agentic_promotion.<key>`` entries.
        They take precedence over the legacy top-level
        ``commitment_threshold`` / ``dml.commitment_threshold`` keys (which only
        ever affected the threshold). Unknown nested keys or invalid values
        raise ``ValueError`` fail-closed instead of being silently ignored.
        """
        if not isinstance(config, Mapping):
            raise ValueError("config must be a mapping")

        nested: Dict[str, Any] = {}
        for candidate in (
            config.get("agentic_promotion"),
            (config.get("dml") or {}).get("agentic_promotion")
            if isinstance(config.get("dml"), Mapping)
            else None,
        ):
            if candidate is None:
                continue
            if not isinstance(candidate, Mapping):
                raise ValueError("agentic_promotion config must be a mapping")
            for key, value in candidate.items():
                nested.setdefault(str(key), value)
        for dotted_prefix in ("agentic_promotion.", "dml.agentic_promotion."):
            for key, value in config.items():
                if isinstance(key, str) and key.startswith(dotted_prefix):
                    nested.setdefault(key[len(dotted_prefix):], value)

        unknown = sorted(set(nested) - cls._CONFIG_KEYS)
        if unknown:
            raise ValueError(
                f"Unknown agentic_promotion config keys: {', '.join(unknown)}"
            )

        def _legacy_threshold() -> Any:
            if "commitment_threshold" in config:
                return config["commitment_threshold"]
            return config.get("dml.commitment_threshold", 0.75)

        threshold = nested.get("commitment_threshold", _legacy_threshold())
        if (
            type(threshold) not in (int, float)
            or not math.isfinite(float(threshold))
            or not 0.0 <= float(threshold) <= 1.0
        ):
            raise ValueError(
                "Invalid 'agentic_promotion.commitment_threshold': "
                f"expected a finite number in [0, 1], got {threshold!r}"
            )
        allow_action_observation = nested.get("allow_action_observation", True)
        if type(allow_action_observation) is not bool:
            raise ValueError(
                "Invalid 'agentic_promotion.allow_action_observation': "
                f"expected a bool, got {allow_action_observation!r}"
            )
        strict_mode = nested.get("strict_mode", True)
        if type(strict_mode) is not bool:
            raise ValueError(
                "Invalid 'agentic_promotion.strict_mode': "
                f"expected a bool, got {strict_mode!r}"
            )
        pipeline = cls(
            commitment_threshold=float(threshold),
            allow_action_observation=allow_action_observation,
            strict_mode=strict_mode,
            state_path=state_path,
            journal=journal,
        )
        LOGGER.info(
            "Promotion pipeline configured: threshold=%.3f "
            "allow_action_observation=%s strict_mode=%s",
            pipeline.commitment_threshold,
            pipeline.allow_action_observation,
            pipeline.strict_mode,
        )
        return pipeline

    @staticmethod
    def _set_state(entry: MemoryEntry, state: PromotionState) -> None:
        entry.meta = dict(entry.meta or {})
        entry.meta["promotion_state"] = state
        entry.meta.setdefault("commitment_score", float(entry.fidelity))
        entry.promoted = state in {"verified", "durable"}
        entry.is_durable = state == "durable"

    @staticmethod
    def _to_item(entry: MemoryEntry) -> MemoryItem:
        return MemoryItem(
            id=entry.id,
            text=entry.text,
            embedding=entry.embedding,
            timestamp=entry.timestamp,
            salience=entry.salience,
            fidelity=entry.fidelity,
            level=entry.level,
            meta=dict(entry.meta or {}),
            summary_of=list(entry.summary_of),
        )

    @staticmethod
    def _from_item(item: MemoryItem) -> MemoryEntry:
        meta = dict(item.meta or {})
        state = meta.get("promotion_state", "scratch")
        if state not in {"scratch", "verified", "durable"}:
            raise PersistenceFormatError(
                f"Invalid persisted promotion_state for memory {item.id}: {state}"
            )
        entry = MemoryEntry(
            id=item.id,
            text=item.text,
            embedding=item.embedding,
            timestamp=item.timestamp,
            salience=item.salience,
            fidelity=item.fidelity,
            level=item.level,
            meta=meta,
            summary_of=list(item.summary_of or []),
            kind=meta.get("kind"),
            phase=meta.get("phase"),
            tool=meta.get("tool"),
            outcome=meta.get("outcome"),
        )
        entry.promoted = state in {"verified", "durable"}
        entry.is_durable = state == "durable"
        return entry

    def _replace_entries(self, items: List[MemoryItem]) -> None:
        buckets: dict[str, List[MemoryEntry]] = {
            "scratch": [],
            "verified": [],
            "durable": [],
        }
        for item in items:
            entry = self._from_item(item)
            buckets[entry.meta.get("promotion_state", "scratch")].append(entry)
        self.scratch.entries = buckets["scratch"]
        self.verified.entries = buckets["verified"]
        self.durable.entries = buckets["durable"]

    def _replace_records(self, records: List[dict]) -> None:
        items = []
        for record in records:
            validate_record(record)
            items.append(
                MemoryItem(
                    id=record["id"],
                    text=record["text"],
                    embedding=np.asarray(record["embedding"], dtype=np.float32),
                    timestamp=record["timestamp"],
                    salience=record["salience"],
                    fidelity=record["fidelity"],
                    level=record["level"],
                    meta=record.get("meta") or {},
                    summary_of=list(record.get("summary_of") or []),
                )
            )
        self._replace_entries(items)

    def _persist_transition(self, entry: MemoryEntry, state: PromotionState) -> None:
        """Commit one canonical record, then refresh the in-memory projection."""
        self._set_state(entry, state)
        if self._state_path is not None:
            self._persist_jsonl(entry)
        else:
            self._persist_journal(entry, state)

    def _persist_jsonl(self, entry: MemoryEntry) -> None:
        assert self._state_path is not None
        items = list(load_state(self._state_path))
        replacement = self._to_item(entry)
        for index, item in enumerate(items):
            if item.id == entry.id:
                items[index] = replacement
                break
        else:
            items.append(replacement)
        save_state(items, self._state_path)
        self._replace_entries(items)

    def _persist_journal(self, entry: MemoryEntry, state: PromotionState) -> None:
        assert self._journal is not None
        replacement = self._to_item(entry).to_dict()
        replacement.pop("children", None)
        for _attempt in range(8):
            revision, payload = self._journal.read_snapshot()
            records = list(payload["items"])
            for index, record in enumerate(records):
                if record["id"] == entry.id:
                    records[index] = replacement
                    break
            else:
                records.append(replacement)
            payload["items"] = records
            try:
                self._journal.save(
                    payload,
                    expected_revision=revision,
                    operation=f"agentic-promotion-{state}",
                )
            except RevisionConflict:
                continue
            self._replace_records(records)
            return
        raise RevisionConflict("Promotion remained conflicted after 8 attempts")

    def ingest_to_scratch(self, entry: MemoryEntry) -> None:
        """Ingest entry to scratch store."""
        self.scratch.add(entry)

    def promote_to_verified(self, entry: MemoryEntry) -> bool:
        """Promote entry from scratch to verified.

        Returns ``False`` on rejection; the typed, field-naming reason is
        logged and available on ``self.last_rejection`` / ``self.rejections``.
        """
        if entry.kind and "kind" not in entry.meta:
            entry.meta["kind"] = entry.kind
        required_fields = {"kind", "phase", "tool", "outcome", "text"}
        valid_meta = {key: value for key, value in entry.meta.items() if key in required_fields}
        kind_value = valid_meta.get("kind") or entry.kind
        if not kind_value:
            self._reject(["Required field 'kind' missing"])
            return False
        if kind_value in {"action", "observation"} and not self.allow_action_observation:
            self._reject(
                [
                    f"Invalid 'kind': {kind_value} excluded by "
                    "allow_action_observation=False"
                ]
            )
            return False
        outcome = entry.outcome or entry.meta.get("outcome")
        if outcome and outcome not in {MemoryOutcome.SUCCESS.value, MemoryOutcome.PARTIAL.value}:
            self._reject(
                [f"Invalid 'outcome': {outcome} cannot be promoted to verified"]
            )
            return False
        self.verified.add(entry)
        return True

    def promote_to_durable(self, entry: MemoryEntry) -> bool:
        """Promote entry from verified to durable.

        Returns ``False`` on rejection; the typed, field-naming reason is
        logged and available on ``self.last_rejection`` / ``self.rejections``.
        """
        if entry.is_durable:
            return True
        if self._state_path is None and self._journal is None:
            is_verified = entry in self.verified.entries
        else:
            is_verified = any(candidate.id == entry.id for candidate in self.verified.entries)
        if not is_verified:
            self._reject(
                ["Invalid 'promotion_state': entry is not in the verified store"]
            )
            return False
        outcome_value = entry.outcome or entry.meta.get("outcome", "")
        outcome_str = str(outcome_value).lower() if outcome_value else ""
        if outcome_str in {"partial", "partial_success", "partial-success"} and entry.fidelity < self.commitment_threshold:
            self._reject(
                [
                    f"Invalid 'fidelity': {entry.fidelity} below "
                    f"commitment_threshold {self.commitment_threshold}"
                ]
            )
            return False
        self.durable.add(entry)
        return True

    def auto_promote_all(self) -> Dict[str, int]:
        """Automatically promote verified entries to durable."""
        counts = {
            "scratch": len(self.scratch.entries),
            "verified": len(self.verified.entries),
            "durable": len(self.durable.entries),
        }
        ready = self.verified.get_ready_for_durable(self.commitment_threshold)
        for entry in ready:
            self.promote_to_durable(entry)
        return {**counts, "promoted": len(self.durable.entries) - counts["durable"]}

    def get_all_durable(self, limit: int = 100) -> List[MemoryEntry]:
        """Get all durable entries."""
        return self.durable.get(limit)

    def clear_scratch(self) -> None:
        """Clear scratch store."""
        self.scratch.clear()

    def promotion_state(self, entry_id: int) -> PromotionState | None:
        """Return the canonical state for an ID, or ``None`` when unknown."""
        for state, entries in (
            ("durable", self.durable.entries),
            ("verified", self.verified.entries),
            ("scratch", self.scratch.entries),
        ):
            if any(entry.id == entry_id for entry in entries):
                return state  # type: ignore[return-value]
        return None

    def is_retrievable(
        self,
        entry: MemoryEntry | MemoryItem | int,
        *,
        include_scratch: bool = False,
        include_failed: bool = False,
    ) -> bool:
        """Return whether wave-2 retrieval may expose an entry by default."""
        entry_id = entry if isinstance(entry, int) else entry.id
        candidate = next(
            (
                stored
                for store in (self.durable, self.verified, self.scratch)
                for stored in store.entries
                if stored is entry
            ),
            None,
        )
        if candidate is None:
            candidate = next(
                (
                    stored
                    for store in (self.durable, self.verified, self.scratch)
                    for stored in store.entries
                    if stored.id == entry_id
                ),
                None,
            )
        if candidate is None:
            return False
        state = self.promotion_state(candidate.id)
        if state == "scratch" and not include_scratch:
            return False
        outcome = candidate.outcome or candidate.meta.get("outcome")
        if not include_failed and str(outcome or "").lower() in {"fail", "failed", "error"}:
            return False
        return state is not None
