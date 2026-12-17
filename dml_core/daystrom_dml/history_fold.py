"""M17: the history gist-folding engine (the prefill tranche).

Charter: docs/m17-charter-2026-12-17.md. The 2026-12-17 swarm soak measured
the flood: fold/excerpt substitution of duplicate tool results saved 4.76% of
prefill tokens while accumulated session history — the untruncated tail —
dominated the prompt (fixed overhead + history ~= 94% of policy tokens, per
the M12 decomposition). This module is the repo-side engine the charter
names: per agent session, once the history tail ages past the cadence
boundary, the oldest segment folds into a RECEIPTED gist block; subsequent
renders carry the gist block, not the raw segment.

The binding rules, and how the engine enforces each:

1. **Canonical-preserving, extractive-first (the v3 contract).** Gist blocks
   are built by the M15 deterministic extractive tier
   (:mod:`daystrom_dml.extractive_compactor`) only — zero model calls on the
   fold path. Every canonical fact statement in the folded segment (the four
   enumerated v3 verb forms, list-valued forms included) survives in the gist
   character-for-character, and the gist ENDS at the segment's last canonical
   statement (terminal). Per-turn extraction falls back to a verbatim carry
   (nothing dropped, so nothing can be lost) when a turn has no canonical
   anchor and fits the budget; only a turn that can neither be extracted nor
   carried within budget escalates to the injected model-tier escalator —
   metered per fold on the receipt. With no escalator configured the fold
   DECLINES (fail-closed): no receipt, no state change, the segment stays
   verbatim.

2. **Receipted and restorable.** Every applied fold appends a hash-chained
   receipt to the :class:`FoldLedger` (source turn range, source sha256, gist
   sha256, cadence reason, compactor tier, escalation count). The verbatim
   source segment lands in the archive (the lattice-landing seam) at fold
   time; :meth:`HistoryFolder.restore` resolves a fold_id to the verbatim
   segment and is fail-closed — a missing receipt, a missing archive entry,
   or a sha mismatch raises :class:`FoldRestoreError`. Every gist block
   carries a compact in-prompt restore marker (``[DML-FOLD-RESTORE
   <fold_id>]``) that the drill tool resolves through the same path.

3. **Boundary-stable folds (the KV-cache rule).** Folds land only at turn
   boundaries and only on segments older than the protected tail. A session
   renders as ``[gist blocks in order][verbatim recent tail]``; a fold's
   block bytes are computed once at fold time and never mutated, so between
   fold events the emitted gist prefix is byte-stable (same input state ->
   same bytes) and prefix-cache reuse survives. The engine never touches the
   stable head (system+tools) — it emits only the history section.

4. **Bounded gists.** A folded segment's gist payload compresses to a
   declared budget: ``min(source_tokens // gist_ratio, gist_budget_tokens)``
   (defaults: 1/8 of source or 512 tokens, whichever smaller). Over-budget
   assemblies first drop non-canonical verbatim carries (still extractive,
   zero-call), then may escalate the whole segment (metered), else decline.

5. **Ledger metering.** Fold events meter as maintenance: extractive folds
   record usage source ``deterministic-extractive`` (a true zero — no model
   dispatch); escalations record ``consumer-escalation`` and are counted on
   the receipt and the metrics surface.

The token counter is injectable for tests; the declared default
(:func:`default_token_counter`) is a deterministic ceil(utf-8 bytes / 4)
approximation — never a model tokenizer round-trip.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, MutableMapping, Optional, Tuple

from .extractive_compactor import (
    CANONICAL_VERB_FORMS,
    COMPACTOR_EXTRACTIVE,
    COMPACTOR_MODEL,
    COMPACTOR_TIERS,
    USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE,
    _canonical_statement_spans,
    _sentence_spans,
    extract_gist,
)

#: Receipt schema identity (every ledger entry declares it).
FOLD_RECEIPT_SCHEMA = "dml.m17.history-fold-receipt.v1"
#: Metrics surface schema identity (the health-endpoint dict).
FOLD_METRICS_SCHEMA = "dml.m17.history-fold-metrics.v1"

#: Cadence trigger reasons recorded on the receipt.
CADENCE_TURN_INTERVAL = "turn_interval"
CADENCE_DEPTH_TOKENS = "depth_tokens"
CADENCE_REASONS = (CADENCE_TURN_INTERVAL, CADENCE_DEPTH_TOKENS)

#: Usage provenance for a fold whose gist required the model tier.
USAGE_SOURCE_CONSUMER_ESCALATION = "consumer-escalation"

#: Declared gist-size defaults: 1/8 of the source segment or 512 tokens,
#: whichever smaller (charter rule: bounded gists).
DEFAULT_GIST_RATIO = 8
DEFAULT_GIST_BUDGET_TOKENS = 512

#: The compact in-prompt restore marker every gist block carries; the drill
#: tool resolves it via :meth:`HistoryFolder.restore`.
RESTORE_MARKER_TEMPLATE = "[DML-FOLD-RESTORE {fold_id}]"
RESTORE_MARKER_RE = re.compile(r"\[DML-FOLD-RESTORE ([^\]\s]+)\]")

_FOLD_BLOCK_HEADER = "[DML-FOLD {fold_id} turns {start}-{last} sha256 {sha}]"

_RECEIPT_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "fold_id",
        "session_id",
        "fold_seq",
        "source_turn_range",
        "source_sha256",
        "gist_sha256",
        "cadence_reason",
        "compactor",
        "escalations",
        "source_tokens",
        "gist_tokens",
        "tokens_folded_away",
        "usage_source",
    }
)

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


class FoldRestoreError(Exception):
    """Fail-closed restoration: missing receipt, missing archive, or sha mismatch."""


def default_token_counter(text: str) -> int:
    """The declared deterministic token approximation: ceil(utf-8 bytes / 4)."""
    if not text:
        return 0
    return -(-len(text.encode("utf-8")) // 4)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _receipt_hash(receipt: Dict) -> str:
    payload = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def restore_marker(fold_id: str) -> str:
    """The in-prompt marker a drill tool resolves to restore a folded segment."""
    return RESTORE_MARKER_TEMPLATE.format(fold_id=fold_id)


def find_restore_markers(prompt_text: str) -> List[str]:
    """The fold_ids whose restore markers appear in a prompt, in order."""
    return RESTORE_MARKER_RE.findall(prompt_text or "")


@dataclass(frozen=True)
class Turn:
    """One agent-session turn: role, content, and tool-result receipt ids."""

    role: str
    content: str
    receipts: Tuple[str, ...] = ()

    def render(self) -> str:
        """The deterministic in-history rendering (byte-stable by construction)."""
        head = f"[{self.role}]"
        if self.receipts:
            head += f" [receipts {','.join(self.receipts)}]"
        return f"{head} {self.content}"


@dataclass(frozen=True)
class CadencePolicy:
    """The declared cadence policy (charter rule: configurable, declared).

    A fold triggers when the unfolded tail reaches ``fold_every_k_turns``
    turns OR its depth exceeds ``max_depth_tokens``, whichever first. The
    most recent ``protected_tail_turns`` turns are never folded — the
    in-flight task's evidence stays verbatim (charter rule 4).
    """

    fold_every_k_turns: int = 12
    max_depth_tokens: int = 4096
    protected_tail_turns: int = 4
    gist_ratio: int = DEFAULT_GIST_RATIO
    gist_budget_tokens: int = DEFAULT_GIST_BUDGET_TOKENS

    def __post_init__(self) -> None:
        if self.fold_every_k_turns < 1:
            raise ValueError("fold_every_k_turns must be >= 1")
        if self.max_depth_tokens < 1:
            raise ValueError("max_depth_tokens must be >= 1")
        if self.protected_tail_turns < 1:
            raise ValueError("protected_tail_turns must be >= 1")
        if self.gist_ratio < 1:
            raise ValueError("gist_ratio must be >= 1")
        if self.gist_budget_tokens < 1:
            raise ValueError("gist_budget_tokens must be >= 1")


@dataclass(frozen=True)
class Fold:
    """One applied fold: the receipted gist block and its verbatim source."""

    fold_id: str
    session_id: str
    fold_seq: int
    start: int  # first folded turn index (inclusive)
    end: int  # one past the last folded turn index (exclusive)
    source_text: str
    gist_text: str
    block_text: str
    source_sha256: str
    gist_sha256: str
    source_tokens: int
    gist_tokens: int
    cadence_reason: str
    compactor: str
    escalations: int


class FoldLedger:
    """The append-only, hash-chained fold receipt ledger (the audit trail).

    Each receipt links to its predecessor's hash; ``audit_continuity``
    recomputes the full chain and the per-session fold sequence. A removed or
    mutated receipt — an audit gap — fails the check (charter: audit-gappable
    = fail).
    """

    def __init__(self) -> None:
        self._receipts: List[Dict] = []

    def append(self, receipt: Dict) -> Dict:
        """Validate, chain, and store one fold receipt; returns the stored copy."""
        missing = _RECEIPT_REQUIRED_KEYS - set(receipt)
        if missing:
            raise ValueError(f"fold receipt missing keys: {sorted(missing)!r}")
        if receipt["schema_version"] != FOLD_RECEIPT_SCHEMA:
            raise ValueError(f"fold receipt schema must be {FOLD_RECEIPT_SCHEMA!r}")
        if receipt["cadence_reason"] not in CADENCE_REASONS:
            raise ValueError(f"cadence reason must be one of {CADENCE_REASONS!r}")
        if receipt["compactor"] not in COMPACTOR_TIERS:
            raise ValueError(f"compactor must be one of {COMPACTOR_TIERS!r}")
        for key in ("source_sha256", "gist_sha256"):
            if not _SHA256_RE.match(str(receipt[key])):
                raise ValueError(f"{key} must be a lowercase sha256 hex digest")
        turn_range = receipt["source_turn_range"]
        if (
            not isinstance(turn_range, (list, tuple))
            or len(turn_range) != 2
            or not all(type(index) is int and index >= 0 for index in turn_range)
            or turn_range[0] > turn_range[1]
        ):
            raise ValueError("source_turn_range must be [first, last] turn indices")
        stored = dict(receipt)
        stored["source_turn_range"] = [int(turn_range[0]), int(turn_range[1])]
        stored["prev_receipt_sha256"] = (
            self._receipts[-1]["receipt_sha256"] if self._receipts else None
        )
        stored["receipt_sha256"] = _receipt_hash(stored)
        self._receipts.append(stored)
        return dict(stored)

    def get(self, fold_id: str) -> Optional[Dict]:
        for receipt in self._receipts:
            if receipt["fold_id"] == fold_id:
                return dict(receipt)
        return None

    def receipts(self, session_id: Optional[str] = None) -> List[Dict]:
        return [
            dict(receipt)
            for receipt in self._receipts
            if session_id is None or receipt["session_id"] == session_id
        ]

    def __len__(self) -> int:
        return len(self._receipts)

    def audit_continuity(self) -> bool:
        """Recompute the hash chain and per-session fold sequences.

        ``False`` on any gap, reordering, or mutation — an audit-gappable
        ledger fails.
        """
        previous = None
        sequences: Dict[str, List[int]] = {}
        for receipt in self._receipts:
            if receipt.get("prev_receipt_sha256") != previous:
                return False
            if _receipt_hash(receipt) != receipt.get("receipt_sha256"):
                return False
            previous = receipt.get("receipt_sha256")
            sequences.setdefault(receipt["session_id"], []).append(receipt["fold_seq"])
        for sequence in sequences.values():
            if sequence != list(range(1, len(sequence) + 1)):
                return False
        return True


def _canonical_statements(source: str) -> Optional[List[str]]:
    """Every canonical fact statement in ``source``, verbatim, in order.

    ``None`` when a line carries a canonical verb form but its sentence
    boundaries cannot be trusted — canonical completeness is then unprovable
    and the caller must decline (fail-closed), mirroring the M15 extractor's
    discipline. Lines are parsed independently so multi-line tool results are
    handled; unparseable lines WITHOUT a verb form carry no canonical fact
    and are skipped.
    """
    statements: List[str] = []
    for line in (source or "").splitlines():
        line = line.strip()
        if not line:
            continue
        spans = _sentence_spans(line)
        if spans is None:
            if any(form in line for form in CANONICAL_VERB_FORMS):
                return None
            continue
        for start, end in _canonical_statement_spans(line, spans):
            statements.append(line[start:end].strip())
    return statements


def extract_history_gist(text: str, max_len: int = 128) -> Optional[str]:
    """One deterministic extractive gist of a history turn; ``None`` declines.

    The M15 record path first: a single-paragraph turn compacts through
    :func:`extractive_compactor.extract_gist` (verbatim pass-through or the
    canonical-prefix gist, re-validated against the full v3 check set). A
    multi-line turn declines that path and is instead reduced to its
    canonical fact statements, verbatim, in source order — the gist ends at
    the turn's last canonical statement (terminal by construction). A turn
    with no provable canonical anchor declines; the caller's verbatim carry
    or metered escalation handles it.
    """
    gist = extract_gist(text, max_len=max_len)
    if gist is not None:
        return gist
    if not isinstance(text, str):
        return None
    source = text.strip()
    if not source:
        return None
    statements = _canonical_statements(source)
    if not statements:
        return None
    gist = " ".join(statements)
    if len(gist.split()) > max_len:
        return None
    # Fail-closed re-validation, independent of extraction: every canonical
    # statement verbatim, and the gist ends at the last one (terminal).
    if not gist.endswith(statements[-1]):
        return None
    for statement in statements:
        if statement not in gist:
            return None
    return gist


class _SessionState:
    def __init__(self) -> None:
        self.turns: List[Turn] = []
        self.folds: List[Fold] = []
        self.fold_boundary = 0  # turns[0:fold_boundary] are folded
        self.next_fold_seq = 1
        self.metrics = {
            "turns_ingested": 0,
            "folds_applied": 0,
            "folds_declined": 0,
            "folds_skipped_protected": 0,
            "escalations": 0,
            "tokens_folded_away": 0,
            "restoration_hits": 0,
        }


class HistoryFolder:
    """The M17 history gist-folding engine.

    ``escalator`` is the optional model tier: ``escalator(text, max_len) ->
    gist_text``. It is NEVER called on the extractive path; every call is
    metered on the fold's receipt. ``archive`` is the verbatim-segment store
    (the lattice-landing seam; an in-memory dict by default). ``ledger``
    defaults to a fresh :class:`FoldLedger`.
    """

    def __init__(
        self,
        cadence: Optional[CadencePolicy] = None,
        *,
        ledger: Optional[FoldLedger] = None,
        archive: Optional[MutableMapping[str, str]] = None,
        escalator: Optional[Callable[[str, int], str]] = None,
        token_counter: Callable[[str], int] = default_token_counter,
        max_turn_gist_words: int = 128,
    ) -> None:
        self._cadence = cadence or CadencePolicy()
        self._ledger = ledger if ledger is not None else FoldLedger()
        self._archive: MutableMapping[str, str] = archive if archive is not None else {}
        self._escalator = escalator
        self._token_counter = token_counter
        self._max_turn_gist_words = max(1, int(max_turn_gist_words))
        self._sessions: Dict[str, _SessionState] = {}
        self._lock = threading.RLock()

    @property
    def cadence(self) -> CadencePolicy:
        return self._cadence

    @property
    def ledger(self) -> FoldLedger:
        return self._ledger

    # ------------------------------------------------------------------
    # ingestion + cadence
    # ------------------------------------------------------------------
    def append_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        receipts: Iterable[str] = (),
    ) -> Optional[Dict]:
        """Ingest one turn; apply a fold when the cadence fires.

        Returns the fold receipt when a fold was applied, else ``None``
        (cadence not reached, everything still protected, or the fold
        declined fail-closed).
        """
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("session_id must be a non-empty string")
        if not isinstance(role, str) or not role:
            raise ValueError("role must be a non-empty string")
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        with self._lock:
            session = self._sessions.setdefault(session_id, _SessionState())
            session.turns.append(Turn(role=role, content=content, receipts=tuple(receipts)))
            session.metrics["turns_ingested"] += 1
            reason = self._cadence_reason(session)
            if reason is None:
                return None
            foldable_end = len(session.turns) - self._cadence.protected_tail_turns
            if foldable_end <= session.fold_boundary:
                # The cadence fired but everything unfolded is inside the
                # protected tail: the in-flight task's evidence stays verbatim.
                session.metrics["folds_skipped_protected"] += 1
                return None
            return self._apply_fold(session_id, session, foldable_end, reason)

    def ingest_turns(
        self, session_id: str, turns: List[Dict]
    ) -> List[Dict]:
        """Ingest a turn stream (dicts with role/content/receipts); the receipts of every applied fold."""
        receipts_out: List[Dict] = []
        for turn in turns:
            receipt = self.append_turn(
                session_id,
                turn["role"],
                turn["content"],
                tuple(turn.get("receipts") or ()),
            )
            if receipt is not None:
                receipts_out.append(receipt)
        return receipts_out

    def _cadence_reason(self, session: _SessionState) -> Optional[str]:
        """The cadence trigger, whichever fires first; ``None`` when neither has."""
        unfolded = session.turns[session.fold_boundary :]
        if len(unfolded) >= self._cadence.fold_every_k_turns:
            return CADENCE_TURN_INTERVAL
        depth = sum(self._token_counter(turn.render()) for turn in unfolded)
        if depth > self._cadence.max_depth_tokens:
            return CADENCE_DEPTH_TOKENS
        return None

    # ------------------------------------------------------------------
    # the fold
    # ------------------------------------------------------------------
    def _apply_fold(
        self, session_id: str, session: _SessionState, end: int, reason: str
    ) -> Optional[Dict]:
        start = session.fold_boundary
        segment = session.turns[start:end]
        source_text = "\n".join(turn.render() for turn in segment)
        source_sha = _sha256_text(source_text)
        source_tokens = self._token_counter(source_text)
        budget = min(
            max(source_tokens // self._cadence.gist_ratio, 1),
            self._cadence.gist_budget_tokens,
        )
        built = self._build_gist(segment, source_text, budget)
        if built is None:
            session.metrics["folds_declined"] += 1
            return None
        gist_text, escalations = built
        gist_tokens = self._token_counter(gist_text)
        compactor = COMPACTOR_EXTRACTIVE if escalations == 0 else COMPACTOR_MODEL
        fold_seq = session.next_fold_seq
        fold_id = f"{session_id}:fold-{fold_seq:04d}"
        header = _FOLD_BLOCK_HEADER.format(
            fold_id=fold_id, start=start, last=end - 1, sha=source_sha[:16]
        )
        block_text = f"{header}\n{gist_text}\n{restore_marker(fold_id)}"
        fold = Fold(
            fold_id=fold_id,
            session_id=session_id,
            fold_seq=fold_seq,
            start=start,
            end=end,
            source_text=source_text,
            gist_text=gist_text,
            block_text=block_text,
            source_sha256=source_sha,
            gist_sha256=_sha256_text(gist_text),
            source_tokens=source_tokens,
            gist_tokens=gist_tokens,
            cadence_reason=reason,
            compactor=compactor,
            escalations=escalations,
        )
        receipt = self._ledger.append(
            {
                "schema_version": FOLD_RECEIPT_SCHEMA,
                "fold_id": fold_id,
                "session_id": session_id,
                "fold_seq": fold_seq,
                "source_turn_range": [start, end - 1],
                "source_sha256": fold.source_sha256,
                "gist_sha256": fold.gist_sha256,
                "cadence_reason": reason,
                "compactor": compactor,
                "escalations": escalations,
                "source_tokens": source_tokens,
                "gist_tokens": gist_tokens,
                "tokens_folded_away": source_tokens - gist_tokens,
                "usage_source": (
                    USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE
                    if compactor == COMPACTOR_EXTRACTIVE
                    else USAGE_SOURCE_CONSUMER_ESCALATION
                ),
            }
        )
        # The verbatim segment lands in the archive (the lattice seam) only
        # after its receipt is durable: an un-receipted fold never applies.
        self._archive[fold_id] = source_text
        session.folds.append(fold)
        session.fold_boundary = end
        session.next_fold_seq += 1
        session.metrics["folds_applied"] += 1
        session.metrics["escalations"] += escalations
        session.metrics["tokens_folded_away"] += source_tokens - gist_tokens
        return receipt

    def _build_gist(
        self, segment: List[Turn], source_text: str, budget: int
    ) -> Optional[Tuple[str, int]]:
        """The extractive-first gist assembly; ``None`` declines (fail-closed).

        Returns ``(gist_text, escalations)``. Enforces the v3 contract on the
        assembled gist: every canonical fact statement of the source segment
        survives verbatim, and the gist ends at the segment's LAST canonical
        statement (terminal).
        """
        canonicals = _canonical_statements(source_text)
        if canonicals is None:
            # A canonical fact the parser cannot bound: extraction is
            # unprovable, so the fold declines rather than risk dropping it.
            return None
        escalations = 0
        pieces: List[Tuple[str, bool]] = []  # (text, droppable)
        for turn in segment:
            rendered = turn.render()
            gist = extract_history_gist(rendered, max_len=self._max_turn_gist_words)
            if gist is not None:
                droppable = not (_canonical_statements(rendered) or [])
                pieces.append((gist, droppable))
                continue
            if self._token_counter(rendered) <= budget:
                # No canonical anchor: the verbatim carry drops nothing, so
                # nothing can be lost (the M15 pass-through discipline).
                pieces.append((rendered, True))
                continue
            if self._escalator is None:
                return None
            gist = self._escalator(rendered, min(self._max_turn_gist_words, budget))
            escalations += 1
            if not isinstance(gist, str) or not gist.strip():
                return None
            pieces.append((gist.strip(), False))

        def assemble(keep_carries: bool) -> Optional[str]:
            selected = [text for text, droppable in pieces if keep_carries or not droppable]
            if canonicals:
                # Terminal: the gist ends at the segment's last canonical
                # statement — pieces after it are trailing non-canonical
                # turns, kept verbatim in the archive, not in the gist.
                last = canonicals[-1]
                cut = -1
                for index, text in enumerate(selected):
                    if last in text:
                        cut = index
                if cut < 0:
                    return None
                selected = selected[: cut + 1]
            gist_text = "\n".join(selected).strip()
            if not gist_text:
                return None
            if self._token_counter(gist_text) > budget:
                return None
            # Fail-closed assembly validation: every canonical statement of
            # the segment verbatim in the gist; the gist ends at the last.
            for statement in canonicals:
                if statement not in gist_text:
                    return None
            if canonicals and not gist_text.endswith(canonicals[-1]):
                return None
            return gist_text

        gist_text = assemble(keep_carries=True)
        if gist_text is None:
            # Over budget (or unassemblable): drop the non-canonical
            # carries — still extractive, still zero model calls.
            gist_text = assemble(keep_carries=False)
        if gist_text is None and self._escalator is not None:
            # Whole-segment escalation (metered): extraction within budget
            # failed, so the model tier gists the raw segment.
            gist_text = self._escalator(source_text, budget)
            escalations += 1
            if not isinstance(gist_text, str):
                return None
            gist_text = gist_text.strip()
            if not gist_text or self._token_counter(gist_text) > budget:
                return None
        if gist_text is None:
            return None
        return gist_text, escalations

    # ------------------------------------------------------------------
    # rendering (the KV-cache-stable prompt section)
    # ------------------------------------------------------------------
    def render_gist_prefix(self, session_id: str) -> str:
        """``[gist blocks in order]`` — byte-stable between fold events."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return ""
            return "\n".join(fold.block_text for fold in session.folds)

    def render(self, session_id: str) -> str:
        """The history section: ``[gist blocks in order][verbatim recent tail]``."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return ""
            parts = [fold.block_text for fold in session.folds]
            parts.extend(turn.render() for turn in session.turns[session.fold_boundary :])
            return "\n".join(parts)

    # ------------------------------------------------------------------
    # restoration (fail-closed)
    # ------------------------------------------------------------------
    def restore(self, fold_id: str) -> str:
        """The verbatim source segment for ``fold_id``.

        Fail-closed: a missing receipt, a missing archive entry, or a source
        sha mismatch raises :class:`FoldRestoreError` — a drill never serves
        un-receipted or unverifiable content.
        """
        with self._lock:
            receipt = self._ledger.get(fold_id)
            if receipt is None:
                raise FoldRestoreError(f"no fold receipt for {fold_id!r}")
            session = self._sessions.get(receipt["session_id"])
            archived = self._archive.get(fold_id)
            if archived is None:
                raise FoldRestoreError(f"no archived segment for {fold_id!r}")
            if _sha256_text(archived) != receipt["source_sha256"]:
                raise FoldRestoreError(f"archived segment sha mismatch for {fold_id!r}")
            if session is not None:
                session.metrics["restoration_hits"] += 1
            return archived

    # ------------------------------------------------------------------
    # metrics surface (the health-endpoint dict)
    # ------------------------------------------------------------------
    def metrics(self) -> Dict:
        """Per-session and total fold metrics, as a plain dict."""
        with self._lock:
            sessions: Dict[str, Dict] = {}
            totals = {
                "turns_ingested": 0,
                "folds_applied": 0,
                "folds_declined": 0,
                "folds_skipped_protected": 0,
                "escalations": 0,
                "tokens_folded_away": 0,
                "restoration_hits": 0,
            }
            for session_id, session in self._sessions.items():
                counters = dict(session.metrics)
                counters["gist_blocks"] = len(session.folds)
                counters["verbatim_tail_turns"] = len(session.turns) - session.fold_boundary
                sessions[session_id] = counters
                for key in totals:
                    totals[key] += counters[key]
            return {
                "schema_version": FOLD_METRICS_SCHEMA,
                "cadence": {
                    "fold_every_k_turns": self._cadence.fold_every_k_turns,
                    "max_depth_tokens": self._cadence.max_depth_tokens,
                    "protected_tail_turns": self._cadence.protected_tail_turns,
                    "gist_ratio": self._cadence.gist_ratio,
                    "gist_budget_tokens": self._cadence.gist_budget_tokens,
                },
                "sessions": sessions,
                "totals": totals,
            }
