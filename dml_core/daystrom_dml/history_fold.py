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

1. **Restore-guaranteed LOSSY gists (charter amendment 1, 2026-12-17).** A
   fold's truth guarantee is the RECEIPT-ARCHIVED VERBATIM SEGMENT (the
   restore path: hash-verified, fail-closed) — the gist is a pointer with a
   summary and is ALLOWED to be lossy. Gist blocks are built by the M15
   deterministic extractive tier (:mod:`daystrom_dml.extractive_compactor`)
   first — zero model calls on the fold path. Every canonical fact statement
   in the folded segment (the four enumerated v3 verb forms, list-valued
   forms included) survives in the gist character-for-character, and the
   gist ENDS at the segment's last canonical statement (terminal) — but the
   ABSENCE of canonical facts NEVER blocks a fold. Each fold is tagged with
   its gist tier (:data:`GIST_TIERS`):

   * ``canonical`` — canonical facts present, preserved verbatim + terminal;
   * ``compressed`` — extractive-compressed prose: non-canonical carries
     dropped aggressively to budget;
   * ``truncated`` — a segment with no budgetable extractable structure
     folds as a verbatim-prefix-truncated block (head + ellipsis marker; the
     fold block's restore marker is the receipt pointer).

   The optional model-tier escalator may still gist an oversized turn or
   whole segment when configured — metered per fold on the receipt — but
   truncation is the zero-call fallback, so a fold NEVER declines on prose
   shape. A decline now means the receipt/archive failed (fail-closed): no
   state change, the segment stays verbatim.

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

3a. **KV-block-aligned folds (M18 Track A, opt-in).** When the cadence
   policy declares ``kv_block_tokens`` (deployment-measured — e.g. 16, 32,
   or the swarm's 8,960; default ``None`` keeps the M17 text behavior
   byte-preserved), the prompt's block geometry becomes a fold constraint:

   * **Fold boundaries snap to block multiples from the prompt head.** The
     fold segment rounds to the largest complete-block boundary inside the
     cadence window: a fold event only covers whole KV blocks, so every
     block before the fold point stays byte-identical across the event (a
     fold invalidates only blocks from the fold point forward). A window
     with no complete block defers the fold to the next window — declared,
     metered as ``folds_deferred_kv_blocks``; never fold a partial block.
   * **The gist prefix ends exactly on a block boundary.** Each gist block
     is composed/padded so ``head + gist blocks`` ends at a block multiple;
     the verbatim tail therefore starts at a block boundary. The pad is a
     declared inert marker line (``[DML-FOLD-PAD ...]`` — dots only, no
     canonical verb forms, ignored semantically by the model) appended AFTER
     the restore marker, outside the gist's fact text; the receipt records
     the padding (``kv_pad_tokens`` / ``kv_pad_sha256``) and the gist sha
     stays over the unpadded gist. Restoration is unaffected: the restore
     path serves the receipt-archived verbatim segment regardless of block
     geometry.
   * **Declared arithmetic.** Alignment arithmetic uses the injected token
     counter on the exact emitted substrings: the pad solver measures the
     assembled prefix directly (exact under any counter); the segment snap
     measures the segment substring. The stable head enters as the declared
     ``kv_head_tokens`` (integrator-measured, must itself be block-aligned);
     the single newline seams (head/history, prefix/tail) are the declared
     additivity assumption an integration validates against the serving
     tokenizer. The pad solver requires a counter that is monotone with
     near-unit steps under pad-glyph appends (the declared default
     byte/4 counter and byte-exact counters qualify); a counter that steps
     over every block boundary raises — a misconfiguration, never a silent
     decline.

4. **Bounded gists.** A folded segment's gist payload compresses to a
   declared budget: ``min(source_tokens // gist_ratio, gist_budget_tokens)``
   (defaults: 1/8 of source or 512 tokens, whichever smaller). Over-budget
   assemblies first drop non-canonical verbatim carries (still extractive,
   zero-call), then may escalate the whole segment (metered); the truncated
   tier guarantees EVERY fold lands within budget and stays restorable.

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

#: Gist-tier tags (charter amendment 1): the decline taxonomy of the v3
#: contract ('unbounded canonical sentence' / 'no canonical fact' /
#: 'oversized turn without extractable gist') is RETIRED as decline reasons
#: and survives only as these tags on the receipt and the metrics surface.
GIST_TIER_CANONICAL = "canonical"
GIST_TIER_COMPRESSED = "compressed"
GIST_TIER_TRUNCATED = "truncated"
GIST_TIERS = (GIST_TIER_CANONICAL, GIST_TIER_COMPRESSED, GIST_TIER_TRUNCATED)

#: The ellipsis a truncated-tier gist ends with (amendment 1 rule 4: head +
#: ellipsis + receipt marker — the fold block's restore marker line follows
#: it). One word / one byte-counter token, so even a minimal budget fits it.
TRUNCATION_MARKER = "…"

#: Decline reasons (amendment 1): a decline now means the receipt/archive
#: failed, never the prose shape.
DECLINE_RECEIPT_FAILURE = "receipt_failure"
DECLINE_ARCHIVE_FAILURE = "archive_failure"
#: The retired v3 decline reasons, kept on the metrics surface as zero-valued
#: aliases for one version so the swarm's reasons.json parser doesn't break.
LEGACY_DECLINE_REASONS = (
    "unbounded canonical sentence",
    "oversized turn without extractable gist",
    "no canonical fact",
)
DECLINE_REASONS = (
    DECLINE_RECEIPT_FAILURE,
    DECLINE_ARCHIVE_FAILURE,
) + LEGACY_DECLINE_REASONS

#: Declared gist-size defaults: 1/8 of the source segment or 512 tokens,
#: whichever smaller (charter rule: bounded gists).
DEFAULT_GIST_RATIO = 8
DEFAULT_GIST_BUDGET_TOKENS = 512

#: The compact in-prompt restore marker every gist block carries; the drill
#: tool resolves it via :meth:`HistoryFolder.restore`.
RESTORE_MARKER_TEMPLATE = "[DML-FOLD-RESTORE {fold_id}]"
RESTORE_MARKER_RE = re.compile(r"\[DML-FOLD-RESTORE ([^\]\s]+)\]")

#: M18 Track A: the declared inert pad-marker line. The pad is dots only —
#: no canonical verb forms, no fact text — so the model ignores it
#: semantically and canonical extraction over a padded block is unchanged.
#: It is appended AFTER the restore marker, outside the gist's fact text.
KV_PAD_LINE_TEMPLATE = "[DML-FOLD-PAD {fill}]"
KV_PAD_GLYPH = "."
KV_PAD_LINE_RE = re.compile(r"\[DML-FOLD-PAD (?P<fill>[.]*)\]")
#: Pad-solver guards: a counter that cannot land on a block boundary within
#: these bounds violates the declared monotone-near-unit-step contract.
_KV_PAD_MAX_BUMPS = 8
_KV_PAD_MAX_FILL = 1 << 22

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
        "gist_tier",
        "escalations",
        "source_tokens",
        "gist_tokens",
        "tokens_folded_away",
        "usage_source",
        "kv_block_tokens",
        "kv_pad_tokens",
        "kv_pad_sha256",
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

    M18 Track A: ``kv_block_tokens`` declares the deployment's KV block
    size (measured at integration; ``None`` keeps the M17 text behavior
    byte-preserved). When set, fold segments snap to complete-block
    boundaries and gist blocks pad so ``head + gist prefix`` ends on a
    block multiple. ``kv_head_tokens`` is the integrator-measured token
    length of the stable head (system + tools) upstream of the history
    section; it must itself be block-aligned.
    """

    fold_every_k_turns: int = 12
    max_depth_tokens: int = 4096
    protected_tail_turns: int = 4
    gist_ratio: int = DEFAULT_GIST_RATIO
    gist_budget_tokens: int = DEFAULT_GIST_BUDGET_TOKENS
    kv_block_tokens: Optional[int] = None
    kv_head_tokens: int = 0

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
        if self.kv_block_tokens is not None:
            if type(self.kv_block_tokens) is not int or self.kv_block_tokens < 1:
                raise ValueError("kv_block_tokens must be None or an int >= 1")
            if type(self.kv_head_tokens) is not int or self.kv_head_tokens < 0:
                raise ValueError("kv_head_tokens must be an int >= 0")
            if self.kv_head_tokens % self.kv_block_tokens != 0:
                # The stable head must end on a block boundary (the
                # integrator pads/aligns it), else no history fold point
                # can ever land on a block multiple from the prompt head.
                raise ValueError("kv_head_tokens must be a multiple of kv_block_tokens")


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
    gist_tier: str
    escalations: int
    kv_pad_tokens: int = 0
    kv_pad_sha256: Optional[str] = None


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
        if receipt["gist_tier"] not in GIST_TIERS:
            raise ValueError(f"gist_tier must be one of {GIST_TIERS!r}")
        for key in ("source_sha256", "gist_sha256"):
            if not _SHA256_RE.match(str(receipt[key])):
                raise ValueError(f"{key} must be a lowercase sha256 hex digest")
        # M18 Track A padding record: the pad is declared and auditable.
        kv_block_tokens = receipt["kv_block_tokens"]
        if kv_block_tokens is not None and (
            type(kv_block_tokens) is not int or kv_block_tokens < 1
        ):
            raise ValueError("kv_block_tokens must be null or an int >= 1")
        pad_tokens = receipt["kv_pad_tokens"]
        if type(pad_tokens) is not int or pad_tokens < 0:
            raise ValueError("kv_pad_tokens must be an int >= 0")
        pad_sha = receipt["kv_pad_sha256"]
        if pad_sha is not None and not _SHA256_RE.match(str(pad_sha)):
            raise ValueError("kv_pad_sha256 must be null or a lowercase sha256 hex digest")
        if (pad_tokens == 0) != (pad_sha is None):
            raise ValueError("kv_pad_sha256 is recorded iff padding was applied")
        if kv_block_tokens is None and pad_tokens != 0:
            raise ValueError("padding requires kv_block_tokens alignment")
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
    and the caller falls back to the lossy tiers (amendment 1: the
    receipt-archived verbatim segment is the truth guarantee, so an
    unbounded canonical sentence is a gist-tier tag, never a fold decline).
    Lines are parsed independently so multi-line tool results are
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
    with no provable canonical anchor declines HERE, but per amendment 1 that
    never declines the FOLD: the caller's verbatim carry or truncated tier
    handles it (the receipt-archived verbatim segment is the truth guarantee).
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
            "folds_deferred_kv_blocks": 0,
            "escalations": 0,
            "tokens_folded_away": 0,
            "restoration_hits": 0,
        }
        self.gist_tiers = {tier: 0 for tier in GIST_TIERS}
        self.decline_reasons = {reason: 0 for reason in DECLINE_REASONS}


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
        declined fail-closed on a receipt/archive failure — amendment 1:
        prose shape is never a decline reason).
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
            if self._cadence.kv_block_tokens is not None:
                aligned_end = self._aligned_fold_end(session, foldable_end)
                if aligned_end <= session.fold_boundary:
                    # M18: the cadence window holds no complete KV block —
                    # never fold a partial block; the too-small segment
                    # waits for the next window (declared, metered).
                    session.metrics["folds_deferred_kv_blocks"] += 1
                    return None
                foldable_end = aligned_end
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
    def _aligned_fold_end(self, session: _SessionState, foldable_end: int) -> int:
        """The largest turn boundary inside the cadence window whose segment
        covers complete KV blocks only (M18 Track A rule a).

        The verbatim tail starts at a block boundary (the pad invariant), so
        a segment of ``turns[fold_boundary:e]`` covers whole blocks iff its
        rendered token length — measured on the exact emitted substring — is
        a multiple of ``kv_block_tokens``. The emitted substring includes
        the ``"\\n"`` separator between the gist prefix and the tail when a
        prefix exists: the pad ends the prefix exactly on a boundary, so the
        separator is the first byte of the tail's first block. Returns
        ``session.fold_boundary`` when the window holds no complete block
        (the caller defers the fold).
        """
        block = self._cadence.kv_block_tokens
        assert block is not None  # the caller only aligns when configured
        start = session.fold_boundary
        best = start
        text = "\n" if session.folds else ""
        for end in range(start + 1, foldable_end + 1):
            rendered = session.turns[end - 1].render()
            text = text + rendered if end == start + 1 else text + "\n" + rendered
            if self._token_counter(text) % block == 0:
                best = end
        return best

    def _pad_block_to_boundary(
        self, session: _SessionState, core_text: str
    ) -> Tuple[str, int, Optional[str]]:
        """Pad a gist block so ``head + gist prefix`` ends on a block boundary
        (M18 Track A rule b).

        Returns ``(block_text, pad_tokens, pad_sha256)``. The pad is the
        declared inert marker line (:data:`KV_PAD_LINE_TEMPLATE`) appended
        after the restore marker — outside the gist's fact text. The solver
        measures the exact assembled prefix with the injected token counter
        and binary-searches the pad fill; a counter that steps over every
        block boundary (violating the declared monotone near-unit-step
        contract) raises — a misconfiguration, never a silent decline.
        """
        block = self._cadence.kv_block_tokens
        assert block is not None  # the caller only pads when configured
        head = self._cadence.kv_head_tokens

        def pad_line(fill_len: int) -> str:
            return KV_PAD_LINE_TEMPLATE.format(fill=KV_PAD_GLYPH * fill_len)

        def measure(fill_len: Optional[int]) -> int:
            parts = [fold.block_text for fold in session.folds]
            parts.append(core_text if fill_len is None else core_text + "\n" + pad_line(fill_len))
            return head + self._token_counter("\n".join(parts))

        base_total = measure(None)
        target = -(-base_total // block) * block
        if target == base_total:
            return core_text, 0, None
        for _ in range(_KV_PAD_MAX_BUMPS):
            lo, hi = 0, 1
            while measure(hi) < target:
                hi *= 2
                if hi > _KV_PAD_MAX_FILL:
                    raise ValueError(
                        "kv pad solver did not converge: the token counter must be "
                        "monotone with near-unit steps under pad-glyph appends"
                    )
            while lo < hi:
                mid = (lo + hi) // 2
                if measure(mid) >= target:
                    hi = mid
                else:
                    lo = mid + 1
            if measure(lo) == target:
                line = pad_line(lo)
                return f"{core_text}\n{line}", target - base_total, _sha256_text(line)
            # The counter stepped over this boundary: aim one block later.
            target += block
        raise ValueError(
            "kv pad solver did not converge: the token counter must be "
            "monotone with near-unit steps under pad-glyph appends"
        )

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
        gist_text, escalations, gist_tier = built
        gist_tokens = self._token_counter(gist_text)
        compactor = COMPACTOR_EXTRACTIVE if escalations == 0 else COMPACTOR_MODEL
        fold_seq = session.next_fold_seq
        fold_id = f"{session_id}:fold-{fold_seq:04d}"
        header = _FOLD_BLOCK_HEADER.format(
            fold_id=fold_id, start=start, last=end - 1, sha=source_sha[:16]
        )
        block_text = f"{header}\n{gist_text}\n{restore_marker(fold_id)}"
        pad_tokens, pad_sha = 0, None
        if self._cadence.kv_block_tokens is not None:
            block_text, pad_tokens, pad_sha = self._pad_block_to_boundary(session, block_text)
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
            gist_tier=gist_tier,
            escalations=escalations,
            kv_pad_tokens=pad_tokens,
            kv_pad_sha256=pad_sha,
        )
        try:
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
                    "gist_tier": gist_tier,
                    "escalations": escalations,
                    "source_tokens": source_tokens,
                    "gist_tokens": gist_tokens,
                    "tokens_folded_away": source_tokens - gist_tokens,
                    "usage_source": (
                        USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE
                        if compactor == COMPACTOR_EXTRACTIVE
                        else USAGE_SOURCE_CONSUMER_ESCALATION
                    ),
                    "kv_block_tokens": self._cadence.kv_block_tokens,
                    "kv_pad_tokens": pad_tokens,
                    "kv_pad_sha256": pad_sha,
                }
            )
        except Exception:
            # Amendment 1: a decline now means the receipt/archive failed,
            # never the prose shape. No receipt is durable -> no state
            # change; the segment stays verbatim (fail-closed).
            session.metrics["folds_declined"] += 1
            session.decline_reasons[DECLINE_RECEIPT_FAILURE] += 1
            return None
        # The verbatim segment lands in the archive (the lattice seam) only
        # after its receipt is durable: an un-receipted fold never applies.
        try:
            self._archive[fold_id] = source_text
        except Exception:
            # The receipt is durable but the archive write failed: the fold
            # does not apply (the segment stays verbatim) and a drill on the
            # receipted fold_id fails closed on the missing archive entry.
            # The receipt consumed fold_seq, so advance it to keep the
            # per-session receipt chain contiguous (audit-gappable = fail).
            session.next_fold_seq += 1
            session.metrics["folds_declined"] += 1
            session.decline_reasons[DECLINE_ARCHIVE_FAILURE] += 1
            return None
        session.folds.append(fold)
        session.fold_boundary = end
        session.next_fold_seq += 1
        session.metrics["folds_applied"] += 1
        session.metrics["escalations"] += escalations
        session.metrics["tokens_folded_away"] += source_tokens - gist_tokens
        session.gist_tiers[gist_tier] += 1
        return receipt

    def _truncate_to_budget(self, text: str, budget: int) -> str:
        """The longest verbatim prefix of ``text`` that, plus the truncation
        ellipsis, fits ``budget`` (amendment 1 rule 4: head + ellipsis; the
        fold block's restore marker completes the receipt pointer).

        Deterministic under the injected token counter, so the gist block
        stays byte-stable between fold events.
        """
        marker = "\n" + TRUNCATION_MARKER
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._token_counter(text[:mid] + marker) <= budget:
                lo = mid
            else:
                hi = mid - 1
        head = text[:lo].rstrip()
        if not head:
            # A budget too small for any head: the gist is the bare ellipsis,
            # a pure pointer to the receipted archive.
            return TRUNCATION_MARKER
        return f"{head}{marker}"

    def _build_gist(
        self, segment: List[Turn], source_text: str, budget: int
    ) -> Tuple[str, int, str]:
        """The lossy-but-restorable gist assembly (charter amendment 1).

        Returns ``(gist_text, escalations, gist_tier)`` — NEVER declines on
        prose shape: a fold declines only when the receipt/archive fails
        (the caller). When the segment carries canonical fact statements the
        gist keeps them verbatim and ends at the last one (terminal); the
        ABSENCE of canonical facts never blocks the fold — non-canonical
        carries drop aggressively to budget (``compressed``), and a segment
        with no budgetable extractable structure folds as a
        verbatim-prefix-truncated block (``truncated``).
        """
        canonicals = _canonical_statements(source_text)
        if canonicals is None:
            # 'Unbounded canonical sentence' (the swarm's top decline reason,
            # x2449): canonical completeness is unprovable, so the lossy
            # tiers handle the segment; the archived verbatim segment is the
            # truth guarantee.
            canonicals = []
        escalations = 0
        pieces: List[Tuple[str, bool, str]] = []  # (text, droppable, kind)
        for turn in segment:
            rendered = turn.render()
            gist = extract_history_gist(rendered, max_len=self._max_turn_gist_words)
            if gist is not None:
                droppable = not (_canonical_statements(rendered) or [])
                pieces.append((gist, droppable, "extract"))
                continue
            if self._token_counter(rendered) <= budget:
                # No canonical anchor: the verbatim carry drops nothing, so
                # nothing can be lost (the M15 pass-through discipline).
                pieces.append((rendered, True, "carry"))
                continue
            if self._escalator is not None:
                escalated = self._escalator(rendered, min(self._max_turn_gist_words, budget))
                escalations += 1  # every model-tier call is metered
                if isinstance(escalated, str) and escalated.strip():
                    pieces.append((escalated.strip(), False, "escalated"))
                    continue
            # 'Oversized turn without extractable gist' (x107 on the swarm):
            # a verbatim-prefix-truncated carry — lossy, within budget,
            # restorable. Droppable like any non-canonical carry when the
            # budget bites.
            pieces.append((self._truncate_to_budget(rendered, budget), True, "truncated"))

        def assemble(keep_carries: bool) -> Optional[Tuple[str, List[Tuple[str, bool, str]]]]:
            selected = [piece for piece in pieces if keep_carries or not piece[1]]
            if canonicals:
                # Terminal: the gist ends at the segment's last canonical
                # statement — pieces after it are trailing non-canonical
                # turns, kept verbatim in the archive, not in the gist.
                last = canonicals[-1]
                cut = -1
                for index, (text, _, _) in enumerate(selected):
                    if last in text:
                        cut = index
                if cut < 0:
                    return None
                selected = selected[: cut + 1]
            gist_text = "\n".join(text for text, _, _ in selected).strip()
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
            return gist_text, selected

        assembled = assemble(keep_carries=True)
        if assembled is None:
            # Over budget (or unassemblable): drop the non-canonical
            # carries — still extractive, still zero model calls (amendment
            # 1 rule 3).
            assembled = assemble(keep_carries=False)
        if assembled is None and self._escalator is not None:
            # Whole-segment escalation (metered): extraction within budget
            # failed, so the model tier gists the raw segment.
            gist_text = self._escalator(source_text, budget)
            escalations += 1
            if isinstance(gist_text, str):
                gist_text = gist_text.strip()
                if gist_text and self._token_counter(gist_text) <= budget:
                    return gist_text, escalations, self._classify_gist(
                        gist_text, canonicals, truncated=False
                    )
        if assembled is not None:
            gist_text, used = assembled
            truncated = any(kind == "truncated" for _, _, kind in used)
            return gist_text, escalations, self._classify_gist(
                gist_text, canonicals, truncated=truncated
            )
        # No budgetable extractable structure at all (amendment 1 rule 4):
        # the gist is the source's verbatim prefix truncated to budget —
        # always within budget, always restorable.
        return (
            self._truncate_to_budget(source_text, budget),
            escalations,
            GIST_TIER_TRUNCATED,
        )

    @staticmethod
    def _classify_gist(gist_text: str, canonicals: List[str], *, truncated: bool) -> str:
        """The gist-tier tag for the receipt/metrics (amendment 1 rule 3)."""
        if truncated or gist_text.rstrip().endswith(TRUNCATION_MARKER):
            return GIST_TIER_TRUNCATED
        if (
            canonicals
            and all(statement in gist_text for statement in canonicals)
            and gist_text.endswith(canonicals[-1])
        ):
            return GIST_TIER_CANONICAL
        return GIST_TIER_COMPRESSED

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
        """Per-session and total fold metrics, as a plain dict.

        Amendment 1: per-session counters carry ``gist_tiers`` (the new
        taxonomy: ``canonical`` / ``compressed`` / ``truncated``) and
        ``decline_reasons`` — only ``receipt_failure`` / ``archive_failure``
        can increment; the retired v3 decline reasons stay as zero-valued
        aliases for one version so the swarm's reasons.json parser doesn't
        break.
        """
        with self._lock:
            sessions: Dict[str, Dict] = {}
            flat_totals = {
                "turns_ingested": 0,
                "folds_applied": 0,
                "folds_declined": 0,
                "folds_skipped_protected": 0,
                "folds_deferred_kv_blocks": 0,
                "escalations": 0,
                "tokens_folded_away": 0,
                "restoration_hits": 0,
            }
            tier_totals = {tier: 0 for tier in GIST_TIERS}
            reason_totals = {reason: 0 for reason in DECLINE_REASONS}
            for session_id, session in self._sessions.items():
                counters = dict(session.metrics)
                counters["gist_tiers"] = dict(session.gist_tiers)
                counters["decline_reasons"] = dict(session.decline_reasons)
                counters["gist_blocks"] = len(session.folds)
                counters["verbatim_tail_turns"] = len(session.turns) - session.fold_boundary
                sessions[session_id] = counters
                for key in flat_totals:
                    flat_totals[key] += counters[key]
                for tier in tier_totals:
                    tier_totals[tier] += session.gist_tiers[tier]
                for reason in reason_totals:
                    reason_totals[reason] += session.decline_reasons[reason]
            totals: Dict[str, object] = dict(flat_totals)
            totals["gist_tiers"] = tier_totals
            totals["decline_reasons"] = reason_totals
            return {
                "schema_version": FOLD_METRICS_SCHEMA,
                "cadence": {
                    "fold_every_k_turns": self._cadence.fold_every_k_turns,
                    "max_depth_tokens": self._cadence.max_depth_tokens,
                    "protected_tail_turns": self._cadence.protected_tail_turns,
                    "gist_ratio": self._cadence.gist_ratio,
                    "gist_budget_tokens": self._cadence.gist_budget_tokens,
                    "kv_block_tokens": self._cadence.kv_block_tokens,
                    "kv_head_tokens": self._cadence.kv_head_tokens,
                },
                "sessions": sessions,
                "totals": totals,
            }
