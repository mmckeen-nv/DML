"""Summarisation helpers for the Daystrom Memory Lattice."""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

from .extractive_compactor import (
    COMPACTOR_EXTRACTIVE,
    COMPACTOR_MODEL,
    COMPACTOR_TIER,
    EXTRACTOR_IDENTITY,
    USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE,
    extract_gist,
)
from .gpt_runner import GPTRunner

LOGGER = logging.getLogger(__name__)


class Summarizer:
    """Simple interface used by the memory store."""

    def summarize(self, text: str, max_len: int = 128) -> str:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class LLMSummarizer(Summarizer):
    """Summarise text using the configured :class:`GPTRunner`."""

    runner: GPTRunner

    def summarize(self, text: str, max_len: int = 128) -> str:
        if not text:
            return ""
        return self.runner.summarize(text, max_len=max_len)


class DummySummarizer(Summarizer):
    """Fallback summariser that performs a light-weight truncation."""

    def summarize(self, text: str, max_len: int = 128) -> str:
        if not text:
            return ""
        if len(text) <= max_len:
            return text
        LOGGER.debug("DummySummarizer truncating text to %d chars", max_len)
        return text[: max_len - 3] + "..."


class ExtractiveFirstSummarizer(Summarizer):
    """M15 Track A: extractive-first compaction with fail-closed model escalation.

    Every call first attempts the deterministic extractive tier
    (:func:`daystrom_dml.extractive_compactor.extract_gist`). A record whose
    extraction passes the full canonical-admissibility check set compacts
    with ZERO model calls: the inner summarizer is never invoked, the call is
    attributed ``compactor=extractive``, and its usage is the true zero
    (``input_tokens``/``output_tokens`` 0, usage source
    ``deterministic-extractive``) — no station round-trip, no fabricated
    consumer row. A record the extractor declines escalates to the inner
    (model) summarizer — the v3 station template in the declared gate
    configuration — attributed ``compactor=model`` with the inner's own
    consumer-reported usage.

    ``last_compactor``/``last_usage`` describe only the latest attempt and
    are reset before it, so an exception can never expose a prior call's
    attribution (the M12 reset-before-dispatch discipline).
    """

    def __init__(self, inner: Summarizer) -> None:
        if not isinstance(inner, Summarizer):
            raise TypeError("the extractive-first tier wraps a Summarizer")
        self._inner = inner
        self._last_compactor: str | None = None
        self._last_usage: dict | None = None

    @property
    def inner(self) -> Summarizer:
        """The escalation-tier summarizer (the model path)."""
        return self._inner

    @property
    def last_compactor(self) -> str | None:
        """``extractive`` or ``model`` for the latest attempt; None before any."""
        return self._last_compactor

    @property
    def last_usage(self) -> dict | None:
        return copy.deepcopy(self._last_usage)

    @property
    def last_usage_source(self) -> str | None:
        """The usage provenance of the latest attempt (metering attribution)."""
        if self._last_compactor == COMPACTOR_EXTRACTIVE:
            return USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE
        if self._last_compactor == COMPACTOR_MODEL and self._last_usage is not None:
            return "consumer"
        return None

    @property
    def identity(self) -> dict:
        """The summarizer identity, augmented with the compactor tier.

        The inner identity is preserved verbatim; the ``compactor`` block
        names the extractive tier, the extractor, the admissibility check set,
        and records the ESCALATION template (the inner identity's pinned
        ``prompt_template_sha256`` — v3 in the declared configuration).
        """
        inner_identity = getattr(self._inner, "identity", None)
        compactor = {
            "tier": COMPACTOR_TIER,
            "extractor": EXTRACTOR_IDENTITY,
            "validation": "canonical-admissibility-v1 (verbatim + terminal + no-new-facts + single paragraph)",
            "escalation": COMPACTOR_MODEL,
            "escalation_template_sha256": (
                inner_identity.get("prompt_template_sha256")
                if isinstance(inner_identity, dict) else None
            ),
            "escalation_transport": (
                inner_identity.get("transport")
                if isinstance(inner_identity, dict) else None
            ),
        }
        if isinstance(inner_identity, dict):
            identity = copy.deepcopy(inner_identity)
            identity["compactor"] = compactor
            return identity
        return {"compactor": compactor}

    def summarize(self, text: str, max_len: int = 128) -> str:
        # Reset before the attempt: an exception never exposes a prior call's
        # usage or tier attribution.
        self._last_compactor = None
        self._last_usage = None
        gist = extract_gist(text, max_len=max_len)
        if gist is not None:
            self._last_compactor = COMPACTOR_EXTRACTIVE
            # The true zero: deterministic extraction dispatches no model
            # call. This is not a consumer report and never masquerades as
            # one — the usage source says so.
            self._last_usage = {"input_tokens": 0, "output_tokens": 0}
            return gist
        # Fail-closed escalation: extraction declined, the model tier runs.
        self._last_compactor = COMPACTOR_MODEL
        result = self._inner.summarize(text, max_len=max_len)
        usage = getattr(self._inner, "last_usage", None)
        if usage is None:
            runner = getattr(self._inner, "runner", None)
            usage = getattr(runner, "last_usage", None)
        self._last_usage = copy.deepcopy(usage) if isinstance(usage, dict) else None
        return result

    def __getattr__(self, name: str):
        # Forward anything not overridden (e.g. ``runner``) to the
        # escalation-tier summarizer, so existing attribution reads
        # (``summarizer.runner.last_usage``) keep working through the tier.
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)
