"""Policy router for adaptive DML settings per task/phase."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

from .agent_schema import MemoryPhase
from . import utils

LOGGER = logging.getLogger(__name__)


class TaskType(Enum):
    """Task types for routing decisions."""
    DEVSOPS = "devops"
    CODING = "coding"
    RESEARCH = "research"
    CHAT = "chat"
    OTHER = "other"


@dataclass
class SettingsOverride:
    """Override settings for a specific step."""
    similarity_threshold: Optional[float] = None
    top_k: Optional[int] = None
    token_budget: Optional[int] = None
    semantic_pct: Optional[float] = None
    literal_pct: Optional[float] = None
    free_pct: Optional[float] = None
    recency_weight: Optional[float] = None
    commitment_threshold: Optional[float] = None
    allowed_kinds: Optional[List[str]] = None


@dataclass
class RouterDecision:
    """Decision made by the router."""
    task_type: TaskType
    phase: MemoryPhase
    selected_profile: str
    overrides: SettingsOverride
    reasons: List[str]


class PolicyRouter:
    """Routes task state to appropriate DML settings."""

    # Default profiles for each task type
    PROFILES = {
        TaskType.DEVSOPS.value: {
            "similarity_threshold": 0.4,
            "top_k": 6,
            "token_budget": 400,
            "semantic_pct": 0.6,
            "literal_pct": 0.4,
            "free_pct": 0.0,
            "recency_weight": 0.7,
            "commitment_threshold": 0.8,
            "allowed_kinds": ["observation", "action", "plan"],
        },
        TaskType.CODING.value: {
            "similarity_threshold": 0.35,
            "top_k": 10,
            "token_budget": 500,
            "semantic_pct": 0.5,
            "literal_pct": 0.3,
            "free_pct": 0.2,
            "recency_weight": 0.6,
            "commitment_threshold": 0.75,
            "allowed_kinds": ["action", "observation", "plan", "artifact_ref"],
        },
        TaskType.RESEARCH.value: {
            "similarity_threshold": 0.5,
            "top_k": 10,
            "token_budget": 600,
            "semantic_pct": 0.7,
            "literal_pct": 0.2,
            "free_pct": 0.1,
            "recency_weight": 0.4,
            "commitment_threshold": 0.7,
            "allowed_kinds": ["observation", "plan", "note"],
        },
        TaskType.CHAT.value: {
            "similarity_threshold": 0.3,
            "top_k": 4,
            "token_budget": 300,
            "semantic_pct": 0.6,
            "literal_pct": 0.4,
            "free_pct": 0.0,
            "recency_weight": 0.5,
            "commitment_threshold": 0.5,
            "allowed_kinds": ["note", "plan"],
        },
        # Explicit generic agent profile for tasks with no recognizable
        # signal. Unknown tasks land here instead of silently degrading to
        # chat-only recall (which hides action/observation memories).
        TaskType.OTHER.value: {
            "similarity_threshold": 0.35,
            "top_k": 6,
            "token_budget": 400,
            "semantic_pct": 0.6,
            "literal_pct": 0.3,
            "free_pct": 0.1,
            "recency_weight": 0.5,
            "commitment_threshold": 0.75,
            "allowed_kinds": ["action", "observation", "plan", "note", "error"],
        },
    }

    # Keyword signals for text-based task-type detection. Checked in order;
    # the first type with a hit wins.
    TEXT_TASK_KEYWORDS = {
        TaskType.DEVSOPS.value: (
            "docker", "kubectl", "k8s", "kubernetes", "ssh", "deploy",
            "deployment", "container", "helm", "terraform", "ansible",
            "server", "production", "nginx", "ci/cd", "pipeline",
        ),
        TaskType.CODING.value: (
            "code", "coding", "function", "def ", "class ", "bug",
            "fix", "refactor", "git", "commit", "unit test", "pytest",
            "python", "compile", "implement", "debug the code",
        ),
        TaskType.RESEARCH.value: (
            "research", "summarize", "summary", "paper", "literature",
            "compare", "survey", "investigate", "study", "search for",
        ),
        TaskType.CHAT.value: (
            "chat", "how are you", "hello", "hi there",
        ),
    }

    # Phase modifiers
    PHASE_MODIFIERS = {
        MemoryPhase.PLAN: {
            "similarity_threshold": 0.25,  # Lower for exploration
            "top_k": 12,  # More context for planning
            "recency_weight": 0.3,
        },
        MemoryPhase.BUILD: {
            "similarity_threshold": 0.4,
            "top_k": 8,
            "recency_weight": 0.5,
        },
        MemoryPhase.EXECUTE: {
            "similarity_threshold": 0.5,
            "top_k": 6,
            "recency_weight": 0.8,  # Recent actions important
            "allowed_kinds": ["action", "observation", "error"],
        },
        MemoryPhase.DEBUG: {
            "similarity_threshold": 0.6,  # High precision needed
            "top_k": 4,
            "recency_weight": 0.9,
            "allowed_kinds": ["error", "observation", "action"],
        },
        MemoryPhase.REFLECT: {
            "similarity_threshold": 0.35,
            "top_k": 8,
            "recency_weight": 0.4,
            "allowed_kinds": ["plan", "observation", "note"],
        },
    }

    def __init__(
        self,
        enabled: bool = False,
        profile: Optional[str] = None,
        log_level: str = "info",
    ):
        """
        Initialize policy router.

        Args:
            enabled: Whether router is enabled.
            profile: Force a specific profile (for debugging).
            log_level: Logging level.
        """
        self.enabled = enabled
        self.forced_profile = profile
        self.log_level = log_level
        self.decision_log: List[Dict[str, Any]] = []

    def detect_task_type_from_text(self, task_text: str) -> Optional[TaskType]:
        """
        Infer task type from free-form task text using keyword signals.

        Returns None when no signal matches; callers should fall back to the
        explicit generic agent profile (TaskType.OTHER) rather than chat.
        """
        if not task_text:
            return None
        normalized = task_text.lower()
        for type_name, keywords in self.TEXT_TASK_KEYWORDS.items():
            if any(keyword in normalized for keyword in keywords):
                return TaskType(type_name)
        return None

    @staticmethod
    def _normalize_phase(phase: Optional[Any]) -> Optional[MemoryPhase]:
        """Accept MemoryPhase members or phase value strings; None otherwise."""
        if phase is None:
            return None
        if isinstance(phase, MemoryPhase):
            return phase
        try:
            return MemoryPhase(str(phase).lower())
        except ValueError:
            return None

    def detect_task_type(self, meta: Optional[Dict] = None) -> TaskType:
        """
        Infer task type from context.

        Args:
            meta: Optional metadata with hints.

        Returns:
            Detected task type.
        """
        if not meta:
            return TaskType.OTHER

        # Check for tool hints
        tools = meta.get("tools", [])
        tools_lower = [t.lower() for t in tools]

        if "ssh" in tools_lower or "docker" in tools_lower or "kubectl" in tools_lower or "k8s" in tools_lower:
            return TaskType.DEVSOPS
        elif "git" in tools_lower or "python" in tools_lower or "code" in tools_lower:
            return TaskType.CODING
        elif "research" in tools_lower or "study" in tools_lower or "search" in tools_lower:
            return TaskType.RESEARCH
        else:
            return TaskType.CHAT

    def decide(
        self,
        meta: Optional[Dict] = None,
        phase: Optional[MemoryPhase] = None,
        token_pressure: float = 0.5,
        stuckness: int = 0,
        recency_need: bool = False,
    ) -> Optional[RouterDecision]:
        """
        Make routing decision for current state.

        Args:
            meta: Context metadata.
            phase: Current phase.
            token_pressure: How full context is (0-1).
            stuckness: Number of repeated similar actions.
            recency_need: Whether recent info is critical.

        Returns:
            RouterDecision or None if router disabled.
        """
        if not self.enabled:
            return None

        # Detect task type
        task_type = self.detect_task_type(meta)

        # Get base profile
        profile_name = self.forced_profile or task_type.value
        if profile_name not in self.PROFILES:
            LOGGER.warning(f"Unknown profile {profile_name}, using {task_type.value}")
            profile_name = task_type.value

        base_profile = self.PROFILES[profile_name].copy()

        # Apply phase modifiers
        if phase:
            if phase in self.PHASE_MODIFIERS:
                modifier = self.PHASE_MODIFIERS[phase]
                base_profile.update(modifier)

        # Apply state-based adjustments
        reasons = [f"Task: {task_type.value}"]

        if stuckness > 0:
            base_profile["similarity_threshold"] = min(0.7, base_profile["similarity_threshold"] + 0.1)
            reasons.append(f"Stuckness detected: {stuckness}")

        if token_pressure > 0.8:
            base_profile["top_k"] = max(3, base_profile["top_k"] - 2)
            base_profile["token_budget"] = max(200, int(base_profile["token_budget"] * 0.8))
            reasons.append("High token pressure")

        if recency_need:
            base_profile["recency_weight"] = min(1.0, base_profile["recency_weight"] + 0.2)
            reasons.append("Recency needed")

        # Extract overrides
        overrides = SettingsOverride(
            similarity_threshold=base_profile.get("similarity_threshold"),
            top_k=base_profile.get("top_k"),
            token_budget=base_profile.get("token_budget"),
            semantic_pct=base_profile.get("semantic_pct"),
            literal_pct=base_profile.get("literal_pct"),
            free_pct=base_profile.get("free_pct"),
            recency_weight=base_profile.get("recency_weight"),
            commitment_threshold=base_profile.get("commitment_threshold"),
            allowed_kinds=base_profile.get("allowed_kinds"),
        )

        # Log decision
        if self.log_level in ["debug", "info"]:
            LOGGER.info(
                f"Router decision: {task_type.value}/{phase.value if phase else 'N/A'} "
                f"profile={profile_name} reasons={reasons}"
            )

        return RouterDecision(
            task_type=task_type,
            phase=phase or MemoryPhase.EXECUTE,
            selected_profile=profile_name,
            overrides=overrides,
            reasons=reasons,
        )

    # ------------------------------------------------------------------
    # Integration-facing decision API (F7)
    # ------------------------------------------------------------------
    def route(
        self,
        task_text: str,
        phase: Optional[Any] = None,
        *,
        meta: Optional[Dict] = None,
        task_type: Optional[Any] = None,
        token_pressure: float = 0.5,
        stuckness: int = 0,
        recency_need: bool = False,
    ) -> Dict[str, Any]:
        """
        Decide the retrieval profile for a task and log the decision.

        This is the integration entry point for retrieve_context: it accepts
        free-form task text (not just tool metadata), applies the task-type
        profile and phase modifier, and returns a JSON-safe decision record.
        The same record is appended to ``self.decision_log``.

        Task-type resolution order:
            1. explicit ``task_type`` argument
            2. ``meta["tools"]`` hints (legacy detection)
            3. keyword signals in ``task_text``
            4. the explicit generic agent profile (``other``) — never a
               silent chat fallback.

        A disabled router still returns (and logs) a record with
        ``applied=False`` and no overrides, so callers can record the bypass
        instead of handling None.
        """
        reasons: List[str] = []
        phase_value = self._normalize_phase(phase)
        if phase is not None and phase_value is None:
            reasons.append(f"Ignored unknown phase: {phase!r}")

        resolved_type: Optional[TaskType] = None
        if task_type is not None:
            try:
                resolved_type = task_type if isinstance(task_type, TaskType) else TaskType(str(task_type).lower())
                reasons.append(f"Task type forced by caller: {resolved_type.value}")
            except ValueError:
                reasons.append(f"Unknown task_type override: {task_type!r}")
        if resolved_type is None and meta and meta.get("tools"):
            detected = self.detect_task_type(meta)
            if detected is not TaskType.CHAT:
                resolved_type = detected
                reasons.append(f"Task type from tools: {detected.value}")
        if resolved_type is None:
            text_detected = self.detect_task_type_from_text(task_text)
            if text_detected is not None:
                resolved_type = text_detected
                reasons.append(f"Task type from task text: {text_detected.value}")
        if resolved_type is None and meta and meta.get("tools"):
            resolved_type = TaskType.CHAT
            reasons.append("Task type from tools: chat")
        if resolved_type is None:
            resolved_type = TaskType.OTHER
            reasons.append("No task signal; using explicit generic agent profile")

        overrides: Optional[SettingsOverride] = None
        profile_name: Optional[str] = None
        applied = False
        if not self.enabled:
            reasons.append("Router disabled; decision not applied")
        else:
            profile_name = self.forced_profile or resolved_type.value
            if profile_name not in self.PROFILES:
                LOGGER.warning(f"Unknown profile {profile_name}, using {resolved_type.value}")
                reasons.append(f"Unknown forced profile {profile_name}")
                profile_name = resolved_type.value
            base_profile = dict(self.PROFILES[profile_name])
            if phase_value is not None and phase_value in self.PHASE_MODIFIERS:
                base_profile.update(self.PHASE_MODIFIERS[phase_value])
                reasons.append(f"Phase modifier: {phase_value.value}")
            if stuckness > 0:
                base_profile["similarity_threshold"] = min(0.7, base_profile["similarity_threshold"] + 0.1)
                reasons.append(f"Stuckness detected: {stuckness}")
            if token_pressure > 0.8:
                base_profile["top_k"] = max(3, base_profile["top_k"] - 2)
                base_profile["token_budget"] = max(200, int(base_profile["token_budget"] * 0.8))
                reasons.append("High token pressure")
            if recency_need:
                base_profile["recency_weight"] = min(1.0, base_profile["recency_weight"] + 0.2)
                reasons.append("Recency needed")
            overrides = SettingsOverride(
                similarity_threshold=base_profile.get("similarity_threshold"),
                top_k=base_profile.get("top_k"),
                token_budget=base_profile.get("token_budget"),
                semantic_pct=base_profile.get("semantic_pct"),
                literal_pct=base_profile.get("literal_pct"),
                free_pct=base_profile.get("free_pct"),
                recency_weight=base_profile.get("recency_weight"),
                commitment_threshold=base_profile.get("commitment_threshold"),
                allowed_kinds=base_profile.get("allowed_kinds"),
            )
            applied = True

        overrides_dict = (
            {key: value for key, value in vars(overrides).items()} if overrides is not None else None
        )
        record: Dict[str, Any] = {
            "sequence": len(self.decision_log),
            "timestamp": time.time(),
            "api": "route",
            "enabled": self.enabled,
            "applied": applied,
            "task_type": resolved_type.value,
            "phase": phase_value.value if phase_value is not None else None,
            "profile": profile_name,
            "overrides": overrides_dict,
            "reasons": reasons,
            "task_text_preview": (task_text or "")[:100],
        }
        self.decision_log.append(record)
        if self.log_level in ["debug", "info"]:
            LOGGER.info(
                f"Router route: {resolved_type.value}/{phase_value.value if phase_value else 'N/A'} "
                f"profile={profile_name} applied={applied} reasons={reasons}"
            )
        return record

    def apply_budget(self, text: str, decision: Dict[str, Any]) -> Dict[str, Any]:
        """
        Enforce the token budget from a route() decision on context text.

        The returned counter declares the budget, the measured tokens before
        and after, and whether truncation happened, so the 300-requested /
        370-returned violation class is impossible to miss in a report.
        """
        budget = None
        overrides = decision.get("overrides") if isinstance(decision, dict) else None
        if isinstance(overrides, dict):
            budget = overrides.get("token_budget")
        enforcement = enforce_token_budget(text, budget)
        enforcement["budget_source"] = "route_decision" if budget is not None else "unbounded"
        enforcement["profile"] = decision.get("profile") if isinstance(decision, dict) else None
        return enforcement


def enforce_token_budget(text: str, budget: Optional[int]) -> Dict[str, Any]:
    """
    Truncate ``text`` so its estimated token count never exceeds ``budget``.

    Returns a declared counter dict: budget, original/returned token counts,
    truncation flag, and dropped tokens. Token counts use the repo's standard
    estimator and are flagged as estimates. A None budget means unbounded.
    """
    original_tokens = utils.estimate_tokens(text)
    if budget is None:
        return {
            "text": text,
            "budget": None,
            "original_tokens": original_tokens,
            "returned_tokens": original_tokens,
            "truncated": False,
            "dropped_tokens": 0,
            "token_counts_estimated": True,
        }
    budget = max(0, int(budget))
    if original_tokens <= budget:
        return {
            "text": text,
            "budget": budget,
            "original_tokens": original_tokens,
            "returned_tokens": original_tokens,
            "truncated": False,
            "dropped_tokens": 0,
            "token_counts_estimated": True,
        }
    # estimate_tokens is ~4 chars/token, so budget*4 chars is the ceiling;
    # trim to a word boundary and verify the estimate is within budget.
    candidate = text[: budget * 4]
    if candidate and not candidate[-1].isspace() and " " in candidate:
        candidate = candidate.rsplit(" ", 1)[0]
    while candidate and utils.estimate_tokens(candidate) > budget:
        candidate = candidate[: max(0, len(candidate) - (len(candidate) // 8 + 1))].rstrip()
    returned_tokens = utils.estimate_tokens(candidate) if candidate else 0
    return {
        "text": candidate,
        "budget": budget,
        "original_tokens": original_tokens,
        "returned_tokens": returned_tokens,
        "truncated": True,
        "dropped_tokens": original_tokens - returned_tokens,
        "token_counts_estimated": True,
    }


# Default router instance
_default_router: Optional[PolicyRouter] = None


def get_default_router() -> PolicyRouter:
    """Get or create default router instance."""
    global _default_router
    if _default_router is None:
        _default_router = PolicyRouter()
    return _default_router