"""Tests for the PolicyRouter route() integration API (M11 F7).

Covers the README_AGENTIC task-type profiles and phase modifiers, text-based
task detection, the decision log, and enforceable token budgets (the
300-requested / 370-returned violation class from the agentic audit).
"""
import json

import pytest

from daystrom_dml.agent_schema import MemoryPhase
from daystrom_dml.policy_router import PolicyRouter, TaskType, enforce_token_budget
from daystrom_dml.utils import estimate_tokens


@pytest.fixture
def router():
    return PolicyRouter(enabled=True)


# ---------------------------------------------------------------------------
# Task-type profiles (README_AGENTIC "Task Type Profiles" table)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "task_type, threshold, top_k, budget, kinds",
    [
        ("devops", 0.4, 6, 400, ["observation", "action", "plan"]),
        ("coding", 0.35, 10, 500, ["action", "observation", "plan", "artifact_ref"]),
        ("research", 0.5, 10, 600, ["observation", "plan", "note"]),
        ("chat", 0.3, 4, 300, ["note", "plan"]),
    ],
)
def test_route_applies_documented_task_profiles(router, task_type, threshold, top_k, budget, kinds):
    decision = router.route(f"task of type {task_type}", task_type=task_type)

    assert decision["applied"] is True
    assert decision["task_type"] == task_type
    assert decision["profile"] == task_type
    overrides = decision["overrides"]
    assert overrides["similarity_threshold"] == threshold
    assert overrides["top_k"] == top_k
    assert overrides["token_budget"] == budget
    assert overrides["allowed_kinds"] == kinds


# ---------------------------------------------------------------------------
# Phase modifiers (README_AGENTIC "Phase Modifiers" table)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "phase, threshold, top_k",
    [
        ("plan", 0.25, 12),
        ("build", 0.4, 8),
        ("execute", 0.5, 6),
        ("debug", 0.6, 4),
        ("reflect", 0.35, 8),
    ],
)
def test_route_applies_documented_phase_modifiers(router, phase, threshold, top_k):
    decision = router.route("fix the bug", phase=phase, task_type="coding")

    assert decision["phase"] == phase
    assert decision["overrides"]["similarity_threshold"] == threshold
    assert decision["overrides"]["top_k"] == top_k
    # Phase modifiers do not touch the profile token budget.
    assert decision["overrides"]["token_budget"] == 500


@pytest.mark.parametrize(
    "phase, kinds",
    [
        ("execute", ["action", "observation", "error"]),
        ("debug", ["error", "observation", "action"]),
        ("reflect", ["plan", "observation", "note"]),
    ],
)
def test_route_applies_documented_phase_kind_filters(router, phase, kinds):
    decision = router.route("fix the bug", phase=MemoryPhase(phase), task_type="coding")
    assert decision["overrides"]["allowed_kinds"] == kinds


# ---------------------------------------------------------------------------
# Task-type detection from task text (the audit's misrouting gap)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "task_text, expected",
    [
        ("Deploy the docker container to production with kubectl", "devops"),
        ("Fix the bug in the python function and commit with git", "coding"),
        ("Summarize the research paper on attention", "research"),
        ("Hello, how are you today?", "chat"),
    ],
)
def test_route_detects_task_type_from_text(router, task_text, expected):
    decision = router.route(task_text)
    assert decision["task_type"] == expected
    assert decision["profile"] == expected


def test_route_unknown_task_uses_explicit_generic_profile_not_chat(router):
    decision = router.route("zxqv wqkqj fnord")
    assert decision["task_type"] == "other"
    assert decision["profile"] == "other"
    assert decision["applied"] is True
    # The generic agent profile must not hide action/observation memories.
    assert "action" in decision["overrides"]["allowed_kinds"]


def test_route_meta_tools_take_precedence_over_text(router):
    decision = router.route(
        "summarize the research paper",
        meta={"tools": ["ssh", "docker"]},
    )
    assert decision["task_type"] == "devops"
    assert decision["profile"] == "devops"


def test_route_explicit_task_type_wins(router):
    decision = router.route("deploy the container", task_type="research")
    assert decision["task_type"] == "research"
    assert decision["profile"] == "research"


def test_route_rejects_unknown_phase_without_raising(router):
    decision = router.route("fix the bug", phase="yolo")
    assert decision["applied"] is True
    assert decision["phase"] is None
    assert any("unknown phase" in reason for reason in decision["reasons"])


# ---------------------------------------------------------------------------
# Decision log
# ---------------------------------------------------------------------------

def test_route_appends_json_safe_decision_log_records(router):
    first = router.route("fix the bug", phase="debug")
    second = router.route("deploy with docker", phase="execute")

    assert router.decision_log == [first, second]
    assert first["sequence"] == 0
    assert second["sequence"] == 1
    assert first["timestamp"] > 0
    json.dumps(first)  # must be JSON-safe for retrieval reports
    json.dumps(second)


def test_route_disabled_router_logs_bypass_without_raising():
    router = PolicyRouter(enabled=False)
    decision = router.route("fix the bug", phase="debug")

    assert decision["applied"] is False
    assert decision["enabled"] is False
    assert decision["overrides"] is None
    assert decision["profile"] is None
    assert decision["task_type"] == "coding"  # detection still reported
    assert any("disabled" in reason for reason in decision["reasons"])
    assert router.decision_log[-1] is decision


def test_decide_handles_empty_meta_via_generic_profile(router):
    # Regression: OTHER used to fall through to a KeyError in decide().
    decision = router.decide(meta=None, phase=MemoryPhase.EXECUTE)
    assert decision is not None
    assert decision.task_type is TaskType.OTHER
    assert decision.selected_profile == "other"


# ---------------------------------------------------------------------------
# Enforceable token budgets (the 300-requested / 370-returned violation)
# ---------------------------------------------------------------------------

def _text_with_estimated_tokens(tokens):
    # estimate_tokens = len // 4; build a string of exactly tokens*4 chars.
    chars = tokens * 4
    return ("ab " * (chars // 3 + 1))[:chars]


def test_enforce_token_budget_truncates_over_budget_text():
    text = _text_with_estimated_tokens(370)
    assert estimate_tokens(text) == 370  # the audit's probe shape

    enforcement = enforce_token_budget(text, 300)

    assert enforcement["budget"] == 300
    assert enforcement["original_tokens"] == 370
    assert enforcement["returned_tokens"] <= 300
    assert enforcement["truncated"] is True
    assert enforcement["dropped_tokens"] == 370 - enforcement["returned_tokens"]
    assert enforcement["token_counts_estimated"] is True
    json.dumps(enforcement)


def test_enforce_token_budget_passes_under_budget_text():
    text = _text_with_estimated_tokens(200)
    enforcement = enforce_token_budget(text, 300)

    assert enforcement["text"] == text
    assert enforcement["truncated"] is False
    assert enforcement["returned_tokens"] == 200
    assert enforcement["dropped_tokens"] == 0


def test_enforce_token_budget_zero_budget_returns_empty():
    enforcement = enforce_token_budget(_text_with_estimated_tokens(50), 0)
    assert enforcement["returned_tokens"] == 0
    assert enforcement["text"] == ""
    assert enforcement["truncated"] is True


def test_enforce_token_budget_none_budget_is_unbounded():
    text = _text_with_estimated_tokens(5000)
    enforcement = enforce_token_budget(text, None)
    assert enforcement["text"] == text
    assert enforcement["budget"] is None
    assert enforcement["truncated"] is False


def test_apply_budget_uses_route_decision_budget(router):
    decision = router.route("hello, how are you?")  # chat profile: 300
    text = _text_with_estimated_tokens(370)

    enforcement = router.apply_budget(text, decision)

    assert enforcement["budget"] == 300
    assert enforcement["budget_source"] == "route_decision"
    assert enforcement["profile"] == "chat"
    assert enforcement["returned_tokens"] <= 300
    assert estimate_tokens(enforcement["text"]) <= 300
