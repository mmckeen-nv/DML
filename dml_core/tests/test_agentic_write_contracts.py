"""Typed, field-specific write-contract failures for agentic memories."""
from __future__ import annotations

import math

from daystrom_dml.agent_schema import AgenticMemorySchema


def test_strict_validation_identifies_each_invalid_field() -> None:
    schema = AgenticMemorySchema(strict=True)
    valid, errors = schema.validate(
        {
            "kind": "action",
            "phase": "unknown",
            "outcome": "unknown",
            "provenance": {"task_id": "", "timestamp": math.nan},
        }
    )

    assert not valid
    joined = "\n".join(errors)
    assert "phase" in joined
    assert "outcome" in joined
    assert "provenance.task_id" in joined
    assert "provenance.step_id" in joined
    assert "provenance.episode_id" in joined
    assert "provenance.timestamp" in joined


def test_validate_or_raise_returns_typed_logged_rejection(caplog) -> None:
    import pytest

    from daystrom_dml.agent_schema import AgenticMemoryRejected

    schema = AgenticMemorySchema(strict=True)
    with pytest.raises(AgenticMemoryRejected) as exc_info:
        schema.validate_or_raise({"kind": "action", "phase": "invalid"}, text="")

    rejection = exc_info.value
    assert set(rejection.fields) == {"text", "phase"}
    assert any("phase" in error for error in rejection.errors)
    assert any("text" in error for error in rejection.errors)
    assert "Agentic memory rejected" in caplog.text
    assert "phase" in caplog.text


def _entry(kind=None, outcome="success", fidelity=0.9):
    import time
    from unittest.mock import Mock

    from daystrom_dml.promotion_pipeline import MemoryEntry

    return MemoryEntry(
        text="entry",
        embedding=Mock(),
        timestamp=time.time(),
        kind=kind,
        outcome=outcome,
        fidelity=fidelity,
        meta={key: value for key, value in {"kind": kind, "outcome": outcome}.items() if value},
    )


def test_pipeline_rejections_are_typed_logged_and_field_specific(caplog) -> None:
    from daystrom_dml.agent_schema import AgenticMemoryRejected
    from daystrom_dml.promotion_pipeline import PromotionPipeline

    pipeline = PromotionPipeline(
        commitment_threshold=0.75,
        allow_action_observation=False,
        strict_mode=True,
    )
    with caplog.at_level("WARNING"):
        assert not pipeline.promote_to_verified(_entry(kind=None))
        assert not pipeline.promote_to_verified(_entry(kind="action"))
        assert not pipeline.promote_to_verified(_entry(kind="plan", outcome="fail"))

        partial = _entry(kind="plan", outcome="partial", fidelity=0.6)
        assert not pipeline.promote_to_durable(partial)  # not verified yet
        pipeline.allow_action_observation = True
        assert pipeline.promote_to_verified(partial)
        assert not pipeline.promote_to_durable(partial)  # below threshold

    fields = [rejection.fields[0] for rejection in pipeline.rejections]
    assert fields == ["kind", "kind", "outcome", "promotion_state", "fidelity"]
    assert all(
        isinstance(rejection, AgenticMemoryRejected) for rejection in pipeline.rejections
    )
    assert pipeline.last_rejection is pipeline.rejections[-1]
    assert "fidelity" in str(pipeline.last_rejection)
    assert "0.75" in str(pipeline.last_rejection)
    assert caplog.text.count("Agentic promotion rejected") == 5

    clean = PromotionPipeline()
    assert clean.last_rejection is None
    assert clean.promote_to_verified(_entry(kind="plan"))
    assert clean.rejections == []


def test_from_config_honors_documented_nested_keys() -> None:
    from daystrom_dml.promotion_pipeline import PromotionPipeline

    pipeline = PromotionPipeline.from_config(
        {
            "dml": {
                "agentic_promotion": {
                    "commitment_threshold": 0.9,
                    "allow_action_observation": False,
                    "strict_mode": False,
                }
            },
            "commitment_threshold": 0.1,  # legacy key loses to nested
        }
    )
    assert pipeline.commitment_threshold == 0.9
    assert pipeline.allow_action_observation is False
    assert pipeline.strict_mode is False
    # The documented keys actually take effect on behavior:
    assert not pipeline.promote_to_verified(_entry(kind="action"))
    assert pipeline.last_rejection.fields == ("kind",)

    dotted = PromotionPipeline.from_config({"dml.agentic_promotion.strict_mode": False})
    assert dotted.strict_mode is False
    assert dotted.commitment_threshold == 0.75

    legacy = PromotionPipeline.from_config({"dml.commitment_threshold": 0.6})
    assert legacy.commitment_threshold == 0.6


def test_from_config_rejects_unknown_keys_and_bad_values() -> None:
    import pytest

    from daystrom_dml.promotion_pipeline import PromotionPipeline

    with pytest.raises(ValueError, match="Unknown agentic_promotion config keys: typo_key"):
        PromotionPipeline.from_config({"agentic_promotion": {"typo_key": 1}})
    with pytest.raises(ValueError, match="commitment_threshold"):
        PromotionPipeline.from_config({"agentic_promotion": {"commitment_threshold": 1.5}})
    with pytest.raises(ValueError, match="commitment_threshold"):
        PromotionPipeline.from_config(
            {"agentic_promotion": {"commitment_threshold": math.nan}}
        )
    with pytest.raises(ValueError, match="strict_mode"):
        PromotionPipeline.from_config({"agentic_promotion": {"strict_mode": "yes"}})
    with pytest.raises(ValueError, match="allow_action_observation"):
        PromotionPipeline.from_config(
            {"agentic_promotion": {"allow_action_observation": "true"}}
        )
    with pytest.raises(ValueError, match="must be a mapping"):
        PromotionPipeline.from_config({"agentic_promotion": 42})
