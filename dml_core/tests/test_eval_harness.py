"""Tests for the agentic eval harness (M11 F9).

Covers the fixed import, the labeled simulation mode, and the real-store
mode running end-to-end against a persisted DMLAdapter in a temp dir.
"""
import json

import pytest


def test_harness_imports_via_documented_module_path():
    # The audit reproduced `python -m daystrom_dml.eval.harness` failing with
    # ModuleNotFoundError: No module named 'daystrom_dml.eval.agent_schema'.
    import daystrom_dml.eval.harness as harness

    assert hasattr(harness, "AgenticEvaluator")
    assert hasattr(harness, "TaskSpec")


def test_simulation_mode_is_explicitly_labeled(tmp_path, caplog):
    from daystrom_dml.eval.harness import AgenticEvaluator

    with caplog.at_level("WARNING"):
        evaluator = AgenticEvaluator(output_dir=str(tmp_path / "results"))
    assert evaluator.mode == "simulation"
    assert any("SIMULATION" in record.getMessage() for record in caplog.records)

    task = evaluator.create_task(
        name="sim_task",
        description="Simulated task",
        initial_context="initial context",
        expected_success_signals=["step 0"],
    )
    result = evaluator.evaluate(task)
    assert result.mode == "simulation"
    assert result.final_state["mode"] == "simulation"

    saved = evaluator.save_results()
    data = json.loads(saved.read_text())
    assert data["results"][0]["mode"] == "simulation"


def test_store_mode_runs_end_to_end_against_temp_dir_store(tmp_path):
    from daystrom_dml.eval.harness import AgenticEvaluator

    store_dir = tmp_path / "dml-store"
    evaluator = AgenticEvaluator(
        output_dir=str(tmp_path / "results"),
        store_dir=str(store_dir),
    )
    assert evaluator.mode == "store"

    task = evaluator.create_task(
        name="deploy_check",
        description="Verify the payments API deployment health",
        initial_context=(
            "Deployment runbook: the payments API container health endpoint "
            "/health returned 200 OK after the docker rollout."
        ),
        expected_success_signals=["200 ok"],
        max_steps=3,
    )
    result = evaluator.evaluate(task)

    assert result.mode == "store"
    assert result.final_state["mode"] == "store"
    # Success came from retrieving the seeded memory, not simulated text.
    assert result.success is True
    assert result.steps_completed >= 1
    assert result.total_tokens > 0  # real token counts, not the simulation's 0
    assert result.final_state["episode_id"]

    saved = evaluator.save_results()
    data = json.loads(saved.read_text())
    assert data["results"][0]["mode"] == "store"

    evaluator.close()

    # Persistence proof: a fresh adapter on the same storage dir sees the
    # terminal outcome the harness wrote.
    from daystrom_dml.dml_adapter import DMLAdapter

    adapter = DMLAdapter(
        config_overrides={
            "storage_dir": str(store_dir / "store"),
            "model_name": "dummy",
            "embedding_model": None,
        },
        start_aging_loop=False,
    )
    try:
        report = adapter.retrieve_context(
            prompt="payments API deployment outcome",
            kinds=["action", "observation", "note"],
        )
        context = (report.get("raw_context") or "").lower()
        assert "payments" in context
        assert "terminal outcome" in context
    finally:
        adapter.close()


def test_store_mode_accepts_caller_owned_adapter(tmp_path):
    from daystrom_dml.dml_adapter import DMLAdapter
    from daystrom_dml.eval.harness import AgenticEvaluator

    adapter = DMLAdapter(
        config_overrides={
            "storage_dir": str(tmp_path / "store"),
            "model_name": "dummy",
            "embedding_model": None,
            "agentic_mode": {"enabled": True},
        },
        start_aging_loop=False,
    )
    try:
        evaluator = AgenticEvaluator(
            output_dir=str(tmp_path / "results"),
            adapter=adapter,
        )
        assert evaluator.mode == "store"
        task = evaluator.create_task(
            name="owned_adapter_task",
            description="Check the caller-owned adapter path",
            initial_context="Caller-owned adapter marker: alpha-beta-gamma",
            expected_success_signals=["alpha-beta-gamma"],
            max_steps=2,
        )
        result = evaluator.evaluate(task)
        assert result.mode == "store"
        assert result.success is True
        evaluator.close()  # must not close a caller-owned adapter
        report = adapter.retrieve_context(
            prompt="alpha-beta-gamma marker",
            kinds=["note", "observation", "action"],
        )
        assert "alpha-beta-gamma" in (report.get("raw_context") or "")
    finally:
        adapter.close()


def test_store_dir_and_adapter_are_mutually_exclusive(tmp_path):
    from daystrom_dml.eval.harness import AgenticEvaluator

    with pytest.raises(ValueError):
        AgenticEvaluator(
            output_dir=str(tmp_path / "results"),
            store_dir=str(tmp_path / "store"),
            adapter=object(),
        )
