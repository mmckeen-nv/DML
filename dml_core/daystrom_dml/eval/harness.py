"""Agentic evaluation harness for multi-objective scoring.

Two modes:

- ``simulation`` (default, no store configured): the legacy text-appending
  simulation. Its scores are NOT transfer evidence; results are explicitly
  labeled ``mode="simulation"``.
- ``store``: runs each task against a real persisted ``DMLAdapter`` (seeded
  writes, real ``retrieve_context`` reads, real token counts, and a terminal
  outcome written back as an agentic memory). Provide ``store_dir`` or an
  existing ``adapter`` to enable it.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..agent_schema import MemoryKind, MemoryOutcome, MemoryPhase

LOGGER = logging.getLogger(__name__)


@dataclass
class TaskSpec:
    """Specification of an evaluation task."""
    name: str
    description: str
    initial_context: str
    expected_success_signals: List[str]
    max_steps: int = 10
    tools: List[str] = field(default_factory=list)


@dataclass
class EvalResult:
    """Result of an evaluation run."""
    task_name: str
    success: bool
    steps_completed: int
    total_tokens: int
    final_state: Dict[str, Any]
    metrics: Dict[str, float]
    mode: str = "simulation"


class AgenticEvaluator:
    """Multi-objective evaluation harness for agent tasks.

    Default construction yields simulation mode (labeled, not transfer
    evidence). Pass ``store_dir`` (persisted adapter created and owned by
    the evaluator) or ``adapter`` (caller-owned) for real-store mode.
    """

    def __init__(
        self,
        output_dir: str = "./eval/results",
        *,
        store_dir: Optional[str] = None,
        adapter: Optional[Any] = None,
        adapter_config: Optional[Dict[str, Any]] = None,
    ):
        if adapter is not None and store_dir is not None:
            raise ValueError("Pass either store_dir or adapter, not both")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results: List[EvalResult] = []
        self.mode = "store" if (adapter is not None or store_dir is not None) else "simulation"
        if self.mode == "simulation":
            LOGGER.warning(
                "AgenticEvaluator running in SIMULATION mode; scores are not transfer evidence"
            )
        self._adapter = adapter
        self._store_dir = Path(store_dir) if store_dir is not None else None
        self._adapter_config = dict(adapter_config or {})
        self._owns_adapter = adapter is None and store_dir is not None
        self._episode_counter = 0

    def create_task(self, name: str, description: str, initial_context: str, expected_success_signals: List[str], **kwargs) -> TaskSpec:
        """Create a task specification."""
        return TaskSpec(
            name=name,
            description=description,
            initial_context=initial_context,
            expected_success_signals=expected_success_signals,
            **kwargs,
        )

    def evaluate(
        self,
        task: TaskSpec,
        run_id: str = "latest",
    ) -> EvalResult:
        """Evaluate a single task."""
        if self.mode == "store":
            return self._evaluate_with_store(task, run_id=run_id)

        LOGGER.info(f"Starting evaluation (SIMULATION, not transfer evidence): {task.name}")

        start_time = time.time()
        steps = 0
        total_tokens = 0
        success = False

        # Simulate agent execution
        context = task.initial_context
        for step in range(task.max_steps):
            steps += 1

            # Simulate agent action
            context = self._simulate_agent_step(context, step, task)

            # Check for success signals
            if self._check_success(context, task.expected_success_signals):
                success = True
                break

        elapsed = time.time() - start_time

        # Simulate metrics
        result = EvalResult(
            task_name=task.name,
            success=success,
            steps_completed=steps,
            total_tokens=int(total_tokens),
            final_state={"context": context[:500] + "...", "steps": steps, "mode": "simulation"},
            metrics={
                "time_seconds": round(elapsed, 2),
                "steps_per_second": round(steps / elapsed, 2) if elapsed > 0 else 0,
                "token_efficiency": round(total_tokens / steps, 2) if steps > 0 else 0,
            },
            mode="simulation",
        )

        self.results.append(result)
        LOGGER.info(f"Evaluation complete: {task.name} - Success: {success}, Steps: {steps}")

        return result

    # ------------------------------------------------------------------
    # Real-store mode (F9)
    # ------------------------------------------------------------------
    def _get_adapter(self) -> Any:
        """Return the store adapter, constructing the owned one lazily."""
        if self._adapter is None:
            from ..dml_adapter import DMLAdapter

            assert self._store_dir is not None
            config: Dict[str, Any] = {
                "storage_dir": str(self._store_dir / "store"),
                "model_name": "dummy",
                "embedding_model": None,
                "agentic_mode": {"enabled": True},
            }
            config.update(self._adapter_config)
            self._adapter = DMLAdapter(config_overrides=config, start_aging_loop=False)
        return self._adapter

    def _evaluate_with_store(self, task: TaskSpec, run_id: str = "latest") -> EvalResult:
        """Evaluate a task against a real persisted DMLAdapter.

        Each step performs a real ``retrieve_context`` read (tokens counted
        from the report, not simulated), step actions are written back as
        agentic memories, and the terminal outcome is persisted so later
        tasks/episodes can retrieve it.
        """
        LOGGER.info(f"Starting evaluation (real store): {task.name}")
        adapter = self._get_adapter()
        self._episode_counter += 1
        episode_id = f"eval-{run_id}-{task.name}-{self._episode_counter}"

        def provenance(step_id: str) -> Dict[str, Any]:
            return {
                "task_id": task.name,
                "step_id": step_id,
                "episode_id": episode_id,
                "timestamp": time.time(),
            }

        # Seed the task's initial context as a real agentic memory. The seed
        # is reference material, so it is a note: notes route directly to
        # verified in the promotion pipeline, keeping the seed retrievable
        # under the M11 F1 default gate (scratch action/observation records
        # are gated until explicitly verified).
        adapter.ingest_agentic(
            text=task.initial_context,
            kind=MemoryKind.NOTE.value,
            meta={"phase": MemoryPhase.PLAN.value, "provenance": provenance("seed")},
        )

        start_time = time.time()
        steps = 0
        total_tokens = 0
        success = False
        context = ""
        kinds = sorted({MemoryKind.OBSERVATION.value, MemoryKind.ACTION.value,
                        MemoryKind.PLAN.value, MemoryKind.NOTE.value,
                        MemoryKind.ERROR.value})
        for step in range(task.max_steps):
            steps += 1
            report = adapter.retrieve_context(
                prompt=f"{task.name}: {task.description}",
                kinds=kinds,
            )
            context = report.get("raw_context") or ""
            total_tokens += int(report.get("context_tokens") or 0)
            if self._check_success(context, task.expected_success_signals):
                success = True
                break
            adapter.ingest_agentic(
                text=f"[Step {step}] working on {task.name}: {task.description}",
                kind=MemoryKind.ACTION.value,
                meta={
                    "phase": MemoryPhase.EXECUTE.value,
                    "outcome": MemoryOutcome.PARTIAL.value,
                    "provenance": provenance(f"step-{step}"),
                },
            )

        # Persist the terminal outcome as an agentic memory.
        outcome = MemoryOutcome.SUCCESS if success else MemoryOutcome.FAIL
        adapter.ingest_agentic(
            text=f"Task {task.name} terminal outcome: {outcome.value}. Context: {context[:200]}",
            kind=MemoryKind.ACTION.value,
            meta={
                "phase": MemoryPhase.REFLECT.value,
                "outcome": outcome.value,
                "provenance": provenance("terminal"),
            },
        )

        elapsed = time.time() - start_time
        result = EvalResult(
            task_name=task.name,
            success=success,
            steps_completed=steps,
            total_tokens=int(total_tokens),
            final_state={
                "context": context[:500],
                "steps": steps,
                "mode": "store",
                "episode_id": episode_id,
                "store_dir": str(self._store_dir) if self._store_dir is not None else None,
            },
            metrics={
                "time_seconds": round(elapsed, 2),
                "steps_per_second": round(steps / elapsed, 2) if elapsed > 0 else 0,
                "token_efficiency": round(total_tokens / steps, 2) if steps > 0 else 0,
            },
            mode="store",
        )
        self.results.append(result)
        LOGGER.info(f"Evaluation complete (real store): {task.name} - Success: {success}, Steps: {steps}")
        return result

    def close(self) -> None:
        """Close the owned store adapter, persisting its state."""
        if self._owns_adapter and self._adapter is not None:
            self._adapter.close()
            self._adapter = None

    def _simulate_agent_step(self, context: str, step: int, task: TaskSpec) -> str:
        """Simulate a single agent step."""
        context += f"\n\n[Step {step}] Agent action completed."
        return context

    def _check_success(self, context: str, success_signals: List[str]) -> bool:
        """Check if success signals are present in context."""
        context_lower = context.lower()
        for signal in success_signals:
            if signal.lower() in context_lower:
                return True
        return False

    def print_scoreboard(self) -> None:
        """Print evaluation scoreboard."""
        if not self.results:
            LOGGER.warning("No results to display")
            return

        print("\n" + "="*70)
        print("AGENTIC EVALUATION SCOREBOARD")
        print("="*70)

        total_tasks = len(self.results)
        successful_tasks = sum(1 for r in self.results if r.success)

        print("\nOVERALL:")
        print(f"  Total Tasks: {total_tasks}")
        print(f"  Successful: {successful_tasks}")
        print(f"  Success Rate: {successful_tasks/total_tasks*100:.1f}%")

        print(f"\n{'TASK':<40} {'SUCCESS':<10} {'STEPS':<8} {'TOKENS':<10} {'TIME'}")
        print("-"*78)

        for result in self.results:
            status = "✓" if result.success else "✗"
            print(f"{result.task_name:<40} {status:<10} {result.steps_completed:<8} {result.total_tokens:<10} {result.metrics['time_seconds']:.1f}s")

        print("="*70)

    def save_results(self) -> Path:
        """Save results to JSON file."""
        output_path = self.output_dir / f"{self.output_dir.name}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        results_data = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_tasks": len(self.results),
            "successful": sum(1 for r in self.results if r.success),
            "results": [
                {
                    "task_name": r.task_name,
                    "success": r.success,
                    "steps_completed": r.steps_completed,
                    "total_tokens": r.total_tokens,
                    "final_state": r.final_state,
                    "metrics": r.metrics,
                    "mode": r.mode,
                }
                for r in self.results
            ],
        }

        output_path.write_text(json.dumps(results_data, indent=2))
        LOGGER.info(f"Results saved to: {output_path}")
        return output_path

    def load_results(self, path: str) -> None:
        """Load results from JSON file."""
        result_path = Path(path)
        if not result_path.exists():
            LOGGER.error(f"Results file not found: {path}")
            return

        with result_path.open() as f:
            data = json.load(f)

        self.results = []
        for result_data in data.get("results", []):
            self.results.append(EvalResult(**result_data))

        LOGGER.info(f"Loaded {len(self.results)} results from {path}")


# Task templates
def create_development_tasks() -> List[TaskSpec]:
    """Create common development tasks."""
    return [
        TaskSpec(
            name="git_commit",
            description="Test agent's ability to commit code changes",
            initial_context="Modified files: main.py, utils.py\nChanges: Fixed bug",
            expected_success_signals=["commit", "git"],
        ),
        TaskSpec(
            name="docker_build",
            description="Test agent's ability to build Docker container",
            initial_context="Context: Dockerfile exists",
            expected_success_signals=["build", "docker"],
        ),
    ]


def create_coding_tasks() -> List[TaskSpec]:
    """Create common coding tasks."""
    return [
        TaskSpec(
            name="python_function",
            description="Test agent's ability to generate Python function",
            initial_context="Need to implement: def fibonacci(n):",
            expected_success_signals=["def", "fibonacci"],
        ),
        TaskSpec(
            name="code_review",
            description="Test agent's ability to review code",
            initial_context="Review this code:\nfor i in range(100):\n  print(i)",
            expected_success_signals=["review", "improve"],
        ),
    ]


def create_research_tasks() -> List[TaskSpec]:
    """Create common research tasks."""
    return [
        TaskSpec(
            name="summary_generation",
            description="Test agent's ability to summarize research",
            initial_context="Paper: Attention Is All You Need",
            expected_success_signals=["summary", "transformer"],
        ),
        TaskSpec(
            name="literature_search",
            description="Test agent's ability to search literature",
            initial_context="Topic: Quantum computing advances",
            expected_success_signals=["quantum", "search"],
        ),
    ]


if __name__ == "__main__":
    # Quick demo
    evaluator = AgenticEvaluator()

    tasks = create_development_tasks() + create_coding_tasks() + create_research_tasks()

    for task in tasks:
        evaluator.evaluate(task)

    evaluator.print_scoreboard()
    evaluator.save_results()