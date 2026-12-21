"""M16 battery harness: cold/warm run orchestration.

Per task and arm:
  1. prep   — fresh workdir under the sandbox root, fixtures materialized by
              scripts.m16_battery.tasks_data (deterministic, seeded).
  2. run    — ``hermes chat -q <prompt>`` as a subprocess with
              HERMES_HOME pointed at the dml-m16 profile, cwd=workdir.
              429 responses are retried with a 90–150s backoff.
  3. collect— pull the session transcript from the profile's state.db,
              count tool calls / invalid actions / wall time, run the task
              verifier (exit 0/1), write evidence with sha256 manifests.

Nothing here runs the battery by itself at declaration time; the CLI is the
entry point for the live window once Tracks A+B are up.

Usage:
  python3 -m scripts.m16_battery.harness prep --task log-triage --arm cold
  python3 -m scripts.m16_battery.harness run --task log-triage --arm cold \
      --profile-home ~/.hermes/profiles/dml-m16 --store-dir <dml storage dir>
  python3 -m scripts.m16_battery.harness run-all --arm warm-1 \
      --profile-home ~/.hermes/profiles/dml-m16 --store-dir <dml storage dir>
  python3 -m scripts.m16_battery.harness verify --task log-triage --arm cold

Rounds (charter amendment 1): cold, warm-1, warm-2. Between rounds the
cookbook worker (Track B) distills/reinforces; the harness snapshots the
store after every task run so the scorer can track per-recipe confidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.m16_battery import tasks_data, transcript  # noqa: E402

DECLARATION_PATH = REPO_ROOT / "docs" / "artifacts" / "m16-battery-tasks-2026-12-16.json"
DEFAULT_SANDBOX_ROOT = Path.home() / "dev" / "DML-test-run" / "m16-battery"
DEFAULT_EVIDENCE_ROOT = REPO_ROOT / "data" / "m16-battery-evidence"
DEFAULT_PROFILE_HOME = Path.home() / ".hermes" / "profiles" / "dml-m16"
ARMS = ["cold", "warm-1", "warm-2"]
RATE_LIMIT_BACKOFF_RANGE = (90.0, 150.0)
MAX_RATE_LIMIT_RETRIES = 4
RUN_TIMEOUT_SECONDS = 900


def load_declaration(path: Path = DECLARATION_PATH) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def get_task(task_id: str, declaration: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    decl = declaration or load_declaration()
    for task in decl["tasks"]:
        if task["id"] == task_id:
            return task
    raise KeyError(f"task not in declaration: {task_id}")


def task_variant(task: Dict[str, Any], arm: str) -> Optional[str]:
    """Environment variant for an adaptation-probe task at a given round."""
    return (task.get("variants") or {}).get(arm)


def workdir_for(sandbox_root: Path, arm: str, task_id: str) -> Path:
    return sandbox_root / "runs" / arm / task_id


def evidence_dir_for(evidence_root: Path, arm: str, task_id: str) -> Path:
    return evidence_root / arm / task_id


def prep_workdir(sandbox_root: Path, arm: str, task_id: str, variant: Optional[str] = None) -> Path:
    """Create a fresh fixture workdir. Refuses to clobber a non-empty dir."""
    workdir = workdir_for(sandbox_root, arm, task_id)
    if workdir.exists() and any(workdir.iterdir()):
        raise FileExistsError(f"workdir not empty, refusing to clobber: {workdir}")
    tasks_data.build(task_id, workdir, variant)
    return workdir


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(evidence_dir: Path) -> Path:
    manifest = {
        "files": {
            p.name: sha256_file(p)
            for p in sorted(evidence_dir.iterdir())
            if p.is_file() and p.name != "MANIFEST.json"
        }
    }
    path = evidence_dir / "MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def run_verifier(verifier_path: Path, workdir: Path, variant: Optional[str] = None) -> Dict[str, Any]:
    cmd = [sys.executable, str(verifier_path), str(workdir)]
    if variant:
        cmd.append(variant)
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=120)
    return {"exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr, "completed": proc.returncode == 0}


def snapshot_store(store_dir: Path, evidence_root: Path, arm: str) -> Optional[Path]:
    """Copy the DML store's dml_state.jsonl into the arm's evidence dir.

    One snapshot per round: recipe confidence/reuse_count receipts (Track B's
    reinforcement contract) are compared across these snapshots by the scorer.
    Repeated calls within a round overwrite; the last snapshot of the round is
    the end-of-round state.
    """
    state = store_dir / "dml_state.jsonl"
    if not state.exists():
        return None
    dest_dir = evidence_root / arm
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "store_snapshot.jsonl"
    dest.write_bytes(state.read_bytes())
    return dest


def _looks_rate_limited(output: str) -> bool:
    return "429" in output or "rate limit" in output.lower() or "too many requests" in output.lower()


def run_agent_once(prompt: str, profile_home: Path, workdir: Path) -> Dict[str, Any]:
    env = dict(os.environ)
    env["HERMES_HOME"] = str(profile_home)
    started = time.time()
    proc = subprocess.run(
        ["hermes", "chat", "-q", prompt],
        cwd=workdir, env=env, text=True, capture_output=True,
        timeout=RUN_TIMEOUT_SECONDS,
    )
    wall = time.time() - started
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "wall_seconds": round(wall, 3),
        "started_after": started,
    }


def run_agent(prompt: str, profile_home: Path, workdir: Path) -> Dict[str, Any]:
    """Run one-shot hermes with 429 backoff (90–150s, up to 4 retries)."""
    attempts: List[Dict[str, Any]] = []
    result: Dict[str, Any] = {}
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        result = run_agent_once(prompt, profile_home, workdir)
        attempts.append({"attempt": attempt, "returncode": result["returncode"], "wall_seconds": result["wall_seconds"]})
        combined = result["stdout"] + result["stderr"]
        if not _looks_rate_limited(combined):
            result["attempts"] = attempts
            return result
        if attempt == MAX_RATE_LIMIT_RETRIES:
            break
        backoff = random.uniform(*RATE_LIMIT_BACKOFF_RANGE)
        time.sleep(backoff)
    result["attempts"] = attempts
    result["rate_limited_out"] = True
    return result


def execute_task(
    task_id: str,
    arm: str,
    *,
    profile_home: Path = DEFAULT_PROFILE_HOME,
    sandbox_root: Path = DEFAULT_SANDBOX_ROOT,
    evidence_root: Path = DEFAULT_EVIDENCE_ROOT,
    store_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full per-task pipeline: prep, agent run, transcript collect, verify, seal."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    task = get_task(task_id)
    variant = task_variant(task, arm)
    workdir = prep_workdir(sandbox_root, arm, task_id, variant)
    evidence_dir = evidence_dir_for(evidence_root, arm, task_id)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    run_started = time.time()
    agent = run_agent(task["prompt"], profile_home, workdir)
    (evidence_dir / "agent_stdout.txt").write_text(agent["stdout"], encoding="utf-8")
    (evidence_dir / "agent_stderr.txt").write_text(agent["stderr"], encoding="utf-8")

    session = transcript.collect_transcript(profile_home, run_started - 1.0, cwd=str(workdir))
    if session is not None:
        (evidence_dir / "transcript.json").write_text(
            json.dumps(session, indent=2, default=str) + "\n", encoding="utf-8"
        )

    verifier_path = REPO_ROOT / task["verifier"]
    verdict = run_verifier(verifier_path, workdir, variant)
    (evidence_dir / "verifier_stdout.txt").write_text(verdict["stdout"], encoding="utf-8")
    (evidence_dir / "verifier_stderr.txt").write_text(verdict["stderr"], encoding="utf-8")

    store_snapshot = snapshot_store(store_dir, evidence_root, arm) if store_dir else None

    metrics = {
        "task_id": task_id,
        "arm": arm,
        "variant": variant,
        "completed": verdict["completed"],
        "tool_calls": session["tool_calls"] if session else None,
        "invalid_actions": session["invalid_actions"] if session else None,
        "calls_by_tool": session["calls_by_tool"] if session else None,
        "wall_seconds": agent["wall_seconds"],
        "session_wall_seconds": session.get("session_wall_seconds") if session else None,
        "session_id": session.get("session_id") if session else None,
        "transcript_source": session.get("source") if session else None,
        "agent_attempts": agent.get("attempts"),
        "rate_limited_out": agent.get("rate_limited_out", False),
        "store_snapshot": str(store_snapshot) if store_snapshot else None,
        "workdir": str(workdir),
        "collected_at": time.time(),
    }
    (evidence_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_manifest(evidence_dir)
    return metrics


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="M16 transfer battery harness")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--arm", choices=ARMS, required=True)
        p.add_argument("--profile-home", type=Path, default=DEFAULT_PROFILE_HOME)
        p.add_argument("--sandbox-root", type=Path, default=DEFAULT_SANDBOX_ROOT)
        p.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE_ROOT)
        p.add_argument("--store-dir", type=Path, default=None, help="DML storage dir to snapshot per round")

    p_prep = sub.add_parser("prep", help="materialize the fixture workdir only")
    add_common(p_prep)
    p_prep.add_argument("--task", required=True)

    p_run = sub.add_parser("run", help="prep + agent run + collect + verify")
    add_common(p_run)
    p_run.add_argument("--task", required=True)

    p_all = sub.add_parser("run-all", help="run every declared task for one arm")
    add_common(p_all)

    p_verify = sub.add_parser("verify", help="re-run a task verifier against its workdir")
    add_common(p_verify)
    p_verify.add_argument("--task", required=True)

    args = parser.parse_args(argv)

    if args.command == "prep":
        task = get_task(args.task)
        workdir = prep_workdir(args.sandbox_root, args.arm, args.task, task_variant(task, args.arm))
        print(json.dumps({"task": args.task, "arm": args.arm, "variant": task_variant(task, args.arm), "workdir": str(workdir)}))
        return 0

    if args.command == "verify":
        task = get_task(args.task)
        verdict = run_verifier(
            REPO_ROOT / task["verifier"],
            workdir_for(args.sandbox_root, args.arm, args.task),
            task_variant(task, args.arm),
        )
        print(verdict["stdout"], end="")
        print(verdict["stderr"], end="", file=sys.stderr)
        return 0 if verdict["completed"] else 1

    if args.command == "run":
        metrics = execute_task(
            args.task, args.arm,
            profile_home=args.profile_home, sandbox_root=args.sandbox_root,
            evidence_root=args.evidence_root, store_dir=args.store_dir,
        )
        print(json.dumps(metrics, indent=2, sort_keys=True))
        return 0 if metrics["completed"] else 1

    # run-all
    decl = load_declaration()
    results = []
    for task in decl["tasks"]:
        metrics = execute_task(
            task["id"], args.arm,
            profile_home=args.profile_home, sandbox_root=args.sandbox_root,
            evidence_root=args.evidence_root, store_dir=args.store_dir,
        )
        print(json.dumps({"task": task["id"], "completed": metrics["completed"], "tool_calls": metrics["tool_calls"]}), flush=True)
        results.append(metrics)
    summary = {
        "arm": args.arm,
        "tasks": len(results),
        "completed": sum(1 for m in results if m["completed"]),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
