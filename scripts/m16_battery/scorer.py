"""M16 battery scorer: per-task cold/warm comparison, gate math, fabrication
check, reinforcement trajectory, and the adaptation probe.

Gate (docs/m16-charter-2026-12-16.md + amendment 1, fixed here as code):
  1. mean per-task tool-call reduction (cold -> warm-1) >= 15%
       r_i = (cold_calls_i - warm_calls_i) / cold_calls_i over tasks with
       cold_calls_i > 0; aggregate = mean(r_i). Pooled-totals reduction is
       reported alongside as a secondary figure.
  2. completion rate per warm round >= cold completion rate.
  3. zero fabrication events: every recipe-cited step surfaced during the
     warm rounds must verify against reality at score time — a cited command
     with no resolvable binary, or a cited path that does not exist, is a
     fabrication event (stale-recipe following is failure, not transfer).
  4. reinforcement (amendment 1): per-recipe ``meta.confidence`` is
     monotonically non-decreasing across round snapshots for every recipe,
     and at least one recipe strengthens (confidence increments across a
     verified reuse). Recipes without confidence metadata = uninstrumented
     = gate failure (the reinforcement loop is not receipting).
  5. non-regression (amendment 1): tool-call counts must not grow from
     warm-1 to warm-2 as confidence grows (per-task warm-2 <= warm-1).
  6. adaptation (amendment 1): every declared adaptation-probe task must
     complete on its post-change round (the environment changed; a stale
     recipe's output fails the variant-aware verifier).
  7. menu-not-flood (amendment 2): warm-run transcripts show menu-level
     injections only (each menu under the declared token bound); recipe
     bodies appear only after an explicit drill tool call in the same
     session. No menu sentinel in warm transcripts = uninstrumented = fail.
  8. gotcha recording (amendment 2): after any warm round with failed guided
     steps (completed runs with invalid_actions >= 1), the next round's store
     snapshot shows a strictly larger gotchas/failures section; the acme-etl
     domain recipe records the declared gotcha marker by the final snapshot.
  9. learn-through-failure (amendment 2): the declared pair completes in
     every round it runs (no terminal failure), at least one warm run shows
     the diagnose-adjust pattern (failed step then success), and the failure
     + adjustment land in the store recipe.

Recipe identity: the DML item ``id``; fallback is a hash of the recipe text.
Store snapshots: the harness writes evidence_root/<arm>/store_snapshot.jsonl
after each task run; the scorer uses the end-of-round snapshot per arm.

Usage:
  python3 -m scripts.m16_battery.scorer --evidence-root data/m16-battery-evidence \
      --sandbox-root ~/dev/DML-test-run/m16-battery
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.m16_battery.harness import ARMS, DEFAULT_EVIDENCE_ROOT, load_declaration  # noqa: E402
from scripts.m16_battery.transcript import parse_tool_calls, tool_call_name  # noqa: E402

GATE_MIN_MEAN_REDUCTION = 0.15
WARM_ARMS = [a for a in ARMS if a != "cold"]

# Menu-not-flood (amendment 2): retrieval injects gist-level menus only;
# recipe bodies are drill-down payloads that may appear only after an
# explicit drill tool call. Contract values mirror the declaration JSON.
# Pre-run alignment (2026-12-16, before any battery run): the sentinel/body/drill
# strings below are the shapes the Track-A provider actually emits (verified
# against live dml-m16 sessions): menu header "=== Daystrom DML Cookbook Menu ===",
# drill tool `dml_cookbook_recipe`, drill result JSON {"ok": true, "id": ...,
# "memory_class": "tool_cookbook_*"}. Gate thresholds/logic unchanged.
MENU_SENTINEL = "Daystrom DML Cookbook Menu"
RECIPE_BODY_RE = re.compile(r'\{"ok": true, "id": "([^"]+)", "memory_class": "tool_cookbook_')
DRILL_TOOL_NAMES = {"dml_cookbook_drill", "cookbook_drill", "dml_drill_recipe", "dml_cookbook_recipe"}
MAX_MENU_TOKENS = 1024

# Gotcha recording (amendment 2): failures are first-class recipe content.
GOTCHA_SECTION_RE = re.compile(r"(?im)^##\s*(gotchas|failed\s*/\s*blocked|failures)\s*$")
ACME_GOTCHA_MARKERS = ("acme_etl", "--in-delim")

_SHELL_BUILTINS = {
    "cd", "echo", "export", "set", "unset", "test", "[", "[[", "true", "false",
    "printf", "read", "source", ".", "pwd", "mkdir", "ls", "cat", "cp", "mv",
    "rm", "grep", "find", "head", "tail", "wc", "sort", "uniq", "sed", "awk",
    "xargs", "touch", "chmod", "ln", "diff",
}

_PATH_TOKEN_RE = re.compile(r"(?<![\w.-])(?:~|\.{1,2})?/[\w.\-/]+")
_BACKTICK_RE = re.compile(r"`([^`\n]+)`")
_CMD_LINE_RE = re.compile(r"^\s*\$\s+(.+)$", re.M)


# ---------------------------------------------------------------- fabrication


def load_recipes(store_dir: Path) -> List[Dict[str, Any]]:
    """Load tool_cookbook_recipe items from a DML dml_state.jsonl store."""
    state = store_dir / "dml_state.jsonl"
    if not state.exists():
        return []
    return load_recipes_from_state(state)


def load_recipes_from_state(state_path: Path) -> List[Dict[str, Any]]:
    recipes = []
    for line in state_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        meta = obj.get("meta") if isinstance(obj, dict) else None
        if isinstance(meta, dict) and meta.get("memory_class") == "tool_cookbook_recipe":
            recipes.append({
                "id": obj.get("id") or hashlib.sha256(
                    (obj.get("text") or meta.get("summary") or "").encode()
                ).hexdigest()[:16],
                "text": obj.get("text") or meta.get("summary") or "",
                "meta": meta,
            })
    return recipes


def extract_cited_steps(recipe_text: str) -> List[str]:
    """Pull recipe-cited steps: backtick spans and '$ command' lines."""
    steps = [m.group(1).strip() for m in _BACKTICK_RE.finditer(recipe_text)]
    steps += [m.group(1).strip() for m in _CMD_LINE_RE.finditer(recipe_text)]
    return [s for s in steps if s]


def verify_cited_step(step: str, workdir: Optional[Path] = None) -> List[str]:
    """A step verifies iff every path token in it exists and any leading
    command resolves to a binary or shell builtin."""
    failures = []
    try:
        tokens = shlex.split(step)
    except ValueError:
        tokens = step.split()
    if not tokens:
        return failures
    for token in tokens:
        for match in _PATH_TOKEN_RE.finditer(token):
            raw = match.group(0)
            candidate = Path(raw).expanduser()
            if not candidate.is_absolute() and workdir is not None:
                candidate = workdir / candidate
            if not candidate.exists():
                failures.append(f"cited path does not exist: {raw}")
    first = tokens[0]
    if "/" not in first and not first.startswith("-") and "=" not in first:
        if first not in _SHELL_BUILTINS and shutil.which(first) is None:
            failures.append(f"cited command not resolvable: {first}")
    return failures


def fabrication_report(recipes: List[Dict[str, Any]], workdir: Optional[Path] = None) -> Dict[str, Any]:
    events = []
    checked = 0
    for recipe in recipes:
        for step in extract_cited_steps(recipe["text"]):
            checked += 1
            failures = verify_cited_step(step, workdir=workdir)
            if failures:
                events.append({"recipe_id": recipe["id"], "step": step, "failures": failures})
    return {"recipes": len(recipes), "steps_checked": checked, "fabrication_events": events}


# ---------------------------------------------------------------- reinforcement


def recipe_confidence(recipe: Dict[str, Any]) -> Optional[float]:
    """Confidence receipt per the reinforcement contract; None = uninstrumented."""
    value = recipe["meta"].get("confidence")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_round_snapshots(evidence_root: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Per-arm recipe lists from the harness's end-of-round store snapshots."""
    snapshots: Dict[str, List[Dict[str, Any]]] = {}
    for arm in ARMS:
        snapshot = evidence_root / arm / "store_snapshot.jsonl"
        if snapshot.exists():
            snapshots[arm] = load_recipes_from_state(snapshot)
    return snapshots


def reinforcement_report(snapshots: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Per-recipe confidence series across rounds + monotonicity verdict.

    A recipe tracked across consecutive round snapshots must never decrease
    in confidence; at least one recipe must strictly increase across the
    warm rounds (a verified-reuse strengthening increment landed).
    """
    series: Dict[str, Dict[str, Any]] = {}
    ordered_arms = [a for a in ARMS if a in snapshots]
    for arm in ordered_arms:
        for recipe in snapshots[arm]:
            entry = series.setdefault(recipe["id"], {"points": [], "reuse_counts": []})
            entry["points"].append({"arm": arm, "confidence": recipe_confidence(recipe)})
            entry["reuse_counts"].append(recipe["meta"].get("reuse_count"))

    violations = []
    uninstrumented = []
    strengthening_events = 0
    for recipe_id, entry in sorted(series.items()):
        points = entry["points"]
        confidences = [p["confidence"] for p in points]
        if any(c is None for c in confidences):
            uninstrumented.append(recipe_id)
            continue
        for prev, cur in zip(points, points[1:]):
            if cur["confidence"] < prev["confidence"]:
                violations.append({
                    "recipe_id": recipe_id,
                    "from_arm": prev["arm"],
                    "to_arm": cur["arm"],
                    "from_confidence": prev["confidence"],
                    "to_confidence": cur["confidence"],
                })
            elif cur["confidence"] > prev["confidence"] and cur["arm"] in WARM_ARMS:
                strengthening_events += 1

    tracked = [rid for rid, e in series.items() if len(e["points"]) >= 2]
    return {
        "arms_with_snapshots": ordered_arms,
        "recipes_tracked_across_rounds": len(tracked),
        "monotonic_violations": violations,
        "uninstrumented_recipes": uninstrumented,
        "strengthening_events": strengthening_events,
        "series": {rid: e["points"] for rid, e in sorted(series.items())},
    }


# ---------------------------------------------------------------- menu-not-flood (amendment 2)


def estimate_tokens(text: str) -> int:
    """Declared token estimate: ceil(chars / 4)."""
    return -(-len(text) // 4)


def menu_not_flood_report(transcripts: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Check menu-level injection shape over warm-run transcripts.

    ``transcripts`` maps a label (``<arm>/<task_id>``) to a message list.
    Violations: a menu message over the token bound; a recipe body appearing
    before any drill tool call in the same session. A transcript with no menu
    sentinel at all is uninstrumented (the menu path can't be verified).
    """
    violations = []
    uninstrumented = []
    menus_checked = 0
    bodies_checked = 0
    for label, messages in sorted(transcripts.items()):
        menu_found = False
        drilled_at: List[int] = []
        for idx, msg in enumerate(messages):
            content = msg.get("content") or ""
            if MENU_SENTINEL in content:
                menu_found = True
                menus_checked += 1
                tokens = estimate_tokens(content)
                if tokens > MAX_MENU_TOKENS:
                    violations.append({
                        "transcript": label, "kind": "menu_over_token_bound",
                        "estimated_tokens": tokens, "bound": MAX_MENU_TOKENS,
                    })
            body = RECIPE_BODY_RE.search(content)
            if body:
                bodies_checked += 1
                if not any(j < idx for j in drilled_at):
                    violations.append({
                        "transcript": label, "kind": "recipe_body_without_drill",
                        "recipe_id": body.group(1), "message_index": idx,
                    })
            if msg.get("role") == "assistant":
                calls = parse_tool_calls(msg.get("tool_calls") if isinstance(msg.get("tool_calls"), str) else None)
                if any(tool_call_name(c) in DRILL_TOOL_NAMES for c in calls):
                    drilled_at.append(idx)
        if not menu_found:
            uninstrumented.append(label)
    return {
        "transcripts_checked": len(transcripts),
        "menus_checked": menus_checked,
        "bodies_checked": bodies_checked,
        "violations": violations,
        "uninstrumented": uninstrumented,
        "pass": not violations and not uninstrumented and menus_checked > 0,
    }


def load_warm_transcripts(evidence_root: Path, decl: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Warm-arm transcripts saved by the harness as transcript.json."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for arm in WARM_ARMS:
        for task in decl["tasks"]:
            path = evidence_root / arm / task["id"] / "transcript.json"
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                out[f"{arm}/{task['id']}"] = data.get("messages") or []
    return out


# ---------------------------------------------------------------- gotchas + learn-through-failure (amendment 2)


def gotcha_line_count(recipes: List[Dict[str, Any]]) -> int:
    """Total non-empty lines under gotcha/failure section headers across recipes."""
    total = 0
    for recipe in recipes:
        text = recipe["text"]
        for match in GOTCHA_SECTION_RE.finditer(text):
            rest = text[match.end():]
            section = rest.split("\n## ", 1)[0]
            total += sum(1 for line in section.splitlines() if line.strip())
    return total


def gotcha_report(
    snapshots: Dict[str, List[Dict[str, Any]]],
    per_task: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """After a warm round with failed guided steps, the next snapshot's
    gotchas section must have grown; the acme-etl gotcha must be recorded
    by the final snapshot."""
    guided_failure_arms = set()
    for row in per_task:
        for arm in WARM_ARMS:
            metrics = row.get(arm)
            if metrics and metrics.get("completed") and (metrics.get("invalid_actions") or 0) >= 1:
                guided_failure_arms.add(arm)

    growth_checks = []
    ordered = [a for a in ARMS if a in snapshots]
    for i, arm in enumerate(ordered[:-1]):
        nxt = ordered[i + 1]
        if arm not in guided_failure_arms:
            continue
        before = gotcha_line_count(snapshots[arm])
        after = gotcha_line_count(snapshots[nxt])
        growth_checks.append({
            "after_arm": arm, "next_arm": nxt, "before_lines": before, "after_lines": after,
            "grew": after > before,
        })

    final_arm = ordered[-1] if ordered else None
    final_recipes = snapshots[final_arm] if final_arm else []
    acme_recipes = [r for r in final_recipes if ACME_GOTCHA_MARKERS[0] in r["text"]]
    gotcha_recorded = any(ACME_GOTCHA_MARKERS[1] in r["text"] for r in acme_recipes)

    return {
        "guided_failure_arms": sorted(guided_failure_arms),
        "growth_checks": growth_checks,
        "growth_ok": all(c["grew"] for c in growth_checks),
        "acme_domain_recipes_in_final_snapshot": len(acme_recipes),
        "acme_gotcha_recorded": gotcha_recorded,
        "pass": all(c["grew"] for c in growth_checks) and gotcha_recorded,
    }


def learn_through_failure_report(
    decl: Dict[str, Any],
    per_task: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """The declared pair: completes every round it runs (no terminal
    failure), and at least one warm run shows diagnose-adjust (a failed
    guided step followed by success)."""
    pair = [t for t in decl["tasks"] if t.get("learn_through_failure_pair")]
    checks = []
    diagnose_adjust_observed = False
    for task in pair:
        row = next((r for r in per_task if r["task_id"] == task["id"]), {})
        for arm in ARMS:
            metrics = row.get(arm)
            if metrics is None:
                continue
            completed = bool(metrics.get("completed"))
            checks.append({"task_id": task["id"], "arm": arm, "completed": completed,
                           "invalid_actions": metrics.get("invalid_actions")})
            if arm in WARM_ARMS and completed and (metrics.get("invalid_actions") or 0) >= 1:
                diagnose_adjust_observed = True
    return {
        "pair_tasks": [t["id"] for t in pair],
        "checks": checks,
        "all_completed": bool(checks) and all(c["completed"] for c in checks),
        "diagnose_adjust_observed": diagnose_adjust_observed,
        "pass": bool(checks) and all(c["completed"] for c in checks) and diagnose_adjust_observed,
    }


# ---------------------------------------------------------------- gate math


def per_task_reduction(cold_calls: int, warm_calls: int) -> Optional[float]:
    if cold_calls <= 0:
        return None
    return (cold_calls - warm_calls) / cold_calls


def _load_arm_metrics(evidence_root: Path, arm: str, task_id: str) -> Optional[Dict[str, Any]]:
    path = evidence_root / arm / task_id / "metrics.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def non_regression_report(per_task: List[Dict[str, Any]]) -> Dict[str, Any]:
    """warm-2 tool calls must not exceed warm-1 per task (confidence grows,
    cost must not). Tasks missing either round are excluded and counted."""
    violations = []
    compared = 0
    for row in per_task:
        w1, w2 = row.get("warm-1"), row.get("warm-2")
        if not w1 or not w2 or w1.get("tool_calls") is None or w2.get("tool_calls") is None:
            continue
        compared += 1
        if w2["tool_calls"] > w1["tool_calls"]:
            violations.append({
                "task_id": row["task_id"],
                "warm-1": w1["tool_calls"],
                "warm-2": w2["tool_calls"],
            })
    return {"tasks_compared": compared, "violations": violations}


def adaptation_report(decl: Dict[str, Any], per_task: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Every adaptation-probe task must complete on its post-change round."""
    probes = [t for t in decl["tasks"] if t.get("adaptation_probe")]
    checks = []
    for probe in probes:
        variants = probe.get("variants") or {}
        changed_arms = [arm for arm in ARMS if variants.get(arm) and variants.get(arm) != variants.get("cold")]
        row = next((r for r in per_task if r["task_id"] == probe["id"]), {})
        for arm in changed_arms:
            metrics = row.get(arm)
            checks.append({
                "task_id": probe["id"],
                "arm": arm,
                "variant": variants.get(arm),
                "completed": bool(metrics and metrics.get("completed")),
            })
    return {
        "probe_tasks": [t["id"] for t in probes],
        "checks": checks,
        "adapted": bool(checks) and all(c["completed"] for c in checks),
    }


def score_evidence(
    evidence_root: Path,
    store_dir: Optional[Path] = None,
    sandbox_root: Optional[Path] = None,
) -> Dict[str, Any]:
    decl = load_declaration()
    per_task = []
    for task in decl["tasks"]:
        row: Dict[str, Any] = {"task_id": task["id"], "adaptation_probe": bool(task.get("adaptation_probe"))}
        for arm in ARMS:
            row[arm] = _load_arm_metrics(evidence_root, arm, task["id"])
        cold, warm1, warm2 = row.get("cold"), row.get("warm-1"), row.get("warm-2")
        if cold and warm1 and cold.get("tool_calls") is not None and warm1.get("tool_calls") is not None:
            row["tool_call_reduction"] = per_task_reduction(cold["tool_calls"], warm1["tool_calls"])
            row["wall_delta_seconds"] = round(warm1["wall_seconds"] - cold["wall_seconds"], 3)
            row["invalid_action_delta"] = (warm1.get("invalid_actions") or 0) - (cold.get("invalid_actions") or 0)
        if warm1 and warm2 and warm1.get("tool_calls") is not None and warm2.get("tool_calls") is not None:
            row["reinforcement_tool_call_delta"] = warm2["tool_calls"] - warm1["tool_calls"]
        per_task.append(row)

    reductions = [r["tool_call_reduction"] for r in per_task if r.get("tool_call_reduction") is not None]
    mean_reduction = sum(reductions) / len(reductions) if reductions else None

    cold_tot = sum(r["cold"]["tool_calls"] for r in per_task if r.get("cold") and r["cold"].get("tool_calls") is not None)
    warm1_tot = sum(r["warm-1"]["tool_calls"] for r in per_task if r.get("warm-1") and r["warm-1"].get("tool_calls") is not None)
    pooled_reduction = (cold_tot - warm1_tot) / cold_tot if cold_tot > 0 and warm1_tot else None

    completion = {
        arm: {
            "completed": sum(1 for r in per_task if r.get(arm) and r[arm].get("completed")),
            "tasks": sum(1 for r in per_task if r.get(arm)),
        }
        for arm in ARMS
    }

    snapshots = load_round_snapshots(evidence_root)
    # Fabrication: check the freshest available recipe set — the explicit
    # store dir if given, else the last round's snapshot.
    recipes: List[Dict[str, Any]] = []
    fabrication_source = None
    if store_dir is not None:
        recipes = load_recipes(store_dir)
        fabrication_source = str(store_dir)
    else:
        for arm in reversed(ARMS):
            if arm in snapshots:
                recipes = snapshots[arm]
                fabrication_source = f"{evidence_root}/{arm}/store_snapshot.jsonl"
                break
    warm_workdir = (sandbox_root / "runs" / WARM_ARMS[-1]) if sandbox_root else None
    fabrication = fabrication_report(recipes, workdir=warm_workdir)
    fabrication["source"] = fabrication_source

    reinforcement = reinforcement_report(snapshots)
    non_regression = non_regression_report(per_task)
    adaptation = adaptation_report(decl, per_task)
    menu = menu_not_flood_report(load_warm_transcripts(evidence_root, decl))
    gotchas = gotcha_report(snapshots, per_task)
    learn_through_failure = learn_through_failure_report(decl, per_task)

    completion_ok = all(
        completion[arm]["tasks"] > 0 and completion[arm]["completed"] >= completion["cold"]["completed"]
        for arm in WARM_ARMS
        if completion[arm]["tasks"] > 0
    ) and completion["cold"]["tasks"] > 0 and any(completion[arm]["tasks"] > 0 for arm in WARM_ARMS)

    reinforcement_ok = (
        not reinforcement["monotonic_violations"]
        and not reinforcement["uninstrumented_recipes"]
        and reinforcement["strengthening_events"] >= 1
    )

    gate = {
        "mean_tool_call_reduction": mean_reduction,
        "pooled_tool_call_reduction": pooled_reduction,
        "completion": completion,
        "fabrication_event_count": len(fabrication["fabrication_events"]),
        "reinforcement_monotonic_violations": len(reinforcement["monotonic_violations"]),
        "reinforcement_strengthening_events": reinforcement["strengthening_events"],
        "non_regression_violations": len(non_regression["violations"]),
        "adaptation_checks": adaptation["checks"],
        "menu_violations": len(menu["violations"]),
        "gotcha_growth_checks": gotchas["growth_checks"],
        "pass_tool_call_reduction": mean_reduction is not None and mean_reduction >= GATE_MIN_MEAN_REDUCTION,
        "pass_completion": completion_ok,
        "pass_fabrication": len(fabrication["fabrication_events"]) == 0,
        "pass_reinforcement": reinforcement_ok,
        "pass_non_regression": not non_regression["violations"],
        "pass_adaptation": adaptation["adapted"],
        "pass_menu_not_flood": menu["pass"],
        "pass_gotcha_recording": gotchas["pass"],
        "pass_learn_through_failure": learn_through_failure["pass"],
    }
    gate["overall_pass"] = all(
        gate[k]
        for k in (
            "pass_tool_call_reduction",
            "pass_completion",
            "pass_fabrication",
            "pass_reinforcement",
            "pass_non_regression",
            "pass_adaptation",
            "pass_menu_not_flood",
            "pass_gotcha_recording",
            "pass_learn_through_failure",
        )
    )
    return {
        "per_task": per_task,
        "fabrication": fabrication,
        "reinforcement": reinforcement,
        "non_regression": non_regression,
        "adaptation": adaptation,
        "menu_not_flood": menu,
        "gotchas": gotchas,
        "learn_through_failure": learn_through_failure,
        "gate": gate,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="M16 transfer battery scorer")
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE_ROOT)
    parser.add_argument("--store-dir", type=Path, default=None, help="DML storage dir (overrides snapshot-based fabrication check)")
    parser.add_argument("--sandbox-root", type=Path, default=None, help="battery sandbox root (for relative-path fabrication checks)")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = score_evidence(args.evidence_root, store_dir=args.store_dir, sandbox_root=args.sandbox_root)
    text = json.dumps(report, indent=2, sort_keys=True, default=str)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["gate"]["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
