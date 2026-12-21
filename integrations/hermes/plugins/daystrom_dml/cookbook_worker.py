"""Daystrom DML cookbook distillation worker.

Consumes compact ``memory_class=tool_cookbook_event`` records from a DML
``dml_state.jsonl`` store, asks a local model to distill them into a reusable
operational cookbook, then ingests that recipe back into DML as
``memory_class=tool_cookbook_recipe``.

Backends (``--backend``):

- ``ollama`` (default, unchanged): the local Ollama ``/api/generate`` path with
  the llama3:8b default model. Byte-compatible with the pre-M16 worker.
- ``openai``: any OpenAI-compatible chat-completions endpoint — the measured
  M16 stack is vllm-small (qwen3-4b, temperature 0) on 192.168.50.133:8000.
  On HTTP 429 the worker backs off 90-150s before retrying.

METERING (M16 Track B): distillation is write-side maintenance. Every model
call — success or failure, dry-run included — is recorded consumer-reported
into two artifacts inside the DML storage dir:

- ``cookbook_metering.jsonl``: one attribution row per call (backend, model
  id, prompt template sha256, in/out tokens, usage source, source event ids).
- ``cookbook_lifecycle_ledger.json``: an aggregate ledger in the exact
  ``dml.m12.lifecycle-cost-ledger.v1`` shape (``write``/``maintenance``
  buckets, m12 counter names) so the frozen M12 ledger tooling can consume
  it. Distillation calls land in the ``maintenance`` bucket. Token totals
  accumulate ONLY from consumer-reported usage; calls without reported usage
  increment ``unknown_usage_calls`` and the bucket's token totals go ``None``
  rather than being fabricated. This module deliberately does NOT import the
  frozen lifecycle ledger — the shape is mirrored, per the M16 charter.

Token counts are CONSUMER-REPORTED: they come only from the upstream
response's own usage fields (OpenAI ``usage.prompt_tokens`` /
``usage.completion_tokens``; Ollama ``prompt_eval_count`` / ``eval_count``).
Missing or malformed usage is recorded as unknown — never estimated.

This module is deliberately secret-safe and dependency-light: it uses only the
standard library plus the existing DML launcher for persistence.

STRUCTURED EXTRACTIVE RECIPES (M16 amendment 3, fix 2 — schema v2): run-1's
fabrication failure was the 4B distiller's prose citing tool names as shell
commands. The v2 recipe's citable facts — worked steps and gotchas — are
extracted VERBATIM from the source events' Action/Result fields by
deterministic code (the M15 extractive lesson: facts never go through the
model). The model writes ONLY glue prose: domain naming, purpose, when-to-use,
reuse guidance. Model prose containing anything command-shaped (code spans,
``$ `` lines, action-field syntax) is stripped; unparseable glue fails closed
to a deterministic fallback — a shorter recipe, never a fabricated one. Only
real shell (``terminal``) commands are ever rendered as citable backtick
lines, and every such line is verbatim-traceable to a receipted event id via
``step_provenance`` in the recipe meta. Legacy prose recipes in a store are
treated as schema v1: left in place, never merged into, never superseded;
new events distill to v2.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import subprocess
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

_SENSITIVE_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password|authorization|bearer)\b\s*[:=]\s*\S+"
)
_TOOL_LOG_NOISE_RE = re.compile(
    r"(?i)\b(?:embedding|wall time|chunk id|process exited|tool_calls|functions\.|multi_tool_use\.|\[truncated\])\b"
)
_DEFAULT_MODEL = "llama3:8b"
_DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_DEFAULT_OPENAI_URL = "http://127.0.0.1:8000/v1"
_DEFAULT_BACKEND = "ollama"
#: On HTTP 429 from the measured vllm-small stack, back off 90-150s (charter).
_DEFAULT_BACKOFF_RANGE = (90.0, 150.0)
_OPENAI_MAX_OUTPUT_TOKENS = 2048

#: Structured recipe schema markers (M16 amendment 3, fix 2). v2 recipes carry
#: verbatim-extracted steps/gotchas + per-line provenance in meta; legacy prose
#: recipes (no marker) are v1 — left in place, never merged, never superseded.
RECIPE_SCHEMA_V2 = "dml.m16.tool-cookbook-recipe.v2"
RECIPE_SCHEMA_V1 = "dml.m16.tool-cookbook-recipe.v1"

#: v2 of the cookbook distillation prompt — the structured-extractive contract
#: (M16 amendment 3 fix 2). The model writes ONLY glue prose (domain naming,
#: purpose, when-to-use, reuse guidance) as JSON. It is FORBIDDEN from
#: emitting commands, paths, code spans, or shell lines: every citable fact in
#: the emitted recipe is extracted verbatim from the source events by
#: deterministic code, so the scorer's 'cited command resolvable' check passes
#: by construction. Everything up to the ``Events:`` marker is the pinned
#: template; the event lines are appended verbatim by ``build_cookbook_prompt``.
COOKBOOK_PROMPT_TEMPLATE_V2 = textwrap.dedent("""\
    You are the local Daystrom DML cookbook worker. You write ONLY the glue prose
    of a structured cookbook recipe. The worked steps and gotchas — exact
    commands, file paths, exit codes — are extracted from the source events
    verbatim by deterministic code. Facts never go through you.

    Rules:
    - Do not include secrets, tokens, API keys, raw logs, embeddings, or transcript wrappers.
    - NEVER emit commands, file paths, flags, URLs, code spans, backticks, or
      shell lines, and never quote an event's action verbatim: anything
      command-shaped in your output is rejected and discarded. Citable lines
      come only from the events' own action fields, inserted by the worker.
    - Failures and blocked calls are first-class gotcha material, never noise:
      your guidance should acknowledge both the worked path and the dead ends.
    - The recipe is advisory, not a rule: phrase reuse guidance as recommendations,
      never obligations.
    - Prefer concise operational guidance over narrative.
    - Output JSON only (no Markdown, no code fences):
      {"domain": "<application/tool domain name>",
       "purpose": "<one or two sentences: what this recipe is for>",
       "when_to_use": "<when a future run should consult this recipe>",
       "reuse_guidance": ["<advisory recommendation>", ...]}

    Events:""")
COOKBOOK_PROMPT_TEMPLATE_SHA256 = hashlib.sha256(
    COOKBOOK_PROMPT_TEMPLATE_V2.encode("utf-8")
).hexdigest()

#: Merge variant (M16 charter amendments 1-2 + amendment 3 fix 2): the worker
#: UNIONS the new events' verbatim steps/gotchas into the existing v2 recipe's
#: structured lists deterministically (deduped by exact command string,
#: provenance unioned); the model only refreshes the glue prose so it still
#: describes the consolidated recipe. The existing recipe's current glue is
#: embedded as JSON; the output replaces it.
COOKBOOK_MERGE_PROMPT_TEMPLATE_V2 = textwrap.dedent("""\
    You are the local Daystrom DML cookbook worker. New agent tool-call outcome
    events arrived for an EXISTING structured cookbook recipe. The worker merges
    the new verbatim steps and gotchas into the recipe deterministically —
    consolidate, do not fork. You ONLY refresh the glue prose so it still
    describes the consolidated recipe.

    Rules:
    - Do not include secrets, tokens, API keys, raw logs, embeddings, or transcript wrappers.
    - NEVER emit commands, file paths, flags, URLs, code spans, backticks, or
      shell lines, and never quote an event's action verbatim: anything
      command-shaped in your output is rejected and discarded. Citable lines
      come only from the events' own action fields, inserted by the worker.
    - Failures and blocked calls are first-class gotcha material, never noise:
      keep guidance for both the worked paths and the dead ends.
    - The recipe is advisory, not a rule: phrase reuse guidance as recommendations,
      never obligations.
    - Prefer concise operational guidance over narrative.
    - Output JSON only (no Markdown, no code fences), same shape as the existing
      glue, refreshed to cover the new events:
      {"domain": "<application/tool domain name>",
       "purpose": "<one or two sentences: what this recipe is for>",
       "when_to_use": "<when a future run should consult this recipe>",
       "reuse_guidance": ["<advisory recommendation>", ...]}

    Existing glue prose (JSON):
    <<<GLUE
    {glue}
    GLUE

    New events:""")
COOKBOOK_MERGE_PROMPT_TEMPLATE_SHA256 = hashlib.sha256(
    COOKBOOK_MERGE_PROMPT_TEMPLATE_V2.encode("utf-8")
).hexdigest()

# ---------------------------------------------------------------------------
# Reinforcement bookkeeping (M16 charter amendment 1): cookbooks are
# REINFORCING and ADVISORY. Salience increments per verified reuse and decays
# on failed/stale reuse; repetition during distillation consolidates.
# ---------------------------------------------------------------------------
CONFIDENCE_INITIAL = 0.5
CONFIDENCE_INCREMENT = 0.1
CONFIDENCE_DECAY = 0.15
CONFIDENCE_MIN = 0.05
CONFIDENCE_MAX = 0.99
RECIPE_ROLE_ADVISORY = "advisory"

_COMMAND_TOKEN_RE = re.compile(r"command=([^\s.,]+)")


def task_family_key(events: Iterable[Dict[str, Any]]) -> str:
    """Deterministic task-family key for a distillation batch.

    Families are keyed on tool name plus the first command token when the
    event text carries one (``terminal:pytest``); a heterogeneous batch gets a
    content-hashed ``mixed:`` key so identical batch shapes consolidate.
    """
    families = set()
    for event in events:
        tool = str(event.get("tool_name") or "unknown").strip() or "unknown"
        match = _COMMAND_TOKEN_RE.search(str(event.get("text") or ""))
        families.add(f"{tool}:{match.group(1)}" if match else tool)
    if len(families) == 1:
        return next(iter(families))
    digest = hashlib.sha256("\n".join(sorted(families)).encode("utf-8")).hexdigest()[:12]
    return f"mixed:{digest}"


def recipe_id(item: Dict[str, Any]) -> str:
    raw = str(item.get("id") or "")
    if raw:
        return raw
    return hashlib.sha256(str(item.get("text") or "").encode("utf-8", errors="ignore")).hexdigest()[:16]


def superseded_recipe_ids(items: Iterable[Dict[str, Any]]) -> set:
    superseded = set()
    for item in items:
        meta = item_meta(item)
        if meta.get("memory_class") != "tool_cookbook_recipe":
            continue
        ids = meta.get("supersedes_recipe_ids")
        if isinstance(ids, list):
            superseded.update(str(x) for x in ids if x)
    return superseded


def active_recipes(items: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Recipes not superseded by a consolidation — at most one per family."""
    superseded = superseded_recipe_ids(items)
    return [
        item for item in items
        if item_meta(item).get("memory_class") == "tool_cookbook_recipe"
        and recipe_id(item) not in superseded
    ]


def latest_family_recipe(items: Iterable[Dict[str, Any]], family: str) -> Optional[Dict[str, Any]]:
    """The newest active recipe carrying ``task_family == family``, if any."""
    best: Optional[Dict[str, Any]] = None
    best_ts = -1.0
    for item in active_recipes(items):
        meta = item_meta(item)
        if meta.get("task_family") != family:
            continue
        try:
            ts = float(meta.get("created_at") or 0)
        except (TypeError, ValueError):
            ts = 0.0
        if ts >= best_ts:
            best, best_ts = item, ts
    return best

# ---------------------------------------------------------------------------
# Structured extractive recipes (M16 amendment 3, fix 2 — schema v2).
#
# The recipe's citable facts (worked steps, gotchas) are extracted VERBATIM
# from the source events' Action/Result fields by the deterministic code in
# this section; the model only writes glue prose. Run-1's fabrication failure
# (the 4B distiller citing tool names as shell commands) is impossible by
# construction: the only backticked lines in an emitted recipe are verbatim
# ``terminal`` commands from receipted events, each traced to its event id in
# ``step_provenance``.
# ---------------------------------------------------------------------------

#: Receipted event text shape (provider ``_tool_cookbook_text``):
#: "Tool cookbook event: <tool> outcome=<o>. Action: command=<cmd>. Result:
#: <payload>. <tail>" — the Action value runs to the first ". Result:".
_ACTION_RE = re.compile(r"\bAction:\s*(command|path)=(.*)", re.DOTALL)
_RESULT_MARKER = ". Result:"
_EVENT_TAILS = (
    ". Reuse when a future related task",
    ". Remember this failure mode",
    ". Remember this blocked path",
)
#: Only real shell commands are ever citable. A backticked ``read_file`` /
#: ``write_file`` / MCP pseudo-command is exactly the run-1 fabrication
#: failure, so non-terminal actions render as plain prose lines instead.
_CITABLE_TOOL = "terminal"
_STEP_KINDS = ("command", "path", "none")
_DETAIL_LIMIT = 200
_RAW_EVENT_TEXT_LIMIT = 4000


def _strip_event_tails(text: str) -> str:
    for tail in _EVENT_TAILS:
        idx = text.find(tail)
        if idx != -1:
            text = text[:idx]
    return text.strip()


def _sanitize_detail(detail: Any, limit: int = _DETAIL_LIMIT) -> str:
    """Result excerpts are prose, never citable: backticks/code spans out."""
    text = str(detail or "")
    text = text.replace("`", " ")
    text = " ".join(text.split())
    return text[:limit].rstrip()


def _parse_result_payload(payload: str) -> Tuple[Optional[int], str]:
    """(exit_code, detail) from the receipted Result payload, deterministically."""
    payload = _strip_event_tails(payload)
    exit_code: Optional[int] = None
    detail = ""
    obj: Any = None
    if payload:
        try:
            obj, _ = json.JSONDecoder().raw_decode(payload)
        except ValueError:
            obj = None
    if not isinstance(obj, dict):
        # A bare scalar prefix ("1 failed - ...") is not a result object —
        # treat the payload as prose so the detail excerpt survives.
        obj = None
    if obj is not None:
        raw_code = obj.get("exit_code")
        if type(raw_code) is int:
            exit_code = raw_code
        error = obj.get("error")
        if isinstance(error, str) and error.strip():
            detail = error.strip()
    if not detail and obj is None and payload:
        if payload.startswith("{"):
            # Truncated JSON receipt (provider bounds event text): never dump
            # raw JSON into the recipe — best-effort the error field, else no
            # detail (the gotcha still records tool + action + outcome).
            match = re.search(r'"error"\s*:\s*"((?:[^"\\]|\\.)*)', payload)
            if match:
                detail = match.group(1).replace('\\"', '"').replace("\\n", " ")
        else:
            detail = payload.rstrip(".")
    return exit_code, _sanitize_detail(detail)


def extract_event_action(text: str) -> Dict[str, Any]:
    """Parse one receipted event's Action/Result fields — verbatim, no model.

    Returns ``{kind, action, exit_code, detail}`` where ``action`` is the exact
    action value as receipted (the shell command for ``command=``, the path
    for ``path=``), ``kind`` is ``command``/``path``/``none`` (blocked calls
    that never ran carry no Action field), and ``exit_code``/``detail`` come
    from the Result payload.
    """
    text = str(text or "")
    kind = "none"
    action = ""
    payload = ""
    match = _ACTION_RE.search(text)
    if match:
        kind = match.group(1)
        action, sep, payload = match.group(2).partition(_RESULT_MARKER)
        action = action.strip()
        if not sep:
            action = _strip_event_tails(action)
    else:
        _, sep, payload = text.partition("Result: ")
        if not sep:
            _, sep, payload = text.partition("Result:")
    exit_code, detail = _parse_result_payload(payload)
    return {"kind": kind, "action": action, "exit_code": exit_code, "detail": detail}


def extract_event_step(event: Dict[str, Any]) -> Dict[str, Any]:
    """One structured step from one pending event — verbatim provenance."""
    tool = str(event.get("tool_name") or "unknown")
    outcome = str(event.get("outcome") or "unknown")
    parsed = extract_event_action(event.get("raw_text") or event.get("text") or "")
    action = parsed["action"]
    return {
        "event_ids": [str(event["event_id"])],
        "tool": tool,
        "outcome": outcome,
        "kind": parsed["kind"] if action or parsed["kind"] == "none" else "none",
        "action": action,
        "exit_code": parsed["exit_code"],
        "detail": parsed["detail"],
        # Citable (rendered in backticks) iff a real shell command receipted
        # from the terminal tool — never a tool name dressed as a command.
        "citable": bool(parsed["kind"] == "command" and action and tool == _CITABLE_TOOL),
    }


def _step_dedupe_key(step: Dict[str, Any]) -> str:
    """Exact-command dedupe: identical action strings consolidate."""
    action = str(step.get("action") or "")
    if action:
        return f"{step.get('kind')}:{action}"
    return f"none:{step.get('tool')}:{step.get('outcome')}:{(step.get('event_ids') or [''])[0]}"


def dedupe_steps(steps: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Union steps, deduped by exact command/action string; event-id
    provenance unions onto the first occurrence (deterministic order)."""
    merged: List[Dict[str, Any]] = []
    index: Dict[str, int] = {}
    for step in steps:
        key = _step_dedupe_key(step)
        if key in index:
            existing = merged[index[key]]
            seen = set(existing["event_ids"])
            for eid in step.get("event_ids") or []:
                if eid not in seen:
                    existing["event_ids"].append(eid)
                    seen.add(eid)
            if existing.get("exit_code") is None and step.get("exit_code") is not None:
                existing["exit_code"] = step["exit_code"]
            if not existing.get("detail") and step.get("detail"):
                existing["detail"] = step["detail"]
        else:
            index[key] = len(merged)
            merged.append({**step, "event_ids": list(step.get("event_ids") or [])})
    return merged


def split_steps(steps: Iterable[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Successes land in Worked; failures/blocked land in Gotchas (amendment 2).

    A command that both failed and later succeeded appears in BOTH sections —
    learn-through-failure records the dead end and the working adjustment.
    """
    steps = list(steps)
    worked = dedupe_steps(s for s in steps if s.get("outcome") == "success")
    gotchas = dedupe_steps(s for s in steps if s.get("outcome") != "success")
    return worked, gotchas


def structured_steps_from_meta(meta: Dict[str, Any], key: str) -> List[Dict[str, Any]]:
    """Validated structured steps from a v2 recipe's meta (merge input)."""
    raw = meta.get(key)
    if not isinstance(raw, list):
        return []
    steps: List[Dict[str, Any]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        kind = entry.get("kind")
        action = entry.get("action")
        if kind not in _STEP_KINDS or not isinstance(action, str):
            continue
        event_ids = [str(e) for e in entry.get("event_ids") or [] if e]
        if not event_ids:
            continue
        exit_code = entry.get("exit_code")
        steps.append({
            "event_ids": event_ids,
            "tool": str(entry.get("tool") or "unknown"),
            "outcome": str(entry.get("outcome") or "unknown"),
            "kind": kind,
            "action": action,
            "exit_code": exit_code if type(exit_code) is int else None,
            "detail": _sanitize_detail(entry.get("detail")),
            "citable": bool(entry.get("citable")),
        })
    return steps


def merge_step_lists(
    base_steps: Iterable[Dict[str, Any]],
    new_steps: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Amendment 1/3 merge: union verbatim steps, dedupe by exact command
    string, union per-line event-id provenance. Base order is preserved."""
    return dedupe_steps([*base_steps, *new_steps])


def render_step_line(step: Dict[str, Any]) -> str:
    """The exact recipe-text line for one step. Citable lines (backticked)
    carry a verbatim terminal command; everything else is prose."""
    event_ids = [str(e) for e in step.get("event_ids") or []]
    tag = f"[event:{event_ids[0]}]" if len(event_ids) == 1 else f"[events:{','.join(event_ids)}]"
    outcome = str(step.get("outcome") or "unknown")
    tool = str(step.get("tool") or "unknown")
    exit_note = f" (exit_code={step['exit_code']})" if step.get("exit_code") is not None else ""
    detail = str(step.get("detail") or "")
    detail_note = f": {detail}" if detail else ""
    verb = "worked" if outcome == "success" else outcome
    kind = step.get("kind")
    action = str(step.get("action") or "")
    if kind == "command" and step.get("citable"):
        body = f"`{action}` — {verb}{exit_note}{detail_note}"
    elif kind in ("command", "path") and action:
        body = f"{tool} {kind}={action} — {verb}{exit_note}{detail_note}"
    else:
        body = f"{tool} call — {verb}{detail_note}"
    return f"{body} {tag}".strip()


def step_provenance_lines(
    worked: List[Dict[str, Any]],
    gotchas: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Per-line provenance: every rendered step line maps to its event ids
    and the verbatim action string it was extracted from."""
    provenance: List[Dict[str, Any]] = []
    for section, steps in (("worked", worked), ("gotchas", gotchas)):
        for step in steps:
            provenance.append({
                "section": section,
                "line": render_step_line(step),
                "verbatim_action": str(step.get("action") or ""),
                "citable": bool(step.get("citable")),
                "event_ids": [str(e) for e in step.get("event_ids") or []],
            })
    return provenance


# --- Glue prose: the model's ONLY output, sanitized fail-closed. -----------

_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_BACKTICK_SPAN_RE = re.compile(r"`[^`\n]*`")
#: Action-field syntax (``command=``/``path=``/``tool_name=``) in glue prose is
#: command-shaped: the line is dropped.
_COMMAND_SHAPED_RE = re.compile(r"(?i)\b(?:command|path|tool_name|tool_outcome)=")
_GLUE_FIELD_LIMITS = {"domain": 120, "purpose": 400, "when_to_use": 400}
_GLUE_GUIDANCE_MAX_ITEMS = 5
_GLUE_GUIDANCE_ITEM_LIMIT = 200


def sanitize_glue_text(value: Any, limit: int) -> str:
    """Strip anything command-shaped from model glue prose (fail-closed):
    code fences, code spans, ``$ `` shell lines, Markdown headers, and
    action-field syntax are removed; only plain prose survives."""
    text = str(value or "")
    text = _CODE_FENCE_RE.sub(" ", text)
    kept: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "$")):
            continue
        if _COMMAND_SHAPED_RE.search(line):
            continue
        line = _BACKTICK_SPAN_RE.sub("", line)
        line = " ".join(line.split())
        if line:
            kept.append(line)
    return " ".join(kept)[:limit].rstrip()


def fallback_glue(events: List[Dict[str, Any]], family: str) -> Dict[str, Any]:
    """Deterministic glue when the model's output is unusable — the recipe
    fails closed to a shorter, still-verbatim recipe instead of failing."""
    tools = sorted({str(e.get("tool_name") or "unknown") for e in events})
    successes = sum(1 for e in events if e.get("outcome") == "success")
    failures = len(events) - successes
    return {
        "domain": family,
        "purpose": (
            f"Distilled from {len(events)} receipted tool-call event(s) on "
            f"{', '.join(tools)}: {successes} worked, {failures} failed or blocked."
        ),
        "when_to_use": f"When a future task matches the {family} domain.",
        "reuse_guidance": [],
    }


def parse_glue_output(raw: Any, *, events: List[Dict[str, Any]], family: str) -> Dict[str, Any]:
    """Parse and sanitize the model's glue JSON. Any field that is missing,
    mistyped, or command-shaped after sanitization fails closed to the
    deterministic fallback for that field; wholly unparseable output fails
    closed to the full fallback (``glue_source == 'fallback'``)."""
    fallback = fallback_glue(events, family)
    text = _CODE_FENCE_RE.sub(" ", str(raw or ""))
    obj: Any = None
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
            break
        except ValueError:
            continue
    if not isinstance(obj, dict):
        return {**fallback, "glue_source": "fallback"}
    glue: Dict[str, Any] = {}
    for field, limit in _GLUE_FIELD_LIMITS.items():
        value = obj.get(field)
        cleaned = sanitize_glue_text(value, limit) if isinstance(value, str) else ""
        glue[field] = cleaned or fallback[field]
    guidance = obj.get("reuse_guidance")
    if isinstance(guidance, str):
        guidance = [guidance]
    items: List[str] = []
    if isinstance(guidance, list):
        for item in guidance[:_GLUE_GUIDANCE_MAX_ITEMS]:
            cleaned = sanitize_glue_text(item, _GLUE_GUIDANCE_ITEM_LIMIT)
            if cleaned:
                items.append(cleaned)
    glue["reuse_guidance"] = items
    glue["glue_source"] = "model"
    return glue


def render_recipe_text(
    glue: Dict[str, Any],
    worked: List[Dict[str, Any]],
    gotchas: List[Dict[str, Any]],
    source_event_ids: List[str],
) -> str:
    """Assemble the human-readable recipe (Domain/Worked/Gotchas/Reuse/
    Evidence). Worked/Gotcha lines are verbatim-extracted steps with per-line
    event-id provenance; the prose sections are sanitized model glue."""
    lines = [
        "# Tool Cookbook",
        "",
        "## Domain / Application",
        f"{glue['domain']}: {glue['purpose']}",
        "",
        "## Worked",
    ]
    if worked:
        lines.extend(f"- {render_step_line(step)}" for step in worked)
    else:
        lines.append("- (no verified worked steps yet)")
    lines.extend(["", "## Gotchas"])
    if gotchas:
        lines.extend(f"- {render_step_line(step)}" for step in gotchas)
    else:
        lines.append("- (no failures or blocked calls recorded)")
    lines.extend(["", "## Reuse Next Time", glue["when_to_use"]])
    lines.extend(f"- {item}" for item in glue.get("reuse_guidance") or [])
    lines.extend(["", "## Evidence Event IDs"])
    lines.extend(f"- {eid}" for eid in source_event_ids)
    return "\n".join(lines).strip()


def recipe_schema_version(meta: Dict[str, Any]) -> str:
    """v2 iff the recipe carries the structured-schema marker; anything else
    (including pre-amendment-3 prose recipes) is legacy v1."""
    return RECIPE_SCHEMA_V2 if meta.get("recipe_schema") == RECIPE_SCHEMA_V2 else RECIPE_SCHEMA_V1


def merge_base_recipe(items: Iterable[Dict[str, Any]], family: str) -> Optional[Dict[str, Any]]:
    """The newest active v2 recipe of the family — the merge base.

    Legacy v1 prose recipes are never merge bases (amendment 3 migration
    rule: mark them v1, leave them, distill new events to v2)."""
    best: Optional[Dict[str, Any]] = None
    best_ts = -1.0
    for item in active_recipes(items):
        meta = item_meta(item)
        if recipe_schema_version(meta) != RECIPE_SCHEMA_V2:
            continue
        if meta.get("task_family") != family:
            continue
        try:
            ts = float(meta.get("created_at") or 0)
        except (TypeError, ValueError):
            ts = 0.0
        if ts >= best_ts:
            best, best_ts = item, ts
    return best



def apply_reuse_feedback(meta: Dict[str, Any], *, success: bool, when: Optional[int] = None) -> Dict[str, Any]:
    """Reinforcement update for one receipted reuse of a recipe (amendment 1).

    A verified reuse (the reuse run completed with the recipe in its retrieval
    set) increments salience; a failed/stale reuse decays it. Pure function —
    persistence is the caller's concern (Track C applies this per reuse run).
    """
    updated = dict(meta)
    at = int(when if when is not None else time.time())
    reuse_count = int(updated.get("reuse_count") or 0)
    failed_count = int(updated.get("failed_reuse_count") or 0)
    try:
        confidence = float(updated.get("confidence", CONFIDENCE_INITIAL))
    except (TypeError, ValueError):
        confidence = CONFIDENCE_INITIAL
    if success:
        reuse_count += 1
        confidence = min(CONFIDENCE_MAX, confidence + CONFIDENCE_INCREMENT)
        updated["last_verified_reuse_at"] = at
    else:
        failed_count += 1
        confidence = max(CONFIDENCE_MIN, confidence - CONFIDENCE_DECAY)
        updated["last_failed_reuse_at"] = at
    updated["reuse_count"] = reuse_count
    updated["failed_reuse_count"] = failed_count
    updated["confidence"] = round(confidence, 4)
    return updated

# ---------------------------------------------------------------------------
# Metering — m12_metering attribution shape, mirrored (never imported).
# ---------------------------------------------------------------------------
#: Per-call attribution rows in ``cookbook_metering.jsonl``.
USAGE_RECORD_SCHEMA = "dml.m16.cookbook-distillation-usage.v1"
#: The aggregate ledger keeps the frozen M12 lifecycle ledger's exact shape so
#: ``m12_metering`` validators/delta tooling can consume it. This is the
#: integration side: the shape is mirrored, the frozen module is not imported.
LEDGER_SCHEMA = "dml.m12.lifecycle-cost-ledger.v1"
LEDGER_FILENAME = "cookbook_lifecycle_ledger.json"
METERING_LOG_FILENAME = "cookbook_metering.jsonl"
USAGE_SOURCE_CONSUMER = "consumer"
USAGE_SOURCE_UNKNOWN = "unknown"
_LEDGER_BUCKETS = ("write", "maintenance")
#: Counter names deliberately identical to m12_metering's closed bucket shape.
_LEDGER_COUNTERS = (
    "summarizer_calls",
    "failed_calls",
    "known_input_tokens",
    "known_output_tokens",
    "unknown_usage_calls",
)

#: Consumer-reported usage of the most recent backend dispatch. Reset at the
#: start of every call; ``None`` after monkeypatched/failed/unknown-usage
#: calls so a stale value can never leak into a later call's attribution.
_LAST_USAGE: Optional[Dict[str, Any]] = None


def last_usage() -> Optional[Dict[str, Any]]:
    """Consumer-reported usage of the latest backend call, or None."""
    return copy.deepcopy(_LAST_USAGE)


def _set_last_usage(usage: Optional[Dict[str, Any]]) -> None:
    global _LAST_USAGE
    _LAST_USAGE = copy.deepcopy(usage) if usage else None


def _usage_from_counts(input_tokens: Any, output_tokens: Any) -> Optional[Dict[str, Any]]:
    """Admit usage only from a consumer's own report; otherwise unknown."""
    if type(input_tokens) is int and type(output_tokens) is int and input_tokens >= 0 and output_tokens >= 0:
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "usage_source": USAGE_SOURCE_CONSUMER,
        }
    return None


def zero_lifecycle_cost_ledger() -> Dict[str, Any]:
    """A new exact architectural-zero ledger in the m12 shape."""
    bucket = {name: 0 for name in _LEDGER_COUNTERS}
    bucket["input_tokens"] = 0
    bucket["output_tokens"] = 0
    return {
        "schema_version": LEDGER_SCHEMA,
        "write": dict(bucket),
        "maintenance": dict(bucket),
    }


def _finalize_bucket(bucket: Dict[str, Any]) -> None:
    if bucket["unknown_usage_calls"]:
        bucket["input_tokens"] = None
        bucket["output_tokens"] = None
    else:
        bucket["input_tokens"] = bucket["known_input_tokens"]
        bucket["output_tokens"] = bucket["known_output_tokens"]


def load_lifecycle_ledger(storage_dir: Path) -> Dict[str, Any]:
    path = storage_dir / LEDGER_FILENAME
    if not path.exists():
        return zero_lifecycle_cost_ledger()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return zero_lifecycle_cost_ledger()
    if not isinstance(data, dict) or data.get("schema_version") != LEDGER_SCHEMA:
        return zero_lifecycle_cost_ledger()
    ledger = zero_lifecycle_cost_ledger()
    for bucket_name in _LEDGER_BUCKETS:
        source = data.get(bucket_name)
        if not isinstance(source, dict):
            continue
        target = ledger[bucket_name]
        for name in _LEDGER_COUNTERS:
            if type(source.get(name)) is int and source[name] >= 0:
                target[name] = source[name]
        _finalize_bucket(target)
    return ledger


def record_distillation_call(
    storage_dir: Path,
    *,
    ok: bool,
    backend: str,
    model: str,
    usage: Optional[Dict[str, Any]],
    source_event_ids: Iterable[str],
    event_count: int,
    dry_run: bool,
    error: Optional[str] = None,
    prompt_template_sha256: str = COOKBOOK_PROMPT_TEMPLATE_SHA256,
    task_family: Optional[str] = None,
    distillation_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Record one distillation call as write-side maintenance.

    Appends the attribution row to ``cookbook_metering.jsonl`` and folds the
    call into the ``maintenance`` bucket of ``cookbook_lifecycle_ledger.json``
    (m12 shape). Returns the recorded row.
    """
    storage_dir.mkdir(parents=True, exist_ok=True)
    row = {
        "schema_version": USAGE_RECORD_SCHEMA,
        "recorded_at": int(time.time()),
        "bucket": "maintenance",
        "phase": "cookbook-distillation",
        "ok": bool(ok),
        "dry_run": bool(dry_run),
        "backend": backend,
        "model_id": model,
        "prompt_template_sha256": prompt_template_sha256,
        "input_tokens": usage.get("input_tokens") if usage else None,
        "output_tokens": usage.get("output_tokens") if usage else None,
        "usage_source": usage.get("usage_source") if usage else USAGE_SOURCE_UNKNOWN,
        "event_count": event_count,
        "source_event_ids": [str(eid) for eid in source_event_ids],
    }
    if task_family:
        row["task_family"] = task_family
    if distillation_mode:
        row["distillation_mode"] = distillation_mode
    if error:
        row["error"] = clean_text(error, 300)
    log_path = storage_dir / METERING_LOG_FILENAME
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    ledger = load_lifecycle_ledger(storage_dir)
    bucket = ledger["maintenance"]
    bucket["summarizer_calls"] += 1
    if not ok:
        bucket["failed_calls"] += 1
    if usage is None:
        bucket["unknown_usage_calls"] += 1
    else:
        bucket["known_input_tokens"] += usage["input_tokens"]
        bucket["known_output_tokens"] += usage["output_tokens"]
    _finalize_bucket(bucket)
    ledger_path = storage_dir / LEDGER_FILENAME
    ledger_path.write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return row

# ---------------------------------------------------------------------------
# Event loading / selection (unchanged semantics).
# ---------------------------------------------------------------------------

def redact_sensitive(text: str) -> str:
    return _SENSITIVE_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", text or "")

def clean_text(value: Any, limit: int = 1200) -> str:
    if isinstance(value, (dict, list)):
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except Exception:
            text = str(value)
    else:
        text = str(value or "")
    text = " ".join(text.split())
    text = redact_sensitive(text)
    return text[:limit].rstrip()

def clean_recipe_text(value: Any, limit: int = 6000) -> str:
    """Model-output cleaning for recipes: redact and truncate, keep newlines.

    The OpenAI-compatible backend returns Markdown; collapsing whitespace (as
    ``clean_text`` does for the legacy Ollama path) would destroy the recipe's
    section structure, so this path preserves line breaks.
    """
    text = str(value or "").strip()
    text = redact_sensitive(text)
    return text[:limit].rstrip()

def load_state_items(storage_dir: Path) -> List[Dict[str, Any]]:
    state = storage_dir / "dml_state.jsonl"
    if not state.exists():
        return []
    items: List[Dict[str, Any]] = []
    with state.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Header/checksum rows are not memory items.
            if line_no == 1 and obj.get("type") == "daystrom_dml.memory":
                continue
            if isinstance(obj, dict):
                items.append(obj)
    return items

def item_meta(item: Dict[str, Any]) -> Dict[str, Any]:
    meta = item.get("meta")
    return meta if isinstance(meta, dict) else {}

def event_id(item: Dict[str, Any]) -> str:
    raw = str(item.get("id") or "")
    if raw:
        return raw
    meta = item_meta(item)
    seed = "\n".join([
        str(item.get("timestamp") or ""),
        str(meta.get("tool_name") or ""),
        str(meta.get("tool_outcome") or ""),
        str(item.get("text") or meta.get("summary") or ""),
    ])
    return hashlib.sha256(seed.encode("utf-8", errors="ignore")).hexdigest()[:16]

def covered_event_ids(items: Iterable[Dict[str, Any]]) -> set:
    covered = set()
    for item in items:
        meta = item_meta(item)
        if meta.get("memory_class") != "tool_cookbook_recipe":
            continue
        ids = meta.get("source_event_ids")
        if isinstance(ids, list):
            covered.update(str(x) for x in ids if x)
    return covered

def pending_tool_events(items: Iterable[Dict[str, Any]], *, limit: int = 12) -> List[Dict[str, Any]]:
    all_items = list(items)
    covered = covered_event_ids(all_items)
    events: List[Dict[str, Any]] = []
    for item in all_items:
        meta = item_meta(item)
        if meta.get("memory_class") != "tool_cookbook_event":
            continue
        if meta.get("memory_state") == "quarantined":
            continue
        eid = event_id(item)
        if eid in covered:
            continue
        text = clean_text(item.get("text") or meta.get("summary") or "", 900)
        if not text or _TOOL_LOG_NOISE_RE.search(text):
            # Tool-output boilerplate should not become cookbook material.
            continue
        # raw_text feeds the deterministic verbatim extractor — redacted and
        # whitespace-normalized but NOT truncated to the prompt budget, so a
        # long command's tail is never silently cut.
        raw_text = redact_sensitive(
            " ".join(str(item.get("text") or meta.get("summary") or "").split())
        )[:_RAW_EVENT_TEXT_LIMIT]
        events.append({
            "event_id": eid,
            "tool_name": clean_text(meta.get("tool_name"), 80),
            "outcome": clean_text(meta.get("tool_outcome"), 40),
            "duration": meta.get("tool_duration_seconds"),
            "text": text,
            "raw_text": raw_text,
        })
    return events[-limit:]

def build_cookbook_prompt(events: List[Dict[str, Any]]) -> str:
    event_lines = []
    for idx, event in enumerate(events, 1):
        duration = event.get("duration")
        dur = f", duration={duration}s" if duration is not None else ""
        event_lines.append(
            f"{idx}. id={event['event_id']} tool={event.get('tool_name') or 'unknown'} "
            f"outcome={event.get('outcome') or 'unknown'}{dur}\n   {event['text']}"
        )
    return f"{COOKBOOK_PROMPT_TEMPLATE_V2}\n{chr(10).join(event_lines)}"

def build_cookbook_merge_prompt(existing_glue: Dict[str, Any], events: List[Dict[str, Any]]) -> str:
    """Merge prompt (amendments 1+3): the model refreshes ONLY the glue prose;
    the worker unions the verbatim steps deterministically."""
    event_lines = []
    for idx, event in enumerate(events, 1):
        duration = event.get("duration")
        dur = f", duration={duration}s" if duration is not None else ""
        event_lines.append(
            f"{idx}. id={event['event_id']} tool={event.get('tool_name') or 'unknown'} "
            f"outcome={event.get('outcome') or 'unknown'}{dur}\n   {event['text']}"
        )
    glue_json = json.dumps(existing_glue or {}, ensure_ascii=False, sort_keys=True)
    template = COOKBOOK_MERGE_PROMPT_TEMPLATE_V2.replace("{glue}", glue_json)
    return f"{template}\n{chr(10).join(event_lines)}"

# ---------------------------------------------------------------------------
# Backends.
# ---------------------------------------------------------------------------

def call_ollama(prompt: str, *, model: str = _DEFAULT_MODEL, base_url: str = _DEFAULT_OLLAMA_URL, timeout: float = 120.0) -> str:
    _set_last_usage(None)
    url = base_url.rstrip("/") + "/api/generate"
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "num_ctx": 4096},
    }).encode("utf-8")
    request = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama cookbook model call failed: {exc}") from exc
    _set_last_usage(_usage_from_counts(data.get("prompt_eval_count"), data.get("eval_count")))
    text = clean_text(data.get("response") or "", 6000)
    if not text:
        raise RuntimeError("Ollama cookbook model returned an empty response")
    return text

def call_openai(
    prompt: str,
    *,
    model: str,
    base_url: str = _DEFAULT_OPENAI_URL,
    timeout: float = 120.0,
    max_retries: int = 2,
    backoff_range: Tuple[float, float] = _DEFAULT_BACKOFF_RANGE,
    max_tokens: int = _OPENAI_MAX_OUTPUT_TOKENS,
    api_key: Optional[str] = None,
    sleep=time.sleep,
    rng=random.uniform,
) -> str:
    """One OpenAI-compatible chat completion at temperature 0.

    On HTTP 429 the call backs off a random interval in ``backoff_range``
    (90-150s on the measured stack) and retries, up to ``max_retries`` extra
    attempts. Usage is consumer-reported only, exposed via ``last_usage()``.
    """
    _set_last_usage(None)
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    attempts = max(0, int(max_retries)) + 1
    data: Dict[str, Any] = {}
    for attempt in range(attempts):
        request = urllib.request.Request(url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < attempts - 1:
                sleep(float(rng(*backoff_range)))
                continue
            raise RuntimeError(f"OpenAI-compatible cookbook model call failed: {exc}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenAI-compatible cookbook model call failed: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError("OpenAI-compatible cookbook model returned a non-object response")
    usage = data.get("usage")
    if isinstance(usage, dict):
        _set_last_usage(_usage_from_counts(usage.get("prompt_tokens"), usage.get("completion_tokens")))
    choices = data.get("choices")
    message = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    text = clean_recipe_text(content or "", 6000)
    if not text:
        raise RuntimeError("OpenAI-compatible cookbook model returned an empty response")
    return text

def build_recipe_meta(
    *,
    source_event_ids: List[str],
    model: str,
    backend: str,
    task_family: Optional[str],
    distillation_mode: str,
    supersedes_recipe_ids: Optional[List[str]],
    reuse_count: int,
    failed_reuse_count: int,
    confidence: float,
    consolidation_count: int,
    last_verified_reuse_at: Optional[int] = None,
    last_failed_reuse_at: Optional[int] = None,
    recipe_schema: str = RECIPE_SCHEMA_V2,
    worked_steps: Optional[List[Dict[str, Any]]] = None,
    gotchas: Optional[List[Dict[str, Any]]] = None,
    step_provenance: Optional[List[Dict[str, Any]]] = None,
    glue: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The stored recipe meta — the amendment-1/2/3 recipe schema (v2)."""
    meta: Dict[str, Any] = {
        "source": "hermes-tool-cookbook-worker",
        "phase": "cookbook-distillation",
        "memory_class": "tool_cookbook_recipe",
        "source_event_ids": list(source_event_ids),
        "summary_source": "hermes_daystrom_cookbook_worker_v2",
        "cookbook_model": model,
        "cookbook_backend": backend,
        "cookbook_prompt_template_sha256": (
            COOKBOOK_MERGE_PROMPT_TEMPLATE_SHA256 if distillation_mode == "merge"
            else COOKBOOK_PROMPT_TEMPLATE_SHA256
        ),
        # Amendment 1: reinforcing, advisory recipe metadata.
        # Amendment 2: domain-organized book of knowledge — the menu fields
        # (domain, confidence, reuse_count) support menu-not-flood retrieval.
        "recipe_role": RECIPE_ROLE_ADVISORY,
        "domain": task_family,
        "task_family": task_family,
        "distillation_mode": distillation_mode,
        "supersedes_recipe_ids": list(supersedes_recipe_ids or []),
        "reuse_count": int(reuse_count),
        "failed_reuse_count": int(failed_reuse_count),
        "confidence": float(confidence),
        "consolidation_count": int(consolidation_count),
        "created_at": int(time.time()),
        # Amendment 3 (fix 2): structured extractive schema — verbatim steps,
        # per-line provenance, sanitized model glue. The provider's menu reads
        # worked_steps/gotchas for the inline key excerpts.
        "recipe_schema": recipe_schema,
        "worked_steps": list(worked_steps or []),
        "gotchas": list(gotchas or []),
        "step_provenance": list(step_provenance or []),
        "glue": dict(glue or {}),
    }
    if last_verified_reuse_at is not None:
        meta["last_verified_reuse_at"] = int(last_verified_reuse_at)
    if last_failed_reuse_at is not None:
        meta["last_failed_reuse_at"] = int(last_failed_reuse_at)
    return meta


def ingest_cookbook(
    cookbook: str,
    *,
    launcher: Path,
    storage_dir: Path,
    config_path: Optional[Path],
    session_id: str,
    tenant_id: str,
    client_id: str,
    source_event_ids: List[str],
    model: str,
    backend: str = _DEFAULT_BACKEND,
    timeout: float = 60.0,
    task_family: Optional[str] = None,
    distillation_mode: str = "fresh",
    supersedes_recipe_ids: Optional[List[str]] = None,
    reuse_count: int = 0,
    failed_reuse_count: int = 0,
    confidence: float = CONFIDENCE_INITIAL,
    consolidation_count: int = 0,
    last_verified_reuse_at: Optional[int] = None,
    last_failed_reuse_at: Optional[int] = None,
    recipe_schema: str = RECIPE_SCHEMA_V2,
    worked_steps: Optional[List[Dict[str, Any]]] = None,
    gotchas: Optional[List[Dict[str, Any]]] = None,
    step_provenance: Optional[List[Dict[str, Any]]] = None,
    glue: Optional[Dict[str, Any]] = None,
) -> None:
    meta = build_recipe_meta(
        source_event_ids=source_event_ids,
        model=model,
        backend=backend,
        task_family=task_family,
        distillation_mode=distillation_mode,
        supersedes_recipe_ids=supersedes_recipe_ids,
        reuse_count=reuse_count,
        failed_reuse_count=failed_reuse_count,
        confidence=confidence,
        consolidation_count=consolidation_count,
        last_verified_reuse_at=last_verified_reuse_at,
        last_failed_reuse_at=last_failed_reuse_at,
        recipe_schema=recipe_schema,
        worked_steps=worked_steps,
        gotchas=gotchas,
        step_provenance=step_provenance,
        glue=glue,
    )
    cmd = [
        str(launcher),
        "--no-require-gpu",
        "--storage-dir", str(storage_dir),
    ]
    if config_path:
        cmd.extend(["--config-path", str(config_path)])
    cmd.extend([
        "ingest",
        "--kind", "action",
        # Track A contract: cookbook records ingest unchunked — chunking splits
        # the worked steps from their gotchas and floods the menu with fragments.
        "--no-chunk",
        "--session-id", session_id,
        "--tenant-id", tenant_id,
        "--client-id", client_id,
        "--summary-policy", "cheap",
        "--no-filter-noise",
        "--meta", json.dumps(meta, separators=(",", ":")),
        "--text", cookbook,
    ])
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or proc.stdout[:500] or f"ingest failed rc={proc.returncode}")

def run_worker(
    *,
    storage_dir: Path,
    launcher: Optional[Path] = None,
    config_path: Optional[Path] = None,
    session_id: str = "hermes-default",
    tenant_id: str = "openclaw",
    client_id: str = "hermes",
    model: str = _DEFAULT_MODEL,
    backend: str = _DEFAULT_BACKEND,
    base_url: str = _DEFAULT_OPENAI_URL,
    api_key: Optional[str] = None,
    max_retries: int = 2,
    ollama_url: str = _DEFAULT_OLLAMA_URL,
    min_events: int = 1,
    limit: int = 12,
    dry_run: bool = False,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    if backend not in ("ollama", "openai"):
        raise ValueError(f"unsupported cookbook backend: {backend}")
    items = load_state_items(storage_dir)
    events = pending_tool_events(items, limit=limit)
    if len(events) < min_events:
        return {"ok": True, "distilled": False, "reason": "not_enough_events", "pending_events": len(events)}

    # Amendment 1: consolidation. New events of the same task family merge
    # into the existing active recipe (repetition consolidates) instead of
    # forking a duplicate; the merged recipe supersedes its base.
    family = task_family_key(events)
    new_ids = [event["event_id"] for event in events]

    # Amendment 3 fix 2: deterministic verbatim extraction from the source
    # events — the recipe's citable facts NEVER go through the model.
    new_worked, new_gotchas = split_steps(extract_event_step(event) for event in events)

    # Amendment 3 migration rule: only v2 (structured) recipes are merge
    # bases; legacy v1 prose recipes are left in place, never superseded.
    base = merge_base_recipe(items, family)
    if base is not None:
        base_meta = item_meta(base)
        base_glue = base_meta.get("glue")
        prompt = build_cookbook_merge_prompt(base_glue if isinstance(base_glue, dict) else {}, events)
        distillation_mode = "merge"
        template_sha = COOKBOOK_MERGE_PROMPT_TEMPLATE_SHA256
        prior_ids = [str(x) for x in base_meta.get("source_event_ids") or [] if x]
        source_ids = prior_ids + [eid for eid in new_ids if eid not in prior_ids]
        # Deterministic union: verbatim steps/gotchas merge, deduped by exact
        # command string, provenance unioned.
        worked = merge_step_lists(structured_steps_from_meta(base_meta, "worked_steps"), new_worked)
        gotchas = merge_step_lists(structured_steps_from_meta(base_meta, "gotchas"), new_gotchas)
        try:
            base_confidence = float(base_meta.get("confidence", CONFIDENCE_INITIAL))
        except (TypeError, ValueError):
            base_confidence = CONFIDENCE_INITIAL
        reinforcement = {
            "reuse_count": int(base_meta.get("reuse_count") or 0),
            "failed_reuse_count": int(base_meta.get("failed_reuse_count") or 0),
            "confidence": round(min(CONFIDENCE_MAX, base_confidence + CONFIDENCE_INCREMENT), 4),
            "consolidation_count": int(base_meta.get("consolidation_count") or 0) + 1,
            "supersedes_recipe_ids": [recipe_id(base)],
            "last_verified_reuse_at": base_meta.get("last_verified_reuse_at"),
            "last_failed_reuse_at": base_meta.get("last_failed_reuse_at"),
        }
    else:
        prompt = build_cookbook_prompt(events)
        distillation_mode = "fresh"
        template_sha = COOKBOOK_PROMPT_TEMPLATE_SHA256
        source_ids = new_ids
        worked, gotchas = new_worked, new_gotchas
        reinforcement = {
            "reuse_count": 0,
            "failed_reuse_count": 0,
            "confidence": CONFIDENCE_INITIAL,
            "consolidation_count": 0,
            "supersedes_recipe_ids": [],
            "last_verified_reuse_at": None,
            "last_failed_reuse_at": None,
        }
    _set_last_usage(None)
    try:
        if backend == "openai":
            raw_glue = call_openai(
                prompt, model=model, base_url=base_url, timeout=timeout,
                max_retries=max_retries, api_key=api_key,
            )
        else:
            raw_glue = call_ollama(prompt, model=model, base_url=ollama_url, timeout=timeout)
    except Exception as exc:
        # Failed distillations are metered (maintenance bucket, failed_calls)
        # and the source events stay pending — nothing is marked covered.
        record_distillation_call(
            storage_dir, ok=False, backend=backend, model=model,
            usage=last_usage(), source_event_ids=new_ids,
            event_count=len(events), dry_run=dry_run, error=str(exc),
            prompt_template_sha256=template_sha,
            task_family=family, distillation_mode=distillation_mode,
        )
        raise
    usage = last_usage()
    # The model wrote ONLY glue prose; sanitize it fail-closed (anything
    # command-shaped is stripped; unparseable output -> deterministic
    # fallback) and assemble the recipe from the verbatim steps.
    glue = parse_glue_output(raw_glue, events=events, family=family)
    provenance = step_provenance_lines(worked, gotchas)
    cookbook = render_recipe_text(glue, worked, gotchas, source_ids)
    if not dry_run:
        if launcher is None:
            raise ValueError("launcher is required unless dry_run=True")
        try:
            ingest_cookbook(
                cookbook,
                launcher=launcher,
                storage_dir=storage_dir,
                config_path=config_path,
                session_id=session_id,
                tenant_id=tenant_id,
                client_id=client_id,
                source_event_ids=source_ids,
                model=model,
                backend=backend,
                timeout=timeout,
                task_family=family,
                distillation_mode=distillation_mode,
                recipe_schema=RECIPE_SCHEMA_V2,
                worked_steps=worked,
                gotchas=gotchas,
                step_provenance=provenance,
                glue=glue,
                **reinforcement,
            )
        except Exception as exc:
            # The model call was consumed even though the ingest failed —
            # meter it (failed) so the ledger never loses a real call.
            record_distillation_call(
                storage_dir, ok=False, backend=backend, model=model,
                usage=usage, source_event_ids=new_ids,
                event_count=len(events), dry_run=dry_run,
                error=f"ingest: {exc}",
                prompt_template_sha256=template_sha,
                task_family=family, distillation_mode=distillation_mode,
            )
            raise
    metering_row = record_distillation_call(
        storage_dir, ok=True, backend=backend, model=model,
        usage=usage, source_event_ids=new_ids,
        event_count=len(events), dry_run=dry_run,
        prompt_template_sha256=template_sha,
        task_family=family, distillation_mode=distillation_mode,
    )
    return {
        "ok": True,
        "distilled": True,
        "dry_run": dry_run,
        "backend": backend,
        "model": model,
        "prompt_template_sha256": template_sha,
        "task_family": family,
        "distillation_mode": distillation_mode,
        "recipe_schema": RECIPE_SCHEMA_V2,
        "glue_source": glue["glue_source"],
        "glue": glue,
        "worked_steps": worked,
        "gotchas": gotchas,
        "step_provenance": provenance,
        "supersedes_recipe_ids": reinforcement["supersedes_recipe_ids"],
        "confidence": reinforcement["confidence"],
        "reuse_count": reinforcement["reuse_count"],
        "consolidation_count": reinforcement["consolidation_count"],
        "usage": usage,
        "metering": metering_row,
        "event_count": len(events),
        "source_event_ids": source_ids,
        "cookbook": cookbook,
        "cookbook_preview": cookbook[:1000],
    }

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Distill DML tool outcome events into cookbook recipes.")
    parser.add_argument("--storage-dir", required=True, type=Path)
    parser.add_argument("--launcher", type=Path)
    parser.add_argument("--config-path", type=Path)
    parser.add_argument("--session-id", default="hermes-default")
    parser.add_argument("--tenant-id", default="openclaw")
    parser.add_argument("--client-id", default="hermes")
    parser.add_argument("--backend", choices=("ollama", "openai"),
                        default=os.environ.get("DAYSTROM_COOKBOOK_BACKEND", _DEFAULT_BACKEND))
    parser.add_argument("--base-url", default=os.environ.get("DAYSTROM_COOKBOOK_BASE_URL", _DEFAULT_OPENAI_URL),
                        help="OpenAI-compatible base URL (backend=openai).")
    parser.add_argument("--api-key", default=os.environ.get("DAYSTROM_COOKBOOK_API_KEY"),
                        help="Optional bearer token for the OpenAI-compatible endpoint.")
    parser.add_argument("--max-retries", type=int, default=2,
                        help="Extra attempts after an HTTP 429 (90-150s backoff each).")
    parser.add_argument("--model", default=os.environ.get("DAYSTROM_COOKBOOK_MODEL", _DEFAULT_MODEL))
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_HOST", _DEFAULT_OLLAMA_URL))
    parser.add_argument("--min-events", type=int, default=1)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--watch", action="store_true", help="Run continuously instead of one-shot.")
    parser.add_argument("--interval", type=float, default=300.0, help="Seconds between watch ticks.")
    args = parser.parse_args(argv)
    watch = args.watch
    interval = args.interval
    delattr(args, "watch")
    delattr(args, "interval")
    if watch:
        while True:
            try:
                result = run_worker(**vars(args))
                print(json.dumps(result, ensure_ascii=False), flush=True)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), flush=True)
            time.sleep(max(1.0, interval))
    try:
        result = run_worker(**vars(args))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
