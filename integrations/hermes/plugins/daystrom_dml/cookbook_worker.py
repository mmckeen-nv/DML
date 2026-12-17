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

#: v2 of the cookbook distillation prompt — the M13/v3 canonical-preservation
#: lesson applied to recipe distillation plus the M16 amendment-2 recipe
#: schema: a first-class GOTCHAS section (failures are as load-bearing as
#: successes — a blocked/failed call is gotcha material, never noise) and a
#: Domain / Application header, organized per application domain.
#: Exact commands, paths, identifiers and values from the source events are
#: canonical and must be copied character for character (verbatim and
#: terminal), never paraphrased.
#: Everything up to the ``Events:`` marker is the pinned template; the event
#: lines are appended verbatim by ``build_cookbook_prompt``.
COOKBOOK_PROMPT_TEMPLATE_V2 = textwrap.dedent("""\
    You are the local Daystrom DML cookbook worker. Distill these agent tool-call
    outcome events into a reusable cookbook for future related runs.

    Rules:
    - Do not include secrets, tokens, API keys, raw logs, embeddings, or transcript wrappers.
    - Canonical preservation (non-negotiable): every command, file path, identifier,
      URL, flag, and value that appears in a source event is canonical. Copy each one
      character for character, exactly as the source event wrote it — never rephrase,
      normalize, recapitalize, reorder, abbreviate, or drop it. A recipe that
      paraphrases a command or path is a failure, not a summary.
    - Keep a canonical statement terminal: after copying an exact command, path, or
      value, do not append extra words to that line; commentary goes on its own line.
    - Extract BOTH paths: every success lands in Worked (what worked, when to reuse
      it, exact command/path verbatim); every failure or blocked call lands in
      Gotchas (what failed, why, and the don't-do) — a failed or blocked tool call
      is gotcha material, never noise to drop.
    - The recipe is advisory, not a rule: phrase reuse guidance as recommendations,
      never obligations.
    - Prefer concise operational guidance over narrative.
    - Output Markdown only with these sections:
      # Tool Cookbook
      ## Domain / Application
      ## Worked
      ## Gotchas
      ## Reuse Next Time
      ## Evidence Event IDs

    Events:""")
COOKBOOK_PROMPT_TEMPLATE_SHA256 = hashlib.sha256(
    COOKBOOK_PROMPT_TEMPLATE_V2.encode("utf-8")
).hexdigest()

#: Merge variant (M16 charter amendments 1-2): distillation CONSOLIDATES new
#: events into an existing same-family recipe instead of forking a duplicate,
#: and new failures merge into the existing recipe's Gotchas section — the
#: merge rule applies to gotchas exactly as to worked steps. The output
#: replaces the existing recipe (the new record supersedes it); the
#: canonical-preservation contract is identical to the fresh template.
COOKBOOK_MERGE_PROMPT_TEMPLATE_V2 = textwrap.dedent("""\
    You are the local Daystrom DML cookbook worker. Merge new agent tool-call
    outcome events into an EXISTING cookbook recipe for the same task family.
    Consolidate — do not fork: the output is ONE updated recipe that replaces
    the existing one.

    Rules:
    - Do not include secrets, tokens, API keys, raw logs, embeddings, or transcript wrappers.
    - Canonical preservation (non-negotiable): every command, file path, identifier,
      URL, flag, and value that appears in the existing recipe or the new events is
      canonical. Copy each one character for character, exactly as written — never
      rephrase, normalize, recapitalize, reorder, abbreviate, or drop it. A recipe
      that paraphrases a command or path is a failure, not a summary.
    - Keep a canonical statement terminal: after copying an exact command, path, or
      value, do not append extra words to that line; commentary goes on its own line.
    - Merge BOTH paths: new successes merge into Worked; new failures and blocked
      calls merge into the existing recipe's Gotchas (what failed, why, and the
      don't-do) — a failed or blocked tool call is gotcha material, never noise to
      drop. Keep the existing recipe's still-valid worked steps AND gotchas.
    - Drop a step or gotcha only when a new event contradicts it, and say so in one line.
    - The recipe is advisory, not a rule: phrase reuse guidance as recommendations,
      never obligations.
    - Prefer concise operational guidance over narrative.
    - Output Markdown only with these sections:
      # Tool Cookbook
      ## Domain / Application
      ## Worked
      ## Gotchas
      ## Reuse Next Time
      ## Evidence Event IDs
    - The Evidence Event IDs section must list every evidence event id — the
      existing recipe's ids and the new events' ids.

    Existing recipe:
    <<<RECIPE
    {recipe}
    RECIPE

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
        events.append({
            "event_id": eid,
            "tool_name": clean_text(meta.get("tool_name"), 80),
            "outcome": clean_text(meta.get("tool_outcome"), 40),
            "duration": meta.get("tool_duration_seconds"),
            "text": text,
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

def build_cookbook_merge_prompt(existing_recipe: str, events: List[Dict[str, Any]]) -> str:
    """Merge prompt (amendment 1): consolidate new events into the recipe."""
    event_lines = []
    for idx, event in enumerate(events, 1):
        duration = event.get("duration")
        dur = f", duration={duration}s" if duration is not None else ""
        event_lines.append(
            f"{idx}. id={event['event_id']} tool={event.get('tool_name') or 'unknown'} "
            f"outcome={event.get('outcome') or 'unknown'}{dur}\n   {event['text']}"
        )
    template = COOKBOOK_MERGE_PROMPT_TEMPLATE_V2.replace("{recipe}", existing_recipe.strip())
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
) -> Dict[str, Any]:
    """The stored recipe meta — the amendment-1/2 recipe schema."""
    meta: Dict[str, Any] = {
        "source": "hermes-tool-cookbook-worker",
        "phase": "cookbook-distillation",
        "memory_class": "tool_cookbook_recipe",
        "source_event_ids": list(source_event_ids),
        "summary_source": "ollama_cookbook_worker_v1",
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
    base = latest_family_recipe(items, family)
    new_ids = [event["event_id"] for event in events]
    if base is not None:
        base_meta = item_meta(base)
        base_text = str(base.get("text") or "")
        prompt = build_cookbook_merge_prompt(base_text, events)
        distillation_mode = "merge"
        template_sha = COOKBOOK_MERGE_PROMPT_TEMPLATE_SHA256
        prior_ids = [str(x) for x in base_meta.get("source_event_ids") or [] if x]
        source_ids = prior_ids + [eid for eid in new_ids if eid not in prior_ids]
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
            cookbook = call_openai(
                prompt, model=model, base_url=base_url, timeout=timeout,
                max_retries=max_retries, api_key=api_key,
            )
        else:
            cookbook = call_ollama(prompt, model=model, base_url=ollama_url, timeout=timeout)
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
    if not dry_run:
        if launcher is None:
            raise ValueError("launcher is required unless dry_run=True")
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
            **reinforcement,
        )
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
