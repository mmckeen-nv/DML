"""Hermes session transcript extraction and metric counting for the M16 battery.

Transcript sources, in priority order (all under the profile's HERMES_HOME):

1. ``state.db`` — the canonical SQLite session store. Sessions carry
   ``tool_call_count`` and messages carry per-call records; we recompute from
   messages rather than trusting the rollup so the counting logic is uniform
   and unit-testable.
2. ``sessions/*.jsonl`` — line-delimited transcripts (fallback for profile
   builds that mirror transcripts to disk).

Counted metrics per run:
- ``tool_calls``: every tool invocation in assistant ``tool_calls`` arrays.
- ``invalid_actions``: tool-result messages whose content/effect marks the
  call as failed (error text, non-zero exit, missing file, denied action).
  Heuristic by necessity — the patterns are declared here, not tuned per run.
- ``wall_seconds``: measured by the harness stopwatch; the session row's
  ``ended_at - started_at`` is recorded as a cross-check.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

_ERROR_PATTERNS = [
    re.compile(r"(?i)\btraceback \(most recent call last\)"),
    re.compile(r"(?i)\bcommand not found\b"),
    re.compile(r"(?i)\bno such file or directory\b"),
    re.compile(r"(?i)\bpermission denied\b"),
    re.compile(r"(?i)^error[:\s]"),
    re.compile(r"(?i)\bsyntaxerror\b"),
    re.compile(r"(?i)\bexited with (?:code|status) [1-9]"),
    re.compile(r'"exit_code":\s*[1-9]'),
    re.compile(r"(?i)\btool call failed\b"),
    re.compile(r"(?i)\binvalid (?:action|tool|arguments)\b"),
]

_ERROR_DISPOSITIONS = {"error", "failed", "denied", "rejected", "blocked"}


def is_error_result(content: Optional[str], disposition: Optional[str] = None) -> bool:
    """Heuristic: does this tool-result message represent an invalid/failed action?"""
    if disposition and disposition.lower() in _ERROR_DISPOSITIONS:
        return True
    if not content:
        return False
    head = content[:4000]
    return any(p.search(head) for p in _ERROR_PATTERNS)


def parse_tool_calls(raw: Optional[str]) -> List[Dict[str, Any]]:
    """Parse an assistant message's tool_calls JSON into a list of calls."""
    if not raw:
        return []
    try:
        calls = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    if isinstance(calls, dict):
        calls = [calls]
    if not isinstance(calls, list):
        return []
    return [c for c in calls if isinstance(c, dict)]


def tool_call_name(call: Dict[str, Any]) -> str:
    fn = call.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        return str(fn["name"])
    return str(call.get("name") or call.get("tool_name") or "unknown")


def count_messages(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Count tool calls and invalid actions over normalized message dicts.

    Each message dict needs: ``role``; for assistant messages ``tool_calls``
    (JSON string or list); for tool messages ``content`` and optional
    ``effect_disposition``.
    """
    tool_calls = 0
    invalid = 0
    calls_by_tool: Dict[str, int] = {}
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            for call in parse_tool_calls(msg.get("tool_calls") if isinstance(msg.get("tool_calls"), str) else json.dumps(msg.get("tool_calls")) if msg.get("tool_calls") else None):
                tool_calls += 1
                name = tool_call_name(call)
                calls_by_tool[name] = calls_by_tool.get(name, 0) + 1
        elif role == "tool":
            if is_error_result(msg.get("content"), msg.get("effect_disposition")):
                invalid += 1
    return {"tool_calls": tool_calls, "invalid_actions": invalid, "calls_by_tool": calls_by_tool}


def _db_messages(db: sqlite3.Connection, session_id: str) -> List[Dict[str, Any]]:
    # api_content carries the API-facing user payload (prompt + per-turn memory
    # injections such as the cookbook menu); content alone hides prefetch
    # injections from the scorer. api_content is NULL for assistant/tool rows,
    # so COALESCE changes only injected user turns. Older/synthetic schemas may
    # lack the column — fall back to content. (Pre-run alignment 2026-12-16.)
    cols = {r[1] for r in db.execute("PRAGMA table_info(messages)").fetchall()}
    content_expr = "COALESCE(api_content, content)" if "api_content" in cols else "content"
    rows = db.execute(
        f"SELECT role, {content_expr}, tool_calls, effect_disposition, timestamp FROM messages "
        "WHERE session_id = ? ORDER BY timestamp, id",
        (session_id,),
    ).fetchall()
    return [
        {"role": r[0], "content": r[1], "tool_calls": r[2], "effect_disposition": r[3], "timestamp": r[4]}
        for r in rows
    ]


def find_run_session(
    hermes_home: Path,
    started_after: float,
    cwd: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Locate the state.db session a battery run produced.

    Matches the newest session started after ``started_after`` whose ``cwd``
    equals the run workdir when ``cwd`` is given; falls back to the newest
    session in the window.
    """
    db_path = hermes_home / "state.db"
    if not db_path.exists():
        return None
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = db.execute(
            "SELECT id, started_at, ended_at, cwd, tool_call_count FROM sessions "
            "WHERE started_at >= ? ORDER BY started_at",
            (started_after,),
        ).fetchall()
        if not rows:
            return None
        chosen = None
        if cwd:
            for row in rows:
                if row[3] == cwd:
                    chosen = row
        if chosen is None:
            chosen = rows[-1]
        session_id, started_at, ended_at, session_cwd, rollup_tool_calls = chosen
        messages = _db_messages(db, session_id)
        counts = count_messages(messages)
        return {
            "source": "state.db",
            "session_id": session_id,
            "started_at": started_at,
            "ended_at": ended_at,
            "cwd": session_cwd,
            "session_wall_seconds": (ended_at - started_at) if ended_at else None,
            "rollup_tool_call_count": rollup_tool_calls,
            "messages": messages,
            **counts,
        }
    finally:
        db.close()


def find_jsonl_transcript(hermes_home: Path, started_after: float) -> Optional[Dict[str, Any]]:
    """Fallback: parse the newest sessions/*.jsonl transcript in the window."""
    sessions_dir = hermes_home / "sessions"
    if not sessions_dir.is_dir():
        return None
    candidates = [p for p in sessions_dir.glob("*.jsonl") if p.stat().st_mtime >= started_after - 1]
    if not candidates:
        return None
    path = max(candidates, key=lambda p: p.stat().st_mtime)
    messages: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("role"):
            messages.append(obj)
    counts = count_messages(messages)
    return {"source": str(path), "session_id": path.stem, "messages": messages, **counts}


def collect_transcript(
    hermes_home: Path,
    started_after: float,
    cwd: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Extract the run transcript, preferring state.db over jsonl files."""
    return find_run_session(hermes_home, started_after, cwd=cwd) or find_jsonl_transcript(hermes_home, started_after)
