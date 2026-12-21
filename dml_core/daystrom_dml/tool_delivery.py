"""Opt-in first delivery of oversized text tool results, separate from M17 history.

Never edit the native transcript. Keep one instance per session. Only advertise
a handle after persisting the exact source in the session-local archive.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
from dataclasses import dataclass

_READ = {"read", "read_file"}
_SHELL = {"terminal", "exec", "bash", "shell", "search", "grep", "search_files"}
_STOP = re.compile(
    r"(?im)\b(?:failed|failure|errors?|critical|warning|denied|fatal|panic|exception|"
    r"traceback|unsafe|approval|timeout|timed out|not found|blocked|truncated|"
    r"dml_history_restore|DML excerpt|DML evidence)\b|^[-+]\+\+ |^@@ |^diff --git "
    r"|(?:exit(?:ed with)?[ _-]?(?:code|status)|returncode)\D{0,6}[1-9]"
)
_EXACT = re.compile(r"(?i)\b(verbatim|entire|unabridged|full file|all lines|every (?:line|row|record)|all (?:records|rows|components|files)|exact copy|physical line|largest|smallest|maximum|minimum|aggregate|whole (?:file|result)|total count|find all)\b")
_WORD = re.compile(r"[a-zA-Z_][a-zA-Z_0-9-]{3,}")
_NOISE = set("file read tool this that path from into with what output command please your have using current return work results workspace".split())
_IMPORTANT = re.compile(r"(?i)^\s*(?:\d+\s*[:|→]\s*)?(?:class |def |function |export |summary|total|result|passed|tests? |status|assert |score|metric|verification)")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Evidence:
    handle: str
    sha256: str
    source: str
    excerpt: str


def _table(text: str) -> str | None:
    """Only pack flat homogeneous tables when the original bytes round-trip."""
    if not text.startswith("[") or not text.rstrip().endswith("]"):
        return None
    try:
        items = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(items, list) or len(items)<10 or not isinstance(items[0],dict):
        return None
    keys = list(items[0])
    if not keys or any(not isinstance(x,dict) or list(x)!=keys for x in items):
        return None
    rows=[list(item.values()) for item in items]
    if any(type(v) not in (int,str,bool,type(None)) for row in rows for v in row):
        return None
    packed = json.dumps({"columns":keys,"rows":rows},ensure_ascii=False,separators=(",",":"))
    decoded=json.loads(packed)
    restored=[dict(zip(decoded["columns"],row)) for row in decoded["rows"]]
    formats=({},{"separators":(",",":")},{"indent":2})
    if not any(json.dumps(restored,ensure_ascii=asc,**style)==text.rstrip()
               for style in formats for asc in (True,False)):
        return None
    return packed


class Delivery:
    """In-memory, bounded, immutable excerpts. No spill, no lookup across sessions."""

    def __init__(self, budget: int = 2200, capacity: int = 4_000_000):
        self.budget = budget
        self.capacity = capacity
        self.used = 0
        self.records: dict[str, Evidence] = {}
        self.by_digest: dict[str, str] = {}

    def restore(self, handle: str) -> str:
        entry = self.records[handle]
        if entry.handle != handle or _sha(entry.source) != entry.sha256:
            raise ValueError("evidence integrity check failed")
        return entry.source

    def select(self, tool: str, raw: str, query: str = "") -> Evidence | None:
        if tool not in _READ | _SHELL or not isinstance(raw, str) or not 4096 <= len(raw) <= 64000:
            return None
        if _EXACT.search(query) or "\x00" in raw:
            return None
        digest = _sha(raw)
        if digest in self.by_digest:
            return self.records[self.by_digest[digest]]
        size = len(raw.encode())
        if self.used + size > self.capacity:
            return None
        if tool in _SHELL and not _STOP.search(raw):
            packed = _table(raw)
            if packed and len(packed.encode())+200 < size*.7:
                handle = "tool-" + secrets.token_hex(12)
                view = "[DML table, all values in column order. Original: /inputs/dml_history_restore "+handle+"]\n"+packed
                entry = Evidence(handle, digest, raw, view)
                self.records[handle]=entry
                self.by_digest[digest]=handle
                self.used+=size
                return entry
        if _STOP.search(raw) and not (tool=="read_file" and raw.startswith("{")):
            return None
        # Only unwrap a successful shell envelope when all other fields are known.
        body = raw
        field = "output"
        if raw.lstrip().startswith(("{", "[")):
            try:
                obj = json.loads(raw)
            except (ValueError, RecursionError):
                if raw.lstrip().startswith("{"):
                    return None
            else:
                if (tool=="read_file" and isinstance(obj,dict) and obj.get("truncated") is False
                        and isinstance(obj.get("content"),str) and not obj.get("error")
                        and all(type(v) in (int,bool) for k,v in obj.items() if k!="content")):
                    field="content"
                elif not (tool in _SHELL and isinstance(obj, dict) and
                        type(obj.get("exit_code")) is int and obj["exit_code"] == 0
                        and isinstance(obj.get("output"), str)
                        and not obj.get("error") and set(obj) <= {"output","exit_code","error"}):
                    return None
                body = obj[field]
                if _STOP.search(body) or body.lstrip().startswith(("{", "[")):
                    return None
        lines = body.splitlines()
        if len(lines) < 12 or len(lines) > 3500 or max(map(len, lines)) > 640:
            return None
        terms = set(_WORD.findall(query[-1800:].lower())) - _NOISE
        def rank(i: int) -> tuple[int, int]:
            text = lines[i]
            hits = len(terms.intersection(_WORD.findall(text.lower())))
            return (-8 * hits - 2 * int(bool(_IMPORTANT.match(text))), i)
        keep = {0, 1, len(lines)-1, len(lines)-2}
        cost = lambda i: len(lines[i].encode()) + 10
        remaining = self.budget - 280 - sum(map(cost, keep))
        if remaining < 256:
            return None
        for i in sorted(range(2, len(lines)-2), key=rank):
            if remaining < 16:
                break
            for j in (i, i+1, i-1):
                if j not in keep and cost(j) <= remaining:
                    keep.add(j)
                    remaining -= cost(j)
        handle = "tool-" + secrets.token_hex(12)
        header = (f"[DML excerpt, {len(keep)}/{len(lines)} lines. Incomplete evidence. "
                  f"Before relying on missing details or replacing a file, recover the original "
                  f"with /inputs/dml_history_restore {handle}]\n")
        excerpt = header + "\n".join(f"{i+1}| {lines[i]}" for i in sorted(keep))
        if body is not raw:
            excerpt = json.dumps({**obj, field:excerpt}, ensure_ascii=False)
        if len(excerpt.encode()) >= min(self.budget + 256, size * 0.7):
            return None
        entry = Evidence(handle, digest, raw, excerpt)
        self.records[handle] = entry
        self.by_digest[digest] = handle
        self.used += size
        return entry
