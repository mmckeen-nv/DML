"""M16 amendment 3 (r2): menu rows carry the recipe's KEY gotchas inline
(bounded, ellipsis-truncated, verbatim-traceable to the recipe) and drilling
is NORMATIVE — the drill tool description says call it FIRST on a domain
match, and the menu gains a 'Matching cookbook available' header iff a row's
domain/purpose lexically matches the current prompt. The whole menu stays
under the charter's 1024-est-token clause (est = ceil(chars/4), mirroring
scripts/m16_battery/scorer.py).
"""

import json

from integrations.hermes.plugins.daystrom_dml import (
    DaystromDMLProvider,
    _COOKBOOK_DRILLDOWN_TOOL,
    _COOKBOOK_MENU_KEY_EXCERPT_CHARS,
    _COOKBOOK_MENU_MATCH_HEADER,
    _COOKBOOK_MENU_MAX_ROWS,
    _COOKBOOK_MENU_ROW_CHARS,
    _COOKBOOK_MENU_ROW_CHARS_WITH_KEY,
    _cookbook_key_excerpt,
    _cookbook_menu_block,
    _cookbook_menu_row,
)


def _est_tokens(text: str) -> int:
    return -(-len(text) // 4)


def _provider(store_dir):
    provider = DaystromDMLProvider()
    provider.enable_memory = True
    provider.sync_turns = True
    provider.tenant_id = "hermes-m16"
    provider.store_dir = store_dir
    return provider


def _write_store(store_dir, records):
    state = store_dir / "dml_state.jsonl"
    lines = [json.dumps({"type": "daystrom_dml.memory", "version": 1})]
    lines.extend(json.dumps(r) for r in records)
    state.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _recipe(recipe_id, *, domain, summary, confidence=0.5, worked=None, gotchas=None, text=""):
    meta = {
        "memory_class": "tool_cookbook_recipe",
        "tenant_id": "hermes-m16",
        "task_family": domain,
        "summary": summary,
        "confidence": confidence,
    }
    if worked is not None:
        meta["worked_steps"] = worked
    if gotchas is not None:
        meta["gotchas"] = gotchas
    return {"id": recipe_id, "text": text, "meta": meta}


def test_inline_key_excerpt_from_structured_meta_with_provenance():
    """The owner's Rhino MCP example shape at menu level: worked + DON'T."""
    item = _recipe(
        "r1",
        domain="rhino-mcp",
        summary="Drive Rhino massing objects through the MCP server.",
        confidence=0.8,
        worked=[{"text": "python via run_script", "confidence": 0.9}],
        gotchas=[
            {"text": "don't try C# — python only", "confidence": 0.7},
            {"text": "low confidence gotcha", "confidence": 0.1},
        ],
    )
    row = _cookbook_menu_row(item)
    assert "Rhino" not in row or "[rhino-mcp]" in row
    assert "worked: python via run_script" in row
    assert "DON'T: don't try C# — python only" in row
    # Highest-confidence gotcha wins; the weak one stays out.
    assert "low confidence gotcha" not in row
    # Provenance: the excerpt payloads are verbatim substrings of the recipe meta.
    assert "python via run_script" in json.dumps(item["meta"])
    excerpt = _cookbook_key_excerpt(item)
    assert len(excerpt) <= _COOKBOOK_MENU_KEY_EXCERPT_CHARS


def test_inline_key_excerpt_markdown_fallback():
    body = (
        "# Tool Cookbook\n## Domain / Application\nterminal:pytest\n"
        "## Worked\n- PYTHONPATH=dml_core pytest -q\n"
        "## Gotchas\n- no PYTHONPATH fails on import\n"
        "## Reuse Next Time\n- reuse\n## Evidence Event IDs\n- abc\n"
    )
    item = _recipe("r2", domain="terminal:pytest", summary="Run the Hermes suite.", text=body)
    row = _cookbook_menu_row(item)
    assert "worked: PYTHONPATH=dml_core pytest -q" in row
    assert "DON'T: no PYTHONPATH fails on import" in row
    # The fallback does not leak section headers into the row.
    assert "##" not in row
    assert "Evidence Event IDs" not in row


def test_key_excerpt_bounded_and_truncated_with_ellipsis():
    long_gotcha = "don't " + "x" * 200
    item = _recipe(
        "r3",
        domain="terminal:kubectl",
        summary="Roll restarts for the staging cluster.",
        gotchas=[{"text": long_gotcha, "confidence": 0.9}],
    )
    excerpt = _cookbook_key_excerpt(item)
    assert len(excerpt) <= _COOKBOOK_MENU_KEY_EXCERPT_CHARS
    assert excerpt.endswith("…")
    row = _cookbook_menu_row(item)
    assert len(row) <= _COOKBOOK_MENU_ROW_CHARS_WITH_KEY


def test_key_excerpt_redacts_secrets():
    item = _recipe(
        "r4",
        domain="terminal:curl",
        summary="Deploy hook via curl.",
        gotchas=[{"text": "deploy rejected with token=abc123", "confidence": 0.9}],
    )
    row = _cookbook_menu_row(item)
    assert "abc123" not in row
    assert "token=[REDACTED]" in row


def test_row_without_key_material_keeps_amendment2_shape():
    item = _recipe("r5", domain="repo-chores", summary="Tidy stale branches.")
    row = _cookbook_menu_row(item)
    assert " | " not in row
    assert len(row) <= _COOKBOOK_MENU_ROW_CHARS


def test_match_header_appears_iff_row_matches():
    items = [
        _recipe(
            "r6",
            domain="rhino-mcp",
            summary="Drive Rhino massing objects through the MCP server.",
            worked=["python via run_script"],
            gotchas=["don't try C#"],
        )
    ]
    matched = _cookbook_menu_block(items, query="Drive Rhino MCP massing objects for the plaza model")
    assert matched.splitlines()[0] == _COOKBOOK_MENU_MATCH_HEADER
    assert _COOKBOOK_MENU_MATCH_HEADER.index("drill") >= 0
    unmatched = _cookbook_menu_block(items, query="Tidy stale git branches in the repo")
    assert _COOKBOOK_MENU_MATCH_HEADER not in unmatched
    # No query (retrieval-path callers without a prompt) never headers.
    assert _COOKBOOK_MENU_MATCH_HEADER not in _cookbook_menu_block(items)


def test_match_header_end_to_end_via_prefetch(tmp_path):
    provider = _provider(tmp_path)
    _write_store(tmp_path, [
        _recipe(
            "r7",
            domain="rhino-mcp",
            summary="Drive Rhino massing objects through the MCP server.",
            confidence=0.8,
            worked=[{"text": "python via run_script", "confidence": 0.9}],
            gotchas=[{"text": "the server accepts python, not C#", "confidence": 0.8}],
        )
    ])
    block = provider.prefetch("Change materials on the Rhino MCP massing model")
    assert "=== Daystrom DML Cookbook Menu ===" in block
    assert _COOKBOOK_MENU_MATCH_HEADER in block
    assert "worked: python via run_script" in block
    assert "DON'T: the server accepts python, not C#" in block

    other = provider.prefetch("Summarize yesterday's discord thread")
    assert _COOKBOOK_MENU_MATCH_HEADER not in other


def test_menu_budget_worst_case_under_1024_est_tokens(tmp_path):
    """Header + 8 rows, all with max-length purposes and gotchas, stays under
    the charter's menu clause (est = ceil(chars/4), mirroring the scorer)."""
    records = []
    for i in range(_COOKBOOK_MENU_MAX_ROWS + 2):  # 10 records; menu caps at 8
        records.append(_recipe(
            f"w{i}",
            domain=f"terminal:tool{i}-with-a-rather-long-domain-name",
            summary=("A deliberately long purpose line for the worst-case menu budget test "
                     "that exercises the purpose cap with verbose wording.")[: 200],
            confidence=0.9,
            worked=[{"text": "worked " + "w" * 200, "confidence": 0.9}],
            gotchas=[{"text": "don't " + "g" * 200, "confidence": 0.9}],
        ))
    provider = _provider(tmp_path)
    _write_store(tmp_path, records)

    block = provider.prefetch("terminal task")
    rows = [line for line in block.splitlines() if line.startswith("- Cookbook [")]
    assert len(rows) == _COOKBOOK_MENU_MAX_ROWS
    assert _COOKBOOK_MENU_MATCH_HEADER in block  # 'terminal' matches every row
    assert all("…" in row for row in rows)  # excerpts truncated at the bound
    assert _est_tokens(block) <= 1024

    # Same bound on the raw block path (no sentinel header).
    items = [json.loads(line) for line in (tmp_path / "dml_state.jsonl").read_text().splitlines()[1:]]
    raw = _cookbook_menu_block(items, query="terminal task")
    assert _est_tokens(raw) <= 1024


def test_drill_tool_description_makes_drilling_normative():
    provider = DaystromDMLProvider()
    provider.enable_memory = True
    schema = provider.get_tool_schemas()[0]
    assert schema["name"] == _COOKBOOK_DRILLDOWN_TOOL
    description = schema["description"]
    assert "FIRST" in description
    assert "matches a listed cookbook domain" in description
    assert "worked steps" in description
