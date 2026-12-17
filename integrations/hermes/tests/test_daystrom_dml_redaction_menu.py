"""M16 Track A: pin the provider redaction contract on realistic tool-log
shapes, the MENU-NOT-FLOOD injection shape (charter amendment 2), and the
drill-down tool contract.

Redaction contract (declared): credential-like sensitive fields — api keys,
tokens, secrets, passwords, authorization/bearer values — in key=value or
key: value form (including prefixed env vars and JSON quoted keys) are
redacted before persistence. Absolute paths are NOT redacted: exact useful
paths/commands are the cookbook's payload. Secrets in *results* and *args*
must never reach the ingest text or meta.
"""

import json

from integrations.hermes.plugins.daystrom_dml import (
    DaystromDMLProvider,
    _COOKBOOK_MENU_ROW_CHARS_WITH_KEY,
    _cookbook_menu_block,
    _cookbook_menu_row,
    _redact_sensitive,
)


def _provider():
    provider = DaystromDMLProvider()
    provider.enable_memory = True
    provider.sync_turns = True
    provider._session_id = "session-redaction"
    return provider


def _ingest_text_and_meta(calls):
    assert len(calls) == 1
    args = calls[0]
    return args[args.index("--text") + 1], json.loads(args[args.index("--meta") + 1])


def test_redaction_covers_realistic_secret_shapes():
    leaked = [
        "OPENAI_API_KEY=sk-live-abc123",
        'Authorization: Bearer eyJhbGciOiJ9.payload.sig',
        '"token": "abc123"',
        "GITHUB_TOKEN=ghp_secret99",
        "password: hunter2",
        "client_secret = s3cr3t-v4lue",
    ]
    for shape in leaked:
        redacted = _redact_sensitive(shape)
        assert "[REDACTED]" in redacted, shape
        for secret in ("sk-live-abc123", "eyJhbGciOiJ9", "abc123", "ghp_secret99", "hunter2", "s3cr3t-v4lue"):
            assert secret not in redacted, (shape, secret)


def test_redaction_leaves_benign_text_and_paths():
    # Paths and ordinary uses of the keyword are the cookbook's payload.
    assert _redact_sensitive("token budget 800, capacity 4000") == "token budget 800, capacity 4000"
    keep = "ls /Users/alice/dev/project && echo 2 passed"
    assert _redact_sensitive(keep) == keep


def test_on_tool_result_redacts_secrets_in_args_and_result(monkeypatch):
    provider = _provider()
    calls = []
    monkeypatch.setattr(provider, "_run_cli", lambda args, *, timeout=None: calls.append(args) or {"ok": True})

    provider.on_tool_result(
        "terminal",
        {
            "command": "curl -H 'Authorization: Bearer eyJhbGciOiJ9.payload.sig' https://api.example.com",
            "workdir": "/Users/alice/dev/DML-test-run",
            "api_key": "sk-live-abc123",
        },
        '{"exit_code": 0, "output": "ok GITHUB_TOKEN=ghp_secret99 saved"}',
        success=True,
        duration=1.2,
    )

    text, meta = _ingest_text_and_meta(calls)
    for secret in ("eyJhbGciOiJ9", "sk-live-abc123", "ghp_secret99"):
        assert secret not in text, secret
        assert secret not in json.dumps(meta), secret
    assert "api_key=[REDACTED]" in text
    # Paths stay: the declared contract redacts credentials, not locations.
    assert "/Users/alice/dev/DML-test-run" in text


def test_on_tool_result_redacts_task_and_call_ids(monkeypatch):
    provider = _provider()
    calls = []
    monkeypatch.setattr(provider, "_run_cli", lambda args, *, timeout=None: calls.append(args) or {"ok": True})

    provider.on_tool_result(
        "terminal",
        {"command": "true"},
        '{"exit_code":0,"output":"done"}',
        success=True,
        duration=0.4,
        task_id="task token=abc123",
        tool_call_id="call secret: s3cr3t",
        metadata={"platform": "cli", "execution_context": "password=hunter2"},
    )

    _, meta = _ingest_text_and_meta(calls)
    assert meta["task_id"] == "task token=[REDACTED]"
    assert meta["tool_call_id"] == "call secret: [REDACTED]" or "s3cr3t" not in meta["tool_call_id"]
    assert meta["execution_context"] == "password=[REDACTED]"
    assert meta["platform"] == "cli"


def test_cookbook_records_render_as_menu_rows_not_bodies():
    provider = DaystromDMLProvider()
    body = (
        "# Tool Cookbook\n## Situation\nLong multi-line recipe body with full commands.\n"
        "## Worked\npython -m pytest integrations/hermes/tests -q  # 37 passed\n" * 5
    )
    items = [
        {
            "id": "42",
            "text": body,
            "meta": {
                "memory_class": "tool_cookbook_recipe",
                "task_family": "pytest-workflows",
                "summary": "Pytest workflow for the Hermes plugin suite.",
                "confidence": 0.5,
                "reuse_count": 3,
            },
        },
        {
            "id": "7",
            "text": "Tool cookbook event: terminal outcome=failure. Action: command=ruff check. Result: error.",
            "meta": {
                "memory_class": "tool_cookbook_event",
                "tool_name": "terminal",
                "tool_outcome": "failure",
            },
        },
    ]
    context = provider._safe_context_from_payload({"items": items})

    menu_lines = [line for line in context.splitlines() if line.startswith("- Cookbook [")]
    assert len(menu_lines) == 2
    recipe_row = next(line for line in menu_lines if "id=42" in line)
    assert "[pytest-workflows]" in recipe_row
    assert "conf=0.50" in recipe_row
    assert "reused=3x" in recipe_row
    event_row = next(line for line in menu_lines if "id=7" in line)
    assert "outcome=failure" in event_row
    # MENU-NOT-FLOOD: no full bodies, bounded rows, drill-down hint present.
    assert "## Worked" not in context
    assert "## Situation" not in context
    assert "dml_cookbook_recipe" in context
    # Amendment 3 (r2): rows may carry a bounded inline key excerpt, so the
    # per-row bound is the with-key cap; the menu stays bounded overall.
    assert all(len(line) <= _COOKBOOK_MENU_ROW_CHARS_WITH_KEY for line in menu_lines)
    # Bounded token count: 8 rows max + hint, each row <= the with-key cap.
    assert len(context) <= 8 * _COOKBOOK_MENU_ROW_CHARS_WITH_KEY + 300


def test_cookbook_menu_row_redacts_secret_in_purpose():
    row = _cookbook_menu_row(
        {
            "id": "9",
            "text": "Tool cookbook event: terminal outcome=failure. Action: command=deploy --token abc123.",
            "meta": {
                "memory_class": "tool_cookbook_event",
                "tool_name": "terminal",
                "tool_outcome": "failure",
                "summary": "deploy failed; token=abc123 rejected",
            },
        }
    )
    assert "abc123" not in row
    assert "[REDACTED]" in row


def test_cookbook_menu_skips_quarantined_and_non_cookbook():
    assert _cookbook_menu_row({"id": "1", "text": "x", "meta": {"memory_class": "preference"}}) == ""
    assert _cookbook_menu_block([]) == ""


def test_drilldown_tool_schema_and_lookup(tmp_path):
    provider = _provider()
    schemas = provider.get_tool_schemas()
    assert [s["name"] for s in schemas] == ["dml_cookbook_recipe"]

    state = tmp_path / "dml_state.jsonl"
    record = {
        "id": "42",
        "text": "# Tool Cookbook\n## Worked\npytest -q worked. api_key=sk-live-abc123",
        "meta": {
            "memory_class": "tool_cookbook_recipe",
            "task_family": "pytest-workflows",
            "confidence": 0.74,
            "reuse_count": 2,
        },
    }
    other = {"id": "5", "text": "user prefers terseness", "meta": {"memory_class": "preference"}}
    state.write_text(
        json.dumps({"type": "daystrom_dml.memory", "version": 1}) + "\n"
        + json.dumps(record) + "\n"
        + json.dumps(other) + "\n",
        encoding="utf-8",
    )
    provider.store_dir = tmp_path

    hit = json.loads(provider.handle_tool_call("dml_cookbook_recipe", {"recipe_id": "42"}))
    assert hit["ok"] is True
    assert hit["memory_class"] == "tool_cookbook_recipe"
    assert hit["confidence"] == 0.74
    assert hit["reuse_count"] == 2
    assert "pytest -q worked" in hit["text"]
    # Drill-down bodies are redacted on the way out, same contract as capture.
    assert "sk-live-abc123" not in hit["text"]

    miss = json.loads(provider.handle_tool_call("dml_cookbook_recipe", {"recipe_id": "5"}))
    assert miss["ok"] is False  # non-cookbook records are not drill targets
    miss2 = json.loads(provider.handle_tool_call("dml_cookbook_recipe", {"recipe_id": "nope"}))
    assert miss2["ok"] is False
    empty = json.loads(provider.handle_tool_call("dml_cookbook_recipe", {}))
    assert empty["ok"] is False


def test_hermes_result_envelope_null_error_classifies_success(monkeypatch):
    # Hermes tool results always carry "error": null on success; the literal key
    # must not flip the outcome to failure (M16 Track A live-smoke finding).
    provider = _provider()
    calls = []
    monkeypatch.setattr(provider, "_run_cli", lambda args, *, timeout=None: calls.append(args) or {"ok": True})

    provider.on_tool_result(
        "terminal",
        {"command": "ls ~/dev/DML-test-run | wc -l"},
        '{"output": "17", "exit_code": 0, "error": null}',
        success=True,
        duration=0.3,
    )

    _, meta = _ingest_text_and_meta(calls)
    assert meta["tool_outcome"] == "success"
    assert meta["tool_success"] is True


def test_envelope_with_real_error_still_classifies_failure(monkeypatch):
    provider = _provider()
    calls = []
    monkeypatch.setattr(provider, "_run_cli", lambda args, *, timeout=None: calls.append(args) or {"ok": True})

    provider.on_tool_result(
        "terminal",
        {"command": "false"},
        '{"output": "", "exit_code": 1, "error": "command failed"}',
        success=False,
        duration=0.1,
    )

    _, meta = _ingest_text_and_meta(calls)
    assert meta["tool_outcome"] == "failure"


def test_retrieve_and_resume_pass_client_id(monkeypatch):
    provider = _provider()
    provider.client_id = "hermes"
    provider.tenant_id = "hermes-m16"
    calls = []
    monkeypatch.setattr(provider, "_run_cli", lambda args, *, timeout=None: calls.append(args) or {"items": []})

    provider._retrieve_block("pytest", "session-x")
    provider._resume_block("session-x")

    assert len(calls) == 2
    for args in calls:
        assert args[args.index("--client-id") + 1] == "hermes"
        assert args[args.index("--tenant-id") + 1] == "hermes-m16"


def _write_store(store_dir, records):
    state = store_dir / "dml_state.jsonl"
    lines = [json.dumps({"type": "daystrom_dml.memory", "version": 1})]
    lines.extend(json.dumps(r) for r in records)
    state.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_prefetch_serves_menu_index_synchronously(tmp_path):
    # MENU-NOT-FLOOD: prefetch() renders the bounded gist-level menu from a
    # direct store read — no subprocess, no full bodies — so it lands inside
    # Hermes' 8s external-prefetch budget on one-shot sessions.
    provider = _provider()
    provider.tenant_id = "hermes-m16"
    provider.store_dir = tmp_path
    _write_store(tmp_path, [
        {
            "id": "11",
            "timestamp": 1000.0,
            "text": "# Tool Cookbook\n## Worked\nFull body that must never be injected verbatim.",
            "meta": {
                "memory_class": "tool_cookbook_recipe",
                "tenant_id": "hermes-m16",
                "task_family": "pytest-workflows",
                "summary": "Run the Hermes plugin suite with pytest -q.",
                "confidence": 0.74,
                "reuse_count": 2,
            },
        },
        {
            "id": "12",
            "timestamp": 900.0,
            "text": "unrelated tenant row",
            "meta": {"memory_class": "tool_cookbook_event", "tenant_id": "other-tenant", "tool_name": "terminal"},
        },
        {
            "id": "13",
            "timestamp": 950.0,
            "text": "quarantined row",
            "meta": {
                "memory_class": "tool_cookbook_event",
                "tenant_id": "hermes-m16",
                "tool_name": "terminal",
                "memory_state": "quarantined",
            },
        },
    ])

    block = provider.prefetch("anything")
    assert "=== Daystrom DML Cookbook Menu ===" in block
    assert "- Cookbook [pytest-workflows]" in block
    assert "conf=0.74" in block
    assert "reused=2x" in block
    assert "id=11" in block
    assert "dml_cookbook_recipe" in block
    # Flood guards: no bodies, no foreign-tenant or quarantined rows.
    assert "## Worked" not in block
    assert "id=12" not in block
    assert "id=13" not in block
    # Bounded token count: well under 500 tokens (~4 chars/token).
    assert len(block) <= 1600


def test_prefetch_menu_respects_retrieval_policy_never(tmp_path):
    provider = _provider()
    provider.tenant_id = "hermes-m16"
    provider.store_dir = tmp_path
    provider.retrieval_policy = "never"
    _write_store(tmp_path, [
        {
            "id": "11",
            "timestamp": 1000.0,
            "text": "Tool cookbook event: terminal outcome=success. Action: command=true.",
            "meta": {"memory_class": "tool_cookbook_event", "tenant_id": "hermes-m16", "tool_name": "terminal"},
        }
    ])
    assert provider.prefetch("anything") == ""


def test_prefetch_consumes_queued_and_cached_recall(tmp_path):
    provider = _provider()
    provider.tenant_id = "hermes-m16"
    provider.store_dir = tmp_path
    _write_store(tmp_path, [])

    provider._queued_prefetch = "=== Daystrom DML Retrieved Memory ===\n- Memory: queued recall."
    block = provider.prefetch("next turn")
    assert "queued recall" in block
    assert provider._queued_prefetch == ""

    provider._write_recall_cache("old query", "=== Daystrom DML Retrieved Memory ===\n- Memory: cached recall.")
    block = provider.prefetch("another turn")
    assert "cached recall" in block
