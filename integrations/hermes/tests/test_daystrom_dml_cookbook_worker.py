"""Tests for the Daystrom DML Ollama cookbook worker."""

import importlib.util
import json
from pathlib import Path


COOKBOOK_WORKER_PATH = Path(__file__).resolve().parents[1] / "plugins" / "daystrom_dml" / "cookbook_worker.py"
_SPEC = importlib.util.spec_from_file_location("daystrom_dml_cookbook_worker", COOKBOOK_WORKER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
cw = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cw)


def _write_state(path: Path, records):
    path.mkdir(parents=True, exist_ok=True)
    state = path / "dml_state.jsonl"
    with state.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"type": "daystrom_dml.memory", "count": len(records)}) + "\n")
        for record in records:
            handle.write(json.dumps(record) + "\n")


def test_pending_tool_events_skips_events_already_covered_by_recipe(tmp_path):
    event = {
        "text": "Tool cookbook event: terminal outcome=success. Action: command=pytest. Result: 2 passed.",
        "timestamp": "1",
        "meta": {"memory_class": "tool_cookbook_event", "tool_name": "terminal", "tool_outcome": "success"},
    }
    eid = cw.event_id(event)
    _write_state(tmp_path, [
        event,
        {"text": "# Tool Cookbook", "meta": {"memory_class": "tool_cookbook_recipe", "source_event_ids": [eid]}},
    ])

    assert cw.pending_tool_events(cw.load_state_items(tmp_path)) == []


def test_build_cookbook_prompt_redacts_secrets():
    prompt = cw.build_cookbook_prompt([
        {
            "event_id": "evt1",
            "tool_name": "terminal",
            "outcome": "failure",
            "duration": 1.2,
            "text": cw.clean_text("Tool cookbook event: terminal. Action: command=run --api_key=abc123. Result: failed"),
        }
    ])

    assert "abc123" not in prompt
    assert "api_key=[REDACTED]" in prompt
    # Schema v2 (amendment 3 fix 2): the model writes glue prose ONLY — the
    # recipe sections are worker-assembled from verbatim event extractions.
    assert "glue prose" in prompt
    assert "Output JSON only" in prompt
    assert "evt1" in prompt  # event lines still land verbatim


def test_run_worker_dry_run_uses_ollama_and_does_not_ingest(monkeypatch, tmp_path):
    _write_state(tmp_path, [
        {
            "text": "Tool cookbook event: terminal outcome=success. Action: command=pytest. Result: 2 passed.",
            "timestamp": "1",
            "meta": {"memory_class": "tool_cookbook_event", "tool_name": "terminal", "tool_outcome": "success"},
        }
    ])
    prompts = []
    monkeypatch.setattr(cw, "call_ollama", lambda prompt, **kwargs: prompts.append((prompt, kwargs)) or "# Tool Cookbook\n## Situation\nTest\n## Evidence Event IDs\nevt")
    monkeypatch.setattr(cw, "ingest_cookbook", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not ingest")))

    result = cw.run_worker(storage_dir=tmp_path, dry_run=True, model="llama3:8b")

    assert result["ok"] is True
    assert result["distilled"] is True
    assert result["dry_run"] is True
    assert result["model"] == "llama3:8b"
    assert prompts
    assert "pytest" in prompts[0][0]


def test_run_worker_ingests_recipe_with_source_event_ids(monkeypatch, tmp_path):
    _write_state(tmp_path, [
        {
            "text": "Tool cookbook event: terminal outcome=failure. Action: command=bad. Result: Error: missing file.",
            "timestamp": "1",
            "meta": {"memory_class": "tool_cookbook_event", "tool_name": "terminal", "tool_outcome": "failure"},
        }
    ])
    # The model's prose NEVER becomes recipe content (schema v2): this fake
    # returns run-1-style markdown; only the deterministic extraction lands.
    monkeypatch.setattr(cw, "call_ollama", lambda prompt, **kwargs: "# Tool Cookbook\n## Failed / Blocked\nMissing file")
    ingests = []
    monkeypatch.setattr(cw, "ingest_cookbook", lambda cookbook, **kwargs: ingests.append((cookbook, kwargs)))

    result = cw.run_worker(storage_dir=tmp_path, launcher=Path("/fake/launcher"), dry_run=False, model="llama3:8b")

    assert result["distilled"] is True
    assert result["backend"] == "ollama"
    assert ingests
    cookbook, kwargs = ingests[0]
    assert "missing file" in cookbook  # deterministic gotcha detail from the event
    assert "`bad`" in cookbook  # verbatim terminal command, citable
    assert "Missing file" not in cookbook  # model prose never reaches the recipe
    assert kwargs["recipe_schema"] == cw.RECIPE_SCHEMA_V2
    assert kwargs["worked_steps"] == [] and len(kwargs["gotchas"]) == 1
    assert kwargs["gotchas"][0]["action"] == "bad"
    assert kwargs["source_event_ids"] == result["source_event_ids"]
    assert kwargs["model"] == "llama3:8b"


# ---------------------------------------------------------------------------
# M16 Track B: openai backend, canonical preservation, metering, idempotency.
# ---------------------------------------------------------------------------

import email.message  # noqa: E402
import hashlib  # noqa: E402
import urllib.error  # noqa: E402


def _sample_event(text, *, outcome="success", tool="terminal", ts="1"):
    return {
        "text": text,
        "timestamp": ts,
        "meta": {"memory_class": "tool_cookbook_event", "tool_name": tool, "tool_outcome": outcome},
    }


def _fake_urlopen(payloads, calls, failures=None):
    """Return a urlopen stand-in replaying failures then payloads, recording bodies."""
    failures = list(failures or [])

    class _Response:
        def __init__(self, payload):
            self._payload = payload

        def read(self, *args):
            return json.dumps(self._payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _open(request, timeout=None):
        calls.append(json.loads(request.data.decode("utf-8")))
        if failures:
            exc = failures.pop(0)
            if exc is not None:
                raise exc
        return _Response(payloads[len(calls) - 1])

    return _open


def _http_429():
    return urllib.error.HTTPError("http://x/v1/chat/completions", 429, "Too Many Requests", email.message.Message(), None)


def test_cookbook_prompt_template_is_pinned_glue_only_structured_extractive():
    """Schema v2 (amendment 3 fix 2): the pinned template forbids the model
    from authoring citable facts — it writes glue prose only; worked steps and
    gotchas are extracted verbatim from the events by deterministic code."""
    assert cw.COOKBOOK_PROMPT_TEMPLATE_SHA256 == hashlib.sha256(
        cw.COOKBOOK_PROMPT_TEMPLATE_V2.encode("utf-8")
    ).hexdigest()
    prompt = cw.build_cookbook_prompt([
        {
            "event_id": "evt1",
            "tool_name": "terminal",
            "outcome": "success",
            "duration": None,
            "text": "Tool cookbook event: terminal outcome=success. Action: command=rsync -a /src/ /dst/. Result: ok.",
        }
    ])
    assert prompt.startswith(cw.COOKBOOK_PROMPT_TEMPLATE_V2)
    assert "NEVER emit commands" in prompt
    assert "glue prose" in prompt
    assert "Facts never go through you" in prompt
    assert "command=rsync -a /src/ /dst/." in prompt  # source event text lands verbatim
    assert "Output JSON only" in prompt
    # Amendment 2: both paths extracted; failures are gotcha material, not noise.
    assert "gotcha material" in prompt
    assert "advisory" in prompt


def test_call_openai_uses_chat_completions_at_temp_zero_and_meters_consumer_usage(monkeypatch):
    calls = []
    payload = {
        "choices": [{"message": {"content": "# Tool Cookbook\n## Worked\nline two\n"}}],
        "usage": {"prompt_tokens": 123, "completion_tokens": 45},
    }
    monkeypatch.setattr(cw.urllib.request, "urlopen", _fake_urlopen([payload], calls))

    text = cw.call_openai("prompt text", model="qwen3-4b", base_url="http://192.168.50.133:8000/v1/")

    assert calls and len(calls) == 1
    body = calls[0]
    assert body["model"] == "qwen3-4b"
    assert body["temperature"] == 0.0
    assert body["stream"] is False
    assert body["messages"] == [{"role": "user", "content": "prompt text"}]
    assert text == "# Tool Cookbook\n## Worked\nline two"  # newlines preserved
    usage = cw.last_usage()
    assert usage == {"input_tokens": 123, "output_tokens": 45, "usage_source": "consumer"}


def test_call_openai_backs_off_90_to_150_seconds_on_429(monkeypatch):
    calls = []
    sleeps = []
    payload = {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    monkeypatch.setattr(
        cw.urllib.request, "urlopen", _fake_urlopen([payload, payload], calls, failures=[_http_429()])
    )

    text = cw.call_openai(
        "p", model="qwen3-4b", base_url="http://x/v1",
        sleep=sleeps.append, rng=lambda a, b: a,  # deterministic lower bound
    )

    assert text == "ok"
    assert len(calls) == 2
    assert sleeps == [90.0]
    assert 90.0 <= sleeps[0] <= 150.0


def test_call_openai_raises_after_429_retries_exhausted(monkeypatch):
    calls = []
    sleeps = []
    monkeypatch.setattr(
        cw.urllib.request, "urlopen",
        _fake_urlopen([{}, {}, {}], calls, failures=[_http_429(), _http_429(), _http_429()]),
    )

    try:
        cw.call_openai("p", model="qwen3-4b", base_url="http://x/v1", max_retries=2,
                       sleep=sleeps.append, rng=lambda a, b: 100.0)
    except RuntimeError as exc:
        assert "429" in str(exc)
    else:
        raise AssertionError("expected RuntimeError after 429 retries exhausted")
    assert len(calls) == 3
    assert sleeps == [100.0, 100.0]
    assert cw.last_usage() is None


def test_run_worker_openai_backend_records_metering_row_and_m12_shape_ledger(monkeypatch, tmp_path):
    _write_state(tmp_path, [
        _sample_event("Tool cookbook event: terminal outcome=success. Action: command=pytest -q. Result: 2 passed.")
    ])

    def fake_openai(prompt, **kwargs):
        cw._set_last_usage({"input_tokens": 200, "output_tokens": 60, "usage_source": "consumer"})
        return "# Tool Cookbook\n## Worked\npytest -q"

    monkeypatch.setattr(cw, "call_openai", fake_openai)

    result = cw.run_worker(
        storage_dir=tmp_path, backend="openai", base_url="http://192.168.50.133:8000/v1",
        model="qwen3-4b", dry_run=True,
    )

    assert result["backend"] == "openai"
    assert result["usage"] == {"input_tokens": 200, "output_tokens": 60, "usage_source": "consumer"}
    assert result["prompt_template_sha256"] == cw.COOKBOOK_PROMPT_TEMPLATE_SHA256

    log_rows = [
        json.loads(line)
        for line in (tmp_path / "cookbook_metering.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(log_rows) == 1
    row = log_rows[0]
    assert row["schema_version"] == "dml.m16.cookbook-distillation-usage.v1"
    assert row["bucket"] == "maintenance"
    assert row["ok"] is True
    assert row["backend"] == "openai"
    assert row["model_id"] == "qwen3-4b"
    assert row["prompt_template_sha256"] == cw.COOKBOOK_PROMPT_TEMPLATE_SHA256
    assert row["input_tokens"] == 200 and row["output_tokens"] == 60
    assert row["usage_source"] == "consumer"
    assert row["source_event_ids"] == result["source_event_ids"]

    ledger = json.loads((tmp_path / "cookbook_lifecycle_ledger.json").read_text(encoding="utf-8"))
    assert ledger["schema_version"] == "dml.m12.lifecycle-cost-ledger.v1"
    assert set(ledger) == {"schema_version", "write", "maintenance"}
    maintenance = ledger["maintenance"]
    assert maintenance["summarizer_calls"] == 1
    assert maintenance["failed_calls"] == 0
    assert maintenance["unknown_usage_calls"] == 0
    assert maintenance["known_input_tokens"] == 200
    assert maintenance["known_output_tokens"] == 60
    assert maintenance["input_tokens"] == 200
    assert maintenance["output_tokens"] == 60
    assert ledger["write"]["summarizer_calls"] == 0


def test_run_worker_unknown_usage_marks_ledger_tokens_none_never_fabricated(monkeypatch, tmp_path):
    _write_state(tmp_path, [
        _sample_event("Tool cookbook event: terminal outcome=success. Action: command=make test. Result: ok.")
    ])
    monkeypatch.setattr(cw, "call_ollama", lambda prompt, **kwargs: "# Tool Cookbook\n## Worked\nmake test")

    cw.run_worker(storage_dir=tmp_path, dry_run=True, model="llama3:8b")

    ledger = json.loads((tmp_path / "cookbook_lifecycle_ledger.json").read_text(encoding="utf-8"))
    maintenance = ledger["maintenance"]
    assert maintenance["summarizer_calls"] == 1
    assert maintenance["unknown_usage_calls"] == 1
    assert maintenance["input_tokens"] is None
    assert maintenance["output_tokens"] is None
    row = json.loads((tmp_path / "cookbook_metering.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["usage_source"] == "unknown"
    assert row["input_tokens"] is None and row["output_tokens"] is None


def test_failed_distillation_is_metered_and_events_are_retained(monkeypatch, tmp_path):
    event = _sample_event("Tool cookbook event: terminal outcome=failure. Action: command=bad. Result: Error: missing file.")
    _write_state(tmp_path, [event])

    def boom(prompt, **kwargs):
        raise RuntimeError("upstream down")

    monkeypatch.setattr(cw, "call_openai", boom)

    try:
        cw.run_worker(storage_dir=tmp_path, backend="openai", model="qwen3-4b", dry_run=True)
    except RuntimeError as exc:
        assert "upstream down" in str(exc)
    else:
        raise AssertionError("expected the backend failure to propagate")

    ledger = json.loads((tmp_path / "cookbook_lifecycle_ledger.json").read_text(encoding="utf-8"))
    maintenance = ledger["maintenance"]
    assert maintenance["summarizer_calls"] == 1
    assert maintenance["failed_calls"] == 1
    assert maintenance["unknown_usage_calls"] == 1
    row = json.loads((tmp_path / "cookbook_metering.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["ok"] is False
    assert "upstream down" in row["error"]

    # The failed distillation did not cover the event: it stays pending.
    pending = cw.pending_tool_events(cw.load_state_items(tmp_path))
    assert [e["event_id"] for e in pending] == [cw.event_id(event)]


def test_redistillation_never_duplicates_recipe(monkeypatch, tmp_path):
    event = _sample_event("Tool cookbook event: terminal outcome=success. Action: command=pytest -q. Result: 2 passed.")
    _write_state(tmp_path, [event])

    def fake_openai(prompt, **kwargs):
        cw._set_last_usage({"input_tokens": 10, "output_tokens": 5, "usage_source": "consumer"})
        return "# Tool Cookbook\n## Worked\npytest -q"

    def fake_ingest(cookbook, **kwargs):
        # Simulate the launcher ingest: append a real recipe record carrying
        # the source_event_ids so the coverage index sees it.
        state = tmp_path / "dml_state.jsonl"
        with state.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "text": cookbook,
                "meta": {
                    "memory_class": "tool_cookbook_recipe",
                    "source_event_ids": kwargs["source_event_ids"],
                },
            }) + "\n")

    monkeypatch.setattr(cw, "call_openai", fake_openai)
    monkeypatch.setattr(cw, "ingest_cookbook", fake_ingest)

    first = cw.run_worker(
        storage_dir=tmp_path, launcher=Path("/fake/launcher"),
        backend="openai", model="qwen3-4b", dry_run=False,
    )
    assert first["distilled"] is True

    calls_after_first = []
    monkeypatch.setattr(cw, "call_openai", lambda prompt, **kwargs: calls_after_first.append(prompt) or "x")
    second = cw.run_worker(
        storage_dir=tmp_path, launcher=Path("/fake/launcher"),
        backend="openai", model="qwen3-4b", dry_run=False,
    )

    assert second == {"ok": True, "distilled": False, "reason": "not_enough_events", "pending_events": 0}
    assert calls_after_first == []  # no second model dispatch
    recipes = [
        item for item in cw.load_state_items(tmp_path)
        if cw.item_meta(item).get("memory_class") == "tool_cookbook_recipe"
    ]
    assert len(recipes) == 1  # re-distillation never duplicates the recipe


# ---------------------------------------------------------------------------
# M16 charter amendment 1: reinforcing, advisory recipes; merge consolidation.
# ---------------------------------------------------------------------------


def _append_recipe(store_dir, text, meta):
    state = store_dir / "dml_state.jsonl"
    record = {"text": text, "meta": {"memory_class": "tool_cookbook_recipe", **meta}}
    with state.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def test_task_family_key_groups_by_tool_and_command_token():
    pytest_event = {"tool_name": "terminal", "text": "Action: command=pytest -q. Result: ok."}
    pytest_event_2 = {"tool_name": "terminal", "text": "Action: command=pytest dml_core/tests -x. Result: 1 failed."}
    ruff_event = {"tool_name": "terminal", "text": "Action: command=ruff check dml_core. Result: clean."}

    assert cw.task_family_key([pytest_event]) == "terminal:pytest"
    assert cw.task_family_key([pytest_event, pytest_event_2]) == "terminal:pytest"
    assert cw.task_family_key([ruff_event]) == "terminal:ruff"
    mixed = cw.task_family_key([pytest_event, ruff_event])
    assert mixed.startswith("mixed:")
    # Deterministic: the same batch shape always keys the same family.
    assert cw.task_family_key([ruff_event, pytest_event]) == mixed
    # No command token -> tool-only family.
    assert cw.task_family_key([{"tool_name": "read_file", "text": "read a file"}]) == "read_file"


def test_merge_prompt_is_pinned_glue_refresh_and_advisory():
    """Schema v2 merge: the prompt embeds the existing recipe's GLUE (JSON)
    for the model to refresh; the verbatim steps union deterministically."""
    assert cw.COOKBOOK_MERGE_PROMPT_TEMPLATE_SHA256 == hashlib.sha256(
        cw.COOKBOOK_MERGE_PROMPT_TEMPLATE_V2.encode("utf-8")
    ).hexdigest()
    prompt = cw.build_cookbook_merge_prompt(
        {"domain": "terminal:pytest", "purpose": "Run the pytest suite.",
         "when_to_use": "When code under test changes.", "reuse_guidance": ["Prefer the quiet flag."]},
        [{"event_id": "evt9", "tool_name": "terminal", "outcome": "failure",
          "duration": None, "text": "Action: command=pytest -q. Result: 1 failed."}],
    )
    assert prompt.startswith(cw.COOKBOOK_MERGE_PROMPT_TEMPLATE_V2.splitlines()[0])
    assert "NEVER emit commands" in prompt
    assert "advisory" in prompt
    assert "consolidate, do not fork" in prompt
    # The existing glue rides the prompt as JSON; the new event is verbatim.
    assert '"purpose": "Run the pytest suite."' in prompt
    assert "Prefer the quiet flag." in prompt
    assert "evt9" in prompt
    assert "command=pytest -q" in prompt


def test_apply_reuse_feedback_increments_on_verified_reuse_and_decays_on_failure():
    meta = {"confidence": cw.CONFIDENCE_INITIAL, "reuse_count": 0, "failed_reuse_count": 0}

    after_success = cw.apply_reuse_feedback(meta, success=True, when=1000)
    assert after_success["reuse_count"] == 1
    assert after_success["confidence"] == round(cw.CONFIDENCE_INITIAL + cw.CONFIDENCE_INCREMENT, 4)
    assert after_success["last_verified_reuse_at"] == 1000
    assert meta["reuse_count"] == 0  # pure function: input untouched

    after_failure = cw.apply_reuse_feedback(after_success, success=False, when=2000)
    assert after_failure["failed_reuse_count"] == 1
    assert after_failure["confidence"] == round(
        cw.CONFIDENCE_INITIAL + cw.CONFIDENCE_INCREMENT - cw.CONFIDENCE_DECAY, 4
    )
    assert after_failure["last_failed_reuse_at"] == 2000
    assert after_failure["last_verified_reuse_at"] == 1000

    # Bounds: confidence never exceeds MAX nor drops below MIN.
    high = {"confidence": cw.CONFIDENCE_MAX, "reuse_count": 50}
    assert cw.apply_reuse_feedback(high, success=True)["confidence"] == cw.CONFIDENCE_MAX
    low = {"confidence": cw.CONFIDENCE_MIN, "failed_reuse_count": 9}
    assert cw.apply_reuse_feedback(low, success=False)["confidence"] == cw.CONFIDENCE_MIN


def test_second_distillation_of_same_family_consolidates_and_increments(monkeypatch, tmp_path):
    """Amendment 1 pin: repetition merges into the existing recipe, bumps the
    reinforcement metadata, and never forks a duplicate active recipe.
    Amendment 3 fix 2: the merge unions verbatim steps deterministically; the
    model only refreshes glue prose."""
    batch1 = [
        _sample_event("Tool cookbook event: terminal outcome=success. Action: command=pytest -q. Result: 2 passed.", ts="1"),
    ]
    _write_state(tmp_path, batch1)
    ingested = []

    def fake_openai(prompt, **kwargs):
        cw._set_last_usage({"input_tokens": 50, "output_tokens": 20, "usage_source": "consumer"})
        ingested.append(("prompt", prompt))
        n = len([p for kind, p in ingested if kind == "prompt"])
        return json.dumps({
            "domain": "terminal:pytest",
            "purpose": f"Running the pytest suite [round {n}].",
            "when_to_use": "When code covered by pytest changes.",
            "reuse_guidance": ["Prefer the quiet flag."],
        })

    def fake_ingest(cookbook, **kwargs):
        _append_recipe(tmp_path, cookbook, {
            "source_event_ids": kwargs["source_event_ids"],
            "task_family": kwargs["task_family"],
            "distillation_mode": kwargs["distillation_mode"],
            "supersedes_recipe_ids": kwargs["supersedes_recipe_ids"],
            "reuse_count": kwargs["reuse_count"],
            "confidence": kwargs["confidence"],
            "consolidation_count": kwargs["consolidation_count"],
            "recipe_schema": kwargs["recipe_schema"],
            "worked_steps": kwargs["worked_steps"],
            "gotchas": kwargs["gotchas"],
            "step_provenance": kwargs["step_provenance"],
            "glue": kwargs["glue"],
            "created_at": 1000 + len(ingested),
        })
        ingested.append(("kwargs", kwargs))

    monkeypatch.setattr(cw, "call_openai", fake_openai)
    monkeypatch.setattr(cw, "ingest_cookbook", fake_ingest)

    first = cw.run_worker(storage_dir=tmp_path, launcher=Path("/fake/launcher"),
                          backend="openai", model="qwen3-4b")
    assert first["distillation_mode"] == "fresh"
    assert first["task_family"] == "terminal:pytest"
    assert first["confidence"] == cw.CONFIDENCE_INITIAL
    assert first["consolidation_count"] == 0
    assert first["supersedes_recipe_ids"] == []
    # Verbatim extraction: the worked step IS the receipted command.
    assert [s["action"] for s in first["worked_steps"]] == ["pytest -q"]
    assert first["gotchas"] == []

    # Second batch: same family (terminal:pytest), new events.
    batch2 = [
        _sample_event("Tool cookbook event: terminal outcome=failure. Action: command=pytest -q. Result: 1 failed - assertion drift.", outcome="failure", ts="2"),
    ]
    state = tmp_path / "dml_state.jsonl"
    with state.open("a", encoding="utf-8") as handle:
        for event in batch2:
            handle.write(json.dumps(event) + "\n")

    base_recipe = cw.active_recipes(cw.load_state_items(tmp_path))[0]
    second = cw.run_worker(storage_dir=tmp_path, launcher=Path("/fake/launcher"),
                           backend="openai", model="qwen3-4b")

    assert second["distillation_mode"] == "merge"
    assert second["task_family"] == "terminal:pytest"
    assert second["consolidation_count"] == 1
    assert second["confidence"] == round(cw.CONFIDENCE_INITIAL + cw.CONFIDENCE_INCREMENT, 4)
    assert second["reuse_count"] == 0  # carried, not invented
    assert second["supersedes_recipe_ids"] == [cw.recipe_id(base_recipe)]
    # The merge prompt embedded the existing glue (JSON) and the new events.
    merge_prompt = [p for kind, p in ingested if kind == "prompt"][-1]
    assert '"purpose": "Running the pytest suite [round 1]."' in merge_prompt
    assert "assertion drift" in merge_prompt
    # Deterministic union: the worked step survives; the new failure lands in
    # gotchas — same exact command string, both sections (learn-through-failure).
    assert [s["action"] for s in second["worked_steps"]] == ["pytest -q"]
    assert [s["action"] for s in second["gotchas"]] == ["pytest -q"]
    assert "assertion drift" in second["gotchas"][0]["detail"]
    # Coverage union: old + new event ids ride the merged recipe.
    assert second["source_event_ids"] == first["source_event_ids"] + [cw.event_id(batch2[0])]
    # No fork: two recipe records exist (append-only history), exactly ONE active.
    all_items = cw.load_state_items(tmp_path)
    recipes = [i for i in all_items if cw.item_meta(i).get("memory_class") == "tool_cookbook_recipe"]
    assert len(recipes) == 2
    active = cw.active_recipes(all_items)
    assert len(active) == 1
    assert cw.item_meta(active[0])["consolidation_count"] == 1
    # And nothing is pending afterwards.
    assert cw.pending_tool_events(all_items) == []


def test_different_family_events_do_not_merge(monkeypatch, tmp_path):
    _write_state(tmp_path, [
        _sample_event("Tool cookbook event: terminal outcome=success. Action: command=ruff check dml_core. Result: clean.", ts="1"),
    ])
    monkeypatch.setattr(cw, "call_openai", lambda prompt, **kwargs: "# Tool Cookbook\n## Worked\n- `ruff check dml_core`")

    def fake_ingest(cookbook, **kwargs):
        _append_recipe(tmp_path, cookbook, {
            "source_event_ids": kwargs["source_event_ids"],
            "task_family": kwargs["task_family"],
            "supersedes_recipe_ids": kwargs["supersedes_recipe_ids"],
            "recipe_schema": kwargs["recipe_schema"],
            "worked_steps": kwargs["worked_steps"],
            "gotchas": kwargs["gotchas"],
            "glue": kwargs["glue"],
            "created_at": 1000,
        })

    monkeypatch.setattr(cw, "ingest_cookbook", fake_ingest)
    cw.run_worker(storage_dir=tmp_path, launcher=Path("/fake/launcher"),
                  backend="openai", model="qwen3-4b")

    # A different family lands: terminal:pytest must NOT merge into the ruff recipe.
    state = tmp_path / "dml_state.jsonl"
    with state.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(
            _sample_event("Tool cookbook event: terminal outcome=success. Action: command=pytest -q. Result: 3 passed.", ts="2")
        ) + "\n")

    result = cw.run_worker(storage_dir=tmp_path, launcher=Path("/fake/launcher"),
                           backend="openai", model="qwen3-4b")
    assert result["distillation_mode"] == "fresh"
    assert result["task_family"] == "terminal:pytest"
    assert result["supersedes_recipe_ids"] == []
    assert len(cw.active_recipes(cw.load_state_items(tmp_path))) == 2  # two families, two recipes


def test_recipe_meta_is_advisory_and_carries_reinforcement_fields(monkeypatch, tmp_path):
    _write_state(tmp_path, [
        _sample_event("Tool cookbook event: terminal outcome=success. Action: command=pytest -q. Result: 2 passed.")
    ])
    monkeypatch.setattr(cw, "call_openai", lambda prompt, **kwargs: "# Tool Cookbook")
    captured = []
    monkeypatch.setattr(cw, "ingest_cookbook", lambda cookbook, **kwargs: captured.append(kwargs))

    cw.run_worker(storage_dir=tmp_path, launcher=Path("/fake/launcher"),
                  backend="openai", model="qwen3-4b")

    kwargs = captured[0]
    assert kwargs["distillation_mode"] == "fresh"
    assert kwargs["confidence"] == cw.CONFIDENCE_INITIAL
    assert kwargs["reuse_count"] == 0
    assert kwargs["failed_reuse_count"] == 0
    assert kwargs["consolidation_count"] == 0
    assert kwargs["supersedes_recipe_ids"] == []
    assert kwargs["task_family"] == "terminal:pytest"


# ---------------------------------------------------------------------------
# M16 charter amendment 2: first-class gotchas — failures are load-bearing.
# ---------------------------------------------------------------------------


def test_failure_and_blocked_events_survive_selection_as_gotcha_material():
    """A blocked/failed tool call is gotcha material, not noise: event
    selection keeps both outcomes for the distillation prompt."""
    events = [
        _sample_event("Tool cookbook event: terminal outcome=success. Action: command=pytest -q. Result: 2 passed.", ts="1"),
        _sample_event("Tool cookbook event: terminal outcome=failure. Action: command=pytest -q. Result: 1 failed - boom.", outcome="failure", ts="2"),
        _sample_event("Tool cookbook event: terminal outcome=blocked. Action: command=rm -rf /tmp/x. Result: blocked by policy.", outcome="blocked", ts="3"),
    ]
    for idx, event in enumerate(events):
        event["meta"]["tool_outcome"] = ["success", "failure", "blocked"][idx]
    pending = cw.pending_tool_events(events)
    outcomes = [e["outcome"] for e in pending]
    assert "failure" in outcomes and "blocked" in outcomes and "success" in outcomes


def test_owner_example_shape_failure_lands_in_gotchas_success_in_worked(monkeypatch, tmp_path):
    """Owner's example shape: a Rhino MCP cookbook records 'server accepts
    python not C# — don't try C#' as a gotcha; 'massing objects: these calls
    worked' as worked steps. Schema v2: the actions are verbatim-extracted
    (prose-rendered — a non-shell tool is never a citable command), the model
    contributes only glue prose, and the stored recipe carries the domain
    metadata + per-line provenance."""
    failure_event = _sample_event(
        "Tool cookbook event: rhino_mcp outcome=failure. "
        "Action: command=rhino.eval C# script. Result: server rejected C#: accepts python not C#. "
        "Remember this failure mode before retrying related tool use.",
        outcome="failure", tool="rhino_mcp", ts="1",
    )
    success_event = _sample_event(
        "Tool cookbook event: rhino_mcp outcome=success. "
        "Action: command=rhino.eval python massing_objects.py. Result: created 3 massing objects. "
        "Reuse when a future related task needs the same tool/action pattern.",
        outcome="success", tool="rhino_mcp", ts="2",
    )
    _write_state(tmp_path, [failure_event, success_event])
    prompts = []
    monkeypatch.setattr(
        cw, "call_openai",
        lambda prompt, **kwargs: prompts.append(prompt) or json.dumps({
            "domain": "Rhino MCP server automation",
            "purpose": "Driving the Rhino MCP server for massing objects and materials.",
            "when_to_use": "When a future task drives Rhino through the MCP server.",
            "reuse_guidance": ["Prefer python for Rhino eval — don't try C#."],
        }),
    )
    captured = []
    monkeypatch.setattr(cw, "ingest_cookbook", lambda cookbook, **kwargs: captured.append((cookbook, kwargs)))

    result = cw.run_worker(storage_dir=tmp_path, launcher=Path("/fake/launcher"),
                           backend="openai", model="qwen3-4b")

    # Both events reached the prompt (failure is gotcha material, not noise).
    prompt = prompts[0]
    assert "accepts python not C#" in prompt
    assert "massing_objects.py" in prompt
    # The recipe carries both paths, verbatim-extracted, and the glue prose.
    cookbook, kwargs = captured[0]
    assert "## Worked" in cookbook and "## Gotchas" in cookbook
    assert "rhino_mcp command=rhino.eval python massing_objects.py — worked" in cookbook
    assert "rhino_mcp command=rhino.eval C# script — failure" in cookbook
    assert "accepts python not C#" in cookbook  # verbatim result detail
    assert "don't try C#" in cookbook  # model glue guidance (prose, sanitized)
    assert "`rhino.eval" not in cookbook  # a tool name is never a citable command
    assert kwargs["task_family"] == result["task_family"]
    assert result["task_family"].startswith("rhino_mcp")  # uniform tool family
    # Per-line provenance: every step line traces to receipted event ids.
    provenance = kwargs["step_provenance"]
    assert {p["section"] for p in provenance} == {"worked", "gotchas"}
    assert all(set(p["event_ids"]) <= set(result["source_event_ids"]) for p in provenance)
    # The stored meta schema (amendments 1/2/3) carries domain + reinforcement
    # + the structured v2 payload.
    meta = cw.build_recipe_meta(
        source_event_ids=kwargs["source_event_ids"], model=kwargs["model"],
        backend=kwargs["backend"], task_family=kwargs["task_family"],
        distillation_mode=kwargs["distillation_mode"],
        supersedes_recipe_ids=kwargs["supersedes_recipe_ids"],
        reuse_count=kwargs["reuse_count"], failed_reuse_count=kwargs["failed_reuse_count"],
        confidence=kwargs["confidence"], consolidation_count=kwargs["consolidation_count"],
        recipe_schema=kwargs["recipe_schema"], worked_steps=kwargs["worked_steps"],
        gotchas=kwargs["gotchas"], step_provenance=kwargs["step_provenance"],
        glue=kwargs["glue"],
    )
    assert meta["domain"] == result["task_family"]
    assert meta["recipe_role"] == "advisory"
    assert meta["confidence"] == cw.CONFIDENCE_INITIAL
    assert meta["reuse_count"] == 0
    assert meta["recipe_schema"] == cw.RECIPE_SCHEMA_V2
    assert meta["glue"]["domain"] == "Rhino MCP server automation"
    # Both source events (success AND failure) ride the recipe's coverage.
    assert set(result["source_event_ids"]) == {cw.event_id(failure_event), cw.event_id(success_event)}


# ---------------------------------------------------------------------------
# M16 charter amendment 3 (fix 2): structured extractive recipes (schema v2) —
# verbatim command provenance, fail-closed glue, legacy v1 handling.
# ---------------------------------------------------------------------------

import re  # noqa: E402


def _glue_json(**overrides):
    glue = {
        "domain": "terminal:ops",
        "purpose": "Operational shell workflows.",
        "when_to_use": "When a future task matches this domain.",
        "reuse_guidance": ["Prefer quiet flags."],
    }
    glue.update(overrides)
    return json.dumps(glue)


def test_extract_event_action_verbatim_command_quoting_and_exit_code():
    """The extractor copies the receipted command character for character,
    quotes and all, and pulls the exit code from the Result payload."""
    command = (
        "grep -c ' ERROR ' app.log && grep ' ERROR ' app.log | "
        "awk '{print $3}' | sort | uniq -c | awk '{print $2 \": \" $1}'"
    )
    text = (
        f"Tool cookbook event: terminal outcome=success. Action: command={command}. "
        'Result: {"output": "22\\nE100: 4", "exit_code": 0, "error": null}. '
        "Reuse when a future related task needs the same tool/action pattern."
    )
    parsed = cw.extract_event_action(text)
    assert parsed["kind"] == "command"
    assert parsed["action"] == command  # verbatim, byte for byte
    assert parsed["exit_code"] == 0


def test_extract_event_action_path_kind_and_blocked_without_action():
    path_parsed = cw.extract_event_action(
        "Tool cookbook event: write_file outcome=success. Action: path=report.md. "
        'Result: {"bytes_written": 49, "verified": true}. '
        "Reuse when a future related task needs the same tool/action pattern."
    )
    assert path_parsed["kind"] == "path"
    assert path_parsed["action"] == "report.md"

    # A blocked call that never ran carries no Action field — still gotcha
    # material, with the block reason as the detail.
    blocked = cw.extract_event_action(
        'Tool cookbook event: execute_code outcome=failure. Result: {"status": "error", '
        '"error": "BLOCKED: execute_code runs arbitrary local Python."}. '
        "Remember this failure mode before retrying related tool use."
    )
    assert blocked["kind"] == "none"
    assert blocked["action"] == ""
    assert blocked["detail"].startswith("BLOCKED: execute_code")


def test_extracted_commands_are_redacted_and_survive_the_prompt_budget(tmp_path):
    """Extraction runs on the redacted raw event text, not the 900-char prompt
    excerpt: secrets never reach a step, long commands are not cut."""
    long_command = "find /src -name '*.py' -exec grep -H TODO {} + " * 5 + "--api_key=supersecret99"
    _write_state(tmp_path, [_sample_event(
        f"Tool cookbook event: terminal outcome=success. Action: command={long_command}. Result: ok.",
    )])
    events = cw.pending_tool_events(cw.load_state_items(tmp_path))
    step = cw.extract_event_step(events[0])
    assert "supersecret99" not in step["action"]
    assert "api_key=[REDACTED]" in step["action"]
    assert step["action"].startswith("find /src -name '*.py'")
    assert step["citable"] is True


def test_only_terminal_commands_render_as_citable_lines():
    """Run-1's failure mode, closed: a tool name (read_file, rhino_mcp, ...)
    is NEVER rendered as a backticked command — only real terminal shell
    commands are citable."""
    shell = cw.extract_event_step({
        "event_id": "e1", "tool_name": "terminal", "outcome": "success",
        "raw_text": "Tool cookbook event: terminal outcome=success. Action: command=ls -la. Result: ok.",
    })
    tool_action = cw.extract_event_step({
        "event_id": "e2", "tool_name": "rhino_mcp", "outcome": "success",
        "raw_text": "Tool cookbook event: rhino_mcp outcome=success. Action: command=rhino.eval python m.py. Result: ok.",
    })
    path_action = cw.extract_event_step({
        "event_id": "e3", "tool_name": "read_file", "outcome": "failure",
        "raw_text": "Tool cookbook event: read_file outcome=failure. Action: path=app.log. Result: denied.",
    })
    assert shell["citable"] is True
    assert tool_action["citable"] is False and path_action["citable"] is False
    assert cw.render_step_line(shell).startswith("`ls -la` — worked")
    assert "`" not in cw.render_step_line(tool_action)
    assert "`" not in cw.render_step_line(path_action)


def test_every_citable_line_traces_verbatim_to_a_receipted_event(monkeypatch, tmp_path):
    """Per-line provenance: every backticked span in the emitted recipe is a
    verbatim event command, and every rendered line maps to event ids."""
    _write_state(tmp_path, [
        _sample_event("Tool cookbook event: terminal outcome=success. Action: command=ls -la. Result: ok.", ts="1"),
        _sample_event("Tool cookbook event: terminal outcome=failure. Action: command=grep -c ERROR app.log. Result: Error: boom.", outcome="failure", ts="2"),
        _sample_event("Tool cookbook event: read_file outcome=failure. Action: path=app.log. Result: denied.", tool="read_file", outcome="failure", ts="3"),
    ])
    monkeypatch.setattr(cw, "call_openai", lambda prompt, **kwargs: _glue_json())

    result = cw.run_worker(storage_dir=tmp_path, backend="openai", model="qwen3-4b", dry_run=True)

    cookbook = result["cookbook"]
    spans = re.findall(r"`([^`\n]+)`", cookbook)
    verbatim_citable = {
        s["action"] for s in result["worked_steps"] + result["gotchas"] if s["citable"]
    }
    assert spans  # the recipe DOES cite commands
    assert set(spans) == verbatim_citable  # and ONLY verbatim event commands
    assert "read_file" not in " ".join(spans)
    for entry in result["step_provenance"]:
        assert f"- {entry['line']}" in cookbook
        assert set(entry["event_ids"]) <= set(result["source_event_ids"])
        if entry["citable"]:
            assert f"`{entry['verbatim_action']}`" in entry["line"]


def test_model_glue_with_command_shaped_content_is_stripped(monkeypatch, tmp_path):
    """Fail-closed sanitization: code spans, $-lines and action-field syntax
    in model glue never reach the recipe."""
    _write_state(tmp_path, [
        _sample_event("Tool cookbook event: terminal outcome=success. Action: command=ls -la. Result: ok."),
    ])
    monkeypatch.setattr(cw, "call_openai", lambda prompt, **kwargs: _glue_json(
        purpose="Run `sudo make install` nightly.",
        when_to_use="$ make test\nWhen code changes.",
        reuse_guidance=["Use command=make test first.", "Prefer quiet output."],
    ))

    result = cw.run_worker(storage_dir=tmp_path, backend="openai", model="qwen3-4b", dry_run=True)

    cookbook = result["cookbook"]
    assert result["glue"]["glue_source"] == "model"
    assert "sudo make install" not in cookbook
    assert "make test" not in cookbook
    assert "Prefer quiet output." in cookbook
    assert "When code changes." in cookbook
    # The only backticked span left is the verbatim event command.
    assert re.findall(r"`([^`\n]+)`", cookbook) == ["ls -la"]


def test_unparseable_model_output_fails_closed_to_fallback_glue(monkeypatch, tmp_path):
    """Garbage model output never fails the distillation and never fabricates:
    the recipe falls back to deterministic glue — shorter, still verbatim."""
    _write_state(tmp_path, [
        _sample_event("Tool cookbook event: terminal outcome=success. Action: command=ls -la. Result: ok."),
    ])
    monkeypatch.setattr(cw, "call_openai", lambda prompt, **kwargs: "I cannot help. ```sh\nrm -rf /\n```")

    result = cw.run_worker(storage_dir=tmp_path, backend="openai", model="qwen3-4b", dry_run=True)

    assert result["distilled"] is True
    assert result["glue"]["glue_source"] == "fallback"
    assert result["glue"]["domain"] == result["task_family"]
    assert "rm -rf" not in result["cookbook"]
    assert "`ls -la` — worked" in result["cookbook"]


def test_legacy_v1_prose_recipe_is_left_alone_and_not_a_merge_base(monkeypatch, tmp_path):
    """Migration rule: a pre-amendment-3 prose recipe in the store is schema
    v1 — the worker doesn't crash on it, never merges into it, never
    supersedes it; new events distill to a fresh v2 recipe."""
    legacy_text = "# Tool Cookbook\n## Worked\n- `pytest -q` worked (run-1 prose)."
    _write_state(tmp_path, [
        _sample_event("Tool cookbook event: terminal outcome=success. Action: command=pytest -q. Result: 2 passed.", ts="2"),
    ])
    _append_recipe(tmp_path, legacy_text, {
        "source_event_ids": ["covered-legacy-event"],
        "task_family": "terminal:pytest",
        "created_at": 500,
        # no recipe_schema -> legacy v1
    })
    monkeypatch.setattr(cw, "call_openai", lambda prompt, **kwargs: _glue_json())

    def fake_ingest(cookbook, **kwargs):
        _append_recipe(tmp_path, cookbook, {
            "source_event_ids": kwargs["source_event_ids"],
            "task_family": kwargs["task_family"],
            "supersedes_recipe_ids": kwargs["supersedes_recipe_ids"],
            "recipe_schema": kwargs["recipe_schema"],
            "worked_steps": kwargs["worked_steps"],
            "gotchas": kwargs["gotchas"],
            "glue": kwargs["glue"],
            "created_at": 2000,
        })

    monkeypatch.setattr(cw, "ingest_cookbook", fake_ingest)
    result = cw.run_worker(storage_dir=tmp_path, launcher=Path("/fake/launcher"),
                           backend="openai", model="qwen3-4b")

    assert result["distillation_mode"] == "fresh"  # v1 recipe is not a merge base
    assert result["supersedes_recipe_ids"] == []  # and is never superseded
    assert result["recipe_schema"] == cw.RECIPE_SCHEMA_V2
    items = cw.load_state_items(tmp_path)
    legacy = [i for i in items if cw.item_meta(i).get("task_family") == "terminal:pytest"
              and cw.recipe_schema_version(cw.item_meta(i)) == cw.RECIPE_SCHEMA_V1]
    assert len(legacy) == 1 and legacy[0]["text"] == legacy_text  # untouched
    assert len(cw.active_recipes(items)) == 2  # legacy stays listed; v2 joins it


def test_merge_unions_verbatim_steps_deduped_by_exact_command(monkeypatch, tmp_path):
    """Merge unions verbatim steps with provenance; an exact-command repeat
    dedupes to one line whose event ids union; a new command appends."""
    event1 = _sample_event(
        "Tool cookbook event: terminal outcome=success. Action: command=grep -c ERROR app.log. Result: 3.", ts="1")
    _write_state(tmp_path, [event1])
    monkeypatch.setattr(cw, "call_openai", lambda prompt, **kwargs: _glue_json())

    def fake_ingest(cookbook, **kwargs):
        _append_recipe(tmp_path, cookbook, {
            "source_event_ids": kwargs["source_event_ids"],
            "task_family": kwargs["task_family"],
            "supersedes_recipe_ids": kwargs["supersedes_recipe_ids"],
            "confidence": kwargs["confidence"],
            "recipe_schema": kwargs["recipe_schema"],
            "worked_steps": kwargs["worked_steps"],
            "gotchas": kwargs["gotchas"],
            "glue": kwargs["glue"],
            "created_at": 1000,
        })

    monkeypatch.setattr(cw, "ingest_cookbook", fake_ingest)
    first = cw.run_worker(storage_dir=tmp_path, launcher=Path("/fake/launcher"),
                          backend="openai", model="qwen3-4b")

    event2 = _sample_event(
        "Tool cookbook event: terminal outcome=success. Action: command=grep -c ERROR app.log. Result: 5.", ts="2")
    event3 = _sample_event(
        "Tool cookbook event: terminal outcome=success. Action: command=grep -n WARN app.log. Result: ok.", ts="3")
    state = tmp_path / "dml_state.jsonl"
    with state.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event2) + "\n")
        handle.write(json.dumps(event3) + "\n")

    second = cw.run_worker(storage_dir=tmp_path, launcher=Path("/fake/launcher"),
                           backend="openai", model="qwen3-4b")

    assert second["distillation_mode"] == "merge"
    actions = [s["action"] for s in second["worked_steps"]]
    assert actions == ["grep -c ERROR app.log", "grep -n WARN app.log"]  # dedupe + union, base order kept
    grep_step = second["worked_steps"][0]
    assert set(grep_step["event_ids"]) == {cw.event_id(event1), cw.event_id(event2)}
    assert first["source_event_ids"] == [cw.event_id(event1)]
    # Provenance: the repeated command's single line carries both event ids.
    grep_prov = [p for p in second["step_provenance"] if p["verbatim_action"] == "grep -c ERROR app.log"]
    assert len(grep_prov) == 1
    assert len(grep_prov[0]["event_ids"]) == 2
    assert "[events:" in grep_prov[0]["line"]


def test_scorer_cited_steps_are_event_verbatim_by_construction(monkeypatch, tmp_path):
    """The battery scorer's fabrication check passes by construction: every
    step its extractor pulls from a v2 recipe is a verbatim receipted terminal
    command and verifies clean — model prose can never add a citation."""
    import sys as _sys

    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in _sys.path:
        _sys.path.insert(0, str(repo_root))
    from scripts.m16_battery import scorer

    _write_state(tmp_path, [
        _sample_event("Tool cookbook event: terminal outcome=success. Action: command=ls -la. Result: ok.", ts="1"),
        _sample_event("Tool cookbook event: terminal outcome=failure. Action: command=grep -c ERROR app.log. Result: Error: boom.", outcome="failure", ts="2"),
        _sample_event("Tool cookbook event: read_file outcome=failure. Action: path=app.log. Result: denied.", tool="read_file", outcome="failure", ts="3"),
    ])
    # The model actively tries to cite a fabricated command in its glue.
    monkeypatch.setattr(cw, "call_openai", lambda prompt, **kwargs: _glue_json(
        purpose="Always run `definitely-not-a-real-binary --fix` first.",
    ))

    result = cw.run_worker(storage_dir=tmp_path, backend="openai", model="qwen3-4b", dry_run=True)

    cited = scorer.extract_cited_steps(result["cookbook"])
    assert cited  # the recipe cites the real commands
    verbatim = {s["action"] for s in result["worked_steps"] + result["gotchas"] if s["citable"]}
    assert set(cited) <= verbatim  # every citation is a verbatim event command
    assert "definitely-not-a-real-binary --fix" not in cited  # model fabrication stripped
    for step in cited:
        assert scorer.verify_cited_step(step, workdir=tmp_path) == []
