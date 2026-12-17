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
    assert "# Tool Cookbook" in prompt
    assert "Evidence Event IDs" in prompt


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
    monkeypatch.setattr(cw, "call_ollama", lambda prompt, **kwargs: "# Tool Cookbook\n## Failed / Blocked\nMissing file")
    ingests = []
    monkeypatch.setattr(cw, "ingest_cookbook", lambda cookbook, **kwargs: ingests.append((cookbook, kwargs)))

    result = cw.run_worker(storage_dir=tmp_path, launcher=Path("/fake/launcher"), dry_run=False, model="llama3:8b")

    assert result["distilled"] is True
    assert result["backend"] == "ollama"
    assert ingests
    cookbook, kwargs = ingests[0]
    assert "Missing file" in cookbook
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


def test_cookbook_prompt_template_is_pinned_and_demands_canonical_preservation():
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
    assert "character for character" in prompt
    assert "never rephrase" in prompt
    assert "command=rsync -a /src/ /dst/." in prompt  # source event text lands verbatim
    assert "# Tool Cookbook" in prompt
    assert "## Domain / Application" in prompt
    assert "## Gotchas" in prompt
    assert "## Evidence Event IDs" in prompt
    # Amendment 2: both paths extracted; failures are gotcha material, not noise.
    assert "gotcha material" in prompt
    assert "every failure or blocked call lands in" in prompt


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


def test_merge_prompt_is_pinned_canonical_and_advisory():
    assert cw.COOKBOOK_MERGE_PROMPT_TEMPLATE_SHA256 == hashlib.sha256(
        cw.COOKBOOK_MERGE_PROMPT_TEMPLATE_V2.encode("utf-8")
    ).hexdigest()
    prompt = cw.build_cookbook_merge_prompt(
        "# Tool Cookbook\n## Worked\n- `pytest -q` worked",
        [{"event_id": "evt9", "tool_name": "terminal", "outcome": "failure",
          "duration": None, "text": "Action: command=pytest -q. Result: 1 failed."}],
    )
    assert prompt.startswith(cw.COOKBOOK_MERGE_PROMPT_TEMPLATE_V2.split("{recipe}")[0].rstrip().splitlines()[0])
    assert "character for character" in prompt
    assert "advisory" in prompt
    assert "do not fork" in prompt.lower().replace("—", "").replace("  ", " ") or "do not fork" in prompt
    # Amendment 2: the merge rule applies to gotchas exactly as to worked steps.
    assert "new failures and blocked" in prompt
    assert "calls merge into the existing recipe's Gotchas" in prompt
    assert "## Gotchas" in prompt
    assert "`pytest -q` worked" in prompt  # existing recipe embedded verbatim
    assert "evt9" in prompt
    assert "## Evidence Event IDs" in prompt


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
    reinforcement metadata, and never forks a duplicate active recipe."""
    batch1 = [
        _sample_event("Tool cookbook event: terminal outcome=success. Action: command=pytest -q. Result: 2 passed.", ts="1"),
    ]
    _write_state(tmp_path, batch1)
    ingested = []

    def fake_openai(prompt, **kwargs):
        cw._set_last_usage({"input_tokens": 50, "output_tokens": 20, "usage_source": "consumer"})
        ingested.append(("prompt", prompt))
        n = len([p for kind, p in ingested if kind == "prompt"])
        return f"# Tool Cookbook\n## Worked\n- `pytest -q` passed (2 passed) [round {n}]"

    def fake_ingest(cookbook, **kwargs):
        _append_recipe(tmp_path, cookbook, {
            "source_event_ids": kwargs["source_event_ids"],
            "task_family": kwargs["task_family"],
            "distillation_mode": kwargs["distillation_mode"],
            "supersedes_recipe_ids": kwargs["supersedes_recipe_ids"],
            "reuse_count": kwargs["reuse_count"],
            "confidence": kwargs["confidence"],
            "consolidation_count": kwargs["consolidation_count"],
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

    # Second batch: same family (terminal:pytest), new events.
    batch2 = [
        _sample_event("Tool cookbook event: terminal outcome=failure. Action: command=pytest -q. Result: 1 failed - assertion drift.", ts="2"),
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
    # The merge prompt embedded the existing recipe and the new events.
    merge_prompt = [p for kind, p in ingested if kind == "prompt"][-1]
    assert "`pytest -q` passed (2 passed) [round 1]" in merge_prompt
    assert "assertion drift" in merge_prompt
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
    worked' as worked steps. The stored recipe keeps both, verbatim text, and
    carries the domain metadata."""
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
        lambda prompt, **kwargs: prompts.append(prompt) or (
            "# Tool Cookbook\n"
            "## Domain / Application\nRhino MCP server automation.\n"
            "## Worked\n- `rhino.eval python massing_objects.py` created 3 massing objects.\n"
            "## Gotchas\n- The server accepts python not C# — don't try C# "
            "(`rhino.eval C# script` was rejected).\n"
            "## Reuse Next Time\n- Prefer python for rhino.eval.\n"
            "## Evidence Event IDs\n- listed below"
        ),
    )
    captured = []
    monkeypatch.setattr(cw, "ingest_cookbook", lambda cookbook, **kwargs: captured.append((cookbook, kwargs)))

    result = cw.run_worker(storage_dir=tmp_path, launcher=Path("/fake/launcher"),
                           backend="openai", model="qwen3-4b")

    # Both events reached the prompt (failure is gotcha material, not noise).
    prompt = prompts[0]
    assert "accepts python not C#" in prompt
    assert "massing_objects.py" in prompt
    # The recipe carries both paths and the domain metadata.
    cookbook, kwargs = captured[0]
    assert "## Worked" in cookbook and "## Gotchas" in cookbook
    assert "don't try C#" in cookbook
    assert "rhino.eval python massing_objects.py" in cookbook
    assert kwargs["task_family"] == result["task_family"]
    assert result["task_family"].startswith("rhino_mcp")  # uniform tool family
    # The stored meta schema (amendment 1/2) carries the domain + reinforcement.
    meta = cw.build_recipe_meta(
        source_event_ids=kwargs["source_event_ids"], model=kwargs["model"],
        backend=kwargs["backend"], task_family=kwargs["task_family"],
        distillation_mode=kwargs["distillation_mode"],
        supersedes_recipe_ids=kwargs["supersedes_recipe_ids"],
        reuse_count=kwargs["reuse_count"], failed_reuse_count=kwargs["failed_reuse_count"],
        confidence=kwargs["confidence"], consolidation_count=kwargs["consolidation_count"],
    )
    assert meta["domain"] == result["task_family"]
    assert meta["recipe_role"] == "advisory"
    assert meta["confidence"] == cw.CONFIDENCE_INITIAL
    assert meta["reuse_count"] == 0
    # Both source events (success AND failure) ride the recipe's coverage.
    assert set(result["source_event_ids"]) == {cw.event_id(failure_event), cw.event_id(success_event)}
