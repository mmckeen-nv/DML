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
    assert "## Evidence Event IDs" in prompt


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
