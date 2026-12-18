"""M17: history gist-folding provider seam (contract:
docs/m17-integration-contract-2026-12-17.md). Tests run against a stub
implementing the chartered engine surface (ingest_turns -> fold receipts;
render_gist_prefix -> the byte-stable [gist blocks]; restore -> verbatim
segment, fail-closed; metrics -> the dml.m17.history-fold-metrics.v1 dict),
plus one integration test against the real daystrom_dml.history_fold engine.
The seam must fail OPEN on the serve path (prompt unchanged on any folder
error) and fail CLOSED on restoration.
"""

import json
import sys

import pytest

from integrations.hermes.plugins.daystrom_dml import (
    _HISTORY_FOLD_DEFAULTS,
    _HISTORY_FOLD_HEADER,
    _HISTORY_RESTORE_TOOL,
    DaystromDMLProvider,
    HistoryFolderProtocol,
    _empty_fold_result,
    _history_fold_block,
)


def _est_tokens(text):
    return -(-len(text) // 4)


class StubHistoryFolder:
    """Engine-native stub of the chartered contract (§0)."""

    def __init__(self, *, prefix="", tail_turns=0, receipts=None, segments=None, error=None):
        self._prefix = prefix
        self._tail_turns = tail_turns
        self._receipts = receipts if receipts is not None else []
        self._segments = segments if segments is not None else {}
        self._error = error
        self.ingest_calls = []

    def ingest_turns(self, session_id, turns):
        self.ingest_calls.append({"session_id": session_id, "turns": turns})
        if self._error:
            raise self._error
        receipts, self._receipts = self._receipts, []
        return receipts

    def render_gist_prefix(self, session_id):
        return self._prefix

    def restore(self, fold_id):
        if fold_id not in self._segments:
            raise KeyError(fold_id)
        return self._segments[fold_id]

    def metrics(self):
        return {
            "schema_version": "dml.m17.history-fold-metrics.v1",
            "sessions": {"sess": {"verbatim_tail_turns": self._tail_turns, "folds_applied": 0}},
            "totals": {"folds_applied": 0, "tokens_folded_away": 0, "restoration_hits": 0},
        }


def _receipt(fold_id="sess:fold-0001", tokens=4120):
    return {
        "schema_version": "dml.m17.history-fold-receipt.v1",
        "fold_id": fold_id,
        "session_id": "sess",
        "source_turn_range": [0, 5],
        "tokens_folded_away": tokens,
    }


def _provider(folder=None, *, enabled=True, **cfg_overrides):
    provider = DaystromDMLProvider()
    provider.enable_memory = True
    cfg = dict(_HISTORY_FOLD_DEFAULTS)
    cfg.update(cfg_overrides)
    cfg["enabled"] = enabled
    provider._cfg = {"history_fold": cfg}
    provider._history_folder = folder
    provider._history_folder_loaded = folder is not None
    return provider


def _messages(n=20):
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"} for i in range(n)]


# -- renderer (header/footer wrap over the engine's byte-stable prefix) ------


def test_block_wraps_prefix_with_header_and_drill_footer():
    block = _history_fold_block("[DML-FOLD sess:fold-0001 turns 0-5 sha256 abc]\ngist text", budget_tokens=1024)
    assert block.startswith(_HISTORY_FOLD_HEADER)
    assert "[DML-FOLD sess:fold-0001" in block
    assert "dml_history_restore" in block


def test_block_byte_stable_between_calls():
    prefix = "[DML-FOLD sess:fold-0001 turns 0-5 sha256 abc]\ngist text"
    assert _history_fold_block(prefix, budget_tokens=1024) == _history_fold_block(prefix, budget_tokens=1024)


def test_block_respects_est_token_budget():
    block = _history_fold_block("g" * 8000, budget_tokens=300)
    assert _est_tokens(block) <= 320  # budget + truncation footer slack
    assert block.startswith(_HISTORY_FOLD_HEADER)


def test_block_empty_when_no_folds():
    assert _history_fold_block("", budget_tokens=1024) == ""
    assert _history_fold_block("   ", budget_tokens=1024) == ""
    assert _empty_fold_result() == {"prompt_block": "", "tail_start": 0, "receipts": [], "metrics": {}}


# -- fold seam ---------------------------------------------------------------


def test_fold_history_disabled_is_noop():
    folder = StubHistoryFolder(prefix="x")
    provider = _provider(folder, enabled=False)
    result = provider.fold_history(_messages())
    assert result["prompt_block"] == "" and result["tail_start"] == 0
    assert folder.ingest_calls == []


def test_fold_history_missing_engine_is_noop(monkeypatch):
    # The engine is genuinely absent (import fails) — not merely declining.
    provider = _provider(None, enabled=True)
    monkeypatch.setitem(sys.modules, "daystrom_dml.history_fold", None)
    result = provider.fold_history(_messages())
    assert result["prompt_block"] == "" and result["tail_start"] == 0


def test_fold_history_renders_block_and_tail_boundary():
    folder = StubHistoryFolder(
        prefix="[DML-FOLD sess:fold-0001 turns 0-13 sha256 abc]\nset up repo; baseline green",
        tail_turns=6,
        receipts=[_receipt()],
    )
    provider = _provider(folder, enabled=True)
    provider._session_id = "sess"
    messages = _messages(20)
    result = provider.fold_history(messages)
    assert result["tail_start"] == 14  # 20 ingested - 6-turn verbatim tail
    assert result["prompt_block"].startswith(_HISTORY_FOLD_HEADER)
    assert "[DML-FOLD sess:fold-0001" in result["prompt_block"]
    assert result["receipts"][0]["fold_id"] == "sess:fold-0001"
    # Only the new turns were ingested (delta tracking).
    assert len(folder.ingest_calls[0]["turns"]) == 20
    # Provider-side metrics accumulate from the receipts.
    metrics = provider.history_fold_metrics()
    assert metrics["folds_applied"] == 1
    assert metrics["tokens_folded"] == 4120
    assert metrics["enabled"] is True


def test_fold_history_ingests_deltas_only():
    folder = StubHistoryFolder(tail_turns=20)
    provider = _provider(folder, enabled=True)
    provider._session_id = "sess"
    provider.fold_history(_messages(20))
    provider.fold_history(_messages(23))  # stream grew by 3
    assert [len(c["turns"]) for c in folder.ingest_calls] == [20, 3]


def test_fold_history_shrunken_stream_renders_without_reingest():
    folder = StubHistoryFolder(prefix="[DML-FOLD sess:fold-0001 turns 0-5 sha256 a]\ngist", tail_turns=4)
    provider = _provider(folder, enabled=True)
    provider._session_id = "sess"
    provider.fold_history(_messages(20))
    result = provider.fold_history(_messages(8))  # post-compaction shrink
    assert len(folder.ingest_calls) == 1  # no duplicate ingestion
    assert result["prompt_block"].startswith(_HISTORY_FOLD_HEADER)


def test_fold_history_fails_open_on_folder_error():
    folder = StubHistoryFolder(error=RuntimeError("store gone"))
    provider = _provider(folder, enabled=True)
    result = provider.fold_history(_messages())
    assert result == {"prompt_block": "", "tail_start": 0, "receipts": [], "metrics": {}, "fold_error": True}
    assert provider.history_fold_metrics()["fold_errors"] == 1
    error_events = [e for e in provider.dcn_observations() if e["event"] == "history_fold.error"]
    assert error_events and error_events[0]["reason"] == "RuntimeError"


def test_fold_history_fails_open_when_boundary_unreadable():
    class NoBoundaryFolder(StubHistoryFolder):
        def metrics(self):
            return {"sessions": {}}

    folder = NoBoundaryFolder(prefix="[DML-FOLD sess:fold-0001]\ngist")
    provider = _provider(folder, enabled=True)
    provider._session_id = "sess"
    result = provider.fold_history(_messages())
    assert result["prompt_block"] == "" and result["tail_start"] == 0 and result["fold_error"] is True


def test_capture_seam_rides_on_pre_compress():
    folder = StubHistoryFolder(tail_turns=20)
    provider = _provider(folder, enabled=True)
    provider.sync_turns = False  # isolate the capture seam from the checkpoint path
    assert provider.on_pre_compress(_messages()) == ""
    assert len(folder.ingest_calls) == 1  # the full turn stream reached the folder


def test_capture_seam_never_blocks_checkpoint_on_error():
    folder = StubHistoryFolder(error=ValueError("boom"))
    provider = _provider(folder, enabled=True)
    provider.sync_turns = False
    assert provider.on_pre_compress(_messages()) == ""  # no raise, checkpoint path intact


# -- restore drill (fail-closed) ---------------------------------------------


def test_restore_returns_verbatim_segment():
    folder = StubHistoryFolder(segments={"sess:fold-0001": "user: set up the repo\nassistant: done."})
    provider = _provider(folder, enabled=True)
    payload = json.loads(provider.handle_tool_call(_HISTORY_RESTORE_TOOL, {"fold_id": "sess:fold-0001"}))
    assert payload["ok"] is True and payload["verbatim"] is True
    assert payload["text"] == "user: set up the repo\nassistant: done."
    assert provider.history_fold_metrics()["restoration_hits"] == 1


def test_restore_unknown_id_fails_closed():
    provider = _provider(StubHistoryFolder(), enabled=True)
    payload = json.loads(provider.handle_tool_call(_HISTORY_RESTORE_TOOL, {"fold_id": "sess:fold-9999"}))
    assert payload["ok"] is False and "text" not in payload
    assert provider.history_fold_metrics()["restoration_misses"] == 1


def test_restore_requires_fold_id_and_engine():
    provider = _provider(StubHistoryFolder(), enabled=True)
    assert json.loads(provider.handle_tool_call(_HISTORY_RESTORE_TOOL, {}))["ok"] is False
    disabled = _provider(StubHistoryFolder(segments={"sess:fold-0001": "x"}), enabled=False)
    payload = json.loads(disabled.handle_tool_call(_HISTORY_RESTORE_TOOL, {"fold_id": "sess:fold-0001"}))
    assert payload["ok"] is False
    assert disabled.history_fold_metrics()["restoration_misses"] == 1


def test_restore_tool_advertised_only_when_enabled():
    enabled = _provider(StubHistoryFolder(), enabled=True)
    names = [s["name"] for s in enabled.get_tool_schemas()]
    assert _HISTORY_RESTORE_TOOL in names and "dml_cookbook_recipe" in names
    disabled = _provider(StubHistoryFolder(), enabled=False)
    assert _HISTORY_RESTORE_TOOL not in [s["name"] for s in disabled.get_tool_schemas()]


def test_system_prompt_block_mentions_drill_only_when_enabled():
    enabled = _provider(StubHistoryFolder(), enabled=True)
    assert "dml_history_restore" in enabled.system_prompt_block()
    disabled = _provider(StubHistoryFolder(), enabled=False)
    assert "dml_history_restore" not in disabled.system_prompt_block()


# -- config knobs ------------------------------------------------------------


def test_config_defaults_and_overrides():
    provider = DaystromDMLProvider()
    provider._cfg = {}
    assert provider._history_fold_config() == _HISTORY_FOLD_DEFAULTS
    provider._cfg = {"history_fold": {"enabled": True, "k_turns": 8, "t_tokens": 2048, "fold_budget_tokens": 512}}
    assert provider._history_fold_config() == {
        "enabled": True,
        "k_turns": 8,
        "t_tokens": 2048,
        "fold_budget_tokens": 512,
        "kv_reload": False,  # M18 Track C: off unless declared
    }


def test_config_env_override(monkeypatch):
    provider = DaystromDMLProvider()
    provider._cfg = {"history_fold": {"enabled": False, "k_turns": 12}}
    monkeypatch.setenv("DAYSTROM_HISTORY_FOLD_ENABLED", "true")
    monkeypatch.setenv("DAYSTROM_HISTORY_FOLD_K_TURNS", "20")
    cfg = provider._history_fold_config()
    assert cfg["enabled"] is True and cfg["k_turns"] == 20


def test_metrics_passthrough_reports_policy_and_engine():
    folder = StubHistoryFolder(prefix="[DML-FOLD sess:fold-0001]\ngist", tail_turns=6, receipts=[_receipt()])
    provider = _provider(folder, enabled=True, k_turns=8)
    provider._session_id = "sess"
    provider.fold_history(_messages())
    metrics = provider.history_fold_metrics()
    assert metrics["policy"] == {"k_turns": 8, "t_tokens": 4096, "fold_budget_tokens": 1024, "kv_reload": False}
    assert metrics["engine"]["schema_version"] == "dml.m17.history-fold-metrics.v1"
    fold_events = [e for e in provider.dcn_observations() if e["event"] == "history_fold.fold"]
    assert fold_events and fold_events[0]["tokens_folded"] == 4120


def test_stub_satisfies_protocol():
    assert isinstance(StubHistoryFolder(), HistoryFolderProtocol)


# -- integration against the real engine -------------------------------------


def test_real_engine_round_trip_through_the_seam():
    """The seam drives the landed daystrom_dml.history_fold engine end to end:
    ingest -> cadence fold -> byte-stable gist block -> fail-closed drill."""
    history_fold = pytest.importorskip("daystrom_dml.history_fold")
    cadence = history_fold.CadencePolicy(
        fold_every_k_turns=4,
        max_depth_tokens=10**9,
        protected_tail_turns=2,
        gist_budget_tokens=512,
    )
    # Short non-canonical turns decline extraction and the 1/8-ratio verbatim
    # carry; the deterministic stub escalator stands in for the metered model
    # tier so the fold path completes end to end.
    folder = history_fold.HistoryFolder(cadence=cadence, escalator=lambda text, max_len: "folded gist.")
    provider = _provider(folder, enabled=True)
    provider._session_id = "sess"
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " + "working detail. " * 20}
        for i in range(10)
    ]
    result = provider.fold_history(messages)
    assert result["receipts"], "the real engine should fold 8 unfolded turns at K=4 (tail 2 protected)"
    assert result["prompt_block"].startswith(_HISTORY_FOLD_HEADER)
    assert "[DML-FOLD-RESTORE" in result["prompt_block"]
    assert "dml_history_restore" in result["prompt_block"]
    assert result["tail_start"] > 0
    # Byte-stability between fold events: a no-op re-render is identical.
    again = provider.fold_history(messages)
    assert again["prompt_block"] == result["prompt_block"]
    # The drill resolves the fold_id from the in-prompt restore marker.
    fold_id = result["receipts"][0]["fold_id"]
    payload = json.loads(provider.handle_tool_call(_HISTORY_RESTORE_TOOL, {"fold_id": fold_id}))
    assert payload["ok"] is True and payload["verbatim"] is True
    assert "turn 0" in payload["text"]
    # Fail-closed on an unknown id.
    miss = json.loads(provider.handle_tool_call(_HISTORY_RESTORE_TOOL, {"fold_id": "sess:fold-9999"}))
    assert miss["ok"] is False and "text" not in miss
    metrics = provider.history_fold_metrics()
    assert metrics["folds_applied"] >= 1 and metrics["restoration_hits"] == 1 and metrics["restoration_misses"] == 1
