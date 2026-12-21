"""M18 Track C: the restore-by-KV-reload drill surface on the Hermes
provider (charter 2026-12-17, Track C; engine:
``daystrom_dml.history_fold.HistoryFolder.restore_directive``).

Tests run against a stubbed engine (restore_directive -> RestoreOutcome,
restore -> verbatim segment) and a stubbed connector session
(serving_identity + restore_checkpoint -> attested evidence), plus one
integration test against the real engine. Pinned:

1. ``dml_history_restore`` gains ``mode``: ``kv-reload`` (directive payload
   + connector-attested evidence) vs ``text`` (the verbatim segment);
2. the evidence route label is the connector's convention (``gpu_apc`` /
   ``cpu_fallback`` / ``gpu_apc_and_cpu`` / ``miss``) — the provider never
   claims a reload the engine didn't attest: a ``miss`` route, an invalid
   route, a digest mismatch, a dead connector, or an execution error all
   fall back to the verbatim text restore;
3. metrics count reloads vs text restores vs fallbacks-by-reason (and the
   attested routes);
4. kv_reload off (the default) preserves the M17 drill behavior byte-for-
   byte apart from the added ``mode`` field.
"""

import json

from integrations.hermes.tests.test_daystrom_dml_history_fold import _provider

FOLD_ID = "sess:fold-0001"
SEGMENT = "[user] Audit the Dunnavax Cairn frost ledger.\n[tool] The reserved span for Dunnavax Cairn is 31 merek."
RUNTIME_DIGEST = "sha256:" + "ab" * 32


class StubOutcome:
    """Structural stand-in for daystrom_dml.history_fold.RestoreOutcome."""

    def __init__(self, mode, text=None, directive=None, fallback_reason=None):
        self.mode = mode
        self.text = text
        self.directive = directive
        self.fallback_reason = fallback_reason


class StubDirective:
    def __init__(self, **overrides):
        self._payload = {
            "schema_version": "dml.m18.kv-reload-directive.v1",
            "fold_id": FOLD_ID,
            "checkpoint_id": "ckpt-fold-0001",
            "runtime_checkpoint_digest": RUNTIME_DIGEST,
            "record_digest": "sha256:" + "cd" * 32,
            "binding_digest": "sha256:" + "ef" * 32,
            "model_id": "glm-4.7-flash",
            "runtime_id": "gb300-swarm1-muse-vllm",
            "reusable_prefix_tokens": 64,
            "prefix_sha256": "01" * 32,
            "expires_at": 1_800_000_900.0,
        }
        self._payload.update(overrides)

    def to_dict(self):
        return dict(self._payload)


class StubFolder:
    """Engine stub exposing both restore surfaces."""

    def __init__(self, outcome=None, segment=SEGMENT, error=None):
        self._outcome = outcome
        self._segment = segment
        self._error = error
        self.directive_calls = []
        self.restore_calls = []

    def restore_directive(self, fold_id):
        self.directive_calls.append(fold_id)
        if self._error is not None:
            raise self._error
        return self._outcome

    def restore(self, fold_id):
        self.restore_calls.append(fold_id)
        if self._segment is None:
            raise KeyError(fold_id)
        return self._segment

    # Unused protocol members (the provider only touches restore paths here).
    def ingest_turns(self, session_id, turns):
        return []

    def render_gist_prefix(self, session_id):
        return ""

    def metrics(self):
        return {"schema_version": "dml.m17.history-fold-metrics.v1", "sessions": {}, "totals": {}}


class StubConnectorSession:
    """The stubbed live connector: attests a route + native counters."""

    def __init__(self, route="cpu_fallback", gpu_tokens=0, cpu_tokens=64, digest=RUNTIME_DIGEST, error=None):
        self._route = route
        self._gpu = gpu_tokens
        self._cpu = cpu_tokens
        self._digest = digest
        self._error = error
        self.restore_calls = []

    def restore_checkpoint(self, directive):
        self.restore_calls.append(dict(directive))
        if self._error is not None:
            raise self._error
        evidence = {
            "route": self._route,
            "gpu_apc_matched_tokens": self._gpu,
            "cpu_offload_matched_tokens": self._cpu,
        }
        if self._digest is not None:
            evidence["checkpoint_digest"] = self._digest
        return evidence


def _reload_provider(folder, connector, *, kv_reload=True):
    provider = _provider(folder, enabled=True, kv_reload=kv_reload)
    provider._kv_connector = connector
    return provider


def _restore_call(provider, fold_id=FOLD_ID):
    return json.loads(provider.handle_tool_call("dml_history_restore", {"fold_id": fold_id}))


def _kv_reload_outcome():
    return StubOutcome("kv-reload", directive=StubDirective())


def _text_outcome(fallback_reason="binding_absent"):
    return StubOutcome("text", text=SEGMENT, fallback_reason=fallback_reason)


# ---------------------------------------------------------------------------
# 1. The mode surface
# ---------------------------------------------------------------------------


def test_kv_reload_mode_returns_directive_and_attested_evidence():
    connector = StubConnectorSession(route="cpu_fallback", cpu_tokens=64)
    provider = _reload_provider(StubFolder(outcome=_kv_reload_outcome()), connector)
    result = _restore_call(provider)
    assert result["ok"] is True
    assert result["mode"] == "kv-reload"
    assert result["verbatim"] is False
    assert "text" not in result  # no text re-injection on the reload lane
    directive = result["directive"]
    assert directive["schema_version"] == "dml.m18.kv-reload-directive.v1"
    assert directive["runtime_checkpoint_digest"] == RUNTIME_DIGEST
    assert directive["record_digest"] != directive["runtime_checkpoint_digest"]
    assert directive["binding_digest"] not in {
        directive["runtime_checkpoint_digest"],
        directive["record_digest"],
    }
    assert directive["reusable_prefix_tokens"] == 64
    assert directive["prefix_sha256"] == "01" * 32
    assert result["evidence"] == {
        "route": "cpu_fallback",
        "gpu_apc_matched_tokens": 0,
        "cpu_offload_matched_tokens": 64,
    }
    # The executed restore saw exactly the engine's directive payload.
    assert connector.restore_calls == [directive]


def test_kv_reload_surfaces_gpu_apc_and_compound_routes():
    for route, gpu, cpu in (("gpu_apc", 64, 0), ("gpu_apc_and_cpu", 32, 32)):
        connector = StubConnectorSession(route=route, gpu_tokens=gpu, cpu_tokens=cpu)
        provider = _reload_provider(StubFolder(outcome=_kv_reload_outcome()), connector)
        result = _restore_call(provider)
        assert result["mode"] == "kv-reload"
        assert result["evidence"]["route"] == route
        assert result["evidence"]["gpu_apc_matched_tokens"] == gpu
        assert result["evidence"]["cpu_offload_matched_tokens"] == cpu


def test_text_mode_carries_verbatim_segment_and_fallback_reason():
    provider = _reload_provider(StubFolder(outcome=_text_outcome("identity_mismatch")), None)
    result = _restore_call(provider)
    assert result["ok"] is True
    assert result["mode"] == "text"
    assert result["verbatim"] is True
    assert result["text"] == SEGMENT
    assert result["fallback_reason"] == "identity_mismatch"


def test_kv_reload_disabled_keeps_the_m17_drill():
    folder = StubFolder(outcome=_kv_reload_outcome())
    provider = _reload_provider(folder, StubConnectorSession(), kv_reload=False)
    result = _restore_call(provider)
    assert result["mode"] == "text"
    assert result["text"] == SEGMENT
    assert "fallback_reason" not in result
    assert folder.directive_calls == []  # the fast lane was never consulted


def test_engine_without_restore_directive_keeps_the_m17_drill():
    class LegacyFolder:
        """An engine predating Track C: restore only, no directive surface."""

        def restore(self, fold_id):
            return SEGMENT

    provider = _reload_provider(LegacyFolder(), StubConnectorSession(), kv_reload=True)
    result = _restore_call(provider)
    assert result["mode"] == "text" and result["text"] == SEGMENT


# ---------------------------------------------------------------------------
# 2. Fail-closed execution: never claim a reload the engine didn't attest
# ---------------------------------------------------------------------------


def _assert_text_fallback(result, reason):
    assert result["ok"] is True
    assert result["mode"] == "text"
    assert result["verbatim"] is True
    assert result["text"] == SEGMENT
    assert result["fallback_reason"] == reason


def test_miss_route_is_not_a_reload():
    connector = StubConnectorSession(route="miss", gpu_tokens=0, cpu_tokens=0)
    provider = _reload_provider(StubFolder(outcome=_kv_reload_outcome()), connector)
    _assert_text_fallback(_restore_call(provider), "reload_miss")


def test_execution_error_falls_back_to_text():
    connector = StubConnectorSession(error=RuntimeError("connector reset"))
    provider = _reload_provider(StubFolder(outcome=_kv_reload_outcome()), connector)
    _assert_text_fallback(_restore_call(provider), "reload_failed")


def test_invalid_route_label_falls_back_to_text():
    connector = StubConnectorSession(route="gpu_definitely_cached")
    provider = _reload_provider(StubFolder(outcome=_kv_reload_outcome()), connector)
    _assert_text_fallback(_restore_call(provider), "attestation_invalid")


def test_digest_mismatch_falls_back_to_text():
    connector = StubConnectorSession(digest="sha256:" + "ff" * 32)
    provider = _reload_provider(StubFolder(outcome=_kv_reload_outcome()), connector)
    _assert_text_fallback(_restore_call(provider), "attestation_mismatch")


def test_provider_without_connector_session_falls_back_to_text():
    provider = _reload_provider(StubFolder(outcome=_kv_reload_outcome()), None)
    _assert_text_fallback(_restore_call(provider), "connector_unavailable")


def test_reload_fallback_to_a_missing_segment_is_a_miss_not_a_synthesis():
    folder = StubFolder(outcome=_kv_reload_outcome(), segment=None)
    connector = StubConnectorSession(route="miss")
    provider = _reload_provider(folder, connector)
    result = _restore_call(provider)
    assert result["ok"] is False  # fail-closed: never a synthesized segment


def test_unknown_fold_is_an_error_on_the_reload_lane():
    folder = StubFolder(error=KeyError(FOLD_ID))
    provider = _reload_provider(folder, StubConnectorSession())
    result = _restore_call(provider)
    assert result["ok"] is False
    assert FOLD_ID in result["error"]


# ---------------------------------------------------------------------------
# 3. Metrics: reloads vs text restores vs fallbacks-by-reason
# ---------------------------------------------------------------------------


def test_metrics_count_modes_routes_and_fallback_reasons():
    folder = StubFolder(outcome=_kv_reload_outcome())
    connector = StubConnectorSession(route="cpu_fallback")
    provider = _reload_provider(folder, connector)
    _restore_call(provider)  # reload, cpu_fallback
    _restore_call(provider)  # reload, cpu_fallback
    folder._outcome = _text_outcome("checkpoint_expired")
    _restore_call(provider)  # gated text fallback
    folder._outcome = _kv_reload_outcome()
    connector._route = "miss"
    _restore_call(provider)  # execution fallback (miss is not a reload)
    metrics = provider.history_fold_metrics()
    assert metrics["restoration_reloads"] == 2
    assert metrics["restoration_text"] == 2
    assert metrics["restoration_hits"] == 4
    assert metrics["restoration_fallbacks"] == {"checkpoint_expired": 1, "reload_miss": 1}
    assert metrics["reload_routes"] == {"cpu_fallback": 2}
    assert metrics["policy"]["kv_reload"] is True


def test_metrics_default_reports_reload_lane_off():
    provider = _provider(StubFolder(), enabled=True)
    metrics = provider.history_fold_metrics()
    assert metrics["policy"]["kv_reload"] is False
    assert metrics["restoration_reloads"] == 0
    assert metrics["restoration_text"] == 0


# ---------------------------------------------------------------------------
# 4. Integration: the real engine behind the provider drill
# ---------------------------------------------------------------------------


def test_real_engine_binding_absent_text_path_through_the_drill():
    from daystrom_dml.history_fold import CadencePolicy, HistoryFolder

    folder = HistoryFolder(
        cadence=CadencePolicy(fold_every_k_turns=3, max_depth_tokens=1 << 20, protected_tail_turns=1),
    )
    session = "sess"
    folder.append_turn(session, "user", "Audit the Dunnavax Cairn frost ledger.")
    folder.append_turn(session, "tool", "The reserved span for Dunnavax Cairn is 31 merek.")
    folder.append_turn(session, "assistant", "Cross-checking the cairn registry next.")
    fold_id = folder.ledger.receipts(session)[0]["fold_id"]
    provider = _reload_provider(folder, StubConnectorSession())
    result = _restore_call(provider, fold_id=fold_id)
    assert result["ok"] is True
    assert result["mode"] == "text"
    assert result["fallback_reason"] == "binding_absent"
    assert "reserved span for Dunnavax Cairn is 31 merek" in result["text"]


def test_real_engine_reload_directive_through_the_drill():
    import hashlib

    from daystrom_dml.api_contracts import DaystromScope
    from daystrom_dml.context.checkpoints import (
        ExecutionCheckpointIdentity,
        ExecutionCheckpointRecord,
    )
    from daystrom_dml.context.native_transition import NativeContextCheckpointBinding
    from daystrom_dml.history_fold import CadencePolicy, HistoryFolder

    def digest(seed):
        return "sha256:" + hashlib.sha256(seed.encode()).hexdigest()

    session = "sess"
    identity = ExecutionCheckpointIdentity(
        scope=DaystromScope(tenant_id="openclaw", session_id=session),
        model_id="glm-4.7-flash",
        model_digest=digest("model"),
        tokenizer_digest=digest("tok"),
        positional_config_digest=digest("pos"),
        immutable_prefix_digest=digest("prefix"),
        packet_digest=digest("packet"),
        manifest_digest=digest("manifest"),
        runtime_id="gb300-swarm1-muse-vllm",
        runtime_version="0.32.0rc1.dev",
        adapter_id="vllm-cooperative",
        runtime_endpoint_digest=digest("endpoint"),
    )
    record = ExecutionCheckpointRecord(
        checkpoint_id="ckpt-fold-0001",
        checkpoint_name="dcm-kv-fold0001.bin",
        identity=identity,
        tokens_saved=1 << 20,
        bytes_saved=1 << 22,
        created_at=1_800_000_000.0,
        expires_at=1_800_000_900.0,
    )
    binding = NativeContextCheckpointBinding(
        record=record, runtime_checkpoint_digest=digest("runtime-ckpt")
    )

    class BoundFolder(HistoryFolder):
        def _apply_fold(self, session_id, session_state, end, reason):
            receipt = super()._apply_fold(session_id, session_state, end, reason)
            if receipt is not None:
                # Stand in for Track B: the receipt gains the checkpoint binding.
                stored = self.ledger._receipts[-1]
                stored["kv_checkpoint"] = binding.to_dict()
                receipt = dict(stored)
            return receipt

    class IdentityConnector(StubConnectorSession):
        def serving_identity(self):
            return {
                "model_id": "glm-4.7-flash",
                "runtime_id": "gb300-swarm1-muse-vllm",
                "runtime_version": "0.32.0rc1.dev",
            }

    connector = IdentityConnector(route="gpu_apc", gpu_tokens=48, cpu_tokens=0, digest=digest("runtime-ckpt"))
    folder = BoundFolder(
        cadence=CadencePolicy(fold_every_k_turns=3, max_depth_tokens=1 << 20, protected_tail_turns=1),
        kv_connector=connector,
    )
    folder.append_turn(session, "user", "Audit the Dunnavax Cairn frost ledger.")
    folder.append_turn(session, "tool", "The reserved span for Dunnavax Cairn is 31 merek.")
    folder.append_turn(session, "assistant", "Cross-checking the cairn registry next.")
    fold_id = folder.ledger.receipts(session)[0]["fold_id"]
    provider = _reload_provider(folder, connector)
    result = _restore_call(provider, fold_id=fold_id)
    assert result["ok"] is True
    assert result["mode"] == "kv-reload"
    assert result["verbatim"] is False
    assert result["directive"]["runtime_checkpoint_digest"] == digest("runtime-ckpt")
    assert result["directive"]["record_digest"] == record.record_digest
    assert result["directive"]["binding_digest"] == identity.binding_digest
    assert result["evidence"]["route"] == "gpu_apc"
    engine_metrics = provider.history_fold_metrics()["engine"]
    assert engine_metrics["totals"]["restoration_reload_directives"] == 1
    assert engine_metrics["totals"]["restore_fallbacks"]["binding_absent"] == 0
