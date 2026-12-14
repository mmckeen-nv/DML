"""M12 summarizer station: round-trip, fail-closed usage, config, template pin.

The station is exercised in-process against a mocked OpenAI-compatible
endpoint; no real network or model is involved.  Unknown usage must surface
as ``None`` with a non-consumer source — never fabricated counts.
"""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import error as url_error
from urllib import request as http

import pytest

from daystrom_dml.services import m12_metering as m
from scripts.m12_longhaul import summarizer_station as st


def _identity(**overrides):
    identity = {
        "schema_version": st.IDENTITY_SCHEMA,
        "backend": "vllm-small-openai",
        "model_id": "qwen3-4b",
        "model_revision": "test-revision",
        "tokenizer_sha256": hashlib.sha256(b"tokenizer-files").hexdigest(),
        "prompt_template_sha256": st.PROMPT_TEMPLATE_SHA256,
        "sampler": {"temperature": 0.0, "seed": 0},
        "transport": st.STATION_TRANSPORT,
    }
    identity.update(overrides)
    return identity


def _config_dict(**overrides):
    config = {
        "schema_version": st.STATION_CONFIG_SCHEMA,
        "endpoint": "http://192.168.50.133:8091/summarize",
        "timeout_seconds": 30,
        "prompt_template": st.PROMPT_TEMPLATE,
        "identity": _identity(),
    }
    config.update(overrides)
    return config


def _write_config(tmp_path, **overrides):
    path = tmp_path / "station.json"
    path.write_text(json.dumps(_config_dict(**overrides)), encoding="utf-8")
    return path


class _MockUpstream:
    """A scripted OpenAI-compatible chat-completions endpoint."""

    def __init__(self, responder):
        self.requests = []
        self._responder = responder

        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.requests.append(json.loads(body.decode("utf-8")))
                status, payload = outer._responder(json.loads(body.decode("utf-8")))
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self):
        host, port = self.server.server_address
        return f"http://{host}:{port}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _completion(content="a gist", usage=None):
    if usage is None:
        usage = {"prompt_tokens": 42, "completion_tokens": 9}
    return 200, {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "qwen3-4b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
    }


@pytest.fixture
def upstream():
    servers = []

    def factory(responder=None):
        server = _MockUpstream(responder or (lambda request: _completion()))
        servers.append(server)
        return server

    yield factory
    for server in servers:
        server.close()


@pytest.fixture
def station_server(upstream):
    servers = []

    def factory(responder=None, config=None):
        mock = upstream(responder)
        station = st.Station(config or _config_dict(), mock.base_url)
        server = st.serve(station, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append((server, mock))
        return server, mock

    yield factory
    for server, _mock in servers:
        server.shutdown()
        server.server_close()


def _station_url(server):
    host, port = server.server_address
    return f"http://{host}:{port}"


def _station_request(text="some record text", max_len=64, **overrides):
    payload = {
        "text": text,
        "max_len": max_len,
        "model_id": "qwen3-4b",
        "model_revision": "test-revision",
        "sampler": {"temperature": 0.0, "seed": 0},
    }
    payload.update(overrides)
    return payload


def _post(url, payload):
    body = json.dumps(payload).encode("utf-8")
    request = http.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with http.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except url_error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


# --- constants cannot drift from the client transport contract --------------------


def test_schema_constants_match_m12_metering():
    assert st.IDENTITY_SCHEMA == m.IDENTITY_SCHEMA
    assert st.STATION_CONFIG_SCHEMA == m.STATION_CONFIG_SCHEMA
    assert st.STATION_TRANSPORT == m.STATION_TRANSPORT
    assert st.PROMPT_TEMPLATE_SHA256 == hashlib.sha256(st.PROMPT_TEMPLATE.encode("utf-8")).hexdigest()


def test_station_config_is_accepted_by_the_client_builder(tmp_path):
    # The same config file must validate under A's build_summarizer with no dispatch.
    summarizer = m.build_summarizer(_write_config(tmp_path))
    assert summarizer.identity["transport"] == m.STATION_TRANSPORT
    assert summarizer.last_usage is None


# --- config validation is fail-closed --------------------------------------------


def test_config_validation_rejects_bad_configs(tmp_path):
    with pytest.raises(st.ConfigError):
        st.load_station_config(str(tmp_path / "missing.json"))
    with pytest.raises(st.ConfigError):
        st.load_station_config(str(_write_config(tmp_path, schema_version="other")))
    with pytest.raises(st.ConfigError):  # credentials in the endpoint
        st.load_station_config(str(_write_config(tmp_path, endpoint="http://u:p@192.168.50.133:8091/s")))
    with pytest.raises(st.ConfigError):
        st.load_station_config(str(_write_config(tmp_path, timeout_seconds=0)))
    with pytest.raises(st.ConfigError):  # extra key breaks the closed shape
        st.load_station_config(str(_write_config(tmp_path, api_key="secret")))


def test_template_sha_pin_is_enforced(tmp_path):
    # A template other than the pinned constant fails even with a recomputed sha.
    other = "Condense into at most {max_len} words:\n{text}"
    with pytest.raises(st.ConfigError):
        st.load_station_config(
            str(
                _write_config(
                    tmp_path,
                    prompt_template=other,
                    identity=_identity(prompt_template_sha256=hashlib.sha256(other.encode("utf-8")).hexdigest()),
                )
            )
        )
    # The pinned template with a wrong declared digest also fails.
    with pytest.raises(st.ConfigError):
        st.load_station_config(
            str(
                _write_config(
                    tmp_path,
                    identity=_identity(prompt_template_sha256=hashlib.sha256(b"other").hexdigest()),
                )
            )
        )
    # A template field outside {text, max_len} fails.
    with pytest.raises(st.ConfigError):
        st.validate_station_config(_config_dict(prompt_template=st.PROMPT_TEMPLATE + " {extra}"))


def test_station_construction_performs_no_dispatch(upstream):
    mock = upstream()
    st.Station(_config_dict(), mock.base_url)
    assert mock.requests == []


# --- request/response round-trip ---------------------------------------------------


def test_round_trip_reports_consumer_usage(station_server):
    server, mock = station_server()
    status, decoded = _post(_station_url(server) + "/summarize", _station_request())
    assert status == 200
    assert decoded == {
        "text": "a gist",
        "input_tokens": 42,
        "output_tokens": 9,
        "usage_source": "consumer",
        "template_sha256": st.PROMPT_TEMPLATE_SHA256,
    }
    # The upstream saw the deterministic sampler and the pinned model id.
    (upstream_request,) = mock.requests
    assert upstream_request["model"] == "qwen3-4b"
    assert upstream_request["temperature"] == 0.0
    assert upstream_request["seed"] == 0
    assert upstream_request["stream"] is False
    assert upstream_request["messages"] == [{"role": "user", "content": "some record text"}]


def test_round_trip_through_the_real_client_transport(station_server):
    # End-to-end: A's _StationTransport against the live in-process station.
    server, _mock = station_server()
    config = _config_dict(endpoint=_station_url(server) + "/summarize")
    summarizer = m.ConsumerReportedSummarizer(m._StationTransport(config), identity=config["identity"])
    assert summarizer.summarize("record body", max_len=64) == "a gist"
    assert summarizer.last_usage == {"input_tokens": 42, "output_tokens": 9}


@pytest.mark.parametrize(
    "usage",
    [
        None,  # usage field absent entirely
        {},  # empty usage object
        {"prompt_tokens": 42},  # partial
        {"prompt_tokens": -1, "completion_tokens": 9},  # negative
        {"prompt_tokens": True, "completion_tokens": 9},  # boolean
        {"prompt_tokens": 42.0, "completion_tokens": 9},  # non-integer
        "garbage",  # wrong type
    ],
)
def test_missing_usage_is_unknown_never_fabricated(station_server, usage):
    def responder(request):
        payload = _completion()[1]
        if usage is None:
            payload.pop("usage")
        else:
            payload["usage"] = usage
        return 200, payload

    server, _mock = station_server(responder)
    status, decoded = _post(_station_url(server) + "/summarize", _station_request())
    assert status == 200
    assert decoded["text"] == "a gist"  # text is retained
    assert decoded["input_tokens"] is None
    assert decoded["output_tokens"] is None
    assert decoded["usage_source"] == "unknown"
    # ... and A's consumer summarizer therefore reports usage unknown.
    config = _config_dict(endpoint=_station_url(server) + "/summarize")
    summarizer = m.ConsumerReportedSummarizer(m._StationTransport(config), identity=config["identity"])
    assert summarizer.summarize("record body") == "a gist"
    assert summarizer.last_usage is None


def test_upstream_failure_is_a_failed_call(station_server):
    server, _mock = station_server(lambda request: (500, {"error": "boom"}))
    status, decoded = _post(_station_url(server) + "/summarize", _station_request())
    assert status == 502
    assert "error" in decoded


# --- request validation --------------------------------------------------------------


def test_identity_mismatch_is_rejected(station_server):
    server, mock = station_server()
    status, decoded = _post(_station_url(server) + "/summarize", _station_request(model_id="other-model"))
    assert status == 409
    assert "error" in decoded
    status, _ = _post(
        _station_url(server) + "/summarize",
        _station_request(sampler={"temperature": 0.7}),
    )
    assert status == 409
    # Rejected requests never reach the upstream model.
    assert mock.requests == []


def test_malformed_requests_are_rejected(station_server):
    server, mock = station_server()
    url = _station_url(server) + "/summarize"
    status, _ = _post(url, _station_request(text=""))
    assert status == 400
    status, _ = _post(url, _station_request(max_len=0))
    assert status == 400
    status, _ = _post(url, _station_request(max_len=True))
    assert status == 400
    status, _ = _post(url, _station_request(unexpected=1))
    assert status == 400
    status, _ = _post(url, ["not", "an", "object"])
    assert status == 400
    assert mock.requests == []


def test_identity_endpoint_serves_the_pinned_block(station_server):
    server, _mock = station_server()
    with http.urlopen(_station_url(server) + "/identity", timeout=10) as response:
        identity = json.loads(response.read().decode("utf-8"))
    assert identity == _identity()
    assert identity["prompt_template_sha256"] == st.PROMPT_TEMPLATE_SHA256

# --- M13: the v2 canonical-fact preservation template --------------------------------


def _v2_config_dict(**overrides):
    config = _config_dict(
        prompt_template=st.PROMPT_TEMPLATE_V2,
        identity=_identity(prompt_template_sha256=st.PROMPT_TEMPLATE_V2_SHA256),
    )
    config.update(overrides)
    return config


def test_v2_template_is_pinned_and_well_formed():
    # The sha constant cannot drift from the template text.
    assert st.PROMPT_TEMPLATE_V2_SHA256 == hashlib.sha256(
        st.PROMPT_TEMPLATE_V2.encode("utf-8")
    ).hexdigest()
    assert st.PROMPT_TEMPLATE_V2 != st.PROMPT_TEMPLATE
    assert set(st.PINNED_TEMPLATES) == {st.PROMPT_TEMPLATE, st.PROMPT_TEMPLATE_V2}
    # The v1 template and its sha stay pinned (sealed evidence history).
    assert st.PROMPT_TEMPLATE in st.PINNED_TEMPLATES
    # Fields stay limited to {text} and {max_len}; the template formats cleanly.
    st._check_template_fields(st.PROMPT_TEMPLATE_V2)
    assert "{text}" in st.PROMPT_TEMPLATE_V2.format(text="{text}", max_len=64)


def test_v2_template_declares_the_canonical_preservation_contract():
    template = st.PROMPT_TEMPLATE_V2
    # Verbatim (character-for-character) copying of `X is <value>.` statements.
    assert "character for character" in template
    assert "X is <value>." in template
    # Unit-bearing values are explicitly in scope.
    assert "unit-bearing" in template
    # Terminal in the sentence: no trailing elaboration after the value (M1).
    assert "end immediately after the value" in template
    # Terminal in the gist: no sentence may follow the fact statements (M2).
    assert "No sentence may come after the copied fact statements" in template
    assert "gist's final sentences" in template
    # Lossy prose, lossless facts: compression is mandated, no new facts.
    assert "Compress even when" in template
    assert "no new facts" in template
    # Single compact paragraph.
    assert "single compact paragraph" in template


def test_v2_contract_shape_against_the_frozen_verifier():
    # The frozen status_value rule (scripts.m8_battery.verifiers) admits a
    # record iff its whole-text final ` is ` partition tail is the value.  A
    # gist complying with the v2 contract (canonical sentence verbatim and
    # terminal in the gist) is admissible; the measured M1/M2 shapes are not.
    from scripts.m8_battery.verifiers import status_value

    claim = {"key": "k", "value": "31 merek"}
    compliant = "Short context sentence. The reserved span for Dunnavax Cairn is 31 merek."
    assert status_value(claim, {"text": compliant})
    # M1: the fact restructured off the canonical ` is <value>.` form.
    m1 = "The Frost index designates a reserved span of 31 merek for Dunnavax Cairn."
    assert not status_value(claim, {"text": m1})
    # M1 comma-splice: elaboration follows the value inside the sentence.
    m1_splice = "The Frost index for Dunnavax-3 is 31 merek, indicating the reserved span."
    assert not status_value(claim, {"text": m1_splice})
    # M2: the canonical sentence is present verbatim, but trailing elaboration
    # sentences move the whole-text tail partition off the value.
    m2 = (
        "The reserved span for Dunnavax Cairn is 31 merek. "
        "This value defines the allocated duration of the cairn."
    )
    assert not status_value(claim, {"text": m2})


def test_dual_template_acceptance_at_config_validation(tmp_path):
    # v1 remains accepted unchanged (evidence history).
    v1 = st.load_station_config(str(_write_config(tmp_path)))
    assert v1["prompt_template"] == st.PROMPT_TEMPLATE
    assert v1["template_sha256"] == st.PROMPT_TEMPLATE_SHA256
    # v2 is accepted with its own sha.
    path = tmp_path / "station-v2.json"
    path.write_text(json.dumps(_v2_config_dict()), encoding="utf-8")
    v2 = st.load_station_config(str(path))
    assert v2["prompt_template"] == st.PROMPT_TEMPLATE_V2
    assert v2["template_sha256"] == st.PROMPT_TEMPLATE_V2_SHA256
    # The v2 config also validates under A's client builder with no dispatch.
    summarizer = m.build_summarizer(path)
    assert summarizer.identity["prompt_template_sha256"] == st.PROMPT_TEMPLATE_V2_SHA256
    # Cross-pinned sha (v2 template, v1 digest) is rejected.
    with pytest.raises(st.ConfigError):
        st.validate_station_config(
            _v2_config_dict(identity=_identity(prompt_template_sha256=st.PROMPT_TEMPLATE_SHA256))
        )


def test_per_call_template_attribution(station_server):
    # Every summarization response records the sha of the template that
    # served it, for both pinned templates.
    v1_server, _ = station_server()
    status, decoded = _post(_station_url(v1_server) + "/summarize", _station_request())
    assert status == 200
    assert decoded["template_sha256"] == st.PROMPT_TEMPLATE_SHA256

    v2_server, _ = station_server(config=_v2_config_dict())
    status, decoded = _post(_station_url(v2_server) + "/summarize", _station_request())
    assert status == 200
    assert decoded["template_sha256"] == st.PROMPT_TEMPLATE_V2_SHA256
    # The v2 station's identity block pins the v2 sha too.
    with http.urlopen(_station_url(v2_server) + "/identity", timeout=10) as response:
        identity = json.loads(response.read().decode("utf-8"))
    assert identity["prompt_template_sha256"] == st.PROMPT_TEMPLATE_V2_SHA256


def test_v2_station_usage_accounting_unchanged(station_server):
    # Unknown usage stays unknown under v2; the template change does not
    # touch the metering discipline.
    def responder(request):
        payload = _completion()[1]
        payload.pop("usage")
        return 200, payload

    server, _mock = station_server(responder, config=_v2_config_dict())
    status, decoded = _post(_station_url(server) + "/summarize", _station_request())
    assert status == 200
    assert decoded["input_tokens"] is None
    assert decoded["output_tokens"] is None
    assert decoded["usage_source"] == "unknown"
    assert decoded["template_sha256"] == st.PROMPT_TEMPLATE_V2_SHA256
    config = _v2_config_dict(endpoint=_station_url(server) + "/summarize")
    summarizer = m.ConsumerReportedSummarizer(m._StationTransport(config), identity=config["identity"])
    assert summarizer.summarize("record body") == "a gist"
    assert summarizer.last_usage is None
