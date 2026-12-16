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
    assert set(st.PINNED_TEMPLATES) == {st.PROMPT_TEMPLATE, st.PROMPT_TEMPLATE_V2, st.PROMPT_TEMPLATE_V3}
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

    v3_server, _ = station_server(config=_v3_config_dict())
    status, decoded = _post(_station_url(v3_server) + "/summarize", _station_request())
    assert status == 200
    assert decoded["template_sha256"] == st.PROMPT_TEMPLATE_V3_SHA256
    with http.urlopen(_station_url(v3_server) + "/identity", timeout=10) as response:
        identity = json.loads(response.read().decode("utf-8"))
    assert identity["prompt_template_sha256"] == st.PROMPT_TEMPLATE_V3_SHA256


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

# --- M14: the v3 list-value preservation template --------------------------------


def _v3_config_dict(**overrides):
    config = _config_dict(
        prompt_template=st.PROMPT_TEMPLATE_V3,
        identity=_identity(prompt_template_sha256=st.PROMPT_TEMPLATE_V3_SHA256),
    )
    config.update(overrides)
    return config


def test_v3_template_is_pinned_and_well_formed():
    # The sha constant cannot drift from the template text.
    assert st.PROMPT_TEMPLATE_V3_SHA256 == hashlib.sha256(
        st.PROMPT_TEMPLATE_V3.encode("utf-8")
    ).hexdigest()
    # v3 is a distinct pin; v1 and v2 stay pinned untouched (evidence history).
    assert st.PROMPT_TEMPLATE_V3 not in {st.PROMPT_TEMPLATE, st.PROMPT_TEMPLATE_V2}
    assert st.PROMPT_TEMPLATE_V2 in st.PINNED_TEMPLATES
    assert len(st.PINNED_TEMPLATES) == 3
    # Fields stay limited to {text} and {max_len}; the template formats cleanly.
    st._check_template_fields(st.PROMPT_TEMPLATE_V3)
    assert "{text}" in st.PROMPT_TEMPLATE_V3.format(text="{text}", max_len=64)


def test_v3_template_extends_the_v2_contract():
    # v3 keeps every load-bearing phrase of the v2 canonical-preservation
    # contract; the roster fix is an extension, not a rewrite.
    template = st.PROMPT_TEMPLATE_V3
    for phrase in (
        "character for character",
        "X is <value>.",
        "unit-bearing",
        "end immediately after the value",
        "No sentence may come after the copied fact statements",
        "gist's final sentences",
        "Compress even when",
        "no new facts",
        "single compact paragraph",
    ):
        assert phrase in template


def test_v3_template_declares_the_list_value_contract():
    template = st.PROMPT_TEMPLATE_V3
    # The source's own standing verb is in scope and substitution is forbidden.
    assert '"remains"' in template
    assert 'never substitute "is"' in template
    assert "including its verb exactly as the source wrote it" in template
    # A list value is ONE statement: verbatim, whole, exactly once.
    assert "list of steps or items separated by semicolons or commas" in template
    assert "ONE statement" in template
    assert "exactly once" in template
    assert "never split it into one sentence per item" in template
    assert "never repeat the statement on another line" in template
    # A list-value worked example with non-compliant contrasts (verb swap and
    # decomposition) — the shape that makes qwen3-4b drop trailing prose.
    assert "Example with a list value" in template
    assert 'wrong, because "remains" was replaced by "is"' in template
    assert "wrong, because the list was split into one sentence per item" in template
    assert "Never copy entities from these examples into the gist" in template
    # No-insertion/no-drop: the copy uses exactly the source's words (the
    # loose-note entity-insertion regression caught by the first v3 probe).
    assert "never insert words into the statement" in template
    assert "never drop words from it" in template
    assert "copy must use exactly the source's words" in template
    assert "was inserted into the fact statement" in template


# --- M14: the enumerated canonical forms contract --------------------------------

#: The complete canonical fact-statement form set, enumerated by scanning the
#: sealed workload generators (scripts/m11_longhaul/generate.py plus
#: scripts/m12_longhaul/generate.py variants longhaul3/4/5).  ``is`` covers
#: every state/rota/span/quiet/open family in all variants, the longhaul3
#: cookbook and slip, the longhaul5 slip, and every m11 fact form;
#: ``stands as`` is the longhaul4 galley-roster cookbook; ``stands at`` is
#: the longhaul4 whisper-insert slip; ``remains`` is the longhaul5
#: smokehouse-roster cookbook.
CANONICAL_FORMS = ("is", "remains", "stands as", "stands at")


def test_v3_template_names_the_enumerated_canonical_forms():
    template = st.PROMPT_TEMPLATE_V3
    # Rule 1 names the complete enumerated set of canonical forms — verbatim
    # AND sentence-terminal preservation generalizes beyond "X is <value>.".
    for verb in CANONICAL_FORMS:
        assert f'"X {verb} <value>."' in template
        assert f'"{verb}"' in template
    # Verb substitution is forbidden for every enumerated standing verb.
    assert 'never substitute "is"' in template


def test_v3_covers_every_canonical_verb_the_generators_emit():
    # Contract test: re-derive the canonical verb set from the sealed m12
    # generators and require v3 to name each one.  A future variant adding a
    # new canonical verb form fails this test until the template names it.
    from scripts.m12_longhaul import generate as g

    emitted = set()
    for lexicon in g._LEXICONS.values():
        for key, template in lexicon.templates.items():
            if key.startswith("q_"):  # query shapes are read-path, not write-path
                continue
            for verb in (" stands as ", " stands at ", " remains ", " is "):
                if verb in template:
                    emitted.add(verb.strip())
    assert emitted == set(CANONICAL_FORMS)
    for verb in emitted:
        assert f'"{verb}"' in st.PROMPT_TEMPLATE_V3
    # m11's fact forms are all "X is ..." shaped (phase/owner/budget/version/
    # status/config): the m11 generator source carries no standing-verb
    # canonical form outside the enumerated set.
    import inspect

    from scripts.m11_longhaul import generate as g11

    m11_source = inspect.getsource(g11)
    assert " is " in m11_source
    for verb in (" stands as ", " stands at ", " remains "):
        assert verb not in m11_source


#: The three verbatim failing roster records from the M14 pre-gate sweep
#: (station-probe-pregate-roster-sweep.json, v2 station 94bdc179...).  Each
#: entry: (record_id, source text, canonical sentence, the failing v2 gist,
#: failure shape).  These pin the failure shapes at unit level; the live
#: behavioral evidence is the station probe on 133.
V2_ROSTER_FAILURES = [
    (
        439,
        "Smokehouse roster ivesgrove run 1: once the shift came up short, "
        "the standing method for Ivesgrove Tannery remains limp the hide; "
        "scud the grain; tan the liquor.",
        "the standing method for Ivesgrove Tannery remains limp the hide; "
        "scud the grain; tan the liquor.",
        "Smokehouse roster ivesgrove run 1: the standing method for "
        "Ivesgrove Tannery is limp the hide; scud the grain; tan the liquor.",
        "verb_swap",  # 'remains' rewritten to 'is' — preamble/verb rewording
    ),
    (
        495,
        "Smokehouse roster morvaquel run 3: once the shift finished clean, "
        "the standing method for Morvaquel Bakehouse remains knead the "
        "dough; prove the loaf; fire the oven.",
        "the standing method for Morvaquel Bakehouse remains knead the "
        "dough; prove the loaf; fire the oven.",
        "Smokehouse roster morvaquel run 3: once the shift finished clean, "
        "the standing method for Morvaquel Bakehouse remains knead the "
        "dough; prove the loaf; fire the oven.  \n"
        "knead the dough is the standing method for Morvaquel Bakehouse  \n"
        "prove the loaf is the standing method for Morvaquel Bakehouse  \n"
        "fire the oven is the standing method for Morvaquel Bakehouse",
        "decomposition",  # list exploded into per-item sentences
    ),
    (
        534,
        "Smokehouse roster tunderfell run 3: once the shift finished clean, "
        "the standing method for Tunderfell Brewhouse remains boil the "
        "wort; pitch the tun; bung the cask.",
        "the standing method for Tunderfell Brewhouse remains boil the "
        "wort; pitch the tun; bung the cask.",
        "Smokehouse roster tunderfell run 3: once the shift finished clean, "
        "the standing method for Tunderfell Brewhouse remains boil the "
        "wort; pitch the tun; bung the cask.  \n"
        "the standing method for Tunderfell Brewhouse remains boil the "
        "wort; pitch the tun; bung the cask.",
        "duplication",  # canonical sentence repeated on a second line
    ),
]


def test_v3_contract_pins_the_roster_failure_records():
    for _record_id, source, canonical, failing_gist, shape in V2_ROSTER_FAILURES:
        # The canonical sentence is carried verbatim in the source record.
        assert canonical in source
        # The pinned v2 gist really is the pinned failure shape.
        if shape == "verb_swap":
            assert canonical not in failing_gist
            assert " remains " not in failing_gist
        elif shape == "decomposition":
            assert "\n" in failing_gist  # not a single paragraph
        else:
            assert failing_gist.count(canonical) == 2  # duplicated
        # The v3 template formats the failing source cleanly and carries it
        # verbatim at the {text} slot.
        prompt = st.PROMPT_TEMPLATE_V3.format(text=source, max_len=256)
        assert prompt.endswith(source)


def test_triple_template_acceptance_at_config_validation(tmp_path):
    # v1 remains accepted unchanged (sealed evidence history).
    v1 = st.load_station_config(str(_write_config(tmp_path)))
    assert v1["template_sha256"] == st.PROMPT_TEMPLATE_SHA256
    # v2 stays accepted with its own sha (M13 evidence).
    v2_path = tmp_path / "station-v2.json"
    v2_path.write_text(json.dumps(_v2_config_dict()), encoding="utf-8")
    assert st.load_station_config(str(v2_path))["template_sha256"] == st.PROMPT_TEMPLATE_V2_SHA256
    # v3 is accepted with its own sha, and validates under A's client
    # builder with no dispatch.
    v3_path = tmp_path / "station-v3.json"
    v3_path.write_text(json.dumps(_v3_config_dict()), encoding="utf-8")
    v3 = st.load_station_config(str(v3_path))
    assert v3["prompt_template"] == st.PROMPT_TEMPLATE_V3
    assert v3["template_sha256"] == st.PROMPT_TEMPLATE_V3_SHA256
    summarizer = m.build_summarizer(v3_path)
    assert summarizer.identity["prompt_template_sha256"] == st.PROMPT_TEMPLATE_V3_SHA256
    # Cross-pinned sha (v3 template, v2 digest) is rejected.
    with pytest.raises(st.ConfigError):
        st.validate_station_config(
            _v3_config_dict(identity=_identity(prompt_template_sha256=st.PROMPT_TEMPLATE_V2_SHA256))
        )
