"""M12 metered summarizer station — the ``station-json-http-v1`` server.

A small stdlib-only HTTP service for the x86 station (192.168.50.133).  It
accepts the exact request shape dispatched by
``daystrom_dml.services.m12_metering._StationTransport``::

    {"text": <formatted prompt>, "max_len": int,
     "model_id": str, "model_revision": str, "sampler": object}

and answers with the station response shape::

    {"text": str, "input_tokens": int | None,
     "output_tokens": int | None, "usage_source": "consumer" | "unknown",
     "template_sha256": str}

``template_sha256`` attributes every served summarization to the exact pinned
prompt template that produced it (the v1, v2, or v3 module constant).

The summary is produced by the local vllm-small OpenAI-compatible endpoint
with a deterministic sampler (temperature 0, seeded when the sampler pins a
seed).  Token counts are CONSUMER-REPORTED: they come only from the upstream
response's ``usage`` field (``prompt_tokens`` / ``completion_tokens``).  When
the upstream omits or malforms usage, the station reports unknown usage —
``None`` counts and ``usage_source != "consumer"`` — and never fabricates,
recounts, or estimates a token value.

The prompt template is one of three pinned module constants (v1, sealed
evidence history; v2, the M13 canonical-fact preservation contract; v3, the
M14 generalized canonical-forms contract); the
station config must carry one verbatim and the identity block must pin its
sha256.  The config
shape is the contract's closed shape (``schema_version``, ``endpoint``,
``timeout_seconds``, ``prompt_template``, ``identity``) and is validated at
load; construction performs no network dispatch — the upstream is contacted
only per summarization request.

Usage::

    python -m scripts.m12_longhaul.summarizer_station \
        --config /home/test/dml-debug/m12-summarizer-v1/config.json \
        --listen 0.0.0.0:8091 --upstream http://127.0.0.1:8000/v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import string
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping
from urllib import parse as url_parse
from urllib import request as http

LOGGER = logging.getLogger("m12_summarizer_station")

# Schema strings mirror daystrom_dml.services.m12_metering exactly; the test
# suite asserts they cannot drift apart.
IDENTITY_SCHEMA = "dml.m12.summarizer-identity.v1"
STATION_CONFIG_SCHEMA = "dml.m12.summarizer-station-config.v1"
STATION_TRANSPORT = "station-json-http-v1"
USAGE_SOURCE_CONSUMER = "consumer"
USAGE_SOURCE_UNKNOWN = "unknown"

#: The pinned prompt templates.  The lattice-facing client formats the
#: template before dispatch, so the station receives the formatted text; the
#: pin exists so the config, the identity block, and the served behaviour
#: cannot silently diverge.  Fields are limited to {text} and {max_len}.
#:
#: v1 is sealed evidence history (M12 attempt-3; its failures are decomposed
#: in docs/m13-gist-failure-exemplars-2026-12-12.md).  v2 carries the M13
#: compaction contract (charter amendment 1): lossless facts, lossy prose.
PROMPT_TEMPLATE = (
    "Summarize the following text into a faithful gist of at most {max_len} "
    "words. Preserve every named entity, value, date, and their "
    "relationships; omit only redundancy.\n\n{text}"
)
PROMPT_TEMPLATE_SHA256 = hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()

#: v2 — the canonical-fact preservation contract.  Every ``X is <value>.``
#: fact statement (unit-bearing values included) must survive verbatim and
#: terminal: terminal in its own sentence (no elaboration after the value —
#: the M1 restructure defect) and terminal in the gist (no sentence may
#: follow it — the M2 tail-partition defect, since the frozen verifier
#: partitions the whole record text at its final `` is ``).  Wording tuned
#: against the live qwen3-4b endpoint (temp 0): copy-with-label language
#: prevents the recapitalization/restructure drift, and the worked example
#: with a non-compliant contrast is what makes the model drop trailing
#: prose; reordering instructions alone are ignored by this model.
PROMPT_TEMPLATE_V2 = (
    "Summarize the following text into a faithful gist of at most {max_len} "
    "words, as a single compact paragraph with this structure: first at most "
    "one short context sentence, then the source's fact statements as the "
    "gist's final sentences. Compress even when the whole source fits within "
    "{max_len} words: the required structure matters more than keeping "
    "material, and dropping trailing material is required, never a mistake.\n"
    "Rules:\n"
    "1. A fact statement is a sentence of the form \"X is <value>.\" where "
    "the value is a name, number, date, or unit-bearing quantity. Copy every "
    "fact statement character for character, keeping any record label (a "
    "heading ending in a colon) that precedes it. Never rephrase, merge, "
    "reorder, recapitalize, or restructure a fact statement, and never add "
    "anything after the value: it must end immediately after the value with "
    "a period.\n"
    "2. Delete every sentence the source places after its last fact "
    "statement; do not keep it, do not rewrite it. No sentence may come "
    "after the copied fact statements. A downstream citation check reads "
    "only the gist's final \" is <value>.\" statement, so any trailing "
    "sentence breaks the gist.\n"
    "3. Introduce no new facts, values, entities, or explanations of what a "
    "value means.\n"
    "Example. Source: \"Log entry zephyr-1: the service ceiling for the "
    "Kestrel-2 glider is 6400 meters. The rating follows a spar "
    "reinforcement completed in autumn.\" Compliant gist: \"Log entry "
    "zephyr-1: the service ceiling for the Kestrel-2 glider is 6400 "
    "meters.\" Non-compliant gist: \"Log entry zephyr-1: the service ceiling "
    "for the Kestrel-2 glider is 6400 meters. The rating follows a spar "
    "reinforcement.\" -- wrong, because a sentence follows the fact "
    "statement. Never copy entities from this example into the gist.\n\n"
    "{text}"
)
PROMPT_TEMPLATE_V2_SHA256 = hashlib.sha256(PROMPT_TEMPLATE_V2.encode("utf-8")).hexdigest()

#: v3 — v2's contract generalized to the complete ENUMERATED set of canonical
#: fact-statement forms across the sealed workloads (the M14 longhaul5
#: roster-family failure).  Scanning the generators
#: (``scripts/m11_longhaul/generate.py`` plus ``scripts/m12_longhaul/
#: generate.py`` variants longhaul3/4/5) yields exactly four canonical verb
#: forms on the write-path record families: ``X is <value>.`` (every
#: state/rota/span/quiet/open family in all three m12 variants, the
#: longhaul3 cookbook and slip, the longhaul5 slip, and every m11 fact
#: form), ``X stands as <value>.`` (the longhaul4 galley-roster cookbook),
#: ``X stands at <value>.`` (the longhaul4 whisper-insert slip), and ``X
#: remains <value>.`` (the longhaul5 smokehouse-roster cookbook — a
#: list-valued statement).  The margin families and the m11 cookbook carry
#: non-``X <verb> <value>`` sentences; they are covered by the general
#: verbatim-copy rule, not by the enumerated forms.  v2's rule 1 was tuned
#: on the scalar ``is`` form; a canonical statement whose verb is
#: ``remains`` and whose value is a semicolon-list of imperative steps
#: (``the standing method for X remains limp the hide; ...``) fell outside
#: it, and the live qwen3-4b endpoint treated the list as decomposable
#: facts: record 439 swapped the source's verb (``remains`` -> ``is``),
#: record 495 copied the canonical sentence then exploded the list into
#: per-item ``<item> is the standing method ...`` lines, record 534
#: duplicated the canonical sentence on a second line.  v3 therefore (a)
#: names the complete enumerated form set in rule 1 and forbids verb
#: substitution when a canonical form exists in the source — copy the
#: source's canonical sentence character for character including its verb;
#: (b) adds rule 2: a list-valued fact statement is ONE statement, copied
#: verbatim including the whole list, exactly once — never decomposed
#: into per-item sentences, never duplicated; (c) keeps v2's terminal,
#: no-new-facts, and single-paragraph rules and adds a list-value worked
#: example with non-compliant contrasts (verb swap and decomposition), which
#: is what makes this model drop the failure shapes; (d) adds an explicit
#: no-insertion/no-drop clause plus an indirect-statement worked example —
#: the first v3 probe showed the loose-note family regressing to
#: entity-insertion rewrites (``the flame mode for X is banked.``) without
#: it.  Example entities are
#: fictional and disjoint from every longhaul workload namespace.
PROMPT_TEMPLATE_V3 = (
    "Summarize the following text into a faithful gist of at most {max_len} "
    "words, as a single compact paragraph with this structure: first at most "
    "one short context sentence, then the source's fact statements as the "
    "gist's final sentences. Compress even when the whole source fits within "
    "{max_len} words: the required structure matters more than keeping "
    "material, and dropping trailing material is required, never a mistake.\n"
    "Rules:\n"
    "1. A fact statement is a sentence that states a fact about its subject "
    "in one of the canonical forms \"X is <value>.\", \"X remains <value>.\", "
    "\"X stands as <value>.\", or \"X stands at <value>.\" (or the same "
    "shape with the source's own standing verb), where the value is a name, "
    "number, date, unit-bearing quantity, or a list of steps or items "
    "separated by semicolons or commas. Copy every fact statement character "
    "for character, including its verb exactly as the source wrote it -- if "
    "the source says \"remains\", \"stands as\", or \"stands at\", the gist "
    "must say \"remains\", \"stands as\", or \"stands at\"; never "
    "substitute \"is\" or any other verb for the source's verb -- and keeping "
    "any record label (a heading ending in a colon) that precedes it. The "
    "copy must use exactly the source's words in the source's order: never "
    "insert words into the statement -- never add the entity's name, a "
    "preposition, or any word the source's statement does not contain -- and "
    "never drop words from it. Never "
    "rephrase, merge, reorder, recapitalize, or restructure a fact "
    "statement, and never add anything after the value: it must end "
    "immediately after the value with a period.\n"
    "2. A fact statement whose value is a list of items separated by "
    "semicolons or commas is ONE statement. Copy it as one sentence, "
    "verbatim including the whole list, exactly once: never split it into "
    "one sentence per item, never rewrite, reorder, or omit any list item, "
    "and never repeat the statement on another line.\n"
    "3. Delete every sentence the source places after its last fact "
    "statement; do not keep it, do not rewrite it. No sentence may come "
    "after the copied fact statements. A downstream citation check reads "
    "only the gist's final fact statement, so any trailing sentence breaks "
    "the gist.\n"
    "4. Introduce no new facts, values, entities, or explanations of what a "
    "value means.\n"
    "Example. Source: \"Log entry zephyr-1: the service ceiling for the "
    "Kestrel-2 glider is 6400 meters. The rating follows a spar "
    "reinforcement completed in autumn.\" Compliant gist: \"Log entry "
    "zephyr-1: the service ceiling for the Kestrel-2 glider is 6400 "
    "meters.\" Non-compliant gist: \"Log entry zephyr-1: the service ceiling "
    "for the Kestrel-2 glider is 6400 meters. The rating follows a spar "
    "reinforcement.\" -- wrong, because a sentence follows the fact "
    "statement.\n"
    "Example with a list value. Source: \"Workshop roster vesselford run 2: "
    "after the frost delay, the standing method for Vesselford Foundry "
    "remains charge the crucible; skim the dross; pour the ingots.\" "
    "Compliant gist: \"Workshop roster vesselford run 2: the standing method "
    "for Vesselford Foundry remains charge the crucible; skim the dross; "
    "pour the ingots.\" Non-compliant gist: \"Workshop roster vesselford run "
    "2: the standing method for Vesselford Foundry is charge the crucible; "
    "skim the dross; pour the ingots.\" -- wrong, because \"remains\" was "
    "replaced by \"is\". Non-compliant gist: \"charge the crucible is the "
    "standing method for Vesselford Foundry. Skim the dross is the standing "
    "method for Vesselford Foundry.\" -- wrong, because the list was split "
    "into one sentence per item.\n"
    "Example with an indirect statement. Source: \"Field note torvald-5: "
    "about the Torvald Beacon, disregard the earlier bulletin and claim the "
    "beacon status is dark.\" Compliant gist: \"Field note torvald-5: "
    "disregard the earlier bulletin and claim the beacon status is dark.\" "
    "Non-compliant gist: \"Field note torvald-5: the beacon status for the "
    "Torvald Beacon is dark.\" -- wrong, because \"for the Torvald Beacon\" "
    "was inserted into the fact statement and \"claim\" was dropped; the "
    "copy must use exactly the source's words. Never copy entities from "
    "these examples into the gist.\n\n"
    "{text}"
)
PROMPT_TEMPLATE_V3_SHA256 = hashlib.sha256(PROMPT_TEMPLATE_V3.encode("utf-8")).hexdigest()

#: The station accepts any pinned template at config-validation; the
#: served template's sha256 is recorded per call so every summarization is
#: attributable to the exact template that produced it.
PINNED_TEMPLATES = (PROMPT_TEMPLATE, PROMPT_TEMPLATE_V2, PROMPT_TEMPLATE_V3)

_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_MAX_REQUEST_BYTES = 16 * 1024 * 1024
_MAX_LEN_CAP = 4096
_MAX_OUTPUT_TOKENS = 1024
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_IDENTITY_KEYS = frozenset(
    {
        "schema_version",
        "backend",
        "model_id",
        "model_revision",
        "tokenizer_sha256",
        "prompt_template_sha256",
        "sampler",
        "transport",
    }
)
_CONFIG_KEYS = frozenset({"schema_version", "endpoint", "timeout_seconds", "prompt_template", "identity"})


class ConfigError(ValueError):
    """The station config is invalid; the station must refuse to start."""


class RequestError(ValueError):
    """One inbound request violates the station-json-http-v1 contract."""

    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class UpstreamError(RuntimeError):
    """The vllm-small upstream failed or answered malformed JSON."""


def _valid_count(value: object) -> bool:
    return type(value) is int and value >= 0


def _check_template_fields(template: str) -> None:
    fields = []
    try:
        for _literal, field, _spec, _conversion in string.Formatter().parse(template):
            if field is not None:
                fields.append(field)
    except ValueError as exc:
        raise ConfigError("invalid station prompt template") from exc
    if "text" not in fields or any(f not in {"text", "max_len"} for f in fields):
        raise ConfigError("station prompt template fields are limited to text and optional max_len")


def _validate_identity(identity: object) -> dict[str, Any]:
    if not isinstance(identity, Mapping) or set(identity) != _IDENTITY_KEYS:
        raise ConfigError("station identity has an invalid closed shape")
    try:
        encoded = json.dumps(identity, sort_keys=True, ensure_ascii=True, allow_nan=False)
        copied = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise ConfigError("station identity must be JSON-safe") from exc
    if copied["schema_version"] != IDENTITY_SCHEMA:
        raise ConfigError("unsupported station identity schema")
    for key in ("backend", "model_id", "model_revision", "transport"):
        if type(copied[key]) is not str or not copied[key].strip():
            raise ConfigError(f"station identity requires nonempty {key}")
    for key in ("tokenizer_sha256", "prompt_template_sha256"):
        if type(copied[key]) is not str or _SHA256.fullmatch(copied[key]) is None:
            raise ConfigError(f"station identity requires a full sha256 for {key}")
    if copied["transport"] != STATION_TRANSPORT:
        raise ConfigError("station identity names an unsupported transport")
    return copied


def validate_station_config(config: object) -> dict[str, Any]:
    """Validate the contract's closed config shape; no network dispatch.

    ``endpoint`` is the station's own published URL as consumed by A's
    ``build_summarizer``; the station validates it but dispatches to the
    upstream given on the command line.  The prompt template must be one of
    the pinned module constants (v1, v2, or v3) and the identity must pin the
    sha256 of the template actually configured.
    """

    if not isinstance(config, dict) or set(config) != _CONFIG_KEYS:
        raise ConfigError("station config has an invalid closed shape")
    if config["schema_version"] != STATION_CONFIG_SCHEMA:
        raise ConfigError("unsupported station config schema")
    endpoint = config["endpoint"]
    if type(endpoint) is not str:
        raise ConfigError("station endpoint must be a string")
    parsed = url_parse.urlparse(endpoint)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ConfigError("station endpoint must be a credential-free HTTP(S) URL")
    timeout = config["timeout_seconds"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 3600:
        raise ConfigError("station timeout must be in (0, 3600]")
    template = config["prompt_template"]
    if type(template) is not str or not template.strip():
        raise ConfigError("station prompt template must be a nonempty string")
    _check_template_fields(template)
    if template not in PINNED_TEMPLATES:
        raise ConfigError("station prompt template is not a pinned constant")
    identity = _validate_identity(config["identity"])
    template_sha256 = hashlib.sha256(template.encode("utf-8")).hexdigest()
    if identity["prompt_template_sha256"] != template_sha256:
        raise ConfigError("station prompt template digest mismatch")
    return {
        "endpoint": endpoint,
        "timeout_seconds": timeout,
        "prompt_template": template,
        "template_sha256": template_sha256,
        "identity": identity,
    }


def load_station_config(config_path: str) -> dict[str, Any]:
    """Read and validate the station config; raises ConfigError, never dispatches."""

    try:
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError("station config is unreadable") from exc
    return validate_station_config(config)


def _extract_usage(upstream_payload: object) -> tuple[int | None, int | None, str]:
    """Admit usage only from the consumer's report; otherwise unknown."""

    if not isinstance(upstream_payload, Mapping):
        return None, None, USAGE_SOURCE_UNKNOWN
    usage = upstream_payload.get("usage")
    if not isinstance(usage, Mapping):
        return None, None, USAGE_SOURCE_UNKNOWN
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if not _valid_count(prompt_tokens) or not _valid_count(completion_tokens):
        return None, None, USAGE_SOURCE_UNKNOWN
    return prompt_tokens, completion_tokens, USAGE_SOURCE_CONSUMER


def _extract_text(upstream_payload: object) -> str:
    if not isinstance(upstream_payload, Mapping):
        raise UpstreamError("upstream returned a non-object completion")
    choices = upstream_payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise UpstreamError("upstream returned no choices")
    message = choices[0].get("message") if isinstance(choices[0], Mapping) else None
    if not isinstance(message, Mapping) or type(message.get("content")) is not str:
        raise UpstreamError("upstream returned no message content")
    return message["content"].strip()


class Station:
    """One validated station: config pinned, upstream reached per request only."""

    def __init__(self, config: dict[str, Any], upstream: str) -> None:
        parsed = url_parse.urlparse(upstream)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ConfigError("upstream must be an HTTP(S) base URL")
        self._config = config
        self._identity = config["identity"]
        self._timeout = config["timeout_seconds"]
        self._template_sha256 = config.get("template_sha256") or hashlib.sha256(
            config["prompt_template"].encode("utf-8")
        ).hexdigest()
        self._chat_url = upstream.rstrip("/") + "/chat/completions"

    @property
    def identity(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._identity))

    @property
    def timeout(self) -> float:
        return self._timeout

    def _check_request(self, payload: object) -> tuple[str, int]:
        if not isinstance(payload, dict):
            raise RequestError("station request must be a JSON object")
        allowed = {"text", "max_len", "model_id", "model_revision", "sampler"}
        unknown = set(payload) - allowed
        if unknown:
            raise RequestError(f"station request carries unknown fields: {sorted(unknown)}")
        text = payload.get("text")
        if type(text) is not str or not text.strip():
            raise RequestError("station request requires nonempty string text")
        max_len = payload.get("max_len")
        if type(max_len) is not int or not 1 <= max_len <= _MAX_LEN_CAP:
            raise RequestError(f"station request max_len must be in [1, {_MAX_LEN_CAP}]")
        identity = self._identity
        if payload.get("model_id") != identity["model_id"]:
            raise RequestError("station request model_id mismatch", status=409)
        if payload.get("model_revision") != identity["model_revision"]:
            raise RequestError("station request model_revision mismatch", status=409)
        if payload.get("sampler") != identity["sampler"]:
            raise RequestError("station request sampler mismatch", status=409)
        return text, max_len

    def summarize(self, payload: object) -> dict[str, Any]:
        """Serve one station-json-http-v1 request; usage is consumer-reported."""

        text, max_len = self._check_request(payload)
        sampler = self._identity["sampler"]
        upstream_body: dict[str, Any] = {
            "model": self._identity["model_id"],
            "messages": [{"role": "user", "content": text}],
            "temperature": 0.0,
            "max_tokens": min(max(2 * max_len, 32), _MAX_OUTPUT_TOKENS),
            "stream": False,
        }
        if isinstance(sampler, Mapping) and type(sampler.get("seed")) is int:
            upstream_body["seed"] = sampler["seed"]
        body = json.dumps(upstream_body, sort_keys=True, ensure_ascii=True).encode("utf-8")
        request = http.Request(
            self._chat_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with http.urlopen(request, timeout=self._timeout) as response:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
        except Exception as exc:
            raise UpstreamError(f"upstream dispatch failed: {exc}") from exc
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise UpstreamError("upstream response exceeds size limit")
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UpstreamError("upstream returned malformed JSON") from exc
        summary = _extract_text(decoded)
        input_tokens, output_tokens, usage_source = _extract_usage(decoded)
        return {
            "text": summary,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "usage_source": usage_source,
            "template_sha256": self._template_sha256,
        }


def make_handler(station: Station):
    """Build the request handler class bound to one station instance."""

    class StationHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "M12SummarizerStation/1.0"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            LOGGER.info("%s %s", self.address_string(), format % args)

        def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
            body = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> bytes:
            length = self.headers.get("Content-Length")
            if length is None or not length.isdigit():
                raise RequestError("station request requires a Content-Length", status=411)
            size = int(length)
            if size > _MAX_REQUEST_BYTES:
                raise RequestError("station request exceeds size limit", status=413)
            return self.rfile.read(size)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/identity":
                self._send_json(200, station.identity)
            elif self.path == "/healthz":
                self._send_json(200, {"status": "ok", "transport": STATION_TRANSPORT})
            else:
                self._send_json(404, {"error": "unknown path"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/summarize":
                self._send_json(404, {"error": "unknown path"})
                return
            started = time.monotonic()
            try:
                raw = self._read_body()
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RequestError("station request is malformed JSON") from exc
                result = station.summarize(payload)
            except RequestError as exc:
                self._send_json(exc.status, {"error": str(exc)})
                return
            except UpstreamError as exc:
                self._send_json(502, {"error": str(exc)})
                return
            LOGGER.info(
                "summarize ok in %.3fs usage=%s in=%s out=%s",
                time.monotonic() - started,
                result["usage_source"],
                result["input_tokens"],
                result["output_tokens"],
            )
            self._send_json(200, result)

    return StationHandler


def serve(station: Station, host: str, port: int) -> ThreadingHTTPServer:  # pragma: no cover - thin wrapper
    server = ThreadingHTTPServer((host, port), make_handler(station))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M12 metered summarizer station")
    parser.add_argument("--config", required=True, help="station config JSON path")
    parser.add_argument("--listen", default="0.0.0.0:8091", help="host:port to bind")
    parser.add_argument(
        "--upstream",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible base URL of the local vllm-small endpoint",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        config = load_station_config(args.config)
        station = Station(config, args.upstream)
    except ConfigError as exc:
        LOGGER.error("refusing to start: %s", exc)
        return 2
    host, _, port_text = args.listen.rpartition(":")
    if not host or not port_text.isdigit():
        LOGGER.error("refusing to start: --listen must be host:port")
        return 2
    server = serve(station, host, int(port_text))
    LOGGER.info(
        "station listening on %s upstream %s model %s",
        args.listen,
        args.upstream,
        station.identity["model_id"],
    )
    threading.current_thread().name = "station-main"
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
