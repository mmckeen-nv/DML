"""M12 consumer-reported summarizer metering and lifecycle-cost ledgers.

Unknown usage is represented by ``None`` throughout this module.  No tokenizer
recount, estimate, stale usage value, or missing call is converted into a token
measurement.  The station transport below is deliberately small: it sends the
frozen prompt to a JSON station and admits usage only from that station's
consumer/runtime report.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import string
from typing import Callable, Mapping, TypeGuard
from urllib import parse as url_parse
from urllib import request as http

from ..summarizer import ExtractiveFirstSummarizer, Summarizer


IDENTITY_SCHEMA = "dml.m12.summarizer-identity.v1"
STATION_CONFIG_SCHEMA = "dml.m12.summarizer-station-config.v1"
STATION_TRANSPORT = "station-json-http-v1"
LEDGER_SCHEMA = "dml.m12.lifecycle-cost-ledger.v1"
# M15 Track A: the usage provenance recorded for a zero-token extractive
# compaction (a true zero — no model dispatch — never a consumer report).
USAGE_SOURCE_DETERMINISTIC_EXTRACTIVE = "deterministic-extractive"
_BUCKETS = ("write", "maintenance")
_COUNTERS = (
    "summarizer_calls",
    "failed_calls",
    "known_input_tokens",
    "known_output_tokens",
    "unknown_usage_calls",
)
_BUCKET_KEYS = frozenset((*_COUNTERS, "input_tokens", "output_tokens"))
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
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class SummarizerResponse:
    """One station response; counts are unknown unless consumer-reported."""

    text: str
    input_tokens: int | None
    output_tokens: int | None
    usage_source: str | None


def _valid_count(value: object) -> TypeGuard[int]:
    return type(value) is int and value >= 0


def _usage_counts(usage: object) -> tuple[int, int] | None:
    """Normalize the adapter's legacy usage mapping without inventing counts."""

    if not isinstance(usage, Mapping):
        return None
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if not _valid_count(input_tokens) or not _valid_count(output_tokens):
        return None
    return input_tokens, output_tokens


def _json_copy(value: object, name: str):
    try:
        encoded = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)
        return json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be JSON-safe") from exc


def _validate_identity(identity: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(identity, Mapping) or set(identity) != _IDENTITY_KEYS:
        raise ValueError("summarizer identity has an invalid closed shape")
    copied = _json_copy(dict(identity), "summarizer identity")
    if copied["schema_version"] != IDENTITY_SCHEMA:
        raise ValueError("unsupported summarizer identity schema")
    for key in ("backend", "model_id", "model_revision", "transport"):
        if type(copied[key]) is not str or not copied[key].strip():
            raise ValueError(f"summarizer identity requires nonempty {key}")
    for key in ("tokenizer_sha256", "prompt_template_sha256"):
        if type(copied[key]) is not str or _SHA256.fullmatch(copied[key]) is None:
            raise ValueError(f"summarizer identity requires a full sha256 for {key}")
    return copied


class ConsumerReportedSummarizer(Summarizer):
    """A reusable summarizer whose latest usage describes only its latest attempt."""

    def __init__(
        self,
        transport: Callable[[str, int], SummarizerResponse],
        *,
        identity: Mapping[str, object],
    ) -> None:
        if not callable(transport):
            raise TypeError("transport must be callable")
        self._transport = transport
        self._identity = _validate_identity(identity)
        self._last_usage: dict[str, int] | None = None

    @property
    def last_usage(self) -> dict[str, int] | None:
        return copy.deepcopy(self._last_usage)

    @property
    def identity(self) -> dict[str, object]:
        return copy.deepcopy(self._identity)

    def summarize(self, text: str, max_len: int = 128) -> str:
        # Reset before dispatch: an exception can never expose a prior call's usage.
        self._last_usage = None
        response = self._transport(text, max_len)
        if not isinstance(response, SummarizerResponse):
            raise TypeError("summarizer transport must return SummarizerResponse")
        if type(response.text) is not str:
            raise TypeError("summarizer response text must be a string")
        if (
            response.usage_source == "consumer"
            and _valid_count(response.input_tokens)
            and _valid_count(response.output_tokens)
        ):
            self._last_usage = {
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            }
        return response.text


def _prompt_formatter(template: str) -> None:
    fields = []
    try:
        for _literal, field, _spec, _conversion in string.Formatter().parse(template):
            if field is not None:
                fields.append(field)
    except ValueError as exc:
        raise ValueError("invalid summarizer prompt template") from exc
    if "text" not in fields or any(field not in {"text", "max_len"} for field in fields):
        raise ValueError("summarizer prompt template fields are limited to text and optional max_len")


class _StationTransport:
    """One-attempt JSON HTTP transport; there are no automatic retries."""

    def __init__(self, config: dict) -> None:
        self._endpoint = config["endpoint"]
        self._timeout = config["timeout_seconds"]
        self._template = config["prompt_template"]
        self._identity = config["identity"]

    def __call__(self, text: str, max_len: int) -> SummarizerResponse:
        prompt = self._template.format(text=text, max_len=max_len)
        payload = json.dumps(
            {
                "text": prompt,
                "max_len": max_len,
                "model_id": self._identity["model_id"],
                "model_revision": self._identity["model_revision"],
                "sampler": self._identity["sampler"],
            },
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        request = http.Request(
            self._endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with http.urlopen(request, timeout=self._timeout) as response:
            raw = response.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("summarizer station response exceeds size limit")
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("summarizer station returned malformed JSON") from exc
        if not isinstance(decoded, dict) or type(decoded.get("text")) is not str:
            raise ValueError("summarizer station response requires string text")
        return SummarizerResponse(
            text=decoded["text"],
            input_tokens=decoded.get("input_tokens"),
            output_tokens=decoded.get("output_tokens"),
            usage_source=decoded.get("usage_source"),
        )


def build_summarizer(config_path: str | Path) -> ConsumerReportedSummarizer:
    """Validate and construct one reusable station-backed summarizer.

    The previously unspecified station file shape is closed here as
    ``schema_version``, ``endpoint``, ``timeout_seconds``, ``prompt_template``
    and ``identity``.  Construction performs no network dispatch.
    """

    path = Path(config_path)
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("summarizer station config is unreadable") from exc
    required = {"schema_version", "endpoint", "timeout_seconds", "prompt_template", "identity"}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError("summarizer station config has an invalid closed shape")
    if config["schema_version"] != STATION_CONFIG_SCHEMA:
        raise ValueError("unsupported summarizer station config schema")
    endpoint = config["endpoint"]
    if type(endpoint) is not str:
        raise ValueError("summarizer station endpoint must be a string")
    parsed = url_parse.urlparse(endpoint)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("summarizer station endpoint must be a credential-free HTTP(S) URL")
    timeout = config["timeout_seconds"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 3600:
        raise ValueError("summarizer station timeout must be in (0, 3600]")
    template = config["prompt_template"]
    if type(template) is not str or not template.strip():
        raise ValueError("summarizer prompt template must be a nonempty string")
    _prompt_formatter(template)
    identity = _validate_identity(config["identity"])
    if identity["transport"] != STATION_TRANSPORT:
        raise ValueError("summarizer station identity names an unsupported transport")
    prompt_sha = hashlib.sha256(template.encode("utf-8")).hexdigest()
    if identity["prompt_template_sha256"] != prompt_sha:
        raise ValueError("summarizer prompt template digest mismatch")
    normalized = {
        "endpoint": endpoint,
        "timeout_seconds": timeout,
        "prompt_template": template,
        "identity": identity,
    }
    return ConsumerReportedSummarizer(_StationTransport(normalized), identity=identity)


def build_extractive_first_summarizer(config_path: str | Path) -> ExtractiveFirstSummarizer:
    """M15 Track A: the declared compaction stack — extractive tier first.

    The station-backed consumer-reported summarizer (the v3 template) becomes
    the ESCALATION tier, invoked only for sources the deterministic extractor
    declines; everything else compacts with zero model calls and is metered
    as the true zero (tokens 0, usage source ``deterministic-extractive``) —
    no station round-trip, no fabricated usage row. The returned summarizer's
    ``identity`` carries the station identity verbatim plus the ``compactor``
    block recording the tier and the escalation template sha256.

    Construction performs no network dispatch (same discipline as
    :func:`build_summarizer`).
    """
    return ExtractiveFirstSummarizer(build_summarizer(config_path))


def zero_lifecycle_cost_ledger() -> dict:
    """Return a new exact architectural-zero ledger (used by the RAG arm)."""

    bucket = {
        "summarizer_calls": 0,
        "failed_calls": 0,
        "known_input_tokens": 0,
        "known_output_tokens": 0,
        "unknown_usage_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    return {
        "schema_version": LEDGER_SCHEMA,
        "write": dict(bucket),
        "maintenance": dict(bucket),
    }


def _lifecycle_snapshot(counters: Mapping[str, Mapping[str, int]]) -> dict:
    """Build an adapter snapshot from its private raw counters."""

    snapshot = zero_lifecycle_cost_ledger()
    for bucket in _BUCKETS:
        target = snapshot[bucket]
        source = counters[bucket]
        for name in _COUNTERS:
            target[name] = source[name]
        if target["unknown_usage_calls"]:
            target["input_tokens"] = None
            target["output_tokens"] = None
        else:
            target["input_tokens"] = target["known_input_tokens"]
            target["output_tokens"] = target["known_output_tokens"]
    return copy.deepcopy(snapshot)


def _validate_ledger(ledger: object, name: str) -> dict:
    if not isinstance(ledger, dict) or set(ledger) != {"schema_version", *_BUCKETS}:
        raise ValueError(f"{name} has an invalid lifecycle ledger shape")
    if ledger["schema_version"] != LEDGER_SCHEMA:
        raise ValueError(f"{name} has an unsupported lifecycle ledger schema")
    copied = _json_copy(ledger, name)
    for bucket_name in _BUCKETS:
        bucket = copied[bucket_name]
        if not isinstance(bucket, dict) or set(bucket) != _BUCKET_KEYS:
            raise ValueError(f"{name}.{bucket_name} has an invalid bucket shape")
        for counter in _COUNTERS:
            if not _valid_count(bucket[counter]):
                raise ValueError(f"{name}.{bucket_name}.{counter} must be a nonnegative integer")
        for token_key, known_key in (
            ("input_tokens", "known_input_tokens"),
            ("output_tokens", "known_output_tokens"),
        ):
            value = bucket[token_key]
            if bucket["unknown_usage_calls"]:
                if value is not None:
                    raise ValueError(f"{name}.{bucket_name}.{token_key} must be None when usage is unknown")
            elif value != bucket[known_key] or not _valid_count(value):
                raise ValueError(f"{name}.{bucket_name}.{token_key} disagrees with known usage")
    return copied


def lifecycle_cost_delta(before: dict, after: dict) -> dict:
    """Subtract raw counters and recompute unknown propagation for the interval."""

    start = _validate_ledger(before, "before")
    end = _validate_ledger(after, "after")
    delta = zero_lifecycle_cost_ledger()
    for bucket_name in _BUCKETS:
        source_before = start[bucket_name]
        source_after = end[bucket_name]
        target = delta[bucket_name]
        for counter in _COUNTERS:
            difference = source_after[counter] - source_before[counter]
            if difference < 0:
                raise ValueError(f"lifecycle counter regression: {bucket_name}.{counter}")
            target[counter] = difference
        if target["unknown_usage_calls"]:
            target["input_tokens"] = None
            target["output_tokens"] = None
        else:
            target["input_tokens"] = target["known_input_tokens"]
            target["output_tokens"] = target["known_output_tokens"]
    return delta
