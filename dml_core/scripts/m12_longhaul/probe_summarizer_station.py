"""M12 summarizer station probe — 10 synthetic non-longhaul3 texts.

Dispatches the exact ``station-json-http-v1`` request shape (as emitted by
``m12_metering._StationTransport``) against a running station, then verifies:

* every response carries CONSUMER-REPORTED usage (positive integer
  ``input_tokens`` / ``output_tokens`` with ``usage_source == "consumer"``);
* per-call latency is sane;
* the station's ``/identity`` block pins the expected schema, template sha256,
  and transport.

The probe texts are synthetic and deliberately unrelated to the longhaul3
workload; running this probe never touches the sealed corpus.  Evidence is
written as one JSON document.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from urllib import request as http

from scripts.m12_longhaul.summarizer_station import (
    PROMPT_TEMPLATE,
    PROMPT_TEMPLATE_SHA256,
    STATION_TRANSPORT,
)

PROBE_ID = "m12-summarizer-station-probe-v1"

#: Ten synthetic memory-record-style texts; fictional entities, no longhaul3
#: content, each with named values a faithful gist must preserve.
SYNTHETIC_TEXTS = [
    "The Halcyon ferry route 7 changed its departure from 06:40 to 07:05 on "
    "Tuesday after harbor control flagged congestion at pier 12.",
    "Vendor Marrowpoint Labs raised the annual calibration fee for the "
    "spectrometer fleet from 1,275 to 1,410 credits effective next quarter.",
    "Dr. Ilsa Verano replaced Dr. Tomasz Beck as the on-call neurologist for "
    "the Riverside clinic's night rotation starting the first of the month.",
    "The Coldwater reservoir release schedule was revised: gate 3 now opens "
    "at 18:00 instead of 16:30, holding the outflow at 42 cubic meters.",
    "Project Nightjar's integration review moved from room B204 to the annex "
    "auditorium because attendance grew from 18 to 47 registered engineers.",
    "The municipal compost pilot expanded to district 9 after the diversion "
    "rate in districts 2 and 5 reached 61 percent, above the 55 percent target.",
    "An updated firmware, build 4.7.2, resolved the overheating fault on the "
    "KX-900 sorter that had caused 11 unplanned stops in the prior month.",
    "Quarterly rail ridership on the Aldervale line fell from 84,200 to "
    "79,650 passengers after the shuttle bridge closed for deck repairs.",
    "Chef Aurelio Bianchi's pop-up dinner series moved from the foundry hall "
    "to the botanical conservatory, with seatings limited to 34 guests.",
    "The archive's microfilm scanner fleet was consolidated from five units "
    "to three after unit 4 and unit 5 both exceeded 9,000 operating hours.",
]


def _post_json(url: str, payload: dict, timeout: float) -> tuple[dict, float]:
    body = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    request = http.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    started = time.monotonic()
    with http.urlopen(request, timeout=timeout) as response:
        decoded = json.loads(response.read().decode("utf-8"))
    return decoded, time.monotonic() - started


def _get_json(url: str, timeout: float) -> dict:
    with http.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def run_probe(station_url: str, identity: dict, timeout: float) -> dict:
    summarize_url = station_url.rstrip("/") + "/summarize"
    calls = []
    for index, text in enumerate(SYNTHETIC_TEXTS):
        prompt = PROMPT_TEMPLATE.format(text=text, max_len=64)
        payload = {
            "text": prompt,
            "max_len": 64,
            "model_id": identity["model_id"],
            "model_revision": identity["model_revision"],
            "sampler": identity["sampler"],
        }
        response, latency = _post_json(summarize_url, payload, timeout)
        calls.append(
            {
                "index": index,
                "source_chars": len(text),
                "summary": response.get("text"),
                "input_tokens": response.get("input_tokens"),
                "output_tokens": response.get("output_tokens"),
                "usage_source": response.get("usage_source"),
                "wall_seconds": round(latency, 3),
            }
        )
    served_identity = _get_json(station_url.rstrip("/") + "/identity", timeout)

    usage_known = all(
        call["usage_source"] == "consumer"
        and type(call["input_tokens"]) is int
        and call["input_tokens"] > 0
        and type(call["output_tokens"]) is int
        and call["output_tokens"] > 0
        for call in calls
    )
    latencies = [call["wall_seconds"] for call in calls]
    checks = {
        "all_10_calls_succeeded": len(calls) == len(SYNTHETIC_TEXTS),
        "usage_consumer_reported_all_calls": usage_known,
        "latency_sane": all(lat < timeout for lat in latencies),
        "identity_matches_config": served_identity == identity,
        "identity_transport": served_identity.get("transport") == STATION_TRANSPORT,
        "identity_template_sha": served_identity.get("prompt_template_sha256")
        == PROMPT_TEMPLATE_SHA256
        == hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest(),
    }
    return {
        "probe": PROBE_ID,
        "station_url": station_url,
        "probed_at_unix": int(time.time()),
        "call_count": len(calls),
        "total_wall_seconds": round(sum(latencies), 3),
        "max_wall_seconds": max(latencies),
        "total_input_tokens": sum(c["input_tokens"] for c in calls),
        "total_output_tokens": sum(c["output_tokens"] for c in calls),
        "identity": served_identity,
        "checks": checks,
        "passed": all(checks.values()),
        "calls": calls,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M12 summarizer station probe")
    parser.add_argument("--station", default="http://127.0.0.1:8091")
    parser.add_argument("--config", required=True, help="station config JSON path")
    parser.add_argument("--out", required=True, help="probe evidence JSON path")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as handle:
        config = json.load(handle)
    evidence = run_probe(args.station, config["identity"], args.timeout)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(evidence, handle, indent=1, sort_keys=True)
        handle.write("\n")
    json.dump({k: v for k, v in evidence.items() if k != "calls"}, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0 if evidence["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
