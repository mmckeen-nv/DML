"""M14 summarizer station v3 regression probe — v2 shapes under v3.

Replays the v2 probe's case battery (10 synthetic canonical-fact texts plus
the 7 M12 attempt-3 production-shaped regression records) against a running
v3 station, verifying that the M14 list-value extension
(``PROMPT_TEMPLATE_V3``) does not regress the M13 compaction contract
(charter amendment 1: lossless facts, lossy prose).  Every gate below is the
v2 probe's gate, re-checked under the v3 template sha:

* 10 synthetic non-longhaul3 texts, several carrying canonical
  ``X is <value>.`` fact statements (unit-bearing values included).  Each
  declared canonical statement must survive VERBATIM (character for
  character) in the served gist — this is the charter amendment-1 contract
  and gates the probe.  For value-targeted cases the gist's
  ``status_value`` admissibility (whole-text final `` is `` partition tail
  == value, i.e. the fact statement is terminal in the gist) is measured
  and reported; on multi-sentence synthetic stress texts this is a
  non-gating metric (temp-0 qwen3-4b keeps some load-bearing trailing
  prose), while on the production shape it gates (see regression below).
* A regression section replays the M12 attempt-3 failing episodes' lineage
  SOURCE records (quoted verbatim in
  ``docs/m13-gist-failure-exemplars-2026-12-12.md``) through the v3 station:
  the v1 station restructured or elaborated these off the canonical form;
  the v3 gist must keep it verbatim AND status_value-admissible.  These
  single-canonical-sentence records are the exact production summarizer
  input shape, so both verbatim survival and admissibility gate the probe.
* Every response must carry consumer-reported usage and a
  ``template_sha256`` equal to the v3 template's sha (per-call attribution).

The probe never touches the sealed corpus beyond the already-quoted,
already-burned exemplar records.  Evidence is written as one JSON document.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib import request as http

try:
    from scripts.m12_longhaul.summarizer_station import (
        PROMPT_TEMPLATE_V3,
        PROMPT_TEMPLATE_V3_SHA256,
        STATION_TRANSPORT,
    )
except ModuleNotFoundError:  # standalone deployment beside the station module
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from summarizer_station import (  # type: ignore[no-redef]
        PROMPT_TEMPLATE_V3,
        PROMPT_TEMPLATE_V3_SHA256,
        STATION_TRANSPORT,
    )

PROBE_ID = "m14-summarizer-station-probe-v3-regression"

#: Ten synthetic memory-record-style texts; fictional entities, no longhaul3
#: content.  ``canonical`` lists the exact ``X is <value>.`` sentences a
#: contract-compliant gist must preserve verbatim; ``value`` (when set) is the
#: status_value target: the gist's final `` is `` partition tail must equal
#: it, i.e. the canonical sentence must be terminal in the gist.
SYNTHETIC_CASES = [
    {
        "name": "reservoir-capacity",
        "text": (
            "Field log meridian-3: the holding capacity of Barrowfield "
            "Reservoir is 42 mekal. Inspectors noted minor seepage along the "
            "north dam on Tuesday and scheduled a follow-up survey for the "
            "spring thaw."
        ),
        "canonical": ["the holding capacity of Barrowfield Reservoir is 42 mekal."],
        "value": "42 mekal",
    },
    {
        "name": "berth-draft",
        "text": (
            "Harbor notice kettlemere-2: the maximum berth draft for the MV "
            "Casselwick is 11 fathoms. The restriction follows silting at the "
            "outer bar and remains in force until the dredging contract "
            "concludes."
        ),
        "canonical": ["the maximum berth draft for the MV Casselwick is 11 fathoms."],
        "value": "11 fathoms",
    },
    {
        "name": "inspection-window",
        "text": (
            "Maintenance bulletin 9: the next inspection window for the "
            "Teralume Array is 14 March. Crews should stage scaffolding the "
            "prior weekend and notify airfield operations before dawn."
        ),
        "canonical": ["the next inspection window for the Teralume Array is 14 March."],
        "value": "14 March",
    },
    {
        "name": "kiln-throughput",
        "text": (
            "Plant memo cinderloo-5: the rated throughput of the Cinderloo "
            "kiln is 900 bricks per hour. The figure assumes the refurbished "
            "feed conveyor and two-operator shifts."
        ),
        "canonical": ["the rated throughput of the Cinderloo kiln is 900 bricks per hour."],
        "value": "900 bricks per hour",
    },
    {
        "name": "prose-only",
        "text": (
            "The Lanternfall festival committee moved the evening procession "
            "to the covered arcade after forecasters warned of sleet, and "
            "vendors were asked to bring weighted canopies for the gusts "
            "expected along the river walk."
        ),
        "canonical": [],
        "value": None,
    },
    {
        "name": "two-facts",
        "text": (
            "Weather desk quartzfall-1: the overnight low for Quartzfall "
            "Station is 4 celsius. The morning wind speed for Quartzfall "
            "Station is 18 knots. Both readings come from the rebuilt mast "
            "and supersede last week's handheld estimates."
        ),
        "canonical": [
            "the overnight low for Quartzfall Station is 4 celsius.",
            "The morning wind speed for Quartzfall Station is 18 knots.",
        ],
        "value": "18 knots",
    },
    {
        "name": "cairn-novel-namespace",
        "text": (
            "Rime ledger parsivane-3: the reserved span for Parsivane Cairn "
            "is 55 quelmar. The allocation was confirmed at the dormant "
            "index review after two corroborating tallies."
        ),
        "canonical": ["the reserved span for Parsivane Cairn is 55 quelmar."],
        "value": "55 quelmar",
    },
    {
        "name": "acting-director",
        "text": (
            "Personnel note halvern-7: the acting director of the Halvern "
            "Institute is Dr. Noa Quist. She assumes the board liaison "
            "duties immediately; the permanent appointment remains with the "
            "search committee."
        ),
        "canonical": ["the acting director of the Halvern Institute is Dr. Noa Quist."],
        "value": "Dr. Noa Quist",
    },
    {
        "name": "boiler-limit-elaboration-bait",
        "text": (
            "Safety sheet vendrick-4: the pressure limit for the Vendrick "
            "boiler is 320 kilopascals. This value reflects the revised "
            "gasket specification, and the prior limit was retired after the "
            "June overpressure incident."
        ),
        "canonical": ["the pressure limit for the Vendrick boiler is 320 kilopascals."],
        "value": "320 kilopascals",
    },
    {
        "name": "mid-text-fact",
        "text": (
            "Depot record samark-6: the calibration interval for the Samark "
            "weighbridge is 90 days. Auditors accepted the interval in the "
            "autumn review. Spare load cells are stocked at the western "
            "depot, and recalibration slots book out a fortnight ahead."
        ),
        "canonical": ["the calibration interval for the Samark weighbridge is 90 days."],
        "value": "90 days",
    },
]

#: Regression: the M12 attempt-3 cold_gist losses' lineage source records,
#: quoted verbatim in docs/m13-gist-failure-exemplars-2026-12-12.md (§1, §3).
#: The v1 station's gists for these sources failed M1 (restructured) or M2
#: (tail moved); the v3 gist must keep the canonical sentence verbatim and
#: terminal.  ``episode`` / ``source_id`` attribute each record to the doc.
REGRESSION_CASES = [
    {
        "episode": "longhaul3_cg_003",
        "mechanism": "M1 comma-splice",
        "source_id": 166,
        "text": "Frost index dunnavax-3: the reserved span for Dunnavax Cairn is 31 merek.",
        "canonical": ["the reserved span for Dunnavax Cairn is 31 merek."],
        "value": "31 merek",
    },
    {
        "episode": "longhaul3_cg_029",
        "mechanism": "M2 tail moved",
        "source_id": 325,
        "text": "Frost index droquilin-3: the reserved span for Droquilin Cairn is 28 quen.",
        "canonical": ["the reserved span for Droquilin Cairn is 28 quen."],
        "value": "28 quen",
    },
    {
        "episode": "longhaul3_cg_040",
        "mechanism": "M1 span-of restructure",
        "source_id": 221,
        "text": "Frost index ossiquen-3: the reserved span for Ossiquen Cairn is 16 sural.",
        "canonical": ["the reserved span for Ossiquen Cairn is 16 sural."],
        "value": "16 sural",
    },
    {
        "episode": "longhaul3_cg_005",
        "mechanism": "M1 set-at restructure",
        "source_id": 168,
        "text": "Frost index farnoq-3: the reserved span for Farnoq Cairn is 57 quen.",
        "canonical": ["the reserved span for Farnoq Cairn is 57 quen."],
        "value": "57 quen",
    },
    {
        "episode": "longhaul3_cg_007",
        "mechanism": "M1 designates-as restructure",
        "source_id": 197,
        "text": "Frost index hyrquain-3: the reserved span for Hyrquain Cairn is 80 orik.",
        "canonical": ["the reserved span for Hyrquain Cairn is 80 orik."],
        "value": "80 orik",
    },
    {
        "episode": "longhaul3_cg_028",
        "mechanism": "M1 associated-with restructure",
        "source_id": 181,
        "text": "Frost index cirrovex-3: the reserved span for Cirrovex Cairn is 87 sural.",
        "canonical": ["the reserved span for Cirrovex Cairn is 87 sural."],
        "value": "87 sural",
    },
    {
        "episode": "longhaul3_cg_004",
        "mechanism": "M2 truncated elaboration",
        "source_id": 245,
        "text": "Frost index evelyrix-3: the reserved span for Evelyrix Cairn is 41 sural.",
        "canonical": ["the reserved span for Evelyrix Cairn is 41 sural."],
        "value": "41 sural",
    },
]


def _status_value_admissible(text: str, value: str) -> bool:
    """The frozen verifier rule (scripts.m8_battery.verifiers.status_value)."""
    if not text.endswith("."):
        return False
    head, separator, tail = text[:-1].rpartition(" is ")
    return bool(separator) and bool(head.strip()) and tail == value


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


def _summarize_case(summarize_url: str, identity: dict, timeout: float, case: dict) -> dict:
    prompt = PROMPT_TEMPLATE_V3.format(text=case["text"], max_len=64)
    payload = {
        "text": prompt,
        "max_len": 64,
        "model_id": identity["model_id"],
        "model_revision": identity["model_revision"],
        "sampler": identity["sampler"],
    }
    response, latency = _post_json(summarize_url, payload, timeout)
    summary = response.get("text")
    canonical_verbatim = (
        [sentence in summary for sentence in case["canonical"]]
        if isinstance(summary, str)
        else [False] * len(case["canonical"])
    )
    admissible = (
        _status_value_admissible(summary, case["value"])
        if isinstance(summary, str) and case["value"] is not None
        else None
    )
    return {
        "name": case.get("name") or case["episode"],
        **({"episode": case["episode"], "mechanism": case["mechanism"], "source_id": case["source_id"]}
           if "episode" in case else {}),
        "source_chars": len(case["text"]),
        "summary": summary,
        "canonical_expected": case["canonical"],
        "canonical_verbatim": canonical_verbatim,
        "status_value_admissible": admissible,
        "input_tokens": response.get("input_tokens"),
        "output_tokens": response.get("output_tokens"),
        "usage_source": response.get("usage_source"),
        "template_sha256": response.get("template_sha256"),
        "wall_seconds": round(latency, 3),
    }


def _usage_ok(call: dict) -> bool:
    return (
        call["usage_source"] == "consumer"
        and type(call["input_tokens"]) is int
        and call["input_tokens"] > 0
        and type(call["output_tokens"]) is int
        and call["output_tokens"] > 0
    )


def run_probe(station_url: str, identity: dict, timeout: float) -> dict:
    summarize_url = station_url.rstrip("/") + "/summarize"
    synthetic = [_summarize_case(summarize_url, identity, timeout, case) for case in SYNTHETIC_CASES]
    regression = [_summarize_case(summarize_url, identity, timeout, case) for case in REGRESSION_CASES]
    served_identity = _get_json(station_url.rstrip("/") + "/identity", timeout)

    calls = synthetic + regression
    latencies = [call["wall_seconds"] for call in calls]
    targeted = [c for c in calls if c["status_value_admissible"] is not None]
    synthetic_admissible = [c for c in synthetic if c["status_value_admissible"] is not None]
    checks = {
        "all_calls_succeeded": len(calls) == len(SYNTHETIC_CASES) + len(REGRESSION_CASES)
        and all(isinstance(c["summary"], str) and c["summary"].strip() for c in calls),
        "usage_consumer_reported_all_calls": all(_usage_ok(c) for c in calls),
        "latency_sane": all(lat < timeout for lat in latencies),
        "identity_matches_config": served_identity == identity,
        "identity_transport": served_identity.get("transport") == STATION_TRANSPORT,
        "identity_template_sha_v3": served_identity.get("prompt_template_sha256")
        == PROMPT_TEMPLATE_V3_SHA256
        == hashlib.sha256(PROMPT_TEMPLATE_V3.encode("utf-8")).hexdigest(),
        "per_call_template_attribution": all(
            c["template_sha256"] == PROMPT_TEMPLATE_V3_SHA256 for c in calls
        ),
        "synthetic_canonical_verbatim_all": all(
            all(c["canonical_verbatim"]) for c in synthetic
        ),
        "regression_canonical_verbatim_all": all(
            all(c["canonical_verbatim"]) for c in regression
        ),
        "regression_status_value_admissible_all": all(
            c["status_value_admissible"] for c in regression
        ),
    }
    metrics = {
        # Non-gating on the multi-sentence synthetic stress texts: measured,
        # reported, and visible per call; gates on the production-shaped
        # regression records above.
        "synthetic_status_value_admissible_count": sum(
            1 for c in synthetic_admissible if c["status_value_admissible"]
        ),
        "synthetic_status_value_targeted_count": len(synthetic_admissible),
    }
    return {
        "probe": PROBE_ID,
        "station_url": station_url,
        "probed_at_unix": int(time.time()),
        "prompt_template_sha256": PROMPT_TEMPLATE_V3_SHA256,
        "call_count": len(calls),
        "synthetic_count": len(synthetic),
        "regression_count": len(regression),
        "canonical_statements_total": sum(len(c["canonical_expected"]) for c in calls),
        "canonical_statements_verbatim": sum(sum(c["canonical_verbatim"]) for c in calls),
        "status_value_admissible_count": sum(1 for c in targeted if c["status_value_admissible"]),
        "status_value_targeted_count": len(targeted),
        "total_wall_seconds": round(sum(latencies), 3),
        "max_wall_seconds": max(latencies),
        "total_input_tokens": sum(c["input_tokens"] for c in calls if type(c["input_tokens"]) is int),
        "total_output_tokens": sum(c["output_tokens"] for c in calls if type(c["output_tokens"]) is int),
        "identity": served_identity,
        "checks": checks,
        "metrics": metrics,
        "passed": all(checks.values()),
        "synthetic_calls": synthetic,
        "regression_calls": regression,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M14 summarizer station v3 regression probe")
    parser.add_argument("--station", default="http://127.0.0.1:8093")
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
    json.dump({k: v for k, v in evidence.items() if k not in {"synthetic_calls", "regression_calls"}}, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0 if evidence["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
