# M14 longhaul5 workload declaration (2026-12-14)

**Status: built, sealed, leakage-clean; the M12 one-shot discipline applies to longhaul5 (one attempt).**

Per the [M14 charter](m14-charter-2026-12-14.md) gate section, longhaul4 is
burned for training by the Track C over-abstention decomposition; longhaul5 is
the fresh gate set. It is a variant of the sealed `scripts.m12_longhaul.generate`
workload, not a substitution into any earlier corpus.

## Variant identity

| field | longhaul4 (burned) | longhaul5 (M14 gate) |
|---|---|---|
| seed | 20261212 | 20261214 |
| workload_id / namespace | `longhaul4` / `longhaul4_` | `longhaul5` / `longhaul5_` |
| generator | `m13-longhaul4-v1` | `m14-longhaul5-v1` |
| schema / serialization | `dml.m12.longhaul3.workload.v1`, canonical JSON | identical (frozen seam) |
| scale | 888 events / 120 queries | identical |
| class mix (amendment 1) | 42/42/18/12/6 | identical |
| sim clock / aging | epoch 1810000000, 63 days, 10 passes | identical |

Entity pools (harbor-lantern, granary-silo, swell-semaphore, smokehouse-roster
stems), stages, rotas, units, cookbooks, scopes, fact keys and all 14 template
families (`m14-*-v1`) are coined for longhaul5; surface templates are reworded,
so the corpus shares zero word 8-grams with every comparison corpus. Every
status_value record family ends with the canonical ` is <value>.` tail — the
longhaul4 template-tail lesson, applied up front and pinned by test.

## Digests (deterministic, byte-identical across regeneration)

```text
set_digest          = dd1a7f804f90a28d9c3fc02d29d031e48516e7534acf94ea8978347dd7263693
event_stream_digest = 5a6ba7466a9c65af66806ebb06877a6e177668117a7e9104a98c3dc8419636b2
generated_at_commit = 98beabb736be55f349712ccd5f93c2a0ad921495 (provenance only)
```

The burned longhaul3 digests (set `d2f9f23b…`, event stream `ccbaa745…`) and
longhaul4 digests (set `c1810869…`, event stream `615cc0f8…`) are unchanged and
re-pinned by `tests/test_m14_longhaul5.py`.

## Audits

- Seal: `verify_seal` roundtrip + tamper detection (byte flip) — generator side,
  fail-closed.
- Winnability: the extended strict-verifier audit passes 120/120 (asked-part
  parity 120, dual-assert conflicts 12, echoable keys, trusted support only).
- Canonical tails: every status_value truth-support record ends
  ` is <value>.` (114 records: 42 cs + 42 cg + 18 dd + 2×12 cp).
- Leakage: zero word-8-gram overlap and zero stem overlap against m8 dev
  fixtures, pilot216/heldout/heldout2/heldout3, the M9 curriculum out/, the M11
  longhaul workload, **and generated longhaul3 and longhaul4** (the burn rule).
  (Two initially coined stems collided with M9 curriculum coinages and were
  re-coined before sealing.)
- Runner seam: `runner.load_workload(..., decisive=True)`,
  `validate_decisive_pins` and `dry_run(decisive=True)` accept the longhaul5
  manifest; the decisive pins are parameterized per declared variant with the
  longhaul3/longhaul4 pins' behavior unchanged; cross-variant identity drift is
  rejected.

Generate with:

```bash
python -m scripts.m12_longhaul.generate --generate --variant longhaul5 --out <dir>
```
