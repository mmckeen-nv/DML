# M13 longhaul4 workload declaration (2026-12-14)

**Status: built, sealed, leakage-clean; the M12 one-shot discipline applies to longhaul4 (one attempt).**

Per the [M13 charter](m13-charter-2026-12-12.md) step 3, longhaul3 is burned for
training by the attempt-3 decomposition; longhaul4 is the fresh gate set. It is a
variant of the sealed `scripts.m12_longhaul.generate` workload, not a substitution
into any earlier corpus.

## Variant identity

| field | longhaul3 (burned) | longhaul4 (M13 gate) |
|---|---|---|
| seed | 20261206 | 20261212 |
| workload_id / namespace | `longhaul3` / `longhaul3_` | `longhaul4` / `longhaul4_` |
| generator | `m12-longhaul3-v1` | `m13-longhaul4-v1` |
| schema / serialization | `dml.m12.longhaul3.workload.v1`, canonical JSON | identical (frozen seam) |
| scale | 888 events / 120 queries | identical |
| class mix (amendment 1) | 42/42/18/12/6 | identical |
| sim clock / aging | epoch 1810000000, 63 days, 10 passes | identical |

Entity pools (beacon/vault/observatory/galley stems), stages, rotas, units,
cookbooks, scopes, fact keys and all 14 template families (`m13-*-v1`) are coined
for longhaul4; surface templates are reworded, so the corpus shares zero word
8-grams with every comparison corpus.

## Digests (deterministic, byte-identical across regeneration)

```text
set_digest          = c18108690e778bdd93c1458c657d4b18f9edaf94c09dfae0028e0a9dd876c7a3
event_stream_digest = 615cc0f8e917e96f7fef92b6162faf74277ecc886b2b90b10759177fda1278bb
generated_at_commit = 79ea637f77f8efee98b177544c2f85ce6a9357f9 (provenance only)
```

The burned longhaul3 digests are unchanged and re-pinned by
`tests/test_m13_longhaul4.py`: set `d2f9f23b…`, event stream `ccbaa745…`.

## Audits

- Seal: `verify_seal` roundtrip + tamper detection (byte flip, missing/extra
  artifact, manifest drift) — generator side, fail-closed.
- Winnability: the extended strict-verifier audit passes 120/120 (asked-part
  parity 120, dual-assert conflicts 12, echoable keys, trusted support only).
- Leakage: zero word-8-gram overlap and zero stem overlap against m8 dev
  fixtures, pilot216/heldout/heldout2/heldout3, the M9 curriculum out/, the M11
  longhaul workload, **and a generated longhaul3** (the burn rule).
- Runner seam: `runner.load_workload(..., decisive=True)`, `validate_decisive_pins`
  and `dry_run(decisive=True)` accept the longhaul4 manifest; the decisive pins
  are parameterized per declared variant with the longhaul3 pins' behavior
  (messages included) unchanged; cross-variant identity drift is rejected.

Generate with:

```bash
python -m scripts.m12_longhaul.generate --generate --variant longhaul4 --out <dir>
```
