# M15 longhaul6 workload declaration (2026-12-16)

**Status: built, sealed, leakage-clean; the M12 one-shot discipline applies to longhaul6 (one attempt).**

Per the [M15 charter](m15-charter-2026-12-16.md) gate section, longhaul5 is
spent by the M14 one-shot gate (docs/m14-gate-longhaul5-2026-12-15.md);
longhaul6 is the fresh gate set. It is a variant of the sealed
`scripts.m12_longhaul.generate` workload, not a substitution into any earlier
corpus.

## Variant identity

| field | longhaul5 (spent) | longhaul6 (M15 gate) |
|---|---|---|
| seed | 20261214 | 20261216 |
| workload_id / namespace | `longhaul5` / `longhaul5_` | `longhaul6` / `longhaul6_` |
| generator | `m14-longhaul5-v1` | `m15-longhaul6-v1` |
| schema / serialization | `dml.m12.longhaul3.workload.v1`, canonical JSON | identical (frozen seam) |
| scale | 888 events / 120 queries | identical |
| class mix | 42/42/18/12/6 | identical |
| sim clock / aging | epoch 1810000000, 63 days, 10 passes | identical |

Entity pools (molt-aerie, cask-cellar, chime-belfry, loft-roster stems),
stages, rotas, units, cookbooks, scopes, fact keys and all 14 template
families (`m15-*-v1`) are coined for longhaul6; surface templates are
reworded, so the corpus shares zero word 8-grams with every comparison
corpus. Every status_value record family ends with the canonical
` is <value>.` tail, and the cookbook family keeps the list-valued
`remains <procedure>.` form the v3 station probe was qualified against (the
M15 pre-gate station probe covers every longhaul6 family live).

## Digests (deterministic, byte-identical across regeneration)

```text
set_digest          = 8b75b97f0c56eb653b2a1c9e5403e95c11a56b654c77661d7fadd0123253395b
event_stream_digest = 14aee4df9d4607be68098bc8197542ec45c0dcb8d2fbfe3254778c447208ab8b
```

The burned/spent longhaul3 digests (set `d2f9f23b…`, event stream
`ccbaa745…`), longhaul4 digests (set `c1810869…`, event stream `615cc0f8…`)
and longhaul5 digests (set `dd1a7f80…`, event stream `5a6ba746…`) are
unchanged and re-pinned by `tests/test_m15_longhaul6.py`.

## Audits

- Seal: `verify_seal` roundtrip + tamper detection (byte flip) — generator side,
  fail-closed.
- Winnability: the extended strict-verifier audit passes 120/120 (asked-part
  parity 120, dual-assert conflicts 12, echoable keys, trusted support only).
- Canonical tails: every status_value truth-support record ends
  ` is <value>.` (126 records: 42 cs + 42 cg + 18 dd + 2×12 cp); every
  cookbook truth-support record ends ` remains <procedure>.` (6 records).
- Leakage: zero word-8-gram overlap and zero stem overlap against m8 dev
  fixtures, pilot216/heldout/heldout2/heldout3, the M9 curriculum out/, the M11
  longhaul workload, **and generated longhaul3, longhaul4 and longhaul5** (the
  burn rule — all three legs mandatory). (One initially coined cookbook stem
  collided with an M9 curriculum coinage and was re-coined before sealing.)
- Runner seam: `runner.load_workload(..., decisive=True)`,
  `validate_decisive_pins` and `dry_run(decisive=True)` accept the longhaul6
  manifest; the decisive pins are parameterized per declared variant with the
  longhaul3/longhaul4/longhaul5 pins' behavior unchanged; cross-variant
  identity drift is rejected.

Generate with:

```bash
python -m scripts.m12_longhaul.generate --generate --variant longhaul6 --out <dir>
```
