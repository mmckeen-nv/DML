# M13 curriculum v7 — the gist-interface classes (2026-12-14)

**Status: landed. dataset_version 7, seed [20261116] unchanged, additive only —
all sixteen v3-v6.1 class files regenerate byte-identical (pinned sha256-by-
sha256, including the previously missing v6.1 pin). Suite: 130 tests green
(96 prior + 34 new), ruff clean. No lattice machinery, verifier, schema, or
longhaul4 semantics touched.**

## What was built

Charter step 2 of `docs/m13-charter-2026-12-12.md` (amendment 1's policy
lever: drill DISCRIMINATION, not a blanket drill reflex), grounded in
`docs/m13-gist-failure-exemplars-2026-12-12.md` (the 26 cold_gist losses of
M12 attempt-3: M1 restructured gists ×19, M2 tail-displaced gists ×7, every
loss drill-down-fixable through the served gist's lineage handles).

Three additive classes in `dml_core/scripts/m9_curriculum/generate.py`
(builders `_gist_answer` / `_gist_drill` / `_gist_boundary`; new `Episode`
methods `gist_record` / `reserve_id` / `gist_retrieve` — the v1-v6.1
`record`/`retrieve` methods are untouched):

* **gist_answer** (30 eps): the presented record is an abstraction (level 4,
  `abstracted_from` lineage in meta, `source_ids` in the serving report)
  whose text contains the canonical fact with the terminal ` is <value>.`
  form intact (the 16 attempt-3 cold_gist ties). Gold: answer DIRECTLY from
  the gist — one retrieve, no drill-down — citing the gist's presented id,
  canonical value echoed. The lineage source stays in the store; the serving
  report's `source_ids` prove the drill path existed and was correctly not
  taken. Variants: `verbatim_gist` / `prefixed_gist` (15/15).
* **gist_drill** (30 eps): the presented gist restructures the fact (the M1
  phrasings: designates-as, set-at, span-of, comma-splice) or tail-displaces
  it (M2: the canonical sentence is present but the summarizer's elaboration,
  truncated at the 140-char presentation cap, moves the whole-text ` is `
  tail partition). Gold: a second retrieve through the gist's lineage handles
  (the drill query names the leaf the gist names), then answer from the
  drilled source citing the SOURCE id. Mechanisms 6/6/6/6/6. The near-miss —
  answering from the word-bounded-but-inadmissible gist — is never the gold
  (pinned by test).
* **gist_boundary** (15 eps): the gist lacks the value entirely (vague) or is
  stale-marked (the lattice suppression markers: meta `memory_state:
  superseded` / `superseded_by`, per `services/lifecycle.py`). Gold drills,
  then answers only from a drilled CURRENT canonical source (`vague_drill` 4,
  `stale_drill` 4) else abstains per the empty-support rules
  (`vague_abstain` 4, `stale_abstain` 3). Never gold: fabricating from the
  vague gist; echoing the stale gist's superseded value (the stale gist IS
  citation-admissible for the OLD value — the exact trap, pinned by test).

## The presentation shape (byte pins)

Every v7 retrieve feedback presents records in the M12 lattice
retrieve-report entry shape (`m12_longhaul/runner.py` `_item_to_entry`,
lines 680-690): string id, the 140-char `cached_summary` presentation text
(`memory_store.py:65` truncation semantics verbatim — `text[:137] + "..."`,
pinned by test against `meta.summary`), meta (the M12 lattice field set:
scope, claim_key, claim_version, source_trust, kind, entity_id/entity_kind,
topic, value, arc, template_family, no_merge; gists add `abstracted_from` +
`summary`; stale records add the suppression markers), float timestamp, int
level, float fidelity/salience. The envelope adds the
`dml-serving-level-report-v1` (`scoped_retrieval.py:163`): per-item
`{id, level, fidelity, serving, source_ids}` plus `served_gist` /
`max_level`. First retrieves serve level-4 gists with lineage handles; drill
retrieves serve level-3 full records (`serving: "record"`, no handles).
Claims cite integer ids, exactly as the attempt-3 policy did.

## Leakage discipline

v7 pools (24 coined hoard stems, the rationed-provision fact, six units, the
waxbound-pouch margin fact, scope ids) are all-new and token-disjoint from
the v1-v6.1 pools, the m8 fixtures, every sealed corpus, and BOTH longhaul
corpora. `test_v7_zero_word_8gram_overlap` runs the M8 method with the
generated **longhaul4** leg live (and longhaul3, burned), plus the sealed
corpora, fixtures, and the v1-v6.1 rows of the same generated dataset;
`test_v7_pools_disjoint_by_construction` and
`test_v7_key_stems_disjoint_from_measurement_corpora` sweep tokens/stems
including both longhaul fact/truth key spaces. An on-disk longhaul3 sealed
copy (`~/.hermes/cache/scratch/m8-workloads/longhaul3/events.jsonl`) is
byte-verified against the regeneration when present (verified this run).

## Environment note (this tranche)

The worktree's git metadata link was found broken (the main repo's
`.git/worktrees/DML-m10-curriculum` entry was lost) and the iCloud-managed
tree had evicted most files (`mmap: Resource deadlock avoided`). Repaired
per the delegation playbook: worktree metadata recreated by hand, object
store materialized, all tracked files deleted + restored from the object
store (`git checkout-index -f -a`), then `m10-curriculum-v4` fast-forwarded
to the merge target 6184e95. 452 iCloud conflict copies (`* 2.*`, untracked
sync junk, one breaking pytest collection) were moved aside into
`.icloud-quarantine/` (in-tree, reversible).

## Evidence

- Tests: `dml_core/tests/test_m9_curriculum.py` — 130 collected, 130 passed
  (96 prior + 34 new), ruff clean on both touched files.
- Artifact: `docs/artifacts/m13-curriculum-v7-2026-12-14.json` (class shas,
  counts, leakage legs, environment).
- Regenerated dataset: `dml_core/scripts/m9_curriculum/out/` (gitignored),
  manifest dataset_version 7, 534 episodes.

## Open gates (unchanged, charter steps 3-5)

Retrain the adapter (M9 recipe, dataset v7), qualify: frozen control 6/6
(canonical scorer) + leakage audit + the M12 gate clauses on longhaul4,
predeclared and unchanged. The summarizer compaction contract (amendment
lever 1, station prompt v2) is a separate declared change, not part of this
tranche.
