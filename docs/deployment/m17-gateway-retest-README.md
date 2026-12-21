# M17 gateway retest

The gateway uses the engine and extractive compactor in the separate DML checkout under `m17/src/dml_core/daystrom_dml`, linked as `m17/m17_engine`. The native harnesses share a gateway. They do not load a second copy of the Hermes provider.

## Read-only monitoring

From the smoke directory run `python3 status.py` for progress and `python3 report.py` for full results. Exit 1 means a threshold has not been met. `m17/latest.json` identifies the active or last closed test. Compare same-tokenizer pairs separately from actual model usage and whole-server cache counters. Replay counts repeated attempts. Watchers should not run the activation, replay or drill tools.

## Operators

The gateway installer `python3 m17/activate.py` requires a deployment window. It drains the existing sandbox supervisor before reloading it. Test the gateway separately with `python3 m17/check.py`. Use `python3 m17/run.py start` and `python3 m17/run.py stop` for an eight-worker evaluation only. Allow pending calls to finish and use `python3 -m m17.export_results` to save aggregate evidence. No promotion is automated.

The terminal helper `/inputs/dml_history_restore <fold_id>` resolves published IDs for the active worker, verifying receipts and source hashes. Raw archives are session memory only. Restart, session replacement or disabled folding makes the old handles unavailable. Internal verification probes are counted separately from agent drills.
