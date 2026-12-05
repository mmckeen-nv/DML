"""M12 longhaul3 workload package: sealed generator and (builder B) policy runner.

Builder A owns ``generate.py`` (deterministic sealed long-horizon workload,
seed 20261206, namespace ``longhaul3_``) and the metering module
``daystrom_dml.services.m12_metering``.  Nothing here runs a model or makes a
quality claim; the seal proves byte integrity and strict-verifier winnability,
not novelty — corpus novelty is proven by the separate leakage tests.
"""
