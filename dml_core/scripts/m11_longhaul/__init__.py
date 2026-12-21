"""M11 long-horizon workload generator: the differentiator gate's measurement instrument.

This package produces a deterministic, sealed LONG-HORIZON operational history
(hundreds of related, timestamped writes over simulated weeks, with corrections,
hot/cold topic arcs, adversarial injections and agentic cookbook episodes) plus
a query battery asked at the end of the horizon. It is the data source the M11
differentiator gate's five measurements (read cost, correction fidelity, gist
correctness, cookbook transfer, fallback) are derived from.

Nothing here runs a model, starts a store, or makes a quality claim. The seal
proves byte integrity, not model quality.
"""
