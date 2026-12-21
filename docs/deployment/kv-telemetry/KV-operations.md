# DML cache monitoring

The same kv_metrics.py runs beside each Station's existing DML services. It polls the configured loopback vLLM metrics endpoints every two seconds. It retains at most one hour of numeric samples in memory and atomically replaces one kv-window.json file. It never reads requests, model responses, memory notes or credentials.

## Inspect the running service

On Linux use the deployment account and run the following commands.

```sh
systemctl --user status dml-kv-metrics.service
cd "$(systemctl --user show -p WorkingDirectory --value dml-kv-metrics.service)"
python3 -m json.tool kv-window.json
```

On the Windows test Station use its Ubuntu WSL distribution and omit both occurrences of --user. Each model has rolling 60, 300 and 3600 second windows. Check the actual sampled seconds before comparing them. Unavailable metrics, a counter reset or a sampling gap of 12 seconds or more prevent combining unrelated counter ranges. A null ratio means the denominator was zero or the completion counters disagreed.

## Comparing the models

Compare computed_per_call, input_per_call, prefill_tps, decode_tps, queued, high_kv_pct and preemptions for the same model on a comparable workload. Prompt tokens served from local cache contribute to local_hit_pct. Computed prefill uses local_compute and excludes those hits. Completed prompts can span interval boundaries, so per-call numbers can differ from interval totals. Engine mean TTFT excludes any upstream wait. Use broker timings for end-to-end latency.

## Admission policy

The Windows GLM trial used a soft target of 21 in-flight requests and retained the existing engine sequence and context settings. Requests sharing at least 60,000 bytes of leading tools and complete messages with the last request from that worker get a three-second priority credit. Extra waiting at this gate is bounded to 12 seconds. The gate fails open when its local pressure sample is stale. The running relay uses a temporary bridge until the next normal DML start, when fleet.py handles the same policy directly. No DML restart is necessary. Removing kv-guard.json in the Windows fleet directory disables the gate and lets existing calls finish.

Linux runs the collector independently of inference. The tested kv_guard.py and its unit tests are included for comparison. No scheduling hook or enable flag was added to either Linux model. Linux has two independently scheduled engines with different workloads. Any future integration should use a distinct Admission instance per engine after routing, a per-engine health check, cancellation handling and timestamps covering admission. Keep external inference outside this gate. Benchmark each model separately before enabling a target. Never copy GLM-specific service files into the Linux supervisor.

## Checks and removal

Run python3 test_kv_metrics.py and python3 test_kv_guard.py from this directory. The tests use synthetic counters and in-memory local messages. They send no inference requests. To stop just the metrics collector, run systemctl --user disable --now dml-kv-metrics.service on Linux or systemctl disable --now dml-kv-metrics.service in WSL. No model service depends on this collector.
