# GLM cache pressure on the Windows test Station

17 December 2026 · UTC · GLM 5.3 Flash · full 30-worker swarm · DML on

Computed prefill changed by -7.0% per second and -15.1% per completion. Decode throughput changed by +26.2%.

| Metric | Normal scheduling, pooled | 21 soft slots |
|---|---:|---:|
| Sampled seconds | 238 | 239 |
| Computed prefill tokens/s | 26,852 | 24,979 |
| Generated tokens/s | 309.1 | 390.1 |
| Prompt tokens reused (%) | 3.8 | 24.0 |
| Computed tokens per completed call | 32,110 | 27,260 |
| Input tokens per completed call | 34,483 | 34,381 |
| Reuse on completed calls (%) | 6.9 | 20.7 |
| Completed requests | 185 | 229 |
| Completed requests/min | 46.6 | 57.5 |
| Requests running in GLM | 25.2 | 20.7 |
| Average KV occupancy (%) | 92.2 | 75.7 |
| Samples at or above 90% KV (%) | 75.4 | 4.6 |
| Engine preemptions | 8 | 1 |
| Median first token incl. admission (s) | 7.15 | 11.45 |
| P95 first token incl. admission (s) | 15.88 | 16.82 |
| Median request duration incl. admission (s) | 18.60 | 17.51 |
| Median extra admission wait (s) | 0.00 | 7.98 |
| Timed requests | 193 | 218 |
| Workers submitting requests | 28 | 29 |
| Workers completing requests | 28 | 29 |
| Broker non-completions incl. cancellations | 0 | 1 |
| DML relay events | 193 | 227 |
| DML bypass or fold errors | 0 | 0 |
| Memory notes delivered | 181 | 219 |
| Folded requests | 82 | 101 |
| Recorded WSL job finishes | 0 | 5 |
| Recognized outputs at finish | 0 | 5 |

## Order of the live test

| Schedule | Start UTC | End UTC | Computed prefill/s | Decode/s | Reuse | Calls/min |
|---|---|---|---:|---:|---:|---:|
| Normal | 22:43:55 | 22:45:54 | 26,218 | 386.5 | 3.1% | 49.4 |
| 21 soft slots | 22:45:55 | 22:49:54 | 24,979 | 390.1 | 24.0% | 57.5 |
| Normal | 22:49:55 | 22:51:54 | 27,485 | 231.8 | 4.4% | 43.8 |

All available workers stayed enabled. The trial used the same model process and the same DML state throughout. No synthetic probes entered these windows. Each control lasted two minutes and the intervention lasted four minutes. One-second samples omit the final unsampled fraction of each window. Rates pool counter deltas over sampled seconds. The active set and job mix change during normal operation.

Computed prefill uses the local compute source of the vLLM prompt counter. Decode uses generated tokens. Reuse is the share of input tokens served from cache. Per-call numbers use the completed-request histograms. In-flight requests can cross boundaries. Timing joins unique worker dispatches to completed broker receipts, includes both queues and is grouped by arrival. Numbers can change as outstanding calls complete. A request can be one of many calls in a job. Output recognition is a workload check and does not establish equivalent answer quality.

## Matched follow-ups

- All matched calls — 68 pairs from 24 workers. Average input 36,078 → 36,253 tokens, computed prefill 33,574 → 27,293, reuse 6.9% → 24.7%.
- At least 60,000 bytes of unchanged tools and leading messages — 45 pairs from 17 workers. Average input 36,535 → 36,566 tokens, computed prefill 33,150 → 25,217, reuse 9.3% → 31.0%.

Each pair matches a worker, the same 8,960-token prompt-length band and the same side of the 60,000-byte continuation threshold. A unique single-completion GPU sample must match the prompt size and completion time. Greedy nearest-length pairing uses each request once. Byte matches are checked in memory before the broker. They do not guarantee identical final tokenizer output.

## What limits reuse

The previous 1,880 seconds of ordinary scheduling contained the following short-gap follow-ups. These had at least 17,920 prior input tokens and grew by 0–8,192 tokens, with at most two seconds from the last response to redispatch. The pressure column uses peak sampled occupancy between the two calls. These observations indicate cache pressure but cannot attribute each miss to a particular evicted checkpoint.

| Peak occupancy | Calls | Reused input tokens |
|---|---:|---:|
| Under 80% | 248 | 40.6% |
| 80–90% | 342 | 33.2% |
| 90–95% | 126 | 12.4% |
| 95% or more | 52 | 4.1% |

GLM uses aligned recurrent checkpoints and multiple KV groups. A hash alone cannot restore a missing state. Active requests pin blocks. Released blocks can still match until another allocation reuses them. This configuration has 656 physical blocks, 8,960-token alignment and speculative decoding that drops one match unit. In the earlier sample all 351 matched prompts below 17,920 tokens missed. That floor persists even with free space.

## Runtime policy

The test admits 21 simultaneous requests ahead of the broker. Recent continuations receive a three-second priority credit based on unchanged leading messages within one worker. No request waits more than 12 seconds at this gate by policy. Existing queues can add time. GLM keeps its 32 sequence setting, 1,048,576-token advertised limit, FP8 KV, five MTP tokens and 16,384-token batch budget. There is no prompt truncation or new DML fold rule. The prior 128-token shared-checkpoint experiment remains rolled back.

A separate 128-second trial that simply delayed new dispatches reduced reuse from 24.7% to 10.1% and decode from 382 to 347 tokens/s. That delay was removed.

## Earlier trial and host interruption

The first control ran 179 seconds at 30,134 computed prefill and 306.5 decode tokens/s. During the subsequent 296 seconds all 30 workers completed requests at an aggregate 24,011 computed prefill and 484.6 decode tokens/s, with 46.5% reuse. That trial was interrupted. Its numbers are excluded from the comparison above.

GLM counters stopped responding for 236 seconds between 22:33:37 and 22:37:34 UTC. There were 4,684 new output tokens and zero additional preemptions across that gap. WSL reported over 200 runnable tasks at several checks, about 80% CPU pressure, no memory pressure and no OOM kills. Four ccx fatal signals appeared in the kernel log near the start. The cause of the stall is unconfirmed. The same vLLM and DML processes recovered. Two temporary telemetry collectors were restarted.

## CPU placement

Across 18 complete sampling windows, the busiest EngineCore thread used an average 99.7% of one CPU. Runnable wait averaged 0.1% of wall time. The worker cgroup used 6.6 cores out of its 16-core quota with 4 throttled periods. The broker, relay, workers and engine have access to CPUs 0–71. The API and engine share a container without a CPU quota. CPU utilization alone cannot distinguish scheduler work from GPU polling.
GB300 utilization averaged 87.0% over 119 samples.

## Follow-up admission test

The second repeat used 90 seconds of normal scheduling, three minutes with a soft target of 22 requests, then 90 seconds of normal scheduling. A follow-up with at least 60,000 unchanged leading bytes received an eight-second priority credit and waited at most one second at this gate. Other requests waited up to eight seconds. The existing broker and vLLM queues were unchanged.

| Metric | Normal scheduling, pooled | Follow-up priority |
|---|---:|---:|
| Computed prefill/s | 29,662.29 | 28,153.19 |
| Decode/s | 290.78 | 355.97 |
| Reused input (%) | 1.50 | 1.06 |
| Input per completion | 41,994.10 | 41,801.67 |
| Computed prefill per completion | 41,359.14 | 41,364.59 |
| Completions/min | 42.81 | 41.22 |
| Median first token (s) | 13.85 | 12.12 |
| P95 first token (s) | 20.56 | 18.87 |
| Median request duration (s) | 23.87 | 21.46 |
| Samples at or above 90% KV (%) | 63.89 | 88.89 |
| Preemptions | 9.00 | 4.00 |
| Submitting workers | 28.00 | 29.00 |
| Workers completing requests | 30.00 | 28.00 |
| Broker non-completions | 0.00 | 3.00 |
| DML requests | 125.00 | 130.00 |
| DML bypass or fold errors | 0.00 | 0.00 |

- 22:55:19 to 22:56:48 UTC — 29,861 prefill tokens/s and 268.8 decode tokens/s.
- 22:56:49 to 22:59:48 UTC — 28,153 prefill tokens/s and 356.0 decode tokens/s.
- 22:59:49 to 23:01:18 UTC — 29,464 prefill tokens/s and 312.8 decode tokens/s.

Across 50 matched pairs, mean computed prefill changed from 47,234 to 47,850 tokens.
