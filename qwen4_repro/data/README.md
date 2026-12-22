# Data behind the figures

| File | Contents |
|---|---|
| `sharegpt_agg.csv`, `sharegpt_rows.csv` | ShareGPT sweep, arms P, BC1, D16C1, V5C1: one line per point, and one line per run |
| `agentic_rows.csv` | Agentic sweep, one line per 300 s run. Lines with `errors` > 0 are the ring-tracker crash and are left out of the figures |
| `agentic_v31_agg.csv` | Original baseline sweep ("v3.1" = arm P), agentic, c1 to c256, two 300 s runs per point |
| `policy_steady.csv` | Cache-policy runs, 1,200 s each, requests that end after the first 300 s. `host`: `node` = on-prem server, `cloudvm` = cloud VM |
| `policy_results_agg.csv`, `policy_runs_all.csv` | The same on-prem cache-policy runs over the full window, and the c1 to c64 checks |
| `c192_ttft_quantiles.csv` | TTFT distribution at c192, two runs per arm pooled, after 300 s |
| `session_replay_c128.json`, `session_replay_c192.json` | Per-session cache accounting from one instrumented baseline run each |
| `half_cache_test.json` | Instrumented c128 run with half the cache blocks, against c128 and c192 with all blocks |
| `kernels.json` | Kernel times, hardware counters, memory model, ShareGPT length histogram |
| `gsm8k.csv` | GSM8K accuracy per run |
| `combined_branch.csv` | Check runs of this whole branch (arms ALL and ALL_P1CA, with P as the control) |

`job` columns are scheduler job numbers and only tell runs apart.
The arm `P1CAWR` in `policy_runs_all.csv` and `policy_results_agg.csv` is P1CA plus a mechanism that is not in this branch (rebuilding a lost GDN state from the last tokens).
