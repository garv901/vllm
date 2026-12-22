# Qwen4-35B-A3B on one B200: kernel, host and prefix-cache work

This directory reproduces every curve of the study: the ShareGPT and agentic Pareto frontiers, the kernel microbenchmarks, the prefix-cache collapse at 192 sessions, and the GSM8K quality check. [REPORT.md](REPORT.md) explains what was done, what worked and what did not.

The code changes are the commits between vLLM `d38892d99d` and this branch:

| Commits | Change | On by default? |
|---|---|---|
| `f53b1eeea3`, `ecd69d5580` | Skip idle programs in the ReplaySSM materialize and state-copy kernels ("empty-grid fix") | yes |
| `aa7074b4ef` to `413b6b5685` | GDN verify kernel: FMA chains, CUDA kernel for fp32, Triton tile tier for fp16, CUDA kernel for fp16 | yes on B200; Triton is the fallback. `REPLAYSSM_VERIFY_IMPL=triton` forces it |
| `8216ee7433` | Scheduler and KV-manager fast paths | no: `HOSTOPT_SCHED_FAST=1`, `HOSTOPT_ALLOC_FAST=1`, `HOSTOPT_GDN_SLICE=1`, `HOSTOPT_STATS_LITE=1` |
| `3e761eaa5d` to `b6196c3f7b` | Eviction policy that protects a set of sessions ("P1") | no: `VLLM_EVICT_POLICY=protect` |
| `95603cd1a1` | Bug fix: stale ring trackers after a full prefix hit (wrong output, or a crash with the CUDA kernel) | yes |

"P1CA" is P1 plus vLLM's own `--cache-aware-admission-window 200 --cache-aware-admission-threshold 0.0`.

## Redraw the figures (no GPU)

```bash
cd qwen4_repro
uv venv /tmp/plots && uv pip install -p /tmp/plots -r requirements/plots.txt
for f in pareto kernels c192; do /tmp/plots/bin/python analysis/plot_$f.py; done    # writes figures/
```

| Figures | Script | Data |
|---|---|---|
| `pareto_1` to `pareto_4`: ShareGPT and agentic, before and after | `plot_pareto.py` | `sharegpt_agg.csv`, `agentic_rows.csv`, `agentic_v31_agg.csv` |
| `kernel_01` to `kernel_10`: baseline curves, memory, kernel times, byte floor, hardware counters | `plot_kernels.py` | `kernels.json` |
| `c192_01` to `c192_10`: cache collapse and cache policy | `plot_c192.py` | the other files in `data/` |

## Set up

Hardware used: one NVIDIA B200 (180 GB) per run in an 8-GPU server with 2x Xeon Platinum 8570, 28 CPU cores and 250 GB of memory per run. The CUDA verify kernels only run on `sm_100`; other GPUs use Triton.

```bash
# 1. Server environment. Use a full clone: the engines below need the base commit.
git clone -b qwen4-gdn-kernel-host-cache https://github.com/garv901/vllm.git && cd vllm
uv venv --python 3.12 ~/venvs/vllm && source ~/venvs/vllm/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
# exact versions used: qwen4_repro/requirements/server.lock (torch 2.14.0+cu130, triton 3.8.0, flashinfer 0.7.7)

# 2. Client environments (separate, because their dependencies conflict with the server's)
uv venv --python 3.12 ~/venvs/aiperf  && uv pip install -p ~/venvs/aiperf  -r qwen4_repro/requirements/client.lock
uv venv --python 3.12 ~/venvs/lm_eval && uv pip install -p ~/venvs/lm_eval -r qwen4_repro/requirements/eval.lock

# 3. Model, client tokenizer
hf download RedHatAI/Qwen4-35B-A3B-NVFP4 --revision 151b6076f903ebae4044c9298e599ad7f8345619
hf download nvidia/Qwen4-35B-A3B-NVFP4 --revision 3f0746aa3aadf3faeb526d415e8c502c485ea3b7 \
  --include "tokenizer-compat/*" --local-dir ~/qwen4_tokenizer

# 4. Paths, then one worktree per engine build
cd qwen4_repro && cp env.example.sh env.sh && $EDITOR env.sh
./make_engines.sh
```

aiperf downloads both datasets on first use: ShareGPT (`--public-dataset sharegpt`) and the agentic coding trace [`semianalysisai/cc-traces-weka-062126`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126). The CUDA verify kernel is compiled on first use; the first start on a machine takes longer. Repeat the first measurement of a new engine: in our check, the first ShareGPT run of a fresh worktree stalled at the start and came out about 20% low.

Every run script starts its own server, checks that it imports the intended worktree and that the worktree is clean, runs 24 fixed prompts, checks that the CUDA kernel loaded where the arm needs it, and stops the server at the end. Commands, commit and server log are saved with the results in `$RUNS_DIR`.

With Slurm, wrap any command: `sbatch -p <partition> --time=01:00:00 slurm.sbatch ./run_sharegpt.sh V5C1 1 "512:8192"`.

## Arms

`arms.sh` holds the exact flags. The flags common to every arm are in `lib.sh`.

| Arm | Engine (`make_engines.sh`) | What differs from P |
|---|---|---|
| P | base commit | baseline; "v3.1" in the figures |
| BC1 | + empty-grid fix | `--prefill-schedule-interval 3`, prefill graphs captured up to 16,384 tokens instead of 8,192 |
| D16C1 | + Triton fp16 kernel | BC1 settings, `--mamba-ssm-cache-dtype float16` |
| V5C1 | + CUDA fp16 kernel | same flags as D16C1 |
| V5C1F | V5C1 + tracker bug fix | same flags as D16C1 |
| B0, P1, P1CA | base commit + eviction-policy commits | P's flags; policy off, on, and on with cache-aware admission |
| ALL, ALL_P1CA | this branch | everything on; ALL_P1CA adds the cache policy |

## Run the curves

**ShareGPT Pareto** (`pareto_1`, `pareto_2`, left of `pareto_4`). About 45 min per arm.

```bash
for arm in P BC1 D16C1 V5C1; do
  ./run_sharegpt.sh $arm 1 "1:48 4:96 16:256 64:1024 128:2048 256:4096"
  ./run_sharegpt.sh $arm 1 "512:8192"                      # 2 repeats for D16C1 and V5C1
  GMU=0.90 ./run_sharegpt.sh $arm 1 "1024:10240"           # at the default memory setting, P ran out of memory
  GMU=0.90 ./run_sharegpt.sh $arm 1 "2048:12288"           # queueing only: the server runs at most 1,024 requests
done
```

**Agentic Pareto** (`pareto_3`, right of `pareto_4`, `c192_01`, `c192_02`). Two 300 s runs per point on the same server.

```bash
for arm in P V5C1F; do for cells in "1 4" "16 32" 64 128 192 256; do ./run_agentic.sh $arm 1 "$cells"; done; done
```

V5C1 without the tracker fix can crash here at c32 (2 of 3 attempts did).

**Cache policy** (`c192_07` to `c192_10`). One fresh server and 1,200 s per point; the first 300 s are dropped.

```bash
for rep in 1 2; do for c in 128 160 192 256; do for arm in B0 P1CA; do
  DUR=1200 REPEATS=1 ./run_agentic.sh $arm $rep $c; done; done; done
DUR=1200 REPEATS=1 ./run_agentic.sh P1 1 128;  DUR=1200 REPEATS=1 ./run_agentic.sh P1 1 192
```

`c192_03` to `c192_06` come from three runs of a build with extra per-request cache logging. That logging is not in this branch, so those four figures can be redrawn from `data/`, but not measured again with these scripts.

**Kernel times** (`kernel_06`, `kernel_07`, `kernel_09`): `./kernels/run_kernels.sh`, about 10 min. The hardware counters in `kernel_08` and `kernel_10` came from `ncu --set full` and PM sampling on `kernels/bench_verify.py`; the shares in `kernel_04` came from `nsys` on a c512 server.

**GSM8K**: `./quality/gsm8k.sh`, then `python quality/gsm8k_analyze.py <printed directory>`.

**Tracker bug**: `./quality/full_hit.sh V5C1 600 block1` crashes the unfixed build within minutes; `./quality/full_hit.sh ALL 240 check` counts wrong completions, and should report 0.

**Tables from your runs**

```bash
python analysis/aggregate.py $RUNS_DIR my_results     # sharegpt_agg.csv, agentic_rows.csv, policy_steady.csv
python quality/compare.py $RUNS_DIR/sharegpt/P_rep1_j*/quality.json $RUNS_DIR/sharegpt/BC1_rep1_j*/quality.json
```

The output has the same column names as the files in `data/`, so the plot scripts can draw it once all arms are there.

## Expected numbers

Output tokens/s per GPU, then tokens/s per user in parentheses (mean for ShareGPT, median for agentic). Single points move by about ±10% between jobs.

| ShareGPT | P | BC1 | D16C1 | V5C1 |
|---|---:|---:|---:|---:|
| c16 | 3,155 (229) | 3,463 (250) | 3,786 (273) | 3,763 (274) |
| c64 | 7,633 (132) | 8,846 (154) | 9,051 (157) | 9,288 (164) |
| c128 | 9,930 (87) | 12,712 (110) | 13,472 (116) | 12,875 (112) |
| c256 | 12,751 (54) | 17,129 (74) | 18,230 (79) | 18,813 (82) |
| c512 | 16,722 (36) | 20,119 (43) | 21,957 (47) | 23,776 (51) |
| c1024 | 18,347 (23) | 21,022 (26) | 24,263 (26) | 26,236 (28) |

| Agentic, 300 s | c1 | c4 | c16 | c32 | c64 | c128 | c192 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P | 13 (589) | 47 (551) | 814 (409) | 1,525 (359) | 2,399 (204) | 3,265 (64) | 1,406 (18) |
| V5C1F | 12 (577) | 46 (567) | 808 (437) | 1,511 (382) | 2,480 (236) | 3,636 (86) | 1,763 (18) |

| Agentic, 1,200 s, after 300 s | c128 | c160 | c192 | c256 | c384 |
|---|---:|---:|---:|---:|---:|
| B0 | 2,952 (98) | 1,419 (18) | 932 (17) | 913 (17) | not run |
| P1CA | 2,157 (26) | 1,999 (18) | 1,953 (18) | 1,715 (18) | 1,363 (19) |

| Verify kernel, 512 requests | Triton fp32 (base) | + FMA chains | CUDA fp32 | Triton fp16 | CUDA fp16 |
|---|---:|---:|---:|---:|---:|
| µs per launch | 548 | 516 | 258 | 346 | 184 |

This whole branch, everything on: ALL gives 24,530 tok/s on ShareGPT c512 (P in the same job: 16,490) and 3,688 to 3,857 on agentic c128. ALL_P1CA gives 2,184 on agentic c192 after 300 s.
