# Report: Qwen4-35B-A3B serving on one B200

## Summary

| Workload | Point | Before | After | Change |
|---|---|---:|---:|---|
| ShareGPT | 512 concurrent requests | 16,722 tok/s per GPU, 36 per user | 23,776 per GPU, 51 per user | **+42%, +40%** |
| ShareGPT | 1,024 concurrent requests | 18,347 per GPU | 26,236 per GPU | +43% |
| Agentic trace | 128 sessions (best point) | 3,265 per GPU, 64 per user | 3,636 per GPU, 86 per user | **+11%, +34%** |
| Agentic trace | 192 sessions, cache policy | 932 per GPU | 1,953 per GPU | +110%, but still worse than running 128 sessions |

- The gains come from two GPU kernels that did much more work than needed, and from two server settings that stop prefill from stalling the host.
- The fp16 state cache changes outputs slightly. GSM8K does not move: 87.2% with fp16, 87.0% with fp32, three runs each.
- Past about 128 agentic sessions, the prefix cache collapses. The cache policy softens this but does not extend the frontier, and it makes 128 sessions 27% worse. It is off by default.
- The "after" rows above were measured on builds that contain only the matching part of this branch. The section "What was checked on this exact branch" lists the runs of the whole branch.

## Scope and setup

- Model: `RedHatAI/Qwen4-35B-A3B-NVFP4`, a hybrid model. Some layers use attention with a KV cache; the others are gated delta network (GDN) layers with a recurrent state. vLLM's ReplaySSM keeps a short ring of recent updates per request, so that speculative decoding can roll the state back.
- Hardware: one B200 per run. Most runs used one GPU of an on-prem 8-GPU server ("node"); a few used a rented B200 VM ("cloud VM"). Numbers from the two are never mixed within one comparison, except where stated.
- Baseline (arm P, "v3.1" in the figures): vLLM `d38892d99d` with ReplaySSM, NVFP4 KV cache, multi-token prediction with 3 draft tokens, prefix caching and async scheduling. This is an already tuned recipe, not vLLM's defaults.
- Workloads: ShareGPT through the chat endpoint, 1,024 output tokens requested; and an agentic coding trace with long, growing contexts (median 63K tokens) and pauses between turns.

## What the analysis showed

1. **An almost empty kernel launch cost 5.7 ms per step.** ReplaySSM's materialize and state-copy kernels launched one program per running request, although in a typical step almost none had work. At 512 requests this was 8% of GPU time.
2. **The GDN verify kernel was the largest kernel, at 27% of GPU time.** It took 548 µs, against a floor of 206 µs given by the bytes it has to move. It used few threads with many registers each, so it spent its time waiting for memory.
3. **After the kernels got faster, the CPU was the limit.** At 512 requests, 98% of steps mixed prefill with decode, and each of these made the host launch the model piece by piece (34 ms per step).
4. **At 192 agentic sessions the server recomputes contexts it had already cached.** The hit rate falls from 0.84 at 128 sessions to 0.38, and median TTFT rises from 0.4 s to 30 s. Requests wait in the queue, their cached state is evicted while they wait, they then need a full prefill, and that makes the queue longer. In one instrumented run, 81% of the lost tokens were still usable when the request arrived. As a test, we halved the cache at 128 sessions: it collapsed in the same way (`c192_03`).

## What worked

**Empty-grid fix.** The kernels now compact the active requests on the device and launch a grid of at most 4 programs. Materialize: 4,181 → 33 µs per step. End to end, on its own: +9.1% at 512 requests on the cloud VM, and +3.8% on a second VM with a slow CPU. Output is bit-exact.

**Verify kernel.** Time per launch for 512 requests:

| Version | µs | Data moved | Exact? |
|---|---:|---:|---|
| Triton, fp32 state (base) | 548 | 1.45 GB | reference |
| + fused multiply-add chains | 516 | 1.45 GB | rounding differences |
| CUDA, fp32 state | 258 | 1.45 GB | rounding differences |
| Triton, fp16 state | 346 | 0.75 GB | fp16 state |
| CUDA, fp16 state | **184** | 0.75 GB | fp16 state |

The CUDA versions use asynchronous copies, more threads with fewer registers, and tensor cores. An fp16 state also halves the cache page, which raises the number of requests that fit at 1,024 concurrency.

**Host settings.** `--prefill-schedule-interval 3` batches prefill into every third step, and capturing prefill graphs up to 16,384 tokens keeps those steps on the fast path. The cost is a slightly later first token at some points.

**ShareGPT at 512 requests, step by step:** 16,722 → 20,119 (empty-grid fix and host settings) → 21,957 (fp16 state, Triton) → 23,776 tok/s (CUDA kernel). The empty-grid fix was not run with the host settings alone, so the first step cannot be split further.

**A correctness bug in the base commit.** When a prompt hits the cache on all but one token, ReplaySSM treats that token as a decode step and reads ring positions that were never reset. The base Triton kernel then silently computes a wrong state; the CUDA kernel reads out of bounds and crashes. In a stress test built to trigger it, with the fp16 state cache:

| Build | Affected requests with wrong output | Control requests |
|---|---:|---:|
| Triton, no fix | 623 of 4,773 | 0 of 3,998 |
| Triton, with fix | 0 of 4,899 | 0 of 4,268 |
| CUDA, with fix | 0 of 4,797 | 0 of 4,549 |

The 13% applies to this stress test. The rate in normal traffic was not measured. The crash appeared in 2 of 3 agentic runs at 32 sessions.

## What helped only partly: the cache policy

P1 protects as many sessions as fit in memory from eviction. Cache-aware admission (CA) lets requests with cached context go first. Steady state, 1,200 s runs on the node:

| Sessions | Baseline tok/s per GPU | P1CA | Change |
|---|---:|---:|---|
| 128 | 2,952 | 2,157 | **−27%** (−29% if the first 600 s are dropped) |
| 160 | 1,419 | 1,999 | +41% (one run each) |
| 192 | 932 | 1,953 | +110% |
| 256 | 913 | 1,715 | +88% |

- At 192 sessions, 63% of requests start within 30 s (baseline: almost none) and half within 1.2 s. The other 37% still wait longer than 30 s.
- P1 alone, on the cloud VM, one run: hit rate 0.06 → 0.37, requests/s 1.77 → 2.58, median TTFT 105 → 66 s. P1CA on the same VM: hit rate 0.61, 3.52 requests/s, 902 → 1,745 tok/s (+93%).
- Every P1CA point past 64 sessions is worse than the baseline at 128 sessions on both axes. Limiting the server to about 128 sessions is better than this policy when that is possible.
- CA without P1 was not run, so its share of the gain is unknown.

## What did not work

| Idea | Result |
|---|---|
| Other verify kernels: pre-kernel split, Triton with tensor cores | 367 to 378 µs for the split; neither beat the CUDA kernel kept here |
| One fused kernel per layer for low concurrency | 5% slower per step, 5 to 9% fewer tok/s per user |
| 8-bit GDN state on top of ReplaySSM | about 1.23x on the GDN kernel over the fixed baseline; not worth the quality risk |
| DFlash2 drafter instead of multi-token prediction | longer accepted drafts, but 0.62x the throughput at 256 requests |
| Smaller cached GDN states | up to 19.5% more cache blocks, no change at 192 sessions |
| Rebuilding a lost GDN state from the last few thousand tokens | no lasting gain, because the KV cache was usually gone as well |
| Most-recently-used eviction | 1.69 requests/s against 1.77 for the baseline |
| Host fast paths (`HOSTOPT_*`) | about 6 ms of CPU time per step saved, but at most a few percent of throughput. Kept, off by default, and not part of the "after" numbers |

Offloading the KV cache to host memory does fix the collapse (192 sessions: 1,116 → 3,920 tok/s, one run). It needs 200 GB or more of host memory and does not work together with ReplaySSM in this vLLM version. We looked for a fix within GPU memory and set it aside; it is not in this branch.

## Quality

| Check | Result |
|---|---|
| Empty-grid fix and host settings, 24 fixed prompts | identical tokens and logprobs |
| fp16 state cache, 24 fixed prompts | not bit-exact: mean logprob difference 0.067, no response fully identical |
| GSM8K, 1,319 questions, 3 runs each | fp32 87.0%, CUDA fp16 87.2%; difference +0.20 points, 95% interval −0.96 to +1.34 |
| GSM8K, Triton fp16, 2 runs | 85.4% and 86.4%. The first is lower than its paired fp32 run by 1.8 points (interval −3.7 to +0.1) |
| CUDA fp16 kernel against an fp64 reference, simulated stream of 1,757 steps | passes on realistic data (worst row error 0.35%). On random data the worst row error is 1.18%, just over our 1% limit; the mean is 0.17%. The Triton fp16 kernel reaches 37% on the same random stream |
| Accepted draft length | unchanged: 3.25 on GSM8K, 2.5 on ShareGPT |

Two fp32 runs also give different text for most GSM8K questions, because batching changes rounding. GSM8K prompts are short, so this check says little about long contexts.

## What was checked on this exact branch

The changes were developed and measured on separate branches. These runs use everything together (arm ALL: all kernels, the bug fix, the host settings and the `HOSTOPT_*` fast paths; arm ALL_P1CA adds the cache policy). Data: `data/combined_branch.csv`.

| Run | Base commit | This branch | Separate build, from above |
|---|---:|---:|---:|
| ShareGPT, 512 requests, same job | 16,490 | **24,530 (+49%)** | 23,776 |
| Agentic, 128 sessions, two 300 s runs | not rerun | 3,857 and 3,688 | 3,636 |
| Agentic, 192 sessions, P1CA, after 300 s | not rerun | 2,184 | 1,953 |

- **ShareGPT ran twice, and the first attempt was slower:** 13,276 for the base commit and 20,430 for this branch (+54%). Both servers were starting on fresh worktrees and stalled for 20 to 30 s when the load began, then reached their usual speed. We did not establish the cause; kernels compiled on first use are one candidate. The table shows the second attempt.
- **Crash case:** agentic at 32 sessions, two runs, no crash and no errors.
- **Bug fix:** 0 wrong completions in 2,474 full prefix hits, and 0 in 2,624 control requests.
- **Kernels, 512 requests:** 559 µs (Triton fp32, base), 258 µs (CUDA fp32), 345 µs (Triton fp16), 183 µs (CUDA fp16). Materialize with no active request: 4,203 → 34 µs. The 52 kernel tests pass with the CUDA and the Triton kernels.
- **GSM8K was not repeated on this branch.** The fp16 kernels are the same code as in the GSM8K runs.

Core unit tests (scheduler, KV cache, prefix cache), on a machine with a GPU:

| Configuration | Passed | Failed | Failures that the base commit does not have |
|---|---:|---:|---|
| Base commit | 1,102 | 3 | |
| This branch, default settings | 1,115 (13 tests are new) | 3 | none |
| + `HOSTOPT_SCHED_FAST`, `_ALLOC_FAST`, `_GDN_SLICE` | 1,113 | 5 | 2: one test, in two files, builds a scheduler without running its constructor, so an attribute is missing |
| + `VLLM_EVICT_POLICY=protect` as well | 1,109 | 9 | the same 2, plus 4 that assert plain LRU eviction order, which this policy changes on purpose |

## Limits

- Most ShareGPT points are single runs, and the same configuration moves by about ±10% between jobs. Differences below about 8% at a single point, such as D16C1 against V5C1 outside c512 and c1024, are within noise.
- The 300 s agentic runs include start-up. In 1,200 s runs the baseline collapse at 192 sessions is deeper (932 instead of 1,406 tok/s).
- The agentic baseline at c1 to c32 comes from an earlier sweep than the "after" line.
- V5C1F, not V5C1, is the "after" line on the agentic trace. ShareGPT was measured before the bug fix. With ShareGPT's short, mostly unique prompts, full prefix hits should be rare, so we do not expect the fix to change those numbers.
- All results are for one model, one GPU type and one vLLM base commit.

## Tools used

vLLM, aiperf 0.15.0 (load generator), lm-eval 0.4.13 (GSM8K), Nsight Systems and Nsight Compute, matplotlib. LLM coding agents (Claude Code, with Claude models) were used throughout: for profiling analysis, kernel and scheduler code, running experiments, plotting and drafting this report.
