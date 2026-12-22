"""Microbenchmark + correctness check of the ReplaySSM GDN verify kernel at serving shapes.

Usage: python bench_verify.py --impl base=/path/gdn_replayssm.py [--impl new=/path/...]
       [--ns 256,512,1024] [--json out.json] [--ncu-one N]

Shapes (Qwen4-35B-A3B GDN layer): H=16, HV=32, K=V=128, MTP k=3 -> T=4, logical window B=16,
R = B + T = 20 (serving; RING_R overrides), fp32 state and rings (mamba_ssm_cache_dtype auto -> fp32), bf16 activations.
mixed_qkv is the packed qkvz view (row stride 2*H*K + 2*HV*V) as in pure-decode serving.
num_committed per slot is uniform in [0, B-1] with seed 0, so ~3/16 of the rows flush
(committed + 4 > 16), as in steady decode.
"""

import argparse
import os
import importlib.util
import json
import math
import sys

import torch

H, HV, K, V, T, B = 16, 32, 128, 128, 4, 16
R = int(os.environ.get("RING_R", B + T))
_DT = dict(fp32=torch.float32, fp16=torch.float16, bf16=torch.bfloat16)
SD_ = _DT[os.environ.get("SD", "fp32")]
RD_ = _DT[os.environ.get("RD", "fp32")]  # serving: replayssm_buffer_len + 1 + num_spec = B + T


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make_inputs(n, seed=0, flush_mode="mix"):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    slots = n + 1  # slot 0 unused (NULL_BLOCK_ID = 0)
    tokens = n * T
    conv_dim = 2 * H * K + HV * V
    qkvz = torch.randn(tokens, conv_dim + HV * V, device=dev, generator=g).to(torch.bfloat16)
    mixed_qkv = qkvz[:, :conv_dim]
    ba = torch.randn(tokens, 2 * HV, device=dev, generator=g).to(torch.bfloat16)
    b, a = ba.chunk(2, dim=-1)
    A_log = torch.rand(HV, device=dev, generator=g) * 0.5
    dt_bias = torch.randn(HV, device=dev, generator=g) * 0.1
    state = torch.randn(slots, HV, V, K, device=dev, generator=g) * 0.05
    d_cache = torch.randn(slots, HV, R, V, device=dev, generator=g) * 0.05
    kk = torch.randn(slots, H, R, K, device=dev, generator=g)
    k_cache = kk / kk.norm(dim=-1, keepdim=True)
    g_cache = -torch.rand(slots, HV, R, device=dev, generator=g).cumsum(-1) * 0.1
    ring_start = torch.randint(0, R, (slots,), device=dev, generator=g, dtype=torch.int32)
    if flush_mode == "none":
        num_committed = torch.randint(0, B - T + 1, (slots,), device=dev, generator=g, dtype=torch.int32)
    elif flush_mode == "all":
        num_committed = torch.randint(B - T + 1, B, (slots,), device=dev, generator=g, dtype=torch.int32)
    else:
        num_committed = torch.randint(0, B, (slots,), device=dev, generator=g, dtype=torch.int32)
    perm = torch.randperm(n, device=dev, generator=g).to(torch.int32) + 1
    slot_indices = perm
    cu = torch.arange(0, tokens + 1, T, device=dev, dtype=torch.int32)
    state, d_cache, k_cache = state.to(SD_), d_cache.to(RD_), k_cache.to(RD_)
    out = torch.empty(tokens, HV, V, device=dev, dtype=torch.bfloat16)
    return dict(mixed_qkv=mixed_qkv, a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=state,
                d_cache=d_cache, k_cache=k_cache, g_cache=g_cache, ring_start=ring_start,
                num_committed=num_committed, slot_indices=slot_indices, cu_seqlens=cu, out=out)


MUT = ("state", "d_cache", "k_cache", "g_cache", "out")


def clone(inp):
    c = dict(inp)
    for k in MUT:
        c[k] = inp[k].clone()
    return c


def call(mod, inp):
    mod.gdn_replayssm_verify(
        inp["mixed_qkv"], inp["a"], inp["b"], inp["A_log"], inp["dt_bias"], inp["state"],
        inp["d_cache"], inp["k_cache"], inp["g_cache"], inp["ring_start"], inp["num_committed"],
        inp["slot_indices"], inp["cu_seqlens"], inp["out"],
        max_query_len=T, logical_window=B, scale=K ** -0.5)


def bytes_moved(inp, n):
    """Lower bound of DRAM bytes for one launch (fp32 state/rings), per the kernel's reads/writes."""
    nc = inp["num_committed"][inp["slot_indices"].long()].float()
    flush = (nc + T > B).float()
    sb, rb = SD_.itemsize, RD_.itemsize
    st = HV * V * K * sb
    per = (st  # h0 read
           + HV * nc * V * rb  # d history
           + H * nc * K * rb  # k history (shared by 2 v heads)
           + HV * nc * 4
           + T * (2 * H * K + HV * V) * 2 + T * 2 * HV * 2  # q,k,v, a, b
           + T * HV * V * 2  # out
           + T * HV * V * rb + T * H * K * rb + T * HV * 4  # ring writes
           + flush * st)  # h0 write on flush
    return float(per.sum())


def time_graph(fn, iters=20, reps=5):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(iters):
            fn()
    gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        gr.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000 / iters)
    return min(ts), sorted(ts)[len(ts) // 2]


def compare(ref, got):
    r = {}
    for k in MUT:
        x, y = ref[k].float(), got[k].float()
        d = (x - y).abs()
        r[k] = dict(max_abs=float(d.max()), max_rel=float(d.max() / (x.abs().max() + 1e-30)),
                    bitexact=bool(torch.equal(ref[k], got[k])))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", action="append", required=True)
    ap.add_argument("--ns", default="256,512,1024")
    ap.add_argument("--modes", default="mix,none,all")
    ap.add_argument("--json")
    ap.add_argument("--ncu-one", type=int, default=0, help="run each impl once at this N (for ncu) and exit")
    args = ap.parse_args()
    impls = []
    for s in args.impl:
        name, path = s.split("=", 1)
        impls.append((name, load(path, "gdn_rs_" + name)))
    if args.ncu_one:
        inp = make_inputs(args.ncu_one)
        for name, m in impls:
            c = clone(inp)
            call(m, c)  # compile
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("measure_" + name)
            call(m, c)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
        return
    res = []
    peak = None
    for n in [int(x) for x in args.ns.split(",")]:
        for mode in args.modes.split(","):
            inp = make_inputs(n, flush_mode=mode)
            nbytes = bytes_moved(inp, n)
            outs = {}
            for name, m in impls:
                c = clone(inp)
                call(m, c)
                torch.cuda.synchronize()
                outs[name] = c
            row = dict(n=n, mode=mode, bytes=nbytes)
            for name, m in impls:
                c = clone(inp)
                tmin, tmed = time_graph(lambda: call(m, c))
                row[name] = dict(us_min=tmin, us_med=tmed, gbps=nbytes / (tmed * 1e-6) / 1e9, gbps_min=nbytes / (tmin * 1e-6) / 1e9)
            base = impls[0][0]
            for name, _ in impls[1:]:
                row[name]["vs_" + base] = compare(outs[base], outs[name])
                row[name]["speedup"] = row[base]["us_med"] / row[name]["us_med"]
            res.append(row)
            print(json.dumps({k: v for k, v in row.items()}, default=str), flush=True)
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
