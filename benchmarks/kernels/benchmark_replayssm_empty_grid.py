# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Old vs new launches of the ReplaySSM materialize kernel and the two mamba
state-copy kernels, per decode step, with CUDA graphs (Qwen4-35B-A3B shapes).

  PYTHONPATH=<worktree> python benchmarks/kernels/benchmark_replayssm_empty_grid.py \
      --old-vllm <pinned vllm checkout> [--batches 256 512 768] [--json out.json]

"Old" is the pinned checkout's source loaded by path (dense per-request grids);
"new" is this tree. Every active-fraction case first checks that both leave
bit-identical state, then times old and new (median us per step).
"""

import argparse
import importlib.util
import json
import statistics

import torch

from vllm.model_executor.layers.mamba.ops import gdn_replayssm as new_gdn
from vllm.triton_utils import triton
from vllm.v1.worker import mamba_utils as new_mu

LAYERS, NS, HV, H, K, V, RING = 30, 4096, 32, 16, 128, 128, 20
PAD = 0
MAX_REQS = 1024
FRACS = (0.0, 0.05, 1.0)


def load(path, rel, name):
    spec = importlib.util.spec_from_file_location(name, f"{path}/{rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def graph_time(fn, reps=10, iters=30):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) / reps * 1000)
    return statistics.median(ts)


def active_ids(N, frac, dev):
    n = int(round(N * frac))
    ids = torch.full((MAX_REQS,), -1, dtype=torch.int32, device=dev)
    ids[:n] = torch.randperm(N, device=dev)[:n].sort().values.to(torch.int32)
    return ids, n


def bench_materialize(N, old_gdn, dev):
    state = torch.randn(NS, HV, V, K, device=dev) * 0.05
    d = torch.randn(NS, HV, RING, V, device=dev) * 0.1
    k = torch.randn(NS, H, RING, K, device=dev) / K**0.5
    g = (-(0.02 + 0.2 * torch.rand(NS, HV, RING, device=dev))).cumsum(-1)
    tabs = []
    for t in (state, d, k, g):
        tabs += [
            torch.full((LAYERS,), t.data_ptr(), dtype=torch.int64, device=dev),
            torch.full((LAYERS,), t.stride(0), dtype=torch.int64, device=dev),
        ]
    ring_start = torch.randint(0, RING, (MAX_REQS,), dtype=torch.int32, device=dev)
    plen = torch.randint(0, 17, (MAX_REQS,), dtype=torch.int32, device=dev)
    perm = torch.randperm(NS - 1, device=dev)[: 2 * N].to(torch.int32) + 1
    kw = dict(
        state_dtype=torch.float32, ring_dtype=torch.float32, num_k_heads=H,
        num_v_heads=HV, head_k_dim=K, head_v_dim=V, ring_buffer_len=RING,
        pad_slot_id=PAD,
    )  # fmt: skip
    out = {}
    for frac in FRACS:
        ids, n = active_ids(N, frac, dev)
        src = torch.full((LAYERS, MAX_REQS), PAD, dtype=torch.int32, device=dev)
        dst = torch.full_like(src, PAD)
        src[:, :N] = perm[:N]
        dst[:, :N] = perm[N:]
        if frac == 0.0:  # as in chat 1024/1024: nobody at a block boundary
            src.fill_(PAD)
            dst.fill_(PAD)
        else:
            mask = torch.ones(MAX_REQS, dtype=torch.bool, device=dev)
            mask[ids[:n].long()] = False
            src[:, mask] = PAD
            dst[:, mask] = PAD

        def call(mod):
            return lambda: mod.gdn_replayssm_materialize(
                *tabs, src, dst, ring_start, plen, ids, num_reqs=N, **kw
            )

        # bit-exactness: same inputs, fresh copy of the state each time
        snap = state.clone()
        call(old_gdn)()
        a = state.clone()
        state.copy_(snap)
        call(new_gdn)()
        b = state.clone()
        state.copy_(snap)
        assert torch.equal(a, b), f"materialize mismatch N={N} frac={frac}"
        out[frac] = (graph_time(call(old_gdn), 4, 15), graph_time(call(new_gdn), 4, 15))
    return out


def build_copy_meta(dev, num_blocks):
    """30 layers x 6 states (conv + five temporal), shared pools per kind."""
    conv = torch.randn(num_blocks, 4, 8192, dtype=torch.bfloat16, device=dev)
    temporal = [
        torch.randn(num_blocks, *shape, dtype=torch.float32, device=dev)
        for shape in ((HV, V, K), (HV, RING, V), (H, RING, K), (HV, RING), (4,))
    ]
    pools = [conv] + temporal
    n = LAYERS * len(pools)
    cols = {c: torch.zeros(n, dtype=dt, device=dev) for c, dt in (
        ("base", torch.int64), ("stride", torch.int64), ("elem", torch.int32),
        ("inner", torch.int64), ("width", torch.int32), ("group", torch.int32),
        ("drc", torch.int32), ("drs", torch.int64))}  # fmt: skip
    i = 0
    for _ in range(LAYERS):
        for j, t in enumerate(pools):
            cols["base"][i] = t.data_ptr()
            cols["stride"][i] = t.stride(0) * t.element_size()
            cols["elem"][i] = t.element_size()
            cols["width"][i] = 4 if j == 0 else 0
            cols["inner"][i] = t.stride(1) if j == 0 else t[0].numel()
            i += 1
    return pools, cols, n


def bench_copies(N, old_mu, dev):
    MAX_COLS = 4
    nb = N * MAX_COLS + 1
    pools, c, n = build_copy_meta(dev, nb)
    bt = torch.arange(1, nb, dtype=torch.int32, device=dev).view(N, MAX_COLS)
    bt_ptrs = torch.tensor([bt.data_ptr()], dtype=torch.int64, device=dev)
    idx_mapping = torch.arange(N, dtype=torch.int32, device=dev)
    tiles = new_mu._TEMPORAL_TILES
    maxr = MAX_REQS
    work = torch.full((maxr,), -1, dtype=torch.int32, device=dev)
    nlanes = new_mu._COPY_REQ_LANES
    block_size = 8
    out = {}
    for frac in FRACS:
        n_act = int(round(N * frac))
        act = torch.zeros(N, dtype=torch.bool, device=dev)
        act[torch.randperm(N, device=dev)[:n_act]] = True
        # precopy: active rows cross from col 2 to col 0
        src_col = torch.where(act, 2, -1).to(torch.int32)
        dst_col = torch.zeros(N, dtype=torch.int32, device=dev)
        bias = torch.ones(N, dtype=torch.int32, device=dev)
        # postprocess: active rows reach an aligned boundary
        acc = torch.full((N,), 2, dtype=torch.int32, device=dev)
        newc = torch.where(act, 8, 5).to(torch.int32)
        sidx = torch.full((N,), 2, dtype=torch.int32, device=dev)
        meta = (bt_ptrs, bt.stride(0), c["base"], c["stride"], c["elem"],
                c["inner"], c["width"], c["group"], c["drc"], c["drs"])  # fmt: skip

        def pre_old():
            old_mu.precopy_mamba_align_fused_kernel[(N, n, tiles)](
                dst_col, src_col, bias, *meta, idx_mapping, N,
                COPY_BLOCK_SIZE=1024, CONV_STATE_DIM_FIRST=False,
                HAS_IDX_MAPPING=True, TEMPORAL_TILES=tiles)  # fmt: skip

        def pre_new():
            new_mu.compact_precopy_work_kernel[(1,)](
                dst_col, src_col, idx_mapping, work, N, HAS_IDX_MAPPING=True,
                MAX_NUM_REQS=maxr, BLOCK_SIZE=triton.next_power_of_2(maxr))  # fmt: skip
            new_mu.precopy_mamba_align_fused_kernel[(min(N, nlanes), n, tiles)](
                dst_col, src_col, bias, *meta, idx_mapping, N,
                COPY_BLOCK_SIZE=1024, CONV_STATE_DIM_FIRST=False,
                HAS_IDX_MAPPING=True, TEMPORAL_TILES=tiles,
                work_list_ptr=work, HAS_WORK_LIST=True)  # fmt: skip

        def post_old():
            old_mu.postprocess_mamba_fused_kernel[(N, n, tiles)](
                acc, sidx, None, newc, None, *meta, acc.clone(), idx_mapping, N,
                block_size=block_size, COPY_BLOCK_SIZE=1024,
                CONV_STATE_DIM_FIRST=False, HAS_IDX_MAPPING=True,
                PRECOMPUTED_NEW_COMPUTED=True, TEMPORAL_TILES=tiles)  # fmt: skip

        def post_new():
            new_mu.compact_postprocess_work_kernel[(1,)](
                acc, sidx, newc, idx_mapping, work, N, block_size=block_size,
                MAX_NUM_REQS=maxr, BLOCK_SIZE=triton.next_power_of_2(maxr))  # fmt: skip
            new_mu.postprocess_mamba_fused_kernel[(min(N, nlanes), n, tiles)](
                acc, sidx, None, newc, None, *meta, acc.clone(), idx_mapping, N,
                block_size=block_size, COPY_BLOCK_SIZE=1024,
                CONV_STATE_DIM_FIRST=False, HAS_IDX_MAPPING=True,
                PRECOMPUTED_NEW_COMPUTED=True, TEMPORAL_TILES=tiles,
                work_list_ptr=work, HAS_WORK_LIST=True)  # fmt: skip

        for name, fo, fn in (("precopy", pre_old, pre_new), ("postprocess", post_old, post_new)):
            snaps = [p.clone() for p in pools]
            fo()
            a = [p.clone() for p in pools]
            for p, s in zip(pools, snaps):
                p.copy_(s)
            fn()
            assert all(torch.equal(x, y) for x, y in zip(a, pools)), (
                f"{name} mismatch N={N} frac={frac}")  # fmt: skip
            out[(name, frac)] = (graph_time(fo, 4, 15), graph_time(fn, 4, 15))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-vllm", required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[256, 512, 768])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    dev = "cuda"
    old_gdn = load(args.old_vllm, "vllm/model_executor/layers/mamba/ops/gdn_replayssm.py", "old_gdn")
    old_mu = load(args.old_vllm, "vllm/v1/worker/mamba_utils.py", "old_mu")
    res = {"gpu": torch.cuda.get_device_name(), "materialize": {}, "copies": {}}
    print(f"{'kernel':<14}{'N':>5}{'active':>8}{'old us':>10}{'new us':>10}{'speedup':>9}")
    for N in args.batches:
        for frac, (o, nw) in bench_materialize(N, old_gdn, dev).items():
            res["materialize"][f"{N}/{frac}"] = [o, nw]
            print(f"{'materialize':<14}{N:>5}{frac:>8.0%}{o:>10.1f}{nw:>10.1f}{o / nw:>8.1f}x", flush=True)
        for (name, frac), (o, nw) in bench_copies(N, old_mu, dev).items():
            res["copies"][f"{name}/{N}/{frac}"] = [o, nw]
            print(f"{name:<14}{N:>5}{frac:>8.0%}{o:>10.1f}{nw:>10.1f}{o / nw:>8.1f}x", flush=True)
        torch.cuda.empty_cache()
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)
