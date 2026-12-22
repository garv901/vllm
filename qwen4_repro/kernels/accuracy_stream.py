"""Accuracy harness for ReplaySSM GDN verify kernels (`gdn_replayssm_verify`).

Usage:
  python acc_stream.py --impl base=/path/gdn_replayssm.py [--impl cand=/path/cand.py ...]
         [--nreq 32] [--tokens 4096] [--data random,realistic] [--ref-dtype float64]
         [--seed 0] [--json out.json]            # stream mode (default)
  python acc_stream.py --quick --impl base=... --impl cand=... [--n 512] [--json out.json]

Each module must expose `gdn_replayssm_verify` with the shipped signature. The first --impl
is "base" (normally the shipped kernel). Shapes: H=16, HV=32, K=V=128, T=4, B=16, R=20 (RING_R),
fp32 state / rings, bf16 activations, packed mixed_qkv view, slot 0 = NULL.

NOTE nreq: the shipped wrapper dispatches the fp32 FMA kernel only when nreq*HV >= 1024 on
Blackwell (nreq >= 32); below that it runs the whole-tile kernel. Default nreq=32 so the
fp32 kernel (the one candidates replace) is what is exercised.

Reference math (derived from `_gdn_replayssm_verify_fp32_kernel`; state h is [V, K]):
  qn = q * rsqrt(sum(q^2)+1e-6) * K^-0.5 ;  kn = k * rsqrt(sum(k^2)+1e-6)   (per k-head;
      v-head hv uses k/q head hv // (HV//H))
  g  = -exp(A_log) * softplus(a + dt_bias)  (softplus = x if x>20) ;  beta = sigmoid(b)
  per token t:  h <- exp(g_t) h                       (decay first, inclusive of own token)
                u = beta_t * (v_t - h kn_t)           (delta-rule residual vs decayed state)
                h <- h + u kn_t^T
                o_t = h qn_t                          (output uses the state AFTER token t)
  (kernel form: h_n = exp(G[n-1]) h0 + sum_j exp(G[n-1]-G_j) k_j d_j^T, d = solved u.)

vLLM tracker contract (v1/worker/replayssm_utils.py::_postprocess_replayssm_kernel): the kernel
is always called with T=4 tokens; after rejection sampling with `accepted` in 1..T tokens:
  checkpointed = num_committed + T > B
  ring_start    <- (ring_start + num_committed) % R   if checkpointed else unchanged
  num_committed <- accepted                            if checkpointed else num_committed+accepted
Rejected rows are never committed (overwritten by the next step). The next step's tokens start
right after the accepted ones. The effective state is
  exp(G_last) h0 + sum_{j<committed} exp(G_last - G_j) d_j k_j^T over ring rows (start+j)%R
(materialized here in fp64 independently of the module's gdn_replayssm_materialize).

Error metrics (vs the fp64/fp32 reference, accepted tokens only):
  row_l2 : ||o-ref||_2 / ||ref||_2 per (token, head) row (== |o-ref| rms / ref rms)   [GATED]
  elem   : |o-ref| / rms(ref row) per element                                         [info]
  state  : Frobenius rel error per (request, head) of the effective state, max / mean.
  floor  : same metrics for ref rounded to bf16 (irreducible output-rounding noise).
Budget: row_l2 max <= 1e-2, row_l2 mean <= 2e-3, state rel max <= 1e-2.
No captured activations are used; "realistic" data is synthetic: AR(1) slowly varying keys/queries/values,
per-channel value scales, Mamba-style A in [0.5,8] and dt in [1e-3,0.1] (decay near 1).
"""
import argparse
import os
import importlib.util
import json
import math
import time

import numpy as np
import torch

H, HV, K, V, T, B = 16, 32, 128, 128, 4, 16
R = int(os.environ.get("RING_R", B + T))  # serving: replayssm_buffer_len + 1 + num_spec = B + T
CONV = 2 * H * K + HV * V
DEV = "cuda"
ACC_P = [0.25, 0.30, 0.25, 0.20]  # P(accepted = 1..4), mean 2.4

_DT = dict(fp32=torch.float32, fp16=torch.float16, bf16=torch.bfloat16)
SD_ = _DT[os.environ.get("SD", "fp32")]   # state (checkpoint) dtype
RD_ = _DT[os.environ.get("RD", "fp32")]   # d/k ring dtype (g ring stays fp32)
BUDGET = dict(row_max=1e-2, row_mean=2e-3, state_max=1e-2)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def call(mod, d):
    mod.gdn_replayssm_verify(
        d["mixed_qkv"], d["a"], d["b"], d["A_log"], d["dt_bias"], d["state"], d["d_cache"],
        d["k_cache"], d["g_cache"], d["ring_start"], d["num_committed"], d["slot_indices"],
        d["cu_seqlens"], d["out"], max_query_len=T, logical_window=B, scale=K ** -0.5)


# ---------------------------------------------------------------- reference
def ref_step(S, qkv, a, b, A_log, dt_bias, adv, dt):
    """S [N,HV,V,K] (dt). qkv [N,T,CONV] bf16, a/b [N,T,HV] bf16, adv [N] #tokens to advance.
    Returns (S_new, o [N,T,HV,V] dt)."""
    n = qkv.shape[0]
    rep = HV // H
    q = qkv[..., :H * K].reshape(n, T, H, K).to(dt)
    k = qkv[..., H * K:2 * H * K].reshape(n, T, H, K).to(dt)
    v = qkv[..., 2 * H * K:].reshape(n, T, HV, V).to(dt)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * K ** -0.5
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = q.repeat_interleave(rep, dim=2)
    k = k.repeat_interleave(rep, dim=2)
    x = a.to(dt) + dt_bias.to(dt)
    sp = torch.where(x <= 20.0, torch.log1p(torch.exp(x.clamp(max=20.0))), x)
    g = -torch.exp(A_log.to(dt)) * sp
    beta = torch.sigmoid(b.to(dt))
    outs = []
    for t in range(T):
        Sn = S * torch.exp(g[:, t])[..., None, None]
        pred = torch.einsum("nhvk,nhk->nhv", Sn, k[:, t])
        u = beta[:, t][..., None] * (v[:, t] - pred)
        Sn = Sn + u[..., :, None] * k[:, t][..., None, :]
        outs.append(torch.einsum("nhvk,nhk->nhv", Sn, q[:, t]))
        S = torch.where((t < adv)[:, None, None, None], Sn, S)
    return S, torch.stack(outs, 1)


def effective_state(d, slots, dt=torch.float64):
    """h0 + replayed committed history for the given slots (fp64)."""
    rs = d["ring_start"][slots].long()
    nc = d["num_committed"][slots].long()
    ar = torch.arange(R, device=DEV)
    idx = (rs[:, None] + ar[None]) % R  # [N,R]
    live = ar[None] < nc[:, None]
    hv = torch.arange(HV, device=DEV)
    sl = slots.long()
    dd = d["d_cache"][sl[:, None, None], hv[None, :, None], idx[:, None, :]].to(dt)  # N,HV,R,V
    kk = d["k_cache"][sl[:, None, None], (hv // (HV // H))[None, :, None], idx[:, None, :]].to(dt)
    G = d["g_cache"][sl[:, None, None], hv[None, :, None], idx[:, None, :]].to(dt)  # N,HV,R
    last = (nc - 1).clamp(min=0)
    gl = torch.where(nc[:, None] > 0, G.gather(2, last[:, None, None].expand(-1, HV, 1))[..., 0],
                     torch.zeros((), dtype=dt, device=DEV))
    w = torch.where(live[:, None, :], torch.exp(gl[..., None] - G), torch.zeros((), dtype=dt, device=DEV))
    h0 = d["state"][sl].to(dt)
    return torch.exp(gl)[..., None, None] * h0 + torch.einsum("nhjv,nhjk->nhvk", dd * w[..., None], kk)


def state_rel(S_eff, S_ref):
    num = (S_eff - S_ref).pow(2).sum((-1, -2)).sqrt()
    den = S_ref.pow(2).sum((-1, -2)).sqrt().clamp_min(1e-30)
    return num / den  # [N,HV]


# ---------------------------------------------------------------- data
def gen_stream(mode, N, L, seed):
    """Returns qkv [N,L,CONV] bf16, ab [N,L,2*HV] bf16 (b|a), A_log, dt_bias (fp32)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, device=DEV, generator=g)
    ru = lambda *s: torch.rand(*s, device=DEV, generator=g)
    qkv = torch.empty(N, L, CONV, device=DEV, dtype=torch.bfloat16)
    ab = torch.empty(N, L, 2 * HV, device=DEV, dtype=torch.bfloat16)
    if mode == "random":
        for n in range(N):
            qkv[n] = rn(L, CONV).to(torch.bfloat16)
            ab[n] = rn(L, 2 * HV).to(torch.bfloat16)
        return qkv, ab, ru(HV) * 0.5, rn(HV) * 0.1
    # realistic (synthetic non-iid)
    A = 0.5 + 7.5 * ru(HV)
    dtv = torch.exp(math.log(1e-3) + (math.log(0.1) - math.log(1e-3)) * ru(HV))
    A_log, dt_bias = torch.log(A), dtv + torch.log(-torch.expm1(-dtv))  # softplus^-1(dt)
    rho_k = 0.9 + 0.095 * ru(N, H, 1)
    rho_q = 0.9
    rho_v = 0.9
    cs_v = torch.exp(0.5 * rn(N, 1, HV * V))
    kd, qd, vd = rn(N, H, K), rn(N, H, K), rn(N, HV * V)
    for t in range(L):
        kd = rho_k * kd + (1 - rho_k ** 2).sqrt() * rn(N, H, K)
        qd = rho_q * qd + math.sqrt(1 - rho_q ** 2) * rn(N, H, K)
        vd = rho_v * vd + math.sqrt(1 - rho_v ** 2) * rn(N, HV * V)
        qkv[:, t, :H * K] = (0.5 * kd + 0.87 * qd).reshape(N, -1).to(torch.bfloat16)
        qkv[:, t, H * K:2 * H * K] = (kd * (1 + 0.3 * rn(N, H, 1)).abs()).reshape(N, -1).to(torch.bfloat16)
        qkv[:, t, 2 * H * K:] = (vd * cs_v[:, 0]).to(torch.bfloat16)
    ab[..., :HV] = (0.5 + rn(N, L, HV)).to(torch.bfloat16)  # b
    ab[..., HV:] = (0.3 * rn(N, L, HV)).to(torch.bfloat16)  # a
    return qkv, ab, A_log, dt_bias


def plan_steps(N, ntok, seed):
    """Host-side schedule: per step accepted counts, positions. Returns arrays [S,N]."""
    rng = np.random.default_rng(seed + 1)
    pos = np.zeros(N, dtype=np.int64)
    P, A = [], []
    while (pos < ntok).any():
        a = rng.choice(np.arange(1, T + 1), size=N, p=ACC_P)
        a = np.minimum(a, ntok - pos)  # clip last step so pos lands exactly on ntok
        P.append(pos.copy())
        A.append(a.copy())  # a == 0 for finished requests
        pos = pos + a
    return np.stack(P), np.stack(A)


def new_pool(N, seed, nslots):
    g = torch.Generator(device=DEV).manual_seed(seed + 7)
    perm = torch.randperm(nslots - 1, device=DEV, generator=g)[:N].to(torch.int32) + 1  # slot 0 NULL
    P = dict(
        state=torch.randn(nslots, HV, V, K, device=DEV, generator=g) * 0.02,
        d_cache=torch.randn(nslots, HV, R, V, device=DEV, generator=g),
        k_cache=torch.randn(nslots, H, R, K, device=DEV, generator=g),
        g_cache=torch.randn(nslots, HV, R, device=DEV, generator=g),
        ring_start=torch.randint(0, R, (nslots,), device=DEV, generator=g, dtype=torch.int32),
        num_committed=torch.zeros(nslots, device=DEV, dtype=torch.int32),
    )
    P['state'] = P['state'].to(SD_); P['d_cache'] = P['d_cache'].to(RD_); P['k_cache'] = P['k_cache'].to(RD_)
    return P, perm


def row_stats(o, ref, valid):
    """o,ref [N,T,HV,V]; valid [N,T] bool. Returns per-row l2 rel [N,T,HV], elem rel [N,T,HV,V]."""
    diff = (o - ref).abs()
    den = ref.pow(2).sum(-1).sqrt().clamp_min(1e-30)
    rms = den / math.sqrt(V)
    return diff.pow(2).sum(-1).sqrt() / den, diff / rms[..., None]


class Acc:
    def __init__(self):
        z = lambda: torch.zeros((), dtype=torch.float64, device=DEV)
        self.rmax, self.rsum, self.emax, self.esum, self.cnt, self.ecnt = z(), z(), z(), z(), z(), z()
        self.bmax = torch.zeros(8, dtype=torch.float64, device=DEV)
        self.bsum = torch.zeros(8, dtype=torch.float64, device=DEV)
        self.bcnt = torch.zeros(8, dtype=torch.float64, device=DEV)

    def add(self, row, elem, valid, bucket):
        m = valid[:, :, None]
        r = torch.where(m, row, torch.zeros((), dtype=row.dtype, device=DEV))
        e = torch.where(m[..., None], elem, torch.zeros((), dtype=row.dtype, device=DEV))
        self.rmax = torch.maximum(self.rmax, r.max())
        self.emax = torch.maximum(self.emax, e.max())
        self.rsum += r.sum()
        self.esum += e.sum()
        w = valid.sum() * HV
        self.cnt += w
        self.ecnt += w * V
        bi = bucket[:, None, None].expand_as(row)
        self.bmax.scatter_reduce_(0, bi.reshape(-1), r.reshape(-1), "amax")
        self.bsum.index_add_(0, bi.reshape(-1), r.reshape(-1))
        self.bcnt.index_add_(0, bi.reshape(-1), m.expand_as(row).reshape(-1).to(torch.float64))

    def result(self):
        nb = int((self.bcnt > 0).sum())
        return dict(row_max=float(self.rmax), row_mean=float(self.rsum / self.cnt),
                    elem_max=float(self.emax), elem_mean=float(self.esum / self.ecnt),
                    row_mean_by_bucket=[float(self.bsum[i] / self.bcnt[i]) for i in range(nb)],
                    row_max_by_bucket=[float(self.bmax[i]) for i in range(nb)], n_rows=int(self.cnt))


# ---------------------------------------------------------------- stream mode
def run_stream(impls, mode, N, ntok, seed, ref_dt, nslots=None):
    nslots = nslots or max(256, 4 * N)
    L = ntok + T + 4
    t0 = time.time()
    qkv_s, ab_s, A_log, dt_bias = gen_stream(mode, N, L, seed)
    P0, slots = new_pool(N, seed, nslots)
    pos_np, adv_np = plan_steps(N, ntok, seed)
    nsteps = pos_np.shape[0]
    pos_all = torch.from_numpy(pos_np).to(DEV)
    adv_all = torch.from_numpy(adv_np).to(DEV).to(torch.int32)
    print(f"[{mode}] data+plan {time.time()-t0:.1f}s, {nsteps} steps, mean accepted "
          f"{adv_np[adv_np > 0].mean():.3f}", flush=True)

    S_ref = P0["state"][slots.long()].to(ref_dt).clone()
    pools = []
    for _ in impls:
        pools.append({k: v.clone() for k, v in P0.items() if k not in ("ring_start", "num_committed")})
    shared_ring = P0["ring_start"].clone()
    shared_nc = P0["num_committed"].clone()
    qkvz = torch.empty(N * T, CONV + HV * V, device=DEV, dtype=torch.bfloat16)
    ba = torch.empty(N * T, 2 * HV, device=DEV, dtype=torch.bfloat16)
    mixed = qkvz[:, :CONV]
    bb, aa = ba.chunk(2, dim=-1)
    cu = torch.arange(0, N * T + 1, T, device=DEV, dtype=torch.int32)
    outs = [torch.empty(N * T, HV, V, device=DEV, dtype=torch.bfloat16) for _ in impls]
    common = dict(mixed_qkv=mixed, a=aa, b=bb, A_log=A_log, dt_bias=dt_bias, cu_seqlens=cu,
                  ring_start=shared_ring, num_committed=shared_nc)
    accs = [Acc() for _ in impls]
    floor = Acc()
    vs_base = [dict(max_abs=torch.zeros((), device=DEV), row=torch.zeros((), dtype=torch.float64, device=DEV))
               for _ in impls]
    state_traj = [[] for _ in impls]
    ar_n = torch.arange(N, device=DEV)
    ar_t = torch.arange(T, device=DEV)
    CHK = 100
    tk = time.time()
    for s in range(nsteps):
        pos, adv = pos_all[s], adv_all[s]
        active = adv > 0
        idx = (pos[:, None] + ar_t[None]).clamp(max=L - 1)
        qkv_t = qkv_s[ar_n[:, None], idx]
        ab_t = ab_s[ar_n[:, None], idx]
        mixed.copy_(qkv_t.reshape(N * T, CONV))
        ba.copy_(ab_t.reshape(N * T, 2 * HV))
        sl_step = torch.where(active, slots, torch.zeros_like(slots))
        S_ref, o_ref = ref_step(S_ref, qkv_t, ab_t[..., HV:], ab_t[..., :HV], A_log, dt_bias,
                                adv.to(torch.int64), ref_dt)
        valid = ar_t[None] < adv[:, None]
        o_ref64 = o_ref.to(torch.float64)
        bucket = (pos // 1024).clamp(max=7)
        r, e = row_stats(o_ref.to(torch.bfloat16).to(torch.float64), o_ref64, valid)
        floor.add(r, e, valid, bucket)
        o_base = None
        for i, (name, mod) in enumerate(impls):
            d = dict(common, **pools[i], slot_indices=sl_step, out=outs[i])
            call(mod, d)
            o = outs[i].view(N, T, HV, V).to(torch.float64)
            r, e = row_stats(o, o_ref64, valid)
            accs[i].add(r, e, valid, bucket)
            if i == 0:
                o_base = o
            else:
                dif = torch.where(valid[:, :, None, None], (o - o_base).abs(), torch.zeros((), dtype=torch.float64, device=DEV))
                vs_base[i]["max_abs"] = torch.maximum(vs_base[i]["max_abs"], dif.max().float())
                rr, _ = row_stats(o, o_base, valid)
                vs_base[i]["row"] = torch.maximum(vs_base[i]["row"], torch.where(valid[:, :, None], rr, torch.zeros((), dtype=torch.float64, device=DEV)).max())
        # vLLM tracker update (same predicate for every impl)
        nc, rs = shared_nc[slots.long()], shared_ring[slots.long()]
        ckpt = (nc + T) > B
        new_rs = torch.where(ckpt, (rs + nc) % R, rs)
        new_nc = torch.where(ckpt, adv, nc + adv)
        shared_ring[slots.long()] = torch.where(active, new_rs, rs)
        shared_nc[slots.long()] = torch.where(active, new_nc, nc)
        if (s + 1) % CHK == 0 or s == nsteps - 1:
            for i in range(len(impls)):
                dd = dict(pools[i], ring_start=shared_ring, num_committed=shared_nc)
                rel = state_rel(effective_state(dd, slots), S_ref.to(torch.float64))
                state_traj[i].append((s + 1, float(rel.max()), float(rel.mean())))
    torch.cuda.synchronize()
    print(f"[{mode}] stream loop {time.time()-tk:.1f}s", flush=True)
    assert (pos_all[-1] + adv_all[-1] == ntok).all()
    res = dict(mode=mode, nreq=N, tokens=ntok, steps=nsteps, ref_dtype=str(ref_dt),
               bf16_rounding_floor=floor.result(), impls={})
    for i, (name, _) in enumerate(impls):
        r = accs[i].result()
        fin = state_traj[i][-1]
        r["state_rel_max_final"], r["state_rel_mean_final"] = fin[1], fin[2]
        r["state_rel_max_over_time"] = max(x[1] for x in state_traj[i])
        r["state_traj"] = state_traj[i][::max(1, len(state_traj[i]) // 12)] + [fin]
        if i > 0:
            r["vs_base_out_max_abs"] = float(vs_base[i]["max_abs"])
            r["vs_base_out_row_rel_max"] = float(vs_base[i]["row"])
        ok = (r["row_max"] <= BUDGET["row_max"] and r["row_mean"] <= BUDGET["row_mean"]
              and r["state_rel_max_final"] <= BUDGET["state_max"]
              and r["state_rel_max_over_time"] <= BUDGET["state_max"])
        r["pass"] = bool(ok)
        res["impls"][name] = r
    return res


# ---------------------------------------------------------------- quick mode
def make_inputs(n, seed=0, flush_mode="mix"):
    """Copy of bench_verify.make_inputs."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    slots, tokens = n + 1, n * T
    qkvz = torch.randn(tokens, CONV + HV * V, device=DEV, generator=g).to(torch.bfloat16)
    ba = torch.randn(tokens, 2 * HV, device=DEV, generator=g).to(torch.bfloat16)
    b, a = ba.chunk(2, dim=-1)
    A_log = torch.rand(HV, device=DEV, generator=g) * 0.5
    dt_bias = torch.randn(HV, device=DEV, generator=g) * 0.1
    state = torch.randn(slots, HV, V, K, device=DEV, generator=g) * 0.05
    d_cache = torch.randn(slots, HV, R, V, device=DEV, generator=g) * 0.05
    kk = torch.randn(slots, H, R, K, device=DEV, generator=g)
    k_cache = kk / kk.norm(dim=-1, keepdim=True)
    g_cache = -torch.rand(slots, HV, R, device=DEV, generator=g).cumsum(-1) * 0.1
    ring_start = torch.randint(0, R, (slots,), device=DEV, generator=g, dtype=torch.int32)
    lo, hi = {"none": (0, B - T + 1), "all": (B - T + 1, B)}.get(flush_mode, (0, B))
    num_committed = torch.randint(lo, hi, (slots,), device=DEV, generator=g, dtype=torch.int32)
    slot_indices = torch.randperm(n, device=DEV, generator=g).to(torch.int32) + 1
    cu = torch.arange(0, tokens + 1, T, device=DEV, dtype=torch.int32)
    out = torch.empty(tokens, HV, V, device=DEV, dtype=torch.bfloat16)
    state, d_cache, k_cache = state.to(SD_), d_cache.to(RD_), k_cache.to(RD_)
    return dict(mixed_qkv=qkvz[:, :CONV], a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=state,
                d_cache=d_cache, k_cache=k_cache, g_cache=g_cache, ring_start=ring_start,
                num_committed=num_committed, slot_indices=slot_indices, cu_seqlens=cu, out=out)


MUT = ("out", "d_cache", "k_cache", "g_cache", "state")
QUICK_TOL = dict(out_row_l2=5e-3, other_rel=1e-4)


def run_quick(impls, n, seed):
    res = []
    ok_all = {name: True for name, _ in impls[1:]}
    for mode in ("mix", "none", "all"):
        inp = make_inputs(n, seed, mode)
        outs = []
        for name, mod in impls:
            c = dict(inp)
            for k in MUT:
                c[k] = inp[k].clone()
            call(mod, c)
            torch.cuda.synchronize()
            outs.append(c)
        for (name, _), c in zip(impls[1:], outs[1:]):
            row = dict(mode=mode, n=n, impl=name, tensors={})
            ok = True
            for k in MUT:
                x, y = outs[0][k].double(), c[k].double()
                dif = (x - y).abs()
                t = dict(max_abs=float(dif.max()), max_rel=float(dif.max() / (x.abs().max() + 1e-30)),
                         max_rel_elem=float((dif / (x.abs() + 1e-6)).max()),
                         bitexact=bool(torch.equal(outs[0][k], c[k])))
                if k == "out":
                    xr = x.reshape(-1, V)
                    t["row_l2_max"] = float(((x - y).reshape(-1, V).norm(dim=-1) / xr.norm(dim=-1).clamp_min(1e-30)).max())
                    ok &= t["row_l2_max"] <= QUICK_TOL["out_row_l2"]
                else:
                    ok &= t["max_rel"] <= QUICK_TOL["other_rel"]
                row["tensors"][k] = t
            row["pass"] = bool(ok)
            ok_all[name] &= ok
            res.append(row)
            print(f"[quick {mode} N={n}] {name} vs base: " + "; ".join(
                f"{k}: abs={v['max_abs']:.3g} rel={v['max_rel']:.3g}{' (=)' if v['bitexact'] else ''}"
                for k, v in row["tensors"].items()) + f" -> {'PASS' if ok else 'FAIL'}", flush=True)
    for name, ok in ok_all.items():
        print(f"QUICK {'PASS' if ok else 'FAIL'}: {name}", flush=True)
    return dict(quick=res, tol=QUICK_TOL, verdict=ok_all)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", action="append", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--nreq", type=int, default=32)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--data", default="random,realistic")
    ap.add_argument("--ref-dtype", default="float64", choices=["float32", "float64"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json")
    args = ap.parse_args()
    impls = []
    for s in args.impl:
        name, path = s.split("=", 1)
        impls.append((name, load(path, "acc_impl_" + name)))
    t0 = time.time()
    if args.quick:
        out = run_quick(impls, args.n, args.seed)
    else:
        ref_dt = getattr(torch, args.ref_dtype)
        out = dict(runs=[], budget=BUDGET, verdict={})
        for mode in args.data.split(","):
            r = run_stream(impls, mode, args.nreq, args.tokens, args.seed, ref_dt)
            out["runs"].append(r)
            fl = r["bf16_rounding_floor"]
            print(f"[{mode}] bf16 rounding floor: row max {fl['row_max']:.3e} mean {fl['row_mean']:.3e} "
                  f"elem max {fl['elem_max']:.3e}", flush=True)
            for name, m in r["impls"].items():
                print(f"[{mode}] {name}: row_l2 max {m['row_max']:.3e} mean {m['row_mean']:.3e} | elem max "
                      f"{m['elem_max']:.3e} mean {m['elem_mean']:.3e} | state rel final max "
                      f"{m['state_rel_max_final']:.3e} mean {m['state_rel_mean_final']:.3e} "
                      f"(max over time {m['state_rel_max_over_time']:.3e})"
                      + (f" | vs base out max_abs {m['vs_base_out_max_abs']:.3e}" if 'vs_base_out_max_abs' in m else "")
                      + f" -> {'PASS' if m['pass'] else 'FAIL'}", flush=True)
        for name, _ in impls:
            out["verdict"][name] = all(r["impls"][name]["pass"] for r in out["runs"])
            print(f"ACC {'PASS' if out['verdict'][name] else 'FAIL'}: {name}", flush=True)
    out["harness_seconds"] = time.time() - t0
    print(f"harness runtime {out['harness_seconds']:.1f}s", flush=True)
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
