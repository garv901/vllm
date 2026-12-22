"""Kernel and memory figures from data/kernels.json. No GPU needed. Arm P = the baseline."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "..", "data", "kernels.json")))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b5b5b5"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
})
kfmt = FuncFormatter(lambda x, _: (f"{x/1000:g}k" if x >= 1000 else f"{x:.0f}"))


def note(fig, text):
    fig.text(0.01, 0.01, text, fontsize=7.5, color=INK2, ha="left", va="bottom")


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200)
    plt.close(fig)
    print("wrote", name)


def fig_pareto():
    P = D["pareto"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, title, color in ((axes[0], "agentic_v31", "AgentX (agentic coding)", ORANGE),
                                  (axes[1], "sharegpt_v31", "ShareGPT (short-context chat)", BLUE)):
        pts = P[key]
        x = [p["tok_s_user_p50"] for p in pts]
        y = [p["tok_s_gpu"] for p in pts]
        ax.plot(x, y, "-o", color=color, lw=2, ms=6, mec="white", mew=1.5)
        for p in pts:
            ax.annotate(f"c{p['conc']}", (p["tok_s_user_p50"], p["tok_s_gpu"]), textcoords="offset points",
                        xytext={512: (8, -6), 1024: (8, -4), 2048: (8, 5)}.get(p["conc"], (6, 4)), fontsize=8.5, color=INK2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("tok/s/user (p50)  →  interactivity")
        ax.set_ylabel("tok/s/GPU  →  throughput")
        ax.yaxis.set_major_formatter(kfmt)
        ax.set_ylim(0, 1.1 * max(y))
    note(fig, "v3.1 flags, 1x B200. AgentX: 2 reps/point. "
              "ShareGPT: 1 rep/point, c1024+ at gpu-mem-util 0.90.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "kernel_01_pareto_v31.png")


def fig_knee():
    pts = [p for p in D["pareto"]["sharegpt_v31"] if p["conc"] >= 128]
    labels = [f"c{p['conc']}" for p in pts]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    hl = [BLUE if p["conc"] == 512 else MUTED for p in pts]
    axes[0].bar(labels, [p["ttft_p50_ms"] for p in pts], color=hl, width=0.6)
    axes[0].set_yscale("log"); axes[0].set_title("TTFT p50 (ms, log)", loc="left")
    axes[1].bar(labels, [100 * p["kv_max"] for p in pts], color=hl, width=0.6)
    axes[1].set_title("KV cache used (max %)", loc="left"); axes[1].set_ylim(0, 105)
    axes[2].bar(labels, [p["waiting_mean"] for p in pts], color=hl, width=0.6)
    axes[2].set_title("waiting requests (mean)", loc="left")
    for ax in axes:
        ax.grid(axis="x", visible=False)
        for i, b in enumerate(ax.patches):
            v = b.get_height()
            ax.annotate(f"{v:,.0f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=8.5,
                        color=INK, xytext=(0, 2), textcoords="offset points")
    note(fig, "ShareGPT, plain v3.1 (cfg P), 1 rep per cell. c1024/c2048 ran at --gpu-memory-utilization 0.90 "
              "(OOM workaround).")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "kernel_02_c512_knee.png")


def fig_memory():
    m = D["memory_model"]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(m["ctx"], m["kv_mb"], "-", color=ORANGE, lw=2.2, label="attention KV (grows with tokens)")
    ax.axhline(m["gdn_per_req_mb"], color=BLUE, lw=2.2, label=f"GDN state per request ≈ {m['gdn_per_req_mb']:.0f} MB (measured)")
    ax.axhline(m["gdn_page_mb"], color=BLUE, lw=1.4, ls="--", label=f"one GDN page = {m['gdn_page_mb']} MB")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("tokens in the request (log)"); ax.set_ylabel("HBM per request, MB (log)")
    for x, lab in ((807, "ShareGPT p50\n807 tok"), (63482, "AgentX p50\n63k tok")):
        ax.axvline(x, color=INK2, lw=1, ls=":")
        ax.text(x * 1.08, 1.5, lab, fontsize=9, color=INK2)
    xc = m["crossover_measured_tokens"]
    ax.plot([xc], [m["gdn_per_req_mb"]], "o", color=INK, ms=6)
    ax.annotate(f"crossover ≈ {xc/1000:.0f}k tokens", (xc, m["gdn_per_req_mb"]), xytext=(-150, 25),
                textcoords="offset points", fontsize=9.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2))
    ax.xaxis.set_major_formatter(kfmt)
    ax.set_ylim(1, 3000)
    ax.legend(loc="upper left", fontsize=9)
    note(fig, f"KV ≈ {m['kv_bytes_per_token']/1e3:.1f} KB/token (148.45 GiB / 18.60M tok); GDN ≈ 157 MB/req measured "
              "minus ~18 MB KV. fp32 state.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "kernel_03_memory_crossover.png")


def fig_top_kernels():
    top = D["top_kernels_chat512"]["top"][::-1]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    colors = [ORANGE if "ReplaySSM" in t["k"] else MUTED for t in top]
    ax.barh([t["k"] for t in top], [t["pct"] for t in top], color=colors, height=0.62)
    for i, t in enumerate(top):
        ax.text(t["pct"] + 0.3, i, f"{t['pct']:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_xlabel("share of GPU kernel time (%)"); ax.grid(axis="y", visible=False)
    note(fig, "nsys: chat 1024/1024, c512 (~510 running), pinned vLLM, v3.0 flags.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "kernel_04_top_kernels_chat512.png")


def fig_lengths():
    L = D["sharegpt_lengths"]
    e, h = L["edges"], L["hist"]
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    ax.bar(e[:-1], h, width=92, align="edge", color=BLUE)
    for x, lab, c in ((2688, "2688-token block (fp32 state)\n0.06% of requests reach it", INK),
                      (1408, "1408 (fp16 state)\n21% reach it", INK2)):
        ax.axvline(x, color=c, lw=1.6, ls="--")
        ax.text(x + 30, max(h) * 0.72, lab, fontsize=9, color=c)
    ax.set_xlabel("prompt + completion tokens per request"); ax.set_ylabel("requests")
    ax.grid(axis="x", visible=False)
    note(fig, f"ShareGPT c512, plain v3.1, {L['n']} requests: mean {L['mean']:.0f}, p50 {L['p50']}, p99 {L['p99']}, "
              f"max {L['max']}.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "kernel_05_sharegpt_lengths.png")


def fig_microbench():
    mb = D["materialize_microbench"]
    i = mb["N"].index(512)
    cats = ["0% active\n(typical step)", "5% active", "100% active\n(worst case)"]
    old = [mb["materialize"][k][i][0] for k in ("0", "5", "100")]
    new = [mb["materialize"][k][i][1] for k in ("0", "5", "100")]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    xs = range(len(cats)); w = 0.36
    ax.bar([x - w / 2 for x in xs], old, w, color=ORANGE, label="before: grid N×30×64")
    ax.bar([x + w / 2 for x in xs], new, w, color=BLUE, label="after: grid min(N,4)×30×64")
    for x, o, n in zip(xs, old, new):
        ax.text(x - w / 2, o * 1.08, f"{o:,}", ha="center", fontsize=9, color=INK)
        ax.text(x + w / 2, n * 1.08, f"{n:,}", ha="center", fontsize=9, color=INK)
    ax.set_yscale("log"); ax.set_ylim(10, 40000)
    ax.set_xticks(list(xs)); ax.set_xticklabels(cats)
    ax.set_ylabel("µs per step (log)"); ax.legend(loc="upper left", fontsize=9); ax.grid(axis="x", visible=False)
    note(fig, "materialize kernel, N=512 requests, 30 layers, CUDA graph; old kernel loaded from the pin.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "kernel_06_materialize_microbench.png")


def fig_roofline():
    V = D["verify"]
    lad = [x for x in V["ladder"] if x["name"] in ("Triton fp32 (shipped)", "CUDA v4 fp32", "CUDA v5 fp16")]
    floors = [V["floor_fp32_us_7tbs"], V["floor_fp32_us_7tbs"], V["floor_fp16_us_7tbs"]]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    xs = range(len(lad)); w = 0.36
    ax.bar([x - w / 2 for x in xs], [x["us"] for x in lad], w, color=ORANGE, label="measured µs / launch")
    ax.bar([x + w / 2 for x in xs], floors, w, color=MUTED, label="byte floor at 7 TB/s")
    for x, a, b, l in zip(xs, [x["us"] for x in lad], floors, lad):
        ax.text(x - w / 2, a + 8, f"{a:.0f}", ha="center", fontsize=9.5, color=INK)
        ax.text(x + w / 2, b + 8, f"{b}", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{l['name']}\n{l['bytes_gb']} GB → {l['bytes_gb']/l['us']*1e3:.1f} TB/s" for l in lad], fontsize=9.5)
    ax.set_ylim(0, 620); ax.set_ylabel("µs per launch (N=512)"); ax.legend(fontsize=9); ax.grid(axis="x", visible=False)
    note(fig, "bench_verify byte model; kernel times from data/kernels.json.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "kernel_07_verify_roofline.png")


def fig_pm():
    pm = D["pm_timeline"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for lab, c, name in (("triton", ORANGE, "Triton fp32 (559 µs under ncu)"), ("v5", BLUE, "CUDA v5 fp16 (214 µs under ncu)")):
        ax.plot(pm[lab]["t_us"], pm[lab]["dram_pct"], color=c, lw=1.6,
                label=f"{name}: mean {pm[lab]['mean_active']:.0f}% while running")
    ax.set_ylim(0, 100); ax.set_xlabel("time inside one launch (µs)"); ax.set_ylabel("DRAM throughput, % of peak")
    ax.legend(loc="upper right", fontsize=9)
    note(fig, "ncu PM sampling (~1 µs), N=512 mix. "
              "No PM timeline was captured for v4.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "kernel_08_verify_pm_timeline.png")


def fig_ladder():
    lad = D["verify"]["ladder"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = [x["name"] for x in lad][::-1]
    us = [x["us"] for x in lad][::-1]
    colors = [BLUE if "CUDA" in n else ORANGE for n in names]
    ax.barh(names, us, color=colors, height=0.6)
    for i, u in enumerate(us):
        ax.text(u + 6, i, f"{u:.0f} µs  ({548/u:.2f}×)", va="center", fontsize=9, color=INK)
    ax.axvline(206, color=INK2, ls="--", lw=1); ax.text(208, 4.35, "fp32 floor", fontsize=8.5, color=INK2)
    ax.axvline(107, color=INK2, ls=":", lw=1); ax.text(109, 4.35, "fp16 floor", fontsize=8.5, color=INK2)
    ax.set_xlim(0, 680); ax.set_xlabel("µs per launch, N=512 mix (lower is better)"); ax.grid(axis="y", visible=False)
    note(fig, "Each kernel was compared with the shipped Triton kernel in the same job.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "kernel_09_verify_ladder.png")


def fig_ncu():
    n = D["verify"]["ncu"]
    names = list(n.keys())
    short = ["Triton fp32", "CUDA v4", "CUDA v5*"]
    metrics = [("dram_pct", "DRAM % of peak"), ("warps_sm", "active warps / SM"),
               ("regs", "registers / thread"), ("inst_m", "instructions (M)")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
    for ax, (k, t) in zip(axes, metrics):
        vals = [n[x][k] for x in names]
        ax.bar(short, vals, color=[ORANGE, BLUE, AQUA], width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_title(t, loc="left", fontsize=10.5); ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=8.5)
    note(fig, "ncu --set full, N=512 mix (*v5 first build, before FOLDH/XSW).")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "kernel_10_ncu_compare.png")


if __name__ == "__main__":
    fig_pareto(); fig_knee(); fig_memory(); fig_top_kernels(); fig_lengths()
    fig_microbench(); fig_roofline(); fig_pm(); fig_ladder(); fig_ncu()
