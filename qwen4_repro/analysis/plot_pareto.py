"""Before/after Pareto figures (ShareGPT and agentic) from data/. No GPU needed. Baseline "v3.1" = arm P."""
import csv, math, os
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = H + "/figures"; os.makedirs(OUT, exist_ok=True)
INK, SUB, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 13, "svg.fonttype": "none"})

def sharegpt(user="tok_s_user_mean"):
    d = defaultdict(dict)
    for r in csv.DictReader(open(H + "/data/sharegpt_agg.csv")):
        c = int(r["conc"])
        if c <= 1024:  # c2048 = c1024 + queueing (max-num-seqs 1024)
            d[r["cfg"]][c] = (float(r[user]), float(r["tok_s_gpu_mean"]))
    return d

def agentic():
    acc = defaultdict(list)
    for r in csv.DictReader(open(H + "/data/agentic_rows.csv")):
        if int(r["errors"]) == 0:
            acc[r["cfg"], int(r["conc"])].append((float(r["tok_s_user_p50"]), float(r["tok_s_gpu"])))
    d = defaultdict(dict)
    for (cfg, c), v in acc.items():
        d[cfg][c] = tuple(sum(x) / len(x) for x in zip(*v))
    # c1-c32 were not re-run for v3.1 in this period: take the original v3.1 sweep (same build and flags)
    for r in csv.DictReader(open(H + "/data/agentic_v31_agg.csv")):
        if int(r["conc"]) <= 32: d["P"][int(r["conc"])] = (float(r["tok_s_user_p50_mean"]), float(r["tok_s_gpu_mean"]))
    return d

def canvas(title, sub, foot, xlabel):
    fig, ax = plt.subplots(figsize=(11, 6.6))
    fig.subplots_adjust(left=.085, right=.97, top=.84, bottom=.175)
    fig.text(.02, .945, title, fontsize=19, color=INK, weight="bold")
    fig.text(.02, .895, sub, fontsize=12.5, color=SUB)
    fig.text(.02, .02, foot, fontsize=9.5, color=SUB, linespacing=1.4)
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
    for k, s in ax.spines.items(): s.set_visible(k == "bottom"); s.set_color("#bbbbbb")
    ax.tick_params(colors=SUB, length=0)
    ax.set_xlabel(xlabel, color=SUB); ax.set_ylabel("Output tokens/s per GPU", color=SUB)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v/1000:g}K"))
    return fig, ax

def curve(ax, pts, col, lab, hollow=()):
    cs = [c for c in sorted(pts) if c not in hollow]
    ax.plot([pts[c][0] for c in cs], [pts[c][1] for c in cs], color=col, lw=2.4, marker="o", ms=9, mec="white", mew=1.6, label=lab, zorder=3)
    for c in hollow: ax.plot(*pts[c], "o", ms=9, mfc="white", mec=col, mew=2, zorder=3)

def tag(ax, pts, off, cs=None, **k):
    for c in cs or pts:
        dx, dy = off.get(c, off[None])
        ax.annotate(f"c{c}", pts[c], xytext=(dx, dy), textcoords="offset points", fontsize=10.5, color=SUB, ha="center", va="center", **k)

def arrow(ax, a, b):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, shrinkA=8, shrinkB=8), zorder=4)

def save(fig, n):
    for e in ("png", "svg"): fig.savefig(f"{OUT}/{n}.{e}", dpi=200, facecolor="white")
    plt.close(fig)

def xlog(ax, t, lo, hi):
    ax.set_xscale("log"); ax.set_xlim(lo, hi); ax.set_xticks(t); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))

def at_user(pts, x):
    """tok/s/GPU at a given tok/s/user, log-log interpolation between neighbouring points."""
    s = sorted(pts.values())
    for (x0, y0), (x1, y1) in zip(s, s[1:]):
        if x0 <= x <= x1:
            t = math.log(x / x0) / math.log(x1 / x0); return math.exp(math.log(y0) + t * math.log(y1 / y0))

S, A = sharegpt(), agentic()
P, B, V = S["P"], S["BC1"], S["V5C1"]
pct = lambda a, b: f"+{(b / a - 1) * 100:.0f}%"
SUBT = "Qwen4-35B-A3B NVFP4, ShareGPT, 1x B200. Each point is one concurrency level (c = concurrent requests)."
XS = "Output tokens/s per user (mean, log scale)"
FOOT = ("One run per point, except two at c512 for the kernel + host line; about ±10% between jobs. c1024 used 0.90 GPU memory utilization.\n"
        "c2048 left out: the server caps at 1,024 running requests, so it only adds queueing.")

# 1. hero
fig, ax = canvas("Kernel and host fixes move the whole loaded frontier, not just c512", SUBT, FOOT, XS)
curve(ax, P, BLUE, "v3.1 baseline"); curve(ax, V, ORANGE, "v3.1 + kernel fixes + host fix")
xlog(ax, [25, 50, 100, 200, 400], 20, 760); ax.set_ylim(0, 30000)
tag(ax, V, {None: (15, 13), 1024: (0, 16), 512: (0, 16)}); tag(ax, P, {None: (-15, -13), 1024: (0, -16), 512: (0, -17)}, cs=[16, 64, 128, 256, 512, 1024])
arrow(ax, P[512], V[512])
ax.annotate(f"c512: {pct(P[512][1], V[512][1])} tokens/s per GPU\nand {pct(P[512][0], V[512][0])} tokens/s per user", V[512], xytext=(48, 18), textcoords="offset points", fontsize=13, color=INK, weight="bold", va="center")
ax.legend(frameon=False, loc="lower left", labelcolor=INK); save(fig, "pareto_1_sharegpt_before_after")

# 2. build-up
fig, ax = canvas("Each layer of fixes pushes the ShareGPT frontier out", SUBT, FOOT + " The middle line combines two changes, so it does not isolate either.", XS)
curve(ax, P, BLUE, "v3.1 baseline"); curve(ax, B, AQUA, "+ empty-grid kernel fix + host fix"); curve(ax, V, ORANGE, "+ fp16 state cache + rebuilt CUDA verify kernel")
xlog(ax, [25, 50, 100, 200, 400], 20, 760); ax.set_ylim(0, 30000)
tag(ax, V, {None: (15, 13), 1024: (0, 16), 512: (0, 16)})
for pts, off in ((P, (0, -17)), (B, (0, -17)), (V, (12, 17))):
    if pts is not V: ax.annotate(f"{pts[512][1]/1000:.1f}K", pts[512], xytext=off, textcoords="offset points", ha="center", va="center", fontsize=11.5, color=INK, weight="bold")
ax.annotate(f"c512: 16.7K → 20.1K → {V[512][1]/1000:.1f}K\ntokens/s per GPU ({pct(P[512][1], V[512][1])} in total)", V[512], xytext=(48, 18), textcoords="offset points", fontsize=13, color=INK, weight="bold", va="center")
ax.legend(frameon=False, loc="lower left", labelcolor=INK); save(fig, "pareto_2_sharegpt_build_up")

# 3. agentic
AP, AV = A["P"], A["V5C1F"]  # V5C1F = V5C1 + stale-tracker crash fix
fig, ax = canvas("On the agentic trace, the gain is smaller and appears only under load",
    "Qwen4-35B-A3B NVFP4, agentic coding trace, 1x B200. Hollow = c192, past the cache collapse and off the frontier.",
    "Mean of two 300 s runs per point (four for v3.1 at c128). v3.1 at c1-c32 is from the original v3.1 sweep; c64-c192 is from later control runs.\n"
    "The fixed build includes the ReplaySSM ring-tracker fix. All of its runs finished with zero errors.",
    "Output tokens/s per user (median)")
curve(ax, AP, BLUE, "v3.1 baseline", (192,)); curve(ax, AV, ORANGE, "v3.1 + kernel fixes + host fix", (192,))
ax.set_xlim(0, 650); ax.set_ylim(0, 4200)
tag(ax, AV, {None: (15, 13), 192: (0, 17), 128: (0, 17), 1: (30, 13), 4: (4, 17)}); tag(ax, AP, {None: (-14, -14), 192: (0, -17)}, cs=[16, 32, 64, 128, 192])
arrow(ax, AP[128], AV[128])
ax.annotate(f"c128: {pct(AP[128][1], AV[128][1])} tokens/s per GPU\nand {pct(AP[128][0], AV[128][0])} tokens/s per user", AV[128], xytext=(26, 6), textcoords="offset points", fontsize=13, color=INK, weight="bold", va="center")
ax.legend(frameon=False, loc="upper right", labelcolor=INK); save(fig, "pareto_3_agentic_before_after")

# 4. both traces side by side, same x metric (median) and same x-axis
SM = sharegpt("tok_s_user_p50_mean"); SP, SV = SM["P"], SM["V5C1"]
fig, axs = plt.subplots(1, 2, figsize=(15, 6.8))
fig.subplots_adjust(left=.06, right=.985, top=.76, bottom=.185, wspace=.15)
fig.text(.015, .945, "Kernel and host fixes push out both frontiers, ShareGPT far more than AgentX", fontsize=20, color=INK, weight="bold")
fig.text(.015, .9, "Qwen4-35B-A3B NVFP4, 1x B200. Each point is one concurrency level (c = concurrent requests). The two y-axes have different scales.", fontsize=12.5, color=SUB)
fig.text(.015, .02, "ShareGPT: one run per point, two at c512 for the fixed build; c1024 used 0.90 GPU memory utilization. AgentX: mean of two 300 s runs per point (four for v3.1 at c128).\n"
    "AgentX v3.1 at c1-c32 is from the original v3.1 sweep; the AgentX fixed build includes the ReplaySSM ring-tracker fix. Hollow = c192, past the cache collapse and off the frontier.", fontsize=9.5, color=SUB, linespacing=1.4)
for ax, base, fix, hol, top, hi, name, tb, tf in (
    (axs[0], SP, SV, (), 30000, 512, "ShareGPT: short-context, high-concurrency chat", [16, 64, 128, 256, 512, 1024], {None: (15, 13), 1024: (0, 16), 512: (0, 16)}),
    (axs[1], AP, AV, (192,), 4200, 128, "AgentX: agentic coding trace", [16, 32, 64, 128, 192], {None: (15, 13), 192: (0, 17), 128: (0, 17), 4: (12, 17), 1: (24, 7)})):
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=SUB, length=0)
    for k, s_ in ax.spines.items(): s_.set_visible(k == "bottom"); s_.set_color("#bbbbbb")
    curve(ax, base, BLUE, "v3.1 baseline", hol); curve(ax, fix, ORANGE, "v3.1 + kernel fixes + host fix", hol)
    xlog(ax, [25, 50, 100, 200, 400], 15, 760); ax.set_ylim(0, top)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v/1000:g}K"))
    tag(ax, fix, tf); tag(ax, base, {None: (-15, -13), 1024: (0, -16), 512: (0, -17), 192: (0, -17)}, cs=tb)
    arrow(ax, base[hi], fix[hi])
    ax.annotate(f"c{hi}: {pct(base[hi][1], fix[hi][1])} per GPU\nand {pct(base[hi][0], fix[hi][0])} per user", fix[hi], xytext=(36, 14), textcoords="offset points", fontsize=13, color=INK, weight="bold", va="center")
    ax.set_title(name, loc="left", fontsize=14, color=INK, pad=12); ax.set_xlabel("Output tokens/s per user (median, log scale)", color=SUB)
axs[0].set_ylabel("Output tokens/s per GPU", color=SUB)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(.008, .885), labelcolor=INK)
save(fig, "pareto_4_both_traces_before_after")
for x in (25, 50, 75, 100, 150, 200, 300):
    print("same user speed", x, *[(n, round(at_user(b, x) or 0), round(at_user(f, x) or 0)) for n, b, f in (("ShareGPT", SP, SV), ("AgentX", {c: v for c, v in AP.items() if c != 192}, {c: v for c, v in AV.items() if c != 192}))])
print("ShareGPT median c512", SP[512], SV[512])

for x in (30, 40, 50, 75, 100, 150, 200): print("ShareGPT at", x, "tok/s/user:", round(at_user(P, x)), round(at_user(V, x)), pct(at_user(P, x), at_user(V, x)))
print("c512", P[512], V[512]); print("agentic", {c: (AP.get(c), AV.get(c)) for c in sorted(AV)})
