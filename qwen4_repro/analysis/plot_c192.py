"""Prefix-cache collapse and cache-policy figures from data/. No GPU needed. P1 = protected contexts, CA = cache-aware admission."""
import json, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = H + "/data/"; DECK = False; OUT = H + "/figures/"; os.makedirs(OUT, exist_ok=True)
INK, SUB, GRID, GREY = "#191919", "#666666", "#e4e4e4", "#b8b8b8"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # baseline (LRU), P1CA, P1 alone: same meaning in every figure
plt.rcParams.update({"font.size": 13, "svg.fonttype": "none"})
AN = 10.5 if DECK else 13  # annotation size
K = FuncFormatter(lambda v, _: "0" if v == 0 else f"{v/1000:g}K")
v31 = pd.read_csv(T + "agentic_v31_agg.csv").query("cfg=='v3.1' and shape=='agentic'").set_index("conc")
pol = pd.read_csv(T + "policy_steady.csv"); cay = pol[pol.host == "node"].groupby(["arm", "conc"]).mean(numeric_only=True)
rep = {k: json.load(open(T + f"session_replay_{k[3:]}.json")) for k in ("R0_c128", "R1_c192")}
MODEL = "Qwen4-35B-A3B NVFP4, agentic coding trace (AgentX), 1x B200. "

def canvas(title, sub, foot, n=1, size=(11, 6.6), wspace=.3, **k):
    if DECK: size = (12.1, 3.7) if n > 1 else (7.6, 4.75)
    fig, ax = plt.subplots(1, n, figsize=size, **k); fig.subplots_adjust(left=.085, right=.97, top=.8 if n > 1 else .84, bottom=.175, wspace=wspace)
    if DECK: fig.subplots_adjust(left=.03 if n == 3 else .06 if n == 2 else .12, top=.86 if n > 1 else .97, bottom=.17 if n > 1 else .15); title = sub = foot = ""
    fig.text(.02, .945, title, fontsize=19, color=INK, weight="bold"); fig.text(.02, .9, sub, fontsize=12, color=SUB); fig.text(.02, .02, foot, fontsize=9.5, color=SUB, linespacing=1.4)
    for a in np.atleast_1d(ax):
        a.grid(color=GRID, lw=.8, axis="both" if n == 1 else "y"); a.set_axisbelow(True); a.tick_params(colors=SUB, length=0)
        for s, sp in a.spines.items(): sp.set_visible(s == "bottom"); sp.set_color("#bbbbbb")
    return fig, ax
def save(fig, n):
    for e in ("png",) if DECK else ("png", "svg"): fig.savefig(OUT + n + "." + e, dpi=200, facecolor="white")
    plt.close(fig)
def pts(ax, x, y, col, lab=None, hollow=(), line=True):
    f = [i for i, h in enumerate(hollow) if not h] if len(hollow) else range(len(x))
    if line: ax.plot([x[i] for i in f], [y[i] for i in f], color=col, lw=2.4, zorder=3)
    ax.plot([x[i] for i in f], [y[i] for i in f], "o", ms=9, color=col, mec="white", mew=1.6, label=lab, zorder=4)
    for i, h in enumerate(hollow):
        if h: ax.plot(x[i], y[i], "o", ms=9, mfc="white", mec=col, mew=2, zorder=4)
def tag(ax, s, x, y, dx=0, dy=14, **k): ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points", ha=k.pop("ha", "center"), va="center", **{**dict(fontsize=11, color=SUB), **k})
def bars(ax, lab, val, col, fmt, title, w=.55):
    ax.bar(range(len(val)), val, w, color=col, zorder=3); ax.set_xticks(range(len(val)), lab); ax.set_title(title, loc="left", fontsize=13, color=INK, pad=12); ax.set_ylim(0, max(val) * 1.15); ax.set_yticks([])
    for i, v in enumerate(val): ax.annotate(fmt(v), (i, v), xytext=(0, 9), textcoords="offset points", ha="center", va="center", fontsize=13, color=INK, weight="bold")

# 1. where the story starts
fig, ax = canvas("Past c128 the baseline falls off its own frontier", MODEL + "v3.1 baseline. Hollow = worse than c128 on both axes.", "Mean of two 300 s runs per point. The 300 s window includes the start-up burst, so steady-state c192 is worse than shown here (see c192_10).")
x, y = v31.tok_s_user_p50_mean, v31.tok_s_gpu_mean; pts(ax, list(x), list(y), BLUE, hollow=[c > 128 for c in v31.index])
for c in v31.index: tag(ax, f"c{c}", x[c], y[c], *{192: (22, 0), 256: (22, 0), 1: (0, 15), 4: (0, 15)}.get(c, (16, 12)))
ax.annotate("", (x[192], y[192]), (x[128], y[128]), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, shrinkA=8, shrinkB=8), zorder=5)
ax.annotate(f"c128 → c192: 1.5x the sessions,\n{y[192]/y[128]-1:.0%} tokens/s per GPU and\n{x[192]/x[128]-1:.0%} tokens/s per user".replace("-", "−"), (x[192], 1000 if DECK else 1650), xytext=(62, 0), textcoords="offset points", fontsize=AN, weight="bold", color=INK, va="center")
ax.set_xlim(0, 650); ax.set_ylim(0, 3700); ax.yaxis.set_major_formatter(K); ax.set_xlabel("Output tokens/s per user (median)", color=SUB); ax.set_ylabel("Output tokens/s per GPU", color=SUB); save(fig, "c192_01_c192_off_the_frontier")

# 2. three cheap metrics
fig, axs = canvas("Three metrics every run already reports point at the prefix cache", MODEL + "v3.1 baseline, by number of concurrent sessions.", "Mean of two 300 s runs per point. TTFT = time to first token, TPOT = time per output token; both medians.", 3, (15, 6.2), .22)
cs = [32, 64, 128, 192, 256]
for a, k, f, t, d in ((axs[0], "prefix_hit_mean", lambda v: f"{v:.2f}", "1. Prefix-cache hit rate collapses", 1), (axs[1], "ttft_p50_mean", lambda v: f"{v/1e3:.1f} s" if v < 1e4 else f"{v/1e3:.0f} s", "2. TTFT climbs from 0.4 s to 99 s", 1000), (axs[2], "tpot_p50_mean", lambda v: f"{v:.0f} ms", "3. TPOT jumps, then stays flat", 1)):
    v = [v31[k][c] for c in cs]; pts(a, range(5), v, BLUE); a.set_xticks(range(5), [f"c{c}" for c in cs]); a.set_title(t, loc="left", fontsize=13.5, color=INK, pad=14); a.set_ylim(0, max(v) * 1.18); a.set_xlim(-.4, 4.5); a.set_yticks([])
    for i, q in enumerate(v): tag(a, f(q), i, q, (24 if v[0] > v[-1] else -22) if i in (3,) or (i == 2 and v[-1] > v[0] and v[2] > .05 * max(v)) else 0, 8 if i == 3 else 16, color=INK, weight="bold" if i > 1 else "normal")
save(fig, "c192_02_three_cheap_metrics")

# 3. prediction test: shrink c128's cache
I = {k: dict(hit=v["hit"], wait=v["wait_p50_s"], pf=v["prefill_step_share"]) for k, v in json.load(open(T + "half_cache_test.json")).items()}
lab = ["c128\nfull cache", "c128\nhalf the cache", "c192\nfull cache"]; col = [BLUE, BLUE, BLUE]
fig, axs = canvas("Prediction holds: halve the cache and c128 collapses just like c192", MODEL + "Same server and flags; only the block pool changes (7,865 vs 4,000 blocks).", "Instrumented 600 s runs on a cloud-VM B200, one per bar group, steady state (after 300 s). The prediction was written down before the half-cache run.", 3, (15, 6.2), .18)
bars(axs[0], lab, [v["hit"] for v in I.values()], col, lambda v: f"{v:.2f}", "Prefix-cache hit rate"); bars(axs[1], lab, [v["wait"] for v in I.values()], col, lambda v: f"{v:.1f} s" if v < 1 else f"{v:.0f} s", "Median wait in the queue"); bars(axs[2], lab, [v["pf"] for v in I.values()], col, lambda v: f"{v:.0%}", "Share of engine steps that contain prefill")
save(fig, "c192_03_prediction_half_cache")

# 4. one context's life at c192
r = rep["R1_c192"]; fig, ax = canvas("At c192 the next turn is scheduled after its GDN state is gone", MODEL + "Dot = median, bar = middle 50%. Baseline (LRU).", f"One instrumented cloud-VM run. State and KV: {sum(r['order'].values())} contexts; the state went first in all of them. Next turn: {sum(v['turns'] for v in r['scenarios'].values())} returning turns.\nOn the on-prem node, waits were longer (93-98 s and up), so the KV was probably often gone as well.")
rows = [("GDN state released", r["state_freed_q"], GREY), ("Next turn arrives", r["gap_q10_25_50_75_90"], GREY), ("GDN state evicted", r["state_evicted_q"], ORANGE), ("Next turn scheduled", r["away_q10_25_50_75_90"], INK), ("Attention KV evicted", r["kv_evicted_q"], BLUE)]
for i, (n, q, c) in enumerate(rows):
    ax.plot([q[1], min(q[3], 200)], [-i, -i], color=c, lw=7, alpha=.35, solid_capstyle="round", zorder=3); ax.plot(q[2], -i, "o", ms=12, color=c, mec="white", mew=1.6, zorder=4)
    tag(ax, f"{q[2]:.0f} s".replace("-", "−"), q[2], -i, 14 if 0 < q[2] < 10 else 0, 19, fontsize=13, color=INK, weight="bold")
    if q[3] > 200: tag(ax, "→", 200, -i, 10, 0, fontsize=15)
ax.axvline(0, color=SUB, lw=1.2); tag(ax, "turn finishes", 0, .62, 5, 0, ha="left"); ax.set_yticks([-i for i in range(5)], [a for a, *_ in rows], color=INK); ax.grid(axis="y", visible=False); ax.set_ylim(-4.5, .8); ax.set_xlim(-60, 208); ax.set_xlabel("Seconds after the session's previous turn finished", color=SUB); fig.subplots_adjust(left=.27 if DECK else .2, bottom=.15 if DECK else .19); save(fig, "c192_04_life_of_one_context")

# 5. where the tokens are lost
s = r["scenarios"]; L = [("Usable on arrival; GDN state evicted\nwhile waiting, KV still there", "usable at arrival -> KV left, state gone"), ("Gone before the turn arrived\n(long pause)", "NOT usable at arrival -> KV gone too"), ("Usable on arrival; both evicted\nwhile waiting", "usable at arrival -> KV gone too"), ("State already gone on arrival,\nKV still there", "NOT usable at arrival -> KV left, state gone"), ("Mostly or fully reused", "ok")]
v = [s[k]["lost_share"] for _, k in L]; q = v[0] + v[2]
fig, ax = canvas(f"{q:.0%} of lost tokens were still usable when the turn arrived", "AgentX, 1x B200, c192 baseline, steady state. Lost = processed in an earlier turn, then processed again.", f"One instrumented cloud-VM run, {sum(k['turns'] for k in s.values())} returning turns. Shares add up to 100% of lost tokens. The split between the two waiting cases varies by run: in later on-prem runs\nmissing state alone was only 3-7% of lost tokens, probably because longer waits let the KV go too.")
ax.barh(range(5), v, .55, color=[ORANGE, GREY, ORANGE, GREY, GREY], zorder=3); ax.set_yticks(range(5), [a for a, _ in L], color=INK, fontsize=12); ax.invert_yaxis(); ax.set_xticks([]); ax.grid(False); ax.set_xlim(0, .8)
for i, w in enumerate(v): tag(ax, f"{w:.0%}", w, i, 8, 0, ha="left", fontsize=13, color=INK, weight="bold")
ax.plot([], [], "s", ms=11, color=ORANGE, label="lost while waiting in the queue"); ax.plot([], [], "s", ms=11, color=GREY, label="other"); ax.legend(frameon=False, loc="lower right", labelcolor=INK); fig.subplots_adjust(left=.42 if DECK else .32, bottom=.05 if DECK else .15); save(fig, "c192_05_where_tokens_are_lost")

# 6. the loop over time
fig, axs = canvas("c128 clears its start-up queue; c192 never does, and its hits drain away", MODEL + "Baseline (LRU), first five minutes and then steady state.", "One instrumented cloud-VM run per line. Points are grouped by when a request was scheduled. Hit = share of all prompt tokens served from cache.", 2, (15, 6.4), .14)
b = ["0-60", "60-120", "120-180", "180-240", "240-300", "steady"]; X = range(6)
for k, c, n in (("R0_c128", GREY, "c128"), ("R1_c192", BLUE, "c192")):
    z = rep[k]["causes"]
    for a, val in ((axs[0], [z[i]["waiting_p50"] for i in b]), (axs[1], [z[i]["shares"].get("hit", 0) for i in b])): pts(a, X, val, c); tag(a, n, 5, val[-1], 14, 10 if val[-1] == 0 else 0, ha="left", color=INK, weight="bold", fontsize=13)
for a, t in zip(axs, ("Requests waiting (median)", "Prefix-cache hit rate")): a.set_xticks(X, ["0-1", "1-2", "2-3", "3-4", "4-5", "after 5"]); a.set_xlabel("Minutes since start", color=SUB); a.set_title(t, loc="left", fontsize=14, color=INK, pad=12); a.set_xlim(-.3, 5.7); a.set_ylim(0)
axs[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}")); save(fig, "c192_06_the_loop_over_time")

# 7. P1 alone vs P1CA (cloud VM, the only place P1 alone was run at c192)
z = pol[pol.host == "cloudvm"].set_index("arm"); A = ["B0", "P1", "P1CA"]; al = ["Baseline\n(LRU)", "P1 alone", "P1 + CA"]; C3 = [BLUE, AQUA, ORANGE]
fig, axs = canvas("P1 alone keeps the cache alive, but its owners still wait in line", MODEL + "c192. P1 = protected contexts, CA = cache-aware admission.", "Cloud-VM B200, one 1,200 s run per arm, after the first 300 s. Baseline ran while the other servers were still starting up; an MRU arm that ran alongside P1 and P1CA got 1.69 requests/s,\nclose to the baseline's 1.77. The baseline has no protected group, so its bars show all requests.", 3, (15, 6.6), .18)
bars(axs[0], al, [z.hit["B0"], z.prot_hit["P1"], z.prot_hit["P1CA"]], C3, lambda v: f"{v:.2f}", "Hit rate, protected sessions"); bars(axs[1], al, [z.ttft_p50_s["B0"], z.prot_ttft_p50_s["P1"], z.prot_ttft_p50_s["P1CA"]], C3, lambda v: f"{v:.1f} s" if v < 9 else f"{v:.0f} s", "Median TTFT, protected sessions"); bars(axs[2], al, [z.req_s[a] for a in A], C3, lambda v: f"{v:.2f}", "Requests/s, all sessions"); save(fig, "c192_07_p1_alone_vs_p1ca")

# 8. one equation
o = pol[pol.prefill_tok_s > 9e4]; o = o[o.conc >= 160]; cap = o.prefill_tok_s.mean()
fig, ax = canvas("One ceiling explains it: requests/s = prefill speed ÷ uncached tokens", MODEL + "Curve = what a fixed prefill speed allows. Each point is one run.", f"Steady state (after 300 s), 1,200 s runs, both machines. Curve: {cap/1e3:.0f}K tokens/s, the mean of all runs at c160 and above (range {o.prefill_tok_s.min()/1e3:.0f}-{o.prefill_tok_s.max()/1e3:.0f}K).\nRuns below the curve have spare prefill capacity.")
g = np.linspace(9e3, 62e3, 200); ax.plot(g, cap / g, color=INK, lw=1.8, ls=(0, (5, 3)), zorder=2)
for a, c, n in (("B0", BLUE, "Baseline (LRU)"), ("P1", AQUA, "P1 alone"), ("P1CA", ORANGE, "P1CA")): d = pol[pol.arm == a]; pts(ax, list(d.uncached_per_req), list(d.req_s), c, n, line=False)
for a, c, dx, dy in (("B0", 128, -8, -20), ("P1", 128, -26, -10), ("P1CA", 160, -26, -34), ("B0", 160, 4, 17), ("B0", 192, 26, 17), ("P1CA", 384, -4, -17)): tag(ax, f"c{c}" + (", c256" if (a, c) == ("B0", 192) else " to c256" if (a, c) == ("P1CA", 160) else ""), cay.uncached_per_req[a, c], cay.req_s[a, c], dx, dy)
tag(ax, "c192, P1 alone", *pol[(pol.host == "cloudvm") & (pol.arm == "P1")][["uncached_per_req", "req_s"]].values[0], 34, -24 if DECK else -17); p, q = cay.loc["B0", 192], cay.loc["P1CA", 192]; ax.annotate("", (q.uncached_per_req, q.req_s), (p.uncached_per_req, p.req_s), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, shrinkA=9, shrinkB=9, connectionstyle="arc3,rad=.22"), zorder=5)
tag(ax, f"c192: P1CA moves along the ceiling,\nnot off it ({p.req_s:.1f} → {q.req_s:.1f} requests/s)", 39.5e3, 4.9, fontsize=AN, color=INK, weight="bold", dy=0, ha="left", dx=-55); ax.set_ylim(0, 8); ax.set_xlim(8e3, 62e3); ax.xaxis.set_major_formatter(K); ax.set_xlabel("Prompt tokens that miss the cache, per request", color=SUB); ax.set_ylabel("Requests/s", color=SUB); ax.legend(frameon=False, loc="upper right", labelcolor=INK); save(fig, "c192_08_prefill_ceiling")

# 9. who pays
ttft = pd.read_csv(T + "c192_ttft_quantiles.csv")
def cdf(a): d = ttft[ttft.arm == a]; return d.ttft_s.values, d["quantile"].values
fig, ax = canvas("P1CA splits c192 into a fast group and a slow group", MODEL + "c192, share of requests that got a first token within a given time.", "On-prem node, two 1,200 s runs per line pooled, after the first 300 s.")
for a, c, n in (("B0", BLUE, "Baseline (LRU)"), ("P1CA", ORANGE, "P1CA")): x, y = cdf(a); ax.plot(x, y, color=c, lw=2.6, label=n); u = (x > 30).mean(); print(n, "over 30 s", round(u, 3), "p50", np.median(x))
ax.set_xscale("log"); ax.set_xlim(.1, 200); ax.set_xticks([.1, 1, 10, 30, 100], ["0.1", "1", "10", "30", "100"]); ax.xaxis.set_minor_locator(NullLocator()); ax.set_ylim(0, 1.02); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}")); ax.set_xlabel("Time to first token, seconds (log scale)", color=SUB); ax.set_ylabel("Share of requests", color=SUB)
tag(ax, f"{1-u:.0%} of P1CA requests start within 30 s,\nhalf within {np.median(x):.1f} s", (3 if DECK else 1.6), .74, fontsize=AN, color=INK, weight="bold", dy=0, ha="right", dx=40); tag(ax, f"the other {u:.0%} still\nwait over 30 s", 36, .5, fontsize=AN, color=INK, weight="bold", dy=0, ha="right", dx=-14); ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(.42, .03), labelcolor=INK); save(fig, "c192_09_who_still_waits")

# 10. the trade
fig, ax = canvas("P1CA softens the collapse, but c128 on plain LRU still beats every point", "AgentX, 1x B200. Hollow = off the frontier. Arrows: same number of sessions, baseline → P1CA.", "c128 and up: steady state of 1,200 s on-prem runs (two per point; one at c160). c64: full 300 s runs, two per point. Median tokens/s per user.\nP1CA c384 (1,363 tokens/s per GPU, one run) is left out because it has no baseline run.")
B = {64: (v31.tok_s_user_p50_mean[64], v31.tok_s_gpu_mean[64])}; agg = pd.read_csv(T + "policy_results_agg.csv").set_index(["arm", "conc"]); Q = {64: (agg.tok_s_user_p50_mean["P1CA", 64], agg.tok_s_gpu_mean["P1CA", 64])}
for c in (128, 160, 192, 256): B[c] = tuple(cay.loc[("B0", c), ["tok_s_user_p50", "out_tok_s"]]); Q[c] = tuple(cay.loc[("P1CA", c), ["tok_s_user_p50", "out_tok_s"]])
for S, c, n in ((B, BLUE, "Baseline (LRU)"), (Q, ORANGE, "P1CA")): k = sorted(S); pts(ax, [S[i][0] for i in k], [S[i][1] for i in k], c, n, [i > (128 if S is B else 64) for i in k])
for c in (128, 192): ax.annotate("", Q[c], B[c], arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, shrinkA=9, shrinkB=9), zorder=5)
tag(ax, "c64", *B[64], 0, -17); tag(ax, "c128", *B[128], 22, 10); tag(ax, "c128", *Q[128], 4, 17); [tag(ax, t, *Q[c], -9, 0, ha="right") for c, t in ((160, "c160, c192"), (256, "c256"))]; [tag(ax, f"c{c}", *B[c], *o, ha="right") for c, o in ((160, (-9, 0)), (192, (-9, 5)), (256, (-9, -8)))]
pc = lambda c: f"{Q[c][1]/B[c][1]-1:+.0%}".replace("-", "−"); print("steady >300 s change", {c: pc(c) for c in Q})
tag(ax, f"c192: {pc(192)} tokens/s per GPU,\nsame speed per user", 18, 1350, fontsize=AN, color=INK, weight="bold", dy=0, dx=14, ha="left"); tag(ax, f"c128: {pc(128)} tokens/s per GPU,\n{Q[128][0]/B[128][0]-1:.0%} per user".replace("-", "−"), (38 if DECK else 52), (1880 if DECK else 2420), fontsize=AN, color=INK, weight="bold", dy=0, dx=22, ha="left")
ax.set_xscale("log"); ax.set_xlim(10 if DECK else 12, 260); ax.set_xticks([15, 25, 50, 100, 200]); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_locator(NullLocator()); ax.set_ylim(0, 3500); ax.yaxis.set_major_formatter(K); ax.set_xlabel("Output tokens/s per user (median, log scale)", color=SUB); ax.set_ylabel("Output tokens/s per GPU", color=SUB); ax.legend(frameon=False, loc="lower right", labelcolor=INK); save(fig, "c192_10_the_tradeoff")

need = lambda y: (cap * (1 - 0) / (y / (q.out_tok_s / q.req_s)))
print("away", r["away_q10_25_50_75_90"], "order", r["order"])
print(f"ceiling {cap:.0f}; P1CA c192 out/req {q.out_tok_s/q.req_s:.0f}; to match c128 ({B[128][1]:.0f} tok/s/GPU) uncached/req must be <= {need(B[128][1]):.0f} vs {q.uncached_per_req:.0f}; hit >= {1-need(B[128][1])/q.prompt_per_req:.2f} vs {q.hit:.2f}")
