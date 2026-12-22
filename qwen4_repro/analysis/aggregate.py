"""New runs -> CSVs with the same columns the figures read.
Usage: aggregate.py RUNS_DIR OUT_DIR
Writes OUT_DIR/{sharegpt_agg,agentic_rows,policy_steady}.csv; plot them with plots.py --data OUT_DIR."""
import csv, glob, json, os, re, statistics as st, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import point
R, O = sys.argv[1:3]; os.makedirs(O, exist_ok=True)
K = ["tok_s_user", "tok_s_user_p50", "tok_s_gpu", "req_s", "ttft_p50", "ttft_p99", "tpot_p50", "tpot_p99", "mtp", "prefix_hit", "preempt", "errors", "n_req"]

def runs(kind, pat):
    for rd in sorted(glob.glob(f"{R}/{kind}/*_rep*_j*")):
        arm, rep, job = re.match(r"(\w+)_rep(\w+)_j(\d+)$", os.path.basename(rd)).groups()
        for d in sorted(glob.glob(rd + "/" + pat)):
            if os.path.exists(d + "/profile_export_aiperf.json"): yield arm, rep, job, d

rows = {}
for arm, rep, job, d in runs("sharegpt", "c[0-9]*"):
    p = point(d)
    if p["errors"] == 0: rows.setdefault((arm, int(os.path.basename(d)[1:])), []).append(p)
with open(O + "/sharegpt_agg.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["cfg", "shape", "conc", "n_repeats"] + [f"{k}_mean" for k in K])
    for (arm, c), L in sorted(rows.items()): w.writerow([arm, "sharegpt", c, len(L)] + [st.mean(v) if (v := [p[k] for p in L if p.get(k) is not None]) else "" for k in K])

def steady(d, cut=300):
    """Requests that finish more than `cut` s after the first one started (long policy runs only)."""
    rec = [json.loads(l) for l in open(d + "/profile_export.jsonl")]
    rec = [r for r in rec if not r["metadata"].get("was_cancelled") and "usage_prompt_tokens" in r["metrics"]]
    t0 = min(r["metadata"]["request_start_ns"] for r in rec); end = lambda r: (r["metadata"]["request_end_ns"] - t0) / 1e9
    w = max(map(end, rec)) - cut; s = [r for r in rec if end(r) > cut]
    if w < 300 or len(s) < 20: return None
    v = lambda k: np.array([r["metrics"].get(k, {}).get("value", np.nan) for r in s], float)
    P, C, T = v("usage_prompt_tokens"), np.nan_to_num(v("usage_prompt_cache_read_tokens")), v("time_to_first_token") / 1e3
    return dict(n=len(s), req_s=len(s) / w, out_tok_s=np.nansum(v("usage_completion_tokens")) / w, tok_s_user_p50=np.nanmedian(v("output_token_throughput_per_user")),
                tpot_p50_ms=np.nanmedian(v("inter_token_latency")), hit=C.sum() / P.sum(), prompt_per_req=P.mean(), uncached_per_req=(P - C).mean(),
                ttft_p50_s=np.nanmedian(T), ttft_p90_s=np.nanquantile(T, .9), frac_ttft_over_30s=np.nanmean(T > 30))

A, S = [], []
for arm, rep, job, d in runs("agentic", "agentic_c*_r*"):
    c, r = map(int, re.search(r"c(\d+)_r(\d+)$", d).groups()); A.append([arm, c, r, job] + [point(d).get(k) for k in K])
    if (s := steady(d)): S.append(dict(host="node", arm=arm, conc=c, job=job, **s))
with open(O + "/agentic_rows.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["cfg", "conc", "rep", "job"] + K); w.writerows(A)
if S:
    with open(O + "/policy_steady.csv", "w", newline="") as f: w = csv.DictWriter(f, S[0]); w.writeheader(); w.writerows(S)
print(f"{len(rows)} ShareGPT points, {len(A)} agentic cells, {len(S)} steady-state policy cells -> {O}")
