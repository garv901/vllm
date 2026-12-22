"""Metric definitions shared by every table and figure.

tok_s_gpu   aiperf output_token_throughput (one GPU per server)
tok_s_user  per-request output tokens/s, mean and median
ttft, tpot  time to first token; inter-token latency (aiperf), ms
mtp         accepted length per draft step = 1 + accepted tokens / drafts (server counters)
prefix_hit  cached prompt tokens / looked-up prompt tokens (server counters)
"""
import json, os, re

def prom(path):
    d = {}
    if os.path.exists(path):
        for l in open(path):
            m = re.match(r"(vllm:[a-z_]+)(\{[^}]*\})? ([0-9.e+-]+)$", l.strip())
            if m and "position" not in (m[2] or ""): d[m[1]] = float(m[3])
    return d

def point(d):
    j = json.load(open(d + "/profile_export_aiperf.json")); g = lambda k, s: (j.get(k) or {}).get(s)
    r = dict(tok_s_user=g("output_token_throughput_per_user", "avg"), tok_s_user_p50=g("output_token_throughput_per_user", "p50"),
             tok_s_gpu=g("output_token_throughput", "avg"), req_s=g("request_throughput", "avg"), ttft_p50=g("time_to_first_token", "p50"),
             ttft_p99=g("time_to_first_token", "p99"), tpot_p50=g("inter_token_latency", "p50"), tpot_p99=g("inter_token_latency", "p99"), n_req=g("request_count", "avg"))
    e = j.get("error_summary") or []; r["errors"] = sum(x.get("count", 0) for x in e) if isinstance(e, list) else 0
    b, a = prom(d + ".metrics_before"), prom(d + ".metrics_after"); dl = lambda k: a.get(f"vllm:{k}_total", 0) - b.get(f"vllm:{k}_total", 0)
    if dl("spec_decode_num_drafts") > 0: r["mtp"] = 1 + dl("spec_decode_num_accepted_tokens") / dl("spec_decode_num_drafts")
    if dl("prefix_cache_queries") > 0: r["prefix_hit"] = dl("prefix_cache_hits") / dl("prefix_cache_queries")
    r["preempt"] = dl("num_preemptions")
    return r
