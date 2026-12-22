#!/usr/bin/env python3
"""compare.py REF.json TEST.json -> json: token agreement (mean matched-prefix fraction), exact-match count, mean |dlogprob| on shared prefix"""
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
pf, ex, d, n = [], 0, [], 0
for x, y in zip(a, b):
    tx, ty = x["tokens"], y["tokens"]; L = max(len(tx), len(ty), 1); k = 0
    while k < min(len(tx), len(ty)) and tx[k] == ty[k]: k += 1
    pf.append(k / L); ex += (tx == ty)
    d += [abs(p - q) for p, q in zip(x["lps"][:k], y["lps"][:k]) if p is not None and q is not None]
print(json.dumps({"prefix_agree": sum(pf)/len(pf), "exact": ex, "n": len(a), "mean_abs_dlogprob": (sum(d)/len(d) if d else None), "n_lp": len(d)}))
