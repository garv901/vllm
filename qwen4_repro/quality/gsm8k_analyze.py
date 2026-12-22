"""Per-arm table and paired comparisons for a gsm8k.sh run directory. Usage: gsm8k_analyze.py DIR   (needs numpy, tokenizers and $TOKENIZER)"""
import glob, json, os, re, sys
from math import comb
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
from metrics import prom
tok = Tokenizer.from_file(os.environ["TOKENIZER"] + "/tokenizer.json")
R = sys.argv[1]
arms = [a for a in "fp32 fp16cuda fp16triton fp32_r2 fp16cuda_r2 fp16triton_r2 fp32_r3 fp16cuda_r3".split()
        if glob.glob(f"{R}/{a}/gsm8k/*/samples*.jsonl")]
S, hashes = {}, {}
print("arm | n | strict | flexible | invalid(strict/flex) | len>=510 tok | no '####' | accept_len | lm_eval/server error lines | IMA")
for a in arms:
    rows = [json.loads(l) for l in open(glob.glob(f"{R}/{a}/gsm8k/*/samples*.jsonl")[0])]
    d = {}
    for f in ("strict-match", "flexible-extract"):
        x = sorted((r for r in rows if r["filter"] == f), key=lambda r: r["doc_id"])
        assert [r["doc_id"] for r in x] == list(range(len(x)))
        d[f] = np.array([r["exact_match"] for r in x], float)
        d[f + "_inv"] = sum(r["filtered_resps"][0] == "[invalid]" for r in x)
    resp = [r["resps"][0][0] for r in x]
    hashes[a] = [r["prompt_hash"] for r in x]
    d["resp"] = resp
    long = sum(len(tok.encode(s, add_special_tokens=False).ids) >= 510 for s in resp)
    nohash = sum("####" not in s for s in resp)
    b0, b1 = prom(f"{R}/{a}/spec_before.txt"), prom(f"{R}/{a}/spec_after.txt"); dl = lambda k: b1[f"vllm:spec_decode_num_{k}_total"] - b0[f"vllm:spec_decode_num_{k}_total"]
    acc = f"{1 + dl('accepted_tokens') / dl('drafts'):.4f}"
    err = [sum(bool(re.search(p, l)) for l in open(f"{R}/{a}/{f}", errors="replace"))
           for f, p in (("lm_eval.log", r"(?i)\berror\b|retry|exception|Traceback"),
                        ("server.log", r"\bERROR\b|Traceback|\" [45]\d\d "))]
    ima = sum("illegal memory access" in l.lower() for l in open(f"{R}/{a}/server.log", errors="replace"))
    S[a] = d
    print(f"{a} | {len(resp)} | {d['strict-match'].mean():.4f} | {d['flexible-extract'].mean():.4f} | "
          f"{d['strict-match_inv']}/{d['flexible-extract_inv']} | {long} | {nohash} | {acc} | {err[0]}/{err[1]} | {ima}")
print("identical prompts across arms:", all(h == hashes[arms[0]] for h in hashes.values()))

rng = np.random.default_rng(0)
def boot(diff):
    idx = rng.integers(0, len(diff), (20000, len(diff)))
    return np.quantile(diff[idx].mean(1), [0.025, 0.975])
def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n) if n else 1.0

print("\npaired (B minus A)")
pairs = [("fp32", "fp16cuda"), ("fp32_r2", "fp16cuda_r2"), ("fp32_r3", "fp16cuda_r3"), ("fp32", "fp16triton"),
         ("fp16triton", "fp16cuda"), ("fp32", "fp32_r2"), ("fp32", "fp32_r3"), ("fp16cuda", "fp16cuda_r2")]
for A, B in pairs:
    if A not in S or B not in S: continue
    for f in ("strict-match", "flexible-extract"):
        x, y = S[A][f], S[B][f]
        up, dn = int(((x == 0) & (y == 1)).sum()), int(((x == 1) & (y == 0)).sum())
        lo, hi = boot(y - x)
        print(f"{A} -> {B} [{f}]: diff={100*(y-x).mean():+.2f}pp boot95=[{100*lo:+.2f},{100*hi:+.2f}] "
              f"wrong->right={up} right->wrong={dn} McNemar p={mcnemar(up, dn):.3f}")
    print(f"   identical response text: {sum(p == q for p, q in zip(S[A]['resp'], S[B]['resp']))}/{len(S[A]['resp'])}")

print("\npooled over repeats (per-question mean; bootstrap over questions)")
grp = {k: [a for a in arms if a.split('_')[0] == k] for k in ("fp32", "fp16cuda", "fp16triton")}
for A, B in [("fp32", "fp16cuda"), ("fp32", "fp16triton"), ("fp16triton", "fp16cuda")]:
    if not grp[A] or not grp[B]: continue
    for f in ("strict-match", "flexible-extract"):
        x = np.mean([S[a][f] for a in grp[A]], 0); y = np.mean([S[a][f] for a in grp[B]], 0)
        lo, hi = boot(y - x)
        print(f"{A}({len(grp[A])}) -> {B}({len(grp[B])}) [{f}]: {x.mean():.4f} -> {y.mean():.4f} diff={100*(y-x).mean():+.2f}pp boot95=[{100*lo:+.2f},{100*hi:+.2f}]")

