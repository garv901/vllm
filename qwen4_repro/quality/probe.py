#!/usr/bin/env python3
"""Greedy decode of fixed prompts with logprobs. Run it against two servers, then compare.py: a bit-exact change gives identical files.
Usage: probe.py --port 8000 --model MODEL --out OUT.json [--n 24] [--tokens 256] [--concurrency 1]
Keep --concurrency 1 for bit-exactness checks: batching changes the low bits."""
import argparse, json, urllib.request, concurrent.futures as cf
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8000); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=24); ap.add_argument("--tokens", type=int, default=256); ap.add_argument("--concurrency", type=int, default=1); args = ap.parse_args()
port, out, MODEL = args.port, args.out, args.model
Q = ["Explain how a hash map handles collisions.", "Write a short story about a lighthouse keeper who finds a message in a bottle.",
 "Summarize the causes of the French Revolution.", "What is the difference between TCP and UDP? Give examples.",
 "Describe the process of photosynthesis step by step.", "Write a Python function that merges two sorted lists.",
 "Give advice for a first-time marathon runner.", "Explain the CAP theorem in distributed systems.",
 "Compare renewable and fossil energy sources.", "How does a transformer neural network use attention?",
 "Write a polite email declining a meeting invitation.", "What are the main differences between Rust and C++?",
 "Explain compound interest with a numeric example.", "Describe how vaccines train the immune system.",
 "Write a haiku sequence about autumn rain.", "List the planets of the solar system and one fact about each."]
CTX = ["", "You are a careful assistant. Answer precisely.\n\n", "Context: the reader is a high-school student.\n\n",
 "Please think carefully and be concise but complete.\n\nBackground notes: " + "The topic is widely studied. " * 20 + "\n\n"]
prompts = [c + q for c in CTX for q in Q]
assert len(prompts) == 64
NQ, NTOK, CONC = args.n, args.tokens, args.concurrency
prompts = prompts[::max(1, 64 // NQ)][:NQ]
def run(i):
    body = json.dumps({"model": MODEL, "prompt": prompts[i], "max_tokens": NTOK, "temperature": 0, "logprobs": 1, "ignore_eos": True, "seed": 1}).encode()
    for _ in range(3):
        try:
            r = urllib.request.urlopen(urllib.request.Request(f"http://localhost:{port}/v1/completions", body, {"Content-Type": "application/json"}), timeout=300)
            c = json.loads(r.read())["choices"][0]; lp = c["logprobs"]
            return {"i": i, "tokens": lp["tokens"], "lps": lp["token_logprobs"], "text": c["text"]}
        except Exception as e:
            err = str(e)
    return {"i": i, "error": err, "tokens": [], "lps": []}
with cf.ThreadPoolExecutor(CONC) as ex: res = list(ex.map(run, range(len(prompts))))
json.dump(res, open(out, "w"))
print("quality probe done, errors:", sum(1 for r in res if "error" in r))
