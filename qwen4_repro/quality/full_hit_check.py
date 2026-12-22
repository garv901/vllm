"""Reproducer and correctness check for the ring-tracker bug fixed in "[Bugfix] ReplaySSM: reset ring trackers ...".

Targeted reproducer: resend prompts that end one token after a mamba block
boundary (len = k*BLOCK + 1, so a full prefix hit leaves exactly 1 token to
compute) while other requests decode.  usage: full_hit_check.py PORT SECONDS [MODE]
MODE: block1 (len=k*BLOCK+1, default; an unfixed CUDA build crashes within minutes)
      off    (longer tails: control)
      check  (compare greedy completions of full hits with cold ones: counts wrong outputs)
BLOCK is the attention block size in the server log: 1408 with an fp16 mamba cache, 2688 with fp32."""
import asyncio, json, os, random, sys, time
import aiohttp

PORT, SECONDS = int(sys.argv[1]), float(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else "block1"
BLOCK = int(os.environ.get("BLOCK", 1408))
MODEL = os.environ.get("MODEL", "RedHatAI/Qwen4-35B-A3B-NVFP4")
URL = f"http://localhost:{PORT}/v1/completions"
rng = random.Random(7)
stats = {"hit": 0, "bg": 0, "err": 0, "warm": 0}


def toks(n):
    return [rng.randrange(1000, 60000) for _ in range(n)]


def target_len():
    k = rng.choice([1, 2, 3, 4, 6, 8, 11, 14, 14, 20, 33, 50, 103])
    n = k * BLOCK + 1
    if MODE == "off":
        n += rng.choice([1, 63, 200, 700])
    return n


async def send(s, prompt, max_tokens, kind):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95}
    if kind == "bg":
        body["ignore_eos"] = True
    try:
        async with s.post(URL, json=body) as r:
            await r.read()
            stats[kind if r.status == 200 else "err"] += 1
            return r.status == 200
    except Exception:
        stats["err"] += 1
        await asyncio.sleep(1)
        return False


async def text_toks(s, n):
    """n tokens of a predictable ledger, so greedy continuations are stable."""
    sid, step = rng.randrange(10**6), rng.randrange(3, 50)
    text = f"Ledger {sid}. Every line adds {step} to the running total.\n"
    i, ids = 0, []
    while len(ids) < n:
        for _ in range(max(50, (n - len(ids)) // 12)):
            i += 1
            text += f"Line {i}: added {step}, total {i * step}.\n"
        body = {"model": MODEL, "prompt": text, "add_special_tokens": False}
        async with s.post(f"http://localhost:{PORT}/tokenize", json=body) as r:
            ids = (await r.json())["tokens"]
    return ids[:n]


async def greedy(s, prompt, n):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": n, "temperature": 0.0, "ignore_eos": True}
    try:
        async with s.post(URL, json=body) as r:
            d = await r.json()
            if r.status == 200:
                return d["choices"][0]["text"]
    except Exception:
        await asyncio.sleep(1)
    stats["err"] += 1
    return None


async def check():
    """Compare each full-hit greedy completion with the prompt's first (cold) one.
    "tail1" prompts leave 1 token after the hit (affected path); "ctl" prompts
    leave a longer tail (prefill path) and measure the background mismatch rate."""
    end = time.time() + SECONDS
    res = {c: {"cmp": 0, "diff": 0} for c in ("tail1", "ctl")}

    def make():
        cls = rng.choice(["tail1", "ctl"])
        k = rng.choice([1, 2, 3, 4, 6, 8, 11, 14, 14, 20, 33])
        n = k * BLOCK + 1 + (rng.choice([7, 63, 200, 700]) if cls == "ctl" else 0)
        return cls, n

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
        pool = []

        async def fresh():
            cls, n = make()
            p = await text_toks(s, n)
            ref = await greedy(s, p, 24)
            stats["warm"] += 1
            return (cls, p, ref)

        for _ in range(40):
            pool.append(await fresh())

        async def background(i):
            while time.time() < end and stats["err"] < 20:
                await send(s, toks(rng.choice([20, 100, 600, 2000, 3000])), rng.choice([16, 60, 200, 500]), "bg")

        async def hitter(i):
            while time.time() < end and stats["err"] < 20:
                j = rng.randrange(len(pool))
                if rng.random() < 0.05:
                    pool[j] = await fresh()
                cls, p, ref = pool[j]
                out = await greedy(s, p, 24)
                if out is not None and ref is not None:
                    res[cls]["cmp"] += 1
                    res[cls]["diff"] += out != ref
                    stats["hit"] += 1
                await asyncio.sleep(rng.random() * 0.1)

        async def report():
            while time.time() < end and stats["err"] < 20:
                await asyncio.sleep(30)
                print(time.strftime("%T"), stats, res, flush=True)

        await asyncio.gather(report(), *[background(i) for i in range(12)], *[hitter(i) for i in range(6)])
    print("FINAL", json.dumps(stats), "CHECK", json.dumps(res), flush=True)


async def main():
    end = time.time() + SECONDS
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
        pool = [toks(target_len()) for _ in range(40)]
        for i in range(0, len(pool), 4):
            await asyncio.gather(*[send(s, p, 2, "warm") for p in pool[i:i + 4]])

        async def background(i):
            while time.time() < end and stats["err"] < 20:
                await send(s, toks(rng.choice([20, 100, 600, 2000, 3000])), rng.choice([16, 60, 200, 500]), "bg")

        async def hitter(i):
            while time.time() < end and stats["err"] < 20:
                j = rng.randrange(len(pool))
                if rng.random() < 0.05:
                    pool[j] = toks(target_len())
                    await send(s, pool[j], 2, "warm")
                await send(s, pool[j], rng.choice([2, 8, 40, 130]), "hit")
                await asyncio.sleep(rng.random() * 0.1)

        async def report():
            while time.time() < end and stats["err"] < 20:
                await asyncio.sleep(30)
                print(time.strftime("%T"), stats, flush=True)

        await asyncio.gather(report(), *[background(i) for i in range(12)], *[hitter(i) for i in range(6)])
    print("FINAL", json.dumps(stats), flush=True)


asyncio.run(check() if MODE == "check" else main())
