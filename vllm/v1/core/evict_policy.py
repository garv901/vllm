# SPDX-License-Identifier: Apache-2.0
"""Opt-in prefix-cache eviction policies for cyclic, over-subscribed workloads.

Plain block LRU with a working set larger than the cache evicts every context
just before its owner returns. These policies keep a *subset* of contexts
(attention KV + GDN states) alive instead.

Modes (env ``VLLM_EVICT_POLICY``, off by default):
  protect  Protected resident set. Contexts are identified by a chain key
           (sparse block-hash fingerprints, see ``_match``). At most B
           contexts are protected (first come first served; a member stays
           while it returns within ``VLLM_EVICT_TIMEOUT_S``). Blocks freed by
           a protected context go to the LRU tail as today; blocks freed by
           any other context go to the eviction front (right after uncached
           blocks) so they are evicted first.
  mru      Every freed context goes to the eviction front (MRU eviction of
           idle contexts; classic answer to a cyclic scan larger than cache).

Other env: VLLM_EVICT_PROTECT_B (int, 0 = auto from pool size),
VLLM_EVICT_PROTECT_FRAC (auto budget = frac * pool blocks / mean blocks per
context), VLLM_EVICT_STRIDE_BLOCKS (fingerprint spacing, in lcm blocks),
VLLM_EVICT_MIN_BLOCKS (floor on the blocks-per-context estimate used for the
auto budget, so short early requests cannot over-admit),
VLLM_EVICT_LOG (jsonl path: one line per finished request plus periodic
summaries).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence

# Block tags kept per pool block (set when a block is freed).
TAG_NONE = 0
TAG_PROT = 1
TAG_COLD = 2

SHARED = -1  # fingerprint seen under more than one context: ignore it


class EvictPolicy:
    def __init__(
        self,
        mode: str,
        *,
        num_pool_blocks: int,
        hash_block_size: int,
        lcm_block_tokens: int,
        budget: int = 0,
        frac: float = 0.6,
        timeout_s: float = 300.0,
        stride_blocks: int = 3,
        min_blocks: float = 26.0,
        strict: bool = False,
        log_path: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        assert mode in ("protect", "mru")
        self.mode = mode
        self.num_pool_blocks = num_pool_blocks
        self.budget = budget
        self.frac = frac
        self.timeout_s = timeout_s
        self.clock = clock
        # fingerprint positions (index into request.block_hashes), spaced by
        # stride_blocks lcm blocks, each at an lcm-block boundary
        self.hash_block_size = hash_block_size
        self.lcm_hashes = max(1, lcm_block_tokens // hash_block_size)
        self.step = self.lcm_hashes * max(1, stride_blocks)
        self.fp: dict[object, int] = {}  # fingerprint hash -> ctx id | SHARED
        self.ctx_fps: dict[int, list[object]] = {}
        self.ctx_deepest: dict[int, object] = {}
        self.members: dict[int, float] = {}  # ctx -> last_seen
        self.last_seen: dict[int, float] = {}  # every ctx
        self.req_prot: dict[str, tuple[int, bool]] = {}
        self.req_hit: dict[str, int] = {}
        self.next_ctx = 1
        self.ema_blocks: float | None = None
        self.min_blocks = min_blocks
        self.strict = strict
        self.lcm_block_tokens = lcm_block_tokens
        self._log = open(log_path, "a", buffering=1) if log_path else None
        self._last_summary = clock()
        self.c = {
            "req_prot": 0,
            "req_cold": 0,
            "tok_prompt_prot": 0,
            "tok_hit_prot": 0,
            "tok_prompt_cold": 0,
            "tok_hit_cold": 0,
            "evict_prot": 0,
            "evict_cold": 0,
            "evict_untagged": 0,
            "admitted": 0,
            "expired": 0,
            "rejected_full": 0,
            "refreshed": 0,
        }

    # ---- fingerprints -------------------------------------------------
    def positions(self, n_hashes: int) -> list[int]:
        pos = list(range(self.step - 1, n_hashes, self.step))
        last = (n_hashes // self.lcm_hashes) * self.lcm_hashes - 1
        if last >= 0 and (not pos or pos[-1] != last):
            pos.append(last)
        return pos

    def _n(self, hashes: Sequence[object], num_prompt: int) -> int:
        # fingerprints only inside the prompt: the next turn re-sends it
        return min(len(hashes), num_prompt // self.hash_block_size)

    def _match(self, hashes: Sequence[object], num_prompt: int) -> int | None:
        # Deepest non-shared fingerprint wins. Relaxed by default: a returning
        # request need not reproduce the tip (the chat template re-renders the
        # previous turn's tail; measured: only 48% of consecutive requests of
        # a conversation matched with the strict "must hit the tip" rule).
        # strict=True (VLLM_EVICT_STRICT=1) requires the tip, which avoids
        # aliasing a new session onto one it shares a prefix with.
        for i in reversed(self.positions(self._n(hashes, num_prompt))):
            h = hashes[i]
            c = self.fp.get(h)
            if c is not None and c != SHARED:
                if self.strict and self.ctx_deepest.get(c) != h:
                    return None
                return c
        return None

    def _register(self, ctx: int, hashes: Sequence[object], num_prompt: int) -> None:
        mine = self.ctx_fps.setdefault(ctx, [])
        deepest = None
        for i in self.positions(self._n(hashes, num_prompt)):
            h = hashes[i]
            cur = self.fp.get(h)
            if cur is None:
                self.fp[h] = ctx
                mine.append(h)
                deepest = h
            elif cur == ctx:
                deepest = h
            elif cur != SHARED:
                self.fp[h] = SHARED
        if deepest is not None:
            self.ctx_deepest[ctx] = deepest

    def _forget(self, ctx: int) -> None:
        for h in self.ctx_fps.pop(ctx, ()):
            if self.fp.get(h) == ctx:
                del self.fp[h]
        self.last_seen.pop(ctx, None)
        self.ctx_deepest.pop(ctx, None)

    # ---- membership ---------------------------------------------------
    def current_budget(self) -> int:
        if self.budget > 0:
            return self.budget
        # before any request finished, estimate blocks/context from the prompt
        per_ctx = max(self.ema_blocks or 0.0, self.min_blocks)
        return max(1, int(self.frac * self.num_pool_blocks / per_ctx))

    def _expire(self, now: float) -> None:
        dead = [c for c, t in self.members.items() if now - t > self.timeout_s]
        for c in dead:
            del self.members[c]
            self.c["expired"] += 1
        if len(self.last_seen) > 4096:
            old = [c for c, t in self.last_seen.items()
                   if now - t > 4 * self.timeout_s and c not in self.members]
            for c in old:
                self._forget(c)

    def classify(self, req_id: str, hashes: Sequence[object], num_prompt: int) -> bool:
        """Called when a request first looks up the cache. Returns protected?"""
        got = self.req_prot.get(req_id)
        if got is not None:
            return got[1]
        if self.mode == "mru":
            self.req_prot[req_id] = (0, True)
            return True
        now = self.clock()
        self._expire(now)
        ctx = self._match(hashes, num_prompt)
        if ctx is None:
            ctx = self.next_ctx
            self.next_ctx += 1
        prot = ctx in self.members
        if not prot:
            if len(self.members) < self.current_budget():
                self.members[ctx] = now
                self.c["admitted"] += 1
                prot = True
            else:
                self.c["rejected_full"] += 1
        else:
            self.members[ctx] = now
        self.last_seen[ctx] = now
        self.req_prot[req_id] = (ctx, prot)
        return prot

    def is_protected(self, req_id: str) -> bool:
        got = self.req_prot.get(req_id)
        return True if got is None else got[1]

    def free_tag(self, req_id: str) -> int:
        if self.mode == "mru":
            return TAG_COLD
        return TAG_PROT if self.is_protected(req_id) else TAG_COLD

    def finish(
        self,
        req_id: str,
        hashes: Sequence[object],
        n_blocks: int,
        num_prompt: int,
        num_cached: int,
        status: str = "",
    ) -> tuple[bool, list[object]]:
        """Called at request free. Registers fingerprints, updates stats.
        Returns (protected, fingerprint hashes to refresh)."""
        now = self.clock()
        if req_id not in self.req_prot:
            self.classify(req_id, hashes, num_prompt)
        ctx, prot = self.req_prot.pop(req_id)
        if self.mode == "protect":
            self._register(ctx, hashes, num_prompt)
            self.last_seen[ctx] = now
            if ctx in self.members:
                self.members[ctx] = now
        self.ema_blocks = (
            float(n_blocks)
            if self.ema_blocks is None
            else 0.9 * self.ema_blocks + 0.1 * n_blocks
        )
        k = "prot" if prot else "cold"
        self.c["req_" + k] += 1
        self.c["tok_prompt_" + k] += num_prompt
        self.c["tok_hit_" + k] += num_cached
        if self._log:
            self._log.write(
                json.dumps(
                    {"t": time.time(), "rid": req_id, "ctx": ctx, "prot": int(prot),
                     "prompt": num_prompt, "cached": num_cached, "blocks": n_blocks,
                     "status": status}
                )
                + "\n"
            )
            if now - self._last_summary > 30:
                self._last_summary = now
                self._log.write(json.dumps({"t": time.time(), "summary": self.summary()}) + "\n")
        refresh: list[object] = []
        if prot and self.mode == "protect":
            for i in self.positions(self._n(hashes, num_prompt)):
                refresh.append(hashes[i])
        return prot, refresh

    def summary(self) -> dict:
        d = dict(self.c)
        d["members"] = len(self.members)
        d["budget"] = self.current_budget()
        d["ema_blocks"] = self.ema_blocks
        d["ctxs"] = len(self.last_seen)
        return d

    @classmethod
    def from_env(
        cls, *, num_pool_blocks: int, hash_block_size: int, lcm_block_tokens: int
    ) -> EvictPolicy | None:
        mode = os.environ.get("VLLM_EVICT_POLICY", "off")
        if mode in ("", "off", "0"):
            return None
        return cls(
            mode,
            num_pool_blocks=num_pool_blocks,
            hash_block_size=hash_block_size,
            lcm_block_tokens=lcm_block_tokens,
            budget=int(os.environ.get("VLLM_EVICT_PROTECT_B", "0")),
            frac=float(os.environ.get("VLLM_EVICT_PROTECT_FRAC", "0.6")),
            timeout_s=float(os.environ.get("VLLM_EVICT_TIMEOUT_S", "300")),
            stride_blocks=int(os.environ.get("VLLM_EVICT_STRIDE_BLOCKS", "3")),
            min_blocks=float(os.environ.get("VLLM_EVICT_MIN_BLOCKS", "26")),
            strict=os.environ.get("VLLM_EVICT_STRICT", "0") == "1",
            log_path=os.environ.get("VLLM_EVICT_LOG") or None,
        )
