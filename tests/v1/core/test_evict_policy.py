# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in eviction policies (protected resident set, MRU): CPU tests."""

import pytest

from tests.v1.core.test_prefix_caching import (
    make_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.evict_policy import EvictPolicy
from vllm.v1.core.kv_cache_utils import init_none_hash

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)

BS = 4
CTX_BLOCKS = 12  # tokens per context = 48


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def fake_hashes(tag, n):
    return [(tag, i) for i in range(n)]


def cl(p, rid, h):
    return p.classify(rid, h, len(h) * BS)


def fin(p, rid, h, nb):
    return p.finish(rid, h, nb, len(h) * BS, 0)


def mk_policy(clock=None, **kw):
    kw.setdefault("budget", 2)
    return EvictPolicy(
        "protect",
        num_pool_blocks=100,
        hash_block_size=BS,
        lcm_block_tokens=BS,
        stride_blocks=3,
        clock=clock or Clock(),
        **kw,
    )


def test_budget_fcfs_and_return_match():
    p = mk_policy()
    ha, hb, hc = (fake_hashes(x, 12) for x in "abc")
    assert cl(p, "a1", ha) and cl(p, "b1", hb)
    assert not cl(p, "c1", hc)  # budget 2 reached, FCFS
    for rid, h in (("a1", ha), ("b1", hb), ("c1", hc)):
        fin(p, rid, h, 12)
    # next turn of A extends its chain (same fingerprints, longer): protected
    ha2 = ha + [("a", 100 + i) for i in range(6)]
    assert cl(p, "a2", ha2)
    assert not cl(p, "c2", hc + [("c", 99)] * 3)
    assert len(p.members) == 2


def test_returning_request_without_tip_still_matches():
    p = mk_policy(budget=10)
    ha = fake_hashes("a", 12)
    cl(p, "a1", ha)
    fin(p, "a1", ha, 12)
    # next turn re-renders the tail: same first 9 hashes, different last 6
    ha2 = ha[:9] + fake_hashes("a-rerender", 9)
    assert cl(p, "a2", ha2)
    assert p._match(ha2, 4 * len(ha2)) == 1
    strict = mk_policy(budget=10, strict=True)
    cl(strict, "a1", ha)
    fin(strict, "a1", ha, 12)
    assert strict._match(ha2, 4 * len(ha2)) is None


def test_shared_prefix_not_used_as_identity():
    p = mk_policy(budget=10, strict=True)
    shared = fake_hashes("sys", 9)
    h1, h2 = shared + fake_hashes("x", 6), shared + fake_hashes("y", 6)
    cl(p, "r1", h1)
    fin(p, "r1", h1, 12)
    cl(p, "r2", h2)  # first sight may alias to r1's ctx
    fin(p, "r2", h2, 12)
    # shared fingerprints are now ignored; each session matches only itself
    assert p._match(h1, 60) != p._match(h2, 60)
    assert p._match(shared + fake_hashes("z", 6), 60) is None


def test_timeout_replaces_member():
    clk = Clock()
    p = mk_policy(clk, budget=1, timeout_s=100)
    ha, hb = fake_hashes("a", 12), fake_hashes("b", 12)
    assert cl(p, "a1", ha)
    fin(p, "a1", ha, 12)
    clk.t = 50
    assert not cl(p, "b1", hb)
    fin(p, "b1", hb, 12)
    clk.t = 200  # A did not return within the timeout
    hb2 = hb + fake_hashes("b2", 3)
    assert cl(p, "b2", hb2)  # B takes the freed slot
    assert p.c["expired"] == 1
    clk.t = 210
    assert not cl(p, "a2", ha + fake_hashes("a2", 3))


def test_auto_budget_from_pool():
    p = mk_policy(budget=0, frac=0.5, min_blocks=1)
    cl(p, "a", fake_hashes("a", 12))
    fin(p, "a", fake_hashes("a", 12), 10)
    assert p.current_budget() == 5  # 0.5 * 100 / 10


def _manager(monkeypatch, mode, budget=2, blocks=40):
    monkeypatch.setenv("VLLM_EVICT_POLICY", mode)
    monkeypatch.setenv("VLLM_EVICT_PROTECT_B", str(budget))
    monkeypatch.setenv("VLLM_EVICT_STRIDE_BLOCKS", "3")
    return make_kv_cache_manager(
        make_kv_cache_config(BS, blocks),
        max_model_len=1000,
        hash_block_size=BS,
    )


def _serve(m, rid, tokens):
    r = make_request(rid, tokens, BS, sha256)
    cb, hit, _ = m.get_computed_blocks(r)
    assert m.allocate_slots(r, len(tokens) - hit, hit, cb) is not None
    m.free(r)
    return hit


def ctx_tokens(c, extra=0):
    return [c * 1000 + i for i in range(CTX_BLOCKS * BS + extra * BS)]


def _cycle(m, ctxs, rounds):
    hits = {c: 0 for c in ctxs}
    for r in range(rounds):
        for c in ctxs:
            hits[c] += _serve(m, f"{c}-{r}", ctx_tokens(c))
    return hits


def test_lru_baseline_cycles_to_zero_hits(monkeypatch):
    monkeypatch.delenv("VLLM_EVICT_POLICY", raising=False)
    m = make_kv_cache_manager(
        make_kv_cache_config(BS, 40), max_model_len=1000, hash_block_size=BS
    )
    assert m.evict_policy is None
    # 4 contexts x 12 blocks = 48 > 39 usable: cyclic scan; tail-first free
    # leaves only a few head blocks, so each context gets a partial hit
    hits = _cycle(m, [1, 2, 3, 4], 4)
    assert max(hits.values()) < 3 * 44


def test_protected_set_gets_hits_cold_do_not(monkeypatch):
    m = _manager(monkeypatch, "protect", budget=2)
    hits = _cycle(m, [1, 2, 3, 4], 4)
    assert hits[1] == hits[2] == 3 * 44  # full-context hits every return
    assert hits[3] < hits[1] and hits[4] < hits[1]
    c = m.evict_policy.c
    assert c["tok_hit_prot"] > c["tok_hit_cold"]
    assert m.evict_policy.summary()["members"] == 2


def test_mru_keeps_some_contexts(monkeypatch):
    m = _manager(monkeypatch, "mru")
    hits = _cycle(m, [1, 2, 3, 4], 4)
    assert sum(hits.values()) > 0


def test_cold_blocks_are_evicted_before_protected(monkeypatch):
    m = _manager(monkeypatch, "protect", budget=1)
    _serve(m, "a", ctx_tokens(1))
    _serve(m, "b", ctx_tokens(2))  # cold
    pool = m.block_pool
    first = pool.free_block_queue.get_all_free_blocks()
    cold = [b for b in first if pool._evict_tags[b.block_id] == 2]
    prot = [b for b in first if pool._evict_tags[b.block_id] == 1]
    order = {b.block_id: i for i, b in enumerate(first)}
    assert cold and prot
    assert max(order[b.block_id] for b in cold) < min(order[b.block_id] for b in prot)


def test_evictions_counted_per_class_and_referenced_never_evicted(monkeypatch):
    m = _manager(monkeypatch, "protect", budget=1, blocks=30)
    _serve(m, "a", ctx_tokens(1))
    _serve(m, "b", ctx_tokens(2))
    # a live request holds blocks; filling the pool must not take them
    live = make_request("live", ctx_tokens(1), BS, sha256)
    cb, hit, _ = m.get_computed_blocks(live)
    assert hit > 0
    assert m.allocate_slots(live, len(ctx_tokens(1)) - hit, hit, cb) is not None
    held = {b.block_id for b in m.coordinator.single_type_managers[0].req_to_blocks["live"]}
    for i in range(3):
        _serve(m, f"x{i}", ctx_tokens(10 + i))
    for b in held:
        assert m.block_pool.blocks[b].ref_cnt >= 1
    c = m.evict_policy.c
    assert c["evict_cold"] > 0
    m.free(live)


def test_hybrid_attention_plus_mamba_smoke(monkeypatch):
    """Policy on a hybrid (attention + GDN state) pool: no pool corruption,
    protected contexts keep hits, free count returns to total."""
    import tests.v1.core.test_mamba_align_chunk_split as mt
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig

    monkeypatch.setenv("VLLM_EVICT_POLICY", "protect")
    monkeypatch.setenv("VLLM_EVICT_PROTECT_B", "2")
    monkeypatch.setenv("VLLM_EVICT_STRIDE_BLOCKS", "1")
    base = mt._make_hybrid_kv_cache_manager(num_prefill_checkpoint_blocks=1)
    cfg = base.kv_cache_config
    small = KVCacheConfig(
        num_blocks=900,
        kv_cache_tensors=[],
        kv_cache_groups=cfg.kv_cache_groups,
    )
    m = KVCacheManager(
        small,
        max_model_len=262144,
        scheduler_block_size=mt.MAMBA_BLOCK_SIZE,
        hash_block_size=mt.ATTN_BLOCK_SIZE,
        enable_caching=True,
    )
    assert m.evict_policy is not None
    total_free = m.block_pool.get_num_free_blocks()
    ntok = 2 * mt.MAMBA_BLOCK_SIZE + 5
    hits = {c: 0 for c in range(5)}
    for rnd in range(4):
        for c in range(5):
            toks = [c * 100000 + i for i in range(ntok)]
            r = make_request(f"h{c}-{rnd}", toks, mt.ATTN_BLOCK_SIZE, sha256)
            cb, hit, _ = m.get_computed_blocks(r)
            hits[c] += hit
            r.num_computed_tokens = hit
            mt._run_chunked_prefill(m, r, [ntok - hit])
            m.free(r)
    assert m.block_pool.get_num_free_blocks() == total_free
    s = m.evict_policy.summary()
    assert s["members"] == 2 and s["req_prot"] > 0 and s["req_cold"] > 0
