# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ReplaySSM materialize launch strides a few request lanes over the
compacted active-request list. It must write exactly what one program per
request row (as many lanes as requests) writes, for any mix of active and
padded entries, including none and all active."""

import pytest
import torch

from vllm.model_executor.layers.mamba.ops import gdn_replayssm
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs CUDA/Triton"
)

LAYERS, SLOTS, H, HV, K, V, R = 3, 128, 2, 4, 64, 64, 8
PAD = 0


def _run(lanes, tables, src, dst, ring_start, prefix_len, active, num_reqs):
    state, d, k, g = tables
    # Tolerates repeated runs: each starts from the same state.
    states = [t.clone() for t in tables]
    ptrs = [
        torch.full((LAYERS,), t.data_ptr(), dtype=torch.int64, device="cuda")
        for t in states
    ]
    strides = [
        torch.full((LAYERS,), t.stride(0), dtype=torch.int64, device="cuda")
        for t in states
    ]
    old = gdn_replayssm._MATERIALIZE_REQ_LANES
    gdn_replayssm._MATERIALIZE_REQ_LANES = lanes
    try:
        gdn_replayssm.gdn_replayssm_materialize(
            ptrs[0], strides[0], ptrs[1], strides[1], ptrs[2], strides[2],
            ptrs[3], strides[3], src, dst, ring_start, prefix_len, active,
            num_reqs=num_reqs,
            state_dtype=torch.float32,
            ring_dtype=torch.float32,
            num_k_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            ring_buffer_len=R,
            pad_slot_id=PAD,
        )  # fmt: skip
    finally:
        gdn_replayssm._MATERIALIZE_REQ_LANES = old
    torch.accelerator.synchronize()
    return states[0]


@pytest.mark.parametrize("num_reqs", [1, 7, 32])
@pytest.mark.parametrize("active_frac", [0.0, 0.2, 1.0])
def test_lanes_match_row_per_request(num_reqs, active_frac):
    torch.manual_seed(num_reqs)
    dev = "cuda"
    state = torch.randn(SLOTS, HV, V, K, device=dev) * 0.05
    d = torch.randn(SLOTS, HV, R, V, device=dev) * 0.1
    k = torch.randn(SLOTS, H, R, K, device=dev) / K**0.5
    g = (-(0.02 + 0.2 * torch.rand(SLOTS, HV, R, device=dev))).cumsum(-1)
    max_reqs = 40
    # Distinct slots per request: live source and published destination.
    perm = torch.randperm(SLOTS - 1, device=dev)[: 2 * num_reqs].to(torch.int32) + 1
    src = torch.full((LAYERS, max_reqs), PAD, dtype=torch.int32, device=dev)
    dst = torch.full_like(src, PAD)
    src[:, :num_reqs] = perm[:num_reqs]
    dst[:, :num_reqs] = perm[num_reqs:]
    active_mask = torch.rand(num_reqs, device=dev) < active_frac
    if active_frac == 1.0:
        active_mask[:] = True
    elif active_frac > 0:
        active_mask[0] = True
    # An active request can still lack a slot in one layer.
    if num_reqs > 1:
        src[1, 1] = PAD
    ids = torch.nonzero(active_mask).flatten().to(torch.int32)
    active = torch.full((max_reqs,), -1, dtype=torch.int32, device=dev)
    active[: ids.numel()] = ids
    ring_start = torch.randint(0, R, (max_reqs,), dtype=torch.int32, device=dev)
    prefix_len = torch.randint(0, R + 1, (max_reqs,), dtype=torch.int32, device=dev)
    args = ((state, d, k, g), src, dst, ring_start, prefix_len, active, num_reqs)
    ref = _run(num_reqs, *args)
    out = _run(4, *args)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    if active_frac == 0.0:
        torch.testing.assert_close(out, state, rtol=0, atol=0)
    else:
        assert not torch.equal(out, state)
