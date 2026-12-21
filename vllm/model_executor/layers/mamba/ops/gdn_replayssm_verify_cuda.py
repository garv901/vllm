# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA C++ ReplaySSM verify kernels for fp32 and fp16 states on sm_100.

Same contract as the fp32 Triton kernel in `gdn_replayssm.py`, for the
Qwen GDN shapes it was built for (H=16, HV=32, K=V=128, ring length R >= B + T, T<=4, B<=16).
Each (request, v-head) CTA streams its h0 tile through a per-warp cp.async
ring into tf32 split-precision mma (fp32-class error). fp16 states (fp16 or fp32
d/k rings) use a second source with a single fp16 mma per product. The extensions
are built on first use; set REPLAYSSM_VERIFY_IMPL=triton to keep the Triton kernel.
"""

import ctypes
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_NAME = "gdn_replayssm_verify_sm100"
_SOURCE = os.path.join(os.path.dirname(__file__), "gdn_replayssm_verify.cu")

_SOURCE16 = os.path.join(os.path.dirname(__file__), "gdn_replayssm_verify_f16.cu")
_NAME16 = "gdn_replayssm_verify_f16_sm100"

_lib = None
_lib16 = None
_disabled = os.environ.get("REPLAYSSM_VERIFY_IMPL", "cuda") == "triton"


_half_failed = []


def _build(half=False):
    global _lib, _lib16, _disabled
    from torch.utils.cpp_extension import _get_build_directory, load

    try:
        name, source = (_NAME16, _SOURCE16) if half else (_NAME, _SOURCE)
        build_dir = _get_build_directory(name, verbose=False)
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "10.0a")
        load(
            name=name,
            sources=[source],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_100a,code=sm_100a"],
            is_python_module=False,
        )
        lib = ctypes.CDLL(os.path.join(build_dir, name + ".so"))
        vp, ll = ctypes.c_void_p, ctypes.c_longlong
        lib.verify_launch.argtypes = (
            [vp] * 14 + [ll] * 10 + [ctypes.c_float] + [ctypes.c_int] * (5 if half else 4) + [vp]
        )
        lib.verify_launch.restype = ctypes.c_int
        if half:
            _lib16 = lib
        else:
            _lib = lib
        logger.info("ReplaySSM %s verify runs the CUDA sm_100 kernel", "fp16" if half else "fp32")
    except Exception as err:
        if half:
            _half_failed.append(1)
        else:
            _disabled = True
        logger.warning(
            "ReplaySSM CUDA verify kernel unavailable, using Triton: %s", err
        )


def _dt_code(state, d_cache):
    return {
        (torch.float32, torch.float32): 0,
        (torch.float16, torch.float32): 1,
        (torch.float16, torch.float16): 3,
    }.get((state.dtype, d_cache.dtype))


def supported(state, d_cache, k_cache, g_cache, mixed_qkv, a, b, out, T, B):
    """Whether the CUDA kernels handle these tensors (and they build)."""
    if _disabled or torch.cuda.get_device_capability(state.device) != (10, 0):
        return False
    dt = _dt_code(state, d_cache)
    ok = (
        dt is not None
        and k_cache.dtype == d_cache.dtype
        and g_cache.dtype == torch.float32
        and mixed_qkv.dtype == a.dtype == b.dtype == out.dtype == torch.bfloat16
        and tuple(state.shape[1:]) == (32, 128, 128)
        and k_cache.shape[1] == 16
        and B + T <= k_cache.shape[2] <= 24
        and T <= 4
        and B <= 16
    )
    half = dt != 0
    if ok and half and _half_failed:
        return False
    if ok and (_lib16 if half else _lib) is None:
        _build(half)
    if not ok:
        logger.info_once(
            "ReplaySSM CUDA verify kernel skipped: state %s %s, k ring %s, "
            "qkv/a/b/out %s/%s/%s/%s, T=%d, B=%d",
            state.dtype, tuple(state.shape), tuple(k_cache.shape), mixed_qkv.dtype,
            a.dtype, b.dtype, out.dtype, T, B,
        )
    return ok and (_lib16 if half else _lib) is not None


def gdn_replayssm_verify_cuda(
    mixed_qkv, a, b, A_log, dt_bias, state, d_cache, k_cache, g_cache,
    ring_start, num_committed, slot_indices, cu_seqlens, out, scale, window,
) -> None:
    param_bf16 = int(A_log.dtype == torch.bfloat16) | 2 * int(
        dt_bias.dtype == torch.bfloat16
    )
    assert A_log.dtype in (torch.float32, torch.bfloat16) and A_log.is_contiguous()
    assert dt_bias.dtype in (torch.float32, torch.bfloat16)
    assert dt_bias.is_contiguous()
    for t in (ring_start, num_committed, slot_indices, cu_seqlens):
        assert t.dtype == torch.int32
    dt = _dt_code(state, d_cache)
    lib = _lib if dt == 0 else _lib16
    extra = () if dt == 0 else (dt,)
    err = lib.verify_launch(
        mixed_qkv.data_ptr(), a.data_ptr(), b.data_ptr(), A_log.data_ptr(),
        dt_bias.data_ptr(), state.data_ptr(), d_cache.data_ptr(),
        k_cache.data_ptr(), g_cache.data_ptr(), ring_start.data_ptr(),
        num_committed.data_ptr(), slot_indices.data_ptr(), cu_seqlens.data_ptr(),
        out.data_ptr(), slot_indices.stride(0), ring_start.stride(0),
        num_committed.stride(0), mixed_qkv.stride(0), a.stride(0), b.stride(0),
        state.stride(0), d_cache.stride(0), k_cache.stride(0), g_cache.stride(0),
        scale, window, cu_seqlens.numel() - 1, param_bf16, k_cache.shape[2],
        *extra, torch.cuda.current_stream().cuda_stream,
    )
    assert err == 0, f"ReplaySSM CUDA verify launch failed: {err}"
