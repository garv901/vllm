# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt tails that run as decode must have their ReplaySSM trackers reset.

A cached prefill checkpoint holds valid conv/recurrent states but arbitrary ring
trackers. Dropping the source column makes `reset_new_slots` treat the slot as
fresh, so the trackers are reset after the state has been copied.
"""

from types import SimpleNamespace

import numpy as np
import torch

from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState


def _run(tails: list[bool], idx_mapping: list[int], src: list[int]) -> list[int]:
    state = SimpleNamespace(
        device=torch.device("cpu"), _mamba_src_col_gpu=torch.tensor(src)
    )
    batch = SimpleNamespace(
        prefill_runs_as_decode_np=np.array(tails),
        idx_mapping=torch.tensor(idx_mapping, dtype=torch.int32),
    )
    MambaHybridModelState._drop_replayssm_source_for_prefill_tails(state, batch)
    return state._mamba_src_col_gpu.tolist()


def test_only_prefill_tail_slots_lose_their_source():
    # Batch rows 0 and 2 are tails; they live in slots 3 and 0.
    assert _run([True, False, True], [3, 1, 0], [5, 6, 7, 8]) == [-1, 6, 7, -1]


def test_no_tail_is_a_no_op():
    assert _run([False, False], [1, 0], [5, 6]) == [5, 6]
