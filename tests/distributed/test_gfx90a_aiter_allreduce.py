# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.distributed.device_communicators.cuda_communicator import (
    should_use_gfx90a_aiter_allreduce,
)


@pytest.mark.parametrize("elements", [4096, 32768, 4_194_304])
def test_gfx90a_aiter_allreduce_accepts_valid_tp8_bf16_sizes(elements):
    inp = torch.empty(elements, dtype=torch.bfloat16)
    assert should_use_gfx90a_aiter_allreduce(8, inp)


@pytest.mark.parametrize("elements", [4095, 4_194_305])
def test_gfx90a_aiter_allreduce_rejects_other_sizes(elements):
    inp = torch.empty(elements, dtype=torch.bfloat16)
    assert not should_use_gfx90a_aiter_allreduce(8, inp)


def test_gfx90a_aiter_allreduce_rejects_other_inputs():
    assert not should_use_gfx90a_aiter_allreduce(
        4, torch.empty(4096, dtype=torch.bfloat16)
    )
    assert not should_use_gfx90a_aiter_allreduce(
        8, torch.empty(4096, dtype=torch.float16)
    )
    assert not should_use_gfx90a_aiter_allreduce(
        8, torch.empty((4096, 2), dtype=torch.bfloat16)[:, 0]
    )
