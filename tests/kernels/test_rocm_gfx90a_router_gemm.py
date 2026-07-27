# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.fused_moe.router.rocm_gfx90a_router_gemm import (
    GFX90A_ROUTER_HIDDEN_SIZE,
    GFX90A_ROUTER_MAX_AITER_TOKENS,
    GFX90A_ROUTER_MIN_AITER_TOKENS,
    GFX90A_ROUTER_NUM_EXPERTS,
    gfx90a_router_gemm_dispatch_impl,
    select_gfx90a_router_gemm_config,
)
from vllm.platforms import current_platform


def _require_gfx90a() -> None:
    if not current_platform.is_rocm():
        pytest.skip("ROCm required")

    from vllm.platforms.rocm import on_gfx90a

    if not on_gfx90a():
        pytest.skip("gfx90a required")


@pytest.mark.parametrize(
    "num_tokens,expected_block_m",
    [
        (GFX90A_ROUTER_MIN_AITER_TOKENS, 64),
        (4096, 64),
        (4097, 128),
        (GFX90A_ROUTER_MAX_AITER_TOKENS, 128),
    ],
)
def test_gfx90a_router_gemm_config(
    num_tokens: int,
    expected_block_m: int,
) -> None:
    config = select_gfx90a_router_gemm_config(num_tokens)
    assert config["BLOCK_SIZE_M"] == expected_block_m


@pytest.mark.parametrize(
    "num_tokens",
    [
        GFX90A_ROUTER_MIN_AITER_TOKENS - 1,
        GFX90A_ROUTER_MAX_AITER_TOKENS + 1,
    ],
)
def test_gfx90a_router_gemm_config_rejects_other_batches(
    num_tokens: int,
) -> None:
    with pytest.raises(ValueError, match="num_tokens"):
        select_gfx90a_router_gemm_config(num_tokens)


@pytest.mark.parametrize("num_tokens", [512, 513, 4096, 32768, 32769])
@torch.inference_mode()
def test_gfx90a_router_gemm(num_tokens: int) -> None:
    _require_gfx90a()
    torch.manual_seed(0)
    hidden_states = torch.randn(
        num_tokens,
        GFX90A_ROUTER_HIDDEN_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    weight_bf16 = torch.randn(
        GFX90A_ROUTER_NUM_EXPERTS,
        GFX90A_ROUTER_HIDDEN_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    weight_fp32 = weight_bf16.float()

    output = gfx90a_router_gemm_dispatch_impl(
        hidden_states,
        weight_fp32,
        weight_bf16,
    )
    reference = F.linear(hidden_states.float(), weight_fp32)

    assert output.dtype == torch.float32
    torch.testing.assert_close(output, reference, rtol=2e-3, atol=0.25)
