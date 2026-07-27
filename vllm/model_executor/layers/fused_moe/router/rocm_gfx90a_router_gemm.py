# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Large-batch BF16-to-FP32 router GEMM for AMD gfx90a."""

import torch
import torch.nn.functional as F

from vllm.utils.torch_utils import direct_register_custom_op

GFX90A_ROUTER_HIDDEN_SIZE = 4096
GFX90A_ROUTER_NUM_EXPERTS = 512
GFX90A_ROUTER_MIN_AITER_TOKENS = 513
GFX90A_ROUTER_MAX_AITER_TOKENS = 32768

_SMALL_CONFIG = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 64,
    "GROUP_SIZE_M": 1,
    "num_warps": 4,
    "num_stages": 2,
    "waves_per_eu": 2,
    "matrix_instr_nonkdim": 16,
    "cache_modifier": None,
    "NUM_KSPLIT": 1,
    "kpack": 1,
    "SPLITK_BLOCK_SIZE": GFX90A_ROUTER_HIDDEN_SIZE,
}
_LARGE_CONFIG = {
    "BLOCK_SIZE_M": 128,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 64,
    "GROUP_SIZE_M": 1,
    "num_warps": 8,
    "num_stages": 2,
    "waves_per_eu": 1,
    "matrix_instr_nonkdim": 16,
    "cache_modifier": None,
    "NUM_KSPLIT": 1,
    "kpack": 1,
    "SPLITK_BLOCK_SIZE": GFX90A_ROUTER_HIDDEN_SIZE,
}
_CUSTOM_OP_REGISTERED = False


def select_gfx90a_router_gemm_config(num_tokens: int) -> dict[str, object]:
    """Select the measured launch for a supported large router batch."""
    if (
        not GFX90A_ROUTER_MIN_AITER_TOKENS
        <= num_tokens
        <= (GFX90A_ROUTER_MAX_AITER_TOKENS)
    ):
        raise ValueError(
            "num_tokens must be in "
            f"[{GFX90A_ROUTER_MIN_AITER_TOKENS}, "
            f"{GFX90A_ROUTER_MAX_AITER_TOKENS}], got {num_tokens}"
        )
    return (_SMALL_CONFIG if num_tokens <= 4096 else _LARGE_CONFIG).copy()


def gfx90a_router_gemm_dispatch_impl(
    hidden_states: torch.Tensor,
    weight_fp32: torch.Tensor,
    weight_bf16: torch.Tensor,
) -> torch.Tensor:
    """Use tensor cores for measured large batches and FP32 weights otherwise."""
    num_tokens = hidden_states.shape[0]
    if (
        not GFX90A_ROUTER_MIN_AITER_TOKENS
        <= num_tokens
        <= (GFX90A_ROUTER_MAX_AITER_TOKENS)
    ):
        return F.linear(hidden_states.float(), weight_fp32)

    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    return gemm_a16w16(
        hidden_states,
        weight_bf16,
        dtype=torch.float32,
        config=select_gfx90a_router_gemm_config(num_tokens),
        backend="triton",
    )


def gfx90a_router_gemm_dispatch_fake(
    hidden_states: torch.Tensor,
    weight_fp32: torch.Tensor,
    weight_bf16: torch.Tensor,
) -> torch.Tensor:
    del weight_bf16
    return hidden_states.new_empty(
        (hidden_states.shape[0], weight_fp32.shape[0]),
        dtype=torch.float32,
    )


def register_gfx90a_router_gemm() -> None:
    """Register the compile-safe runtime token-count dispatch."""
    global _CUSTOM_OP_REGISTERED
    if _CUSTOM_OP_REGISTERED:
        return
    direct_register_custom_op(
        op_name="gfx90a_router_gemm_dispatch",
        op_func=gfx90a_router_gemm_dispatch_impl,
        fake_impl=gfx90a_router_gemm_dispatch_fake,
    )
    _CUSTOM_OP_REGISTERED = True
