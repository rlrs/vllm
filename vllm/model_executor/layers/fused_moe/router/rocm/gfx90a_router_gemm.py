# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Low-latency BF16 router GEMM for AMD CDNA2.

The tuned shape is ``[M, 6144] @ [256, 6144].T`` for ``1 <= M <= 2048``.
Accumulation and output are FP32 so routing does not lose precision through an
intermediate BF16 output.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

GFX90A_ROUTER_HIDDEN_SIZE = 6144
GFX90A_ROUTER_NUM_EXPERTS = 256
GFX90A_ROUTER_MAX_TOKENS = 2048


@dataclass(frozen=True)
class Gfx90aRouterGemmConfig:
    """Launch parameters for one measured token bucket."""

    block_m: int
    block_n: int
    block_k: int
    split_k: int
    num_warps: int
    num_stages: int = 1
    waves_per_eu: int = 1
    group_m: int = 1
    matrix_instr_nonkdim: int = 16
    kpack: int = 1
    cache_modifier: str | None = None
    reduce_block_m: int | None = None
    reduce_block_n: int | None = None
    reduce_num_warps: int | None = None


# These configurations were measured on one MI250X GCD. Bucket keys are upper
# bounds so an unmeasured token count never dispatches to a smaller shape.
GFX90A_ROUTER_GEMM_CONFIGS: dict[int, Gfx90aRouterGemmConfig] = {
    1: Gfx90aRouterGemmConfig(16, 64, 32, 16, 4, waves_per_eu=2),
    2: Gfx90aRouterGemmConfig(16, 64, 32, 16, 4, waves_per_eu=2),
    4: Gfx90aRouterGemmConfig(16, 64, 64, 16, 4),
    8: Gfx90aRouterGemmConfig(16, 64, 64, 16, 4),
    16: Gfx90aRouterGemmConfig(16, 64, 64, 16, 4),
    32: Gfx90aRouterGemmConfig(
        32,
        32,
        128,
        12,
        4,
        num_stages=2,
        waves_per_eu=0,
        kpack=2,
        cache_modifier=".cg",
        reduce_block_m=16,
        reduce_block_n=32,
        reduce_num_warps=8,
    ),
    64: Gfx90aRouterGemmConfig(
        32,
        32,
        128,
        12,
        4,
        num_stages=2,
        waves_per_eu=2,
        kpack=2,
        reduce_block_m=16,
        reduce_block_n=32,
        reduce_num_warps=8,
    ),
    128: Gfx90aRouterGemmConfig(
        64,
        32,
        128,
        12,
        4,
        num_stages=2,
        waves_per_eu=0,
        kpack=2,
        cache_modifier=".cg",
        reduce_block_m=16,
        reduce_block_n=32,
        reduce_num_warps=4,
    ),
    256: Gfx90aRouterGemmConfig(
        32,
        64,
        128,
        12,
        4,
        waves_per_eu=0,
        kpack=2,
        cache_modifier=".cg",
        reduce_block_m=16,
        reduce_block_n=32,
        reduce_num_warps=4,
    ),
    512: Gfx90aRouterGemmConfig(
        64,
        64,
        128,
        3,
        8,
        reduce_block_m=32,
        reduce_block_n=64,
        reduce_num_warps=4,
    ),
    1024: Gfx90aRouterGemmConfig(
        64,
        128,
        64,
        2,
        8,
        num_stages=2,
        kpack=2,
    ),
    2048: Gfx90aRouterGemmConfig(64, 64, 64, 2, 8),
}
GFX90A_ROUTER_GEMM_TOKEN_BUCKETS = tuple(GFX90A_ROUTER_GEMM_CONFIGS)


def _on_gfx90a() -> bool:
    if not current_platform.is_rocm():
        return False

    from vllm.platforms.rocm import on_gfx90a

    return on_gfx90a()


def select_gfx90a_router_gemm_config(
    num_tokens: int,
) -> Gfx90aRouterGemmConfig:
    """Return the smallest measured bucket containing ``num_tokens``."""

    if not 0 < num_tokens <= GFX90A_ROUTER_MAX_TOKENS:
        raise ValueError(
            f"num_tokens must be in [1, {GFX90A_ROUTER_MAX_TOKENS}], got {num_tokens}"
        )
    token_bucket = next(
        bucket for bucket in GFX90A_ROUTER_GEMM_TOKEN_BUCKETS if num_tokens <= bucket
    )
    return GFX90A_ROUTER_GEMM_CONFIGS[token_bucket]


def is_gfx90a_router_gemm_supported(
    input_size: int,
    output_size: int,
    weight_dtype: torch.dtype,
    out_dtype: torch.dtype | None,
    bias: bool,
) -> bool:
    """Return whether a ``GateLinear`` instance can use this kernel."""

    return (
        _on_gfx90a()
        and not bias
        and input_size == GFX90A_ROUTER_HIDDEN_SIZE
        and output_size == GFX90A_ROUTER_NUM_EXPERTS
        and weight_dtype == torch.bfloat16
        and out_dtype == torch.float32
    )


@triton.jit
def _router_gemm_split_k_kernel(
    hidden_ptr,
    weight_ptr,
    partial_ptr,
    num_tokens,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    CACHE_CG: tl.constexpr,
):
    expert_block = tl.program_id(0)
    token_block = tl.program_id(1)
    split_id = tl.program_id(2)

    token_offsets = token_block * BLOCK_M + tl.arange(0, BLOCK_M)
    expert_offsets = expert_block * BLOCK_N + tl.arange(0, BLOCK_N)
    split_extent = HIDDEN_SIZE // SPLIT_K
    split_start = split_id * split_extent
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for split_offset in range(0, split_extent, BLOCK_K):
        k_offsets = split_start + split_offset + tl.arange(0, BLOCK_K)
        hidden = tl.load(
            hidden_ptr + token_offsets[:, None] * HIDDEN_SIZE + k_offsets[None, :],
            mask=token_offsets[:, None] < num_tokens,
            other=0.0,
        )
        if CACHE_CG:
            weight = tl.load(
                weight_ptr + expert_offsets[:, None] * HIDDEN_SIZE + k_offsets[None, :],
                cache_modifier=".cg",
            )
        else:
            weight = tl.load(
                weight_ptr + expert_offsets[:, None] * HIDDEN_SIZE + k_offsets[None, :],
            )
        accumulator += tl.dot(hidden, tl.trans(weight), out_dtype=tl.float32)

    partial_offsets = (
        split_id * num_tokens * NUM_EXPERTS
        + token_offsets[:, None] * NUM_EXPERTS
        + expert_offsets[None, :]
    )
    tl.store(
        partial_ptr + partial_offsets,
        accumulator,
        mask=token_offsets[:, None] < num_tokens,
    )


@triton.jit
def _router_gemm_reduce_split_k_kernel(
    partial_ptr,
    output_ptr,
    num_tokens,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    expert_block = tl.program_id(0)
    token_block = tl.program_id(1)
    token_offsets = token_block * BLOCK_M + tl.arange(0, BLOCK_M)
    expert_offsets = expert_block * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets = token_offsets[:, None] * NUM_EXPERTS + expert_offsets[None, :]
    mask = token_offsets[:, None] < num_tokens

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for split_id in range(0, SPLIT_K):
        accumulator += tl.load(
            partial_ptr + split_id * num_tokens * NUM_EXPERTS + offsets,
            mask=mask,
            other=0.0,
        )
    tl.store(output_ptr + offsets, accumulator, mask=mask)


@triton.jit
def _router_gemm_no_split_kernel(
    hidden_ptr,
    weight_ptr,
    output_ptr,
    num_tokens,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    GROUP_M: tl.constexpr,
    CACHE_CG: tl.constexpr,
):
    program_id = tl.program_id(0)
    token_block_count = tl.cdiv(num_tokens, BLOCK_M)
    expert_block_count = tl.cdiv(NUM_EXPERTS, BLOCK_N)
    programs_per_group = GROUP_M * expert_block_count
    group_id = program_id // programs_per_group
    first_token_block = group_id * GROUP_M
    token_blocks_in_group = tl.minimum(token_block_count - first_token_block, GROUP_M)
    token_block = (
        first_token_block + (program_id % programs_per_group) % token_blocks_in_group
    )
    expert_block = (program_id % programs_per_group) // token_blocks_in_group
    token_offsets = token_block * BLOCK_M + tl.arange(0, BLOCK_M)
    expert_offsets = expert_block * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, HIDDEN_SIZE, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        hidden = tl.load(
            hidden_ptr + token_offsets[:, None] * HIDDEN_SIZE + k_offsets[None, :],
            mask=token_offsets[:, None] < num_tokens,
            other=0.0,
        )
        if CACHE_CG:
            weight = tl.load(
                weight_ptr + expert_offsets[:, None] * HIDDEN_SIZE + k_offsets[None, :],
                cache_modifier=".cg",
            )
        else:
            weight = tl.load(
                weight_ptr + expert_offsets[:, None] * HIDDEN_SIZE + k_offsets[None, :],
            )
        accumulator += tl.dot(hidden, tl.trans(weight), out_dtype=tl.float32)

    offsets = token_offsets[:, None] * NUM_EXPERTS + expert_offsets[None, :]
    tl.store(
        output_ptr + offsets,
        accumulator,
        mask=token_offsets[:, None] < num_tokens,
    )


def _launch_gfx90a_router_gemm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    config: Gfx90aRouterGemmConfig,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    output = torch.empty(
        (num_tokens, GFX90A_ROUTER_NUM_EXPERTS),
        dtype=torch.float32,
        device=hidden_states.device,
    )
    grid = (
        triton.cdiv(GFX90A_ROUTER_NUM_EXPERTS, config.block_n),
        triton.cdiv(num_tokens, config.block_m),
    )
    launch_options = {
        "num_warps": config.num_warps,
        "num_stages": config.num_stages,
        "waves_per_eu": config.waves_per_eu,
        "matrix_instr_nonkdim": config.matrix_instr_nonkdim,
        "kpack": config.kpack,
    }
    if config.split_k == 1:
        grouped_grid = (
            triton.cdiv(num_tokens, config.block_m)
            * triton.cdiv(GFX90A_ROUTER_NUM_EXPERTS, config.block_n),
        )
        _router_gemm_no_split_kernel[grouped_grid](
            hidden_states,
            weight,
            output,
            num_tokens,
            BLOCK_M=config.block_m,
            BLOCK_N=config.block_n,
            BLOCK_K=config.block_k,
            HIDDEN_SIZE=GFX90A_ROUTER_HIDDEN_SIZE,
            NUM_EXPERTS=GFX90A_ROUTER_NUM_EXPERTS,
            GROUP_M=config.group_m,
            CACHE_CG=config.cache_modifier == ".cg",
            **launch_options,
        )
        return output

    partial = torch.empty(
        (config.split_k, num_tokens, GFX90A_ROUTER_NUM_EXPERTS),
        dtype=torch.float32,
        device=hidden_states.device,
    )
    _router_gemm_split_k_kernel[(*grid, config.split_k)](
        hidden_states,
        weight,
        partial,
        num_tokens,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        BLOCK_K=config.block_k,
        HIDDEN_SIZE=GFX90A_ROUTER_HIDDEN_SIZE,
        NUM_EXPERTS=GFX90A_ROUTER_NUM_EXPERTS,
        SPLIT_K=config.split_k,
        CACHE_CG=config.cache_modifier == ".cg",
        **launch_options,
    )
    reduce_block_m = config.reduce_block_m or config.block_m
    reduce_block_n = config.reduce_block_n or config.block_n
    reduce_num_warps = config.reduce_num_warps or config.num_warps
    reduce_grid = (
        triton.cdiv(GFX90A_ROUTER_NUM_EXPERTS, reduce_block_n),
        triton.cdiv(num_tokens, reduce_block_m),
    )
    _router_gemm_reduce_split_k_kernel[reduce_grid](
        partial,
        output,
        num_tokens,
        BLOCK_M=reduce_block_m,
        BLOCK_N=reduce_block_n,
        NUM_EXPERTS=GFX90A_ROUTER_NUM_EXPERTS,
        SPLIT_K=config.split_k,
        num_warps=reduce_num_warps,
        num_stages=1,
        waves_per_eu=1,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
    return output


def _validate_inputs(hidden_states: torch.Tensor, weight: torch.Tensor) -> None:
    if not _on_gfx90a() or hidden_states.device.type != "cuda":
        raise ValueError("hidden_states must be on a gfx90a ROCm GPU")
    if torch.version.hip is None:
        raise ValueError("hidden_states must be on a gfx90a ROCm GPU")
    if hidden_states.ndim != 2 or hidden_states.shape[1] != (GFX90A_ROUTER_HIDDEN_SIZE):
        raise ValueError(
            f"hidden_states must have shape [M, {GFX90A_ROUTER_HIDDEN_SIZE}]"
        )
    if not 0 < hidden_states.shape[0] <= GFX90A_ROUTER_MAX_TOKENS:
        raise ValueError(
            f"hidden_states.shape[0] must be in [1, {GFX90A_ROUTER_MAX_TOKENS}]"
        )
    if hidden_states.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("hidden_states and weight must use torch.bfloat16")
    if not hidden_states.is_contiguous() or not weight.is_contiguous():
        raise ValueError("hidden_states and weight must be contiguous")
    if weight.shape != (
        GFX90A_ROUTER_NUM_EXPERTS,
        GFX90A_ROUTER_HIDDEN_SIZE,
    ):
        raise ValueError(
            "weight must have shape "
            f"[{GFX90A_ROUTER_NUM_EXPERTS}, {GFX90A_ROUTER_HIDDEN_SIZE}]"
        )
    if hidden_states.device != weight.device:
        raise ValueError("hidden_states and weight must be on the same device")


def gfx90a_router_gemm_impl(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Compute the tuned router GEMM with FP32 accumulation and output."""

    _validate_inputs(hidden_states, weight)
    config = select_gfx90a_router_gemm_config(hidden_states.shape[0])
    return _launch_gfx90a_router_gemm(hidden_states, weight, config)


def gfx90a_router_gemm_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return hidden_states.new_empty(
        (*hidden_states.shape[:-1], weight.shape[0]),
        dtype=torch.float32,
    )


def gfx90a_router_gemm_dispatch_impl(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Dispatch supported token counts and preserve FP32 fallback semantics."""

    if (
        hidden_states.ndim == 2
        and hidden_states.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and weight.is_contiguous()
        and hidden_states.shape[1] == GFX90A_ROUTER_HIDDEN_SIZE
        and weight.shape == (GFX90A_ROUTER_NUM_EXPERTS, GFX90A_ROUTER_HIDDEN_SIZE)
        and hidden_states.device == weight.device
        and 0 < hidden_states.shape[0] <= GFX90A_ROUTER_MAX_TOKENS
    ):
        return gfx90a_router_gemm_impl(hidden_states, weight)
    return torch.nn.functional.linear(hidden_states.float(), weight.float())


if _on_gfx90a():
    direct_register_custom_op(
        op_name="gfx90a_router_gemm_dispatch",
        op_func=gfx90a_router_gemm_dispatch_impl,
        fake_impl=gfx90a_router_gemm_fake,
    )
