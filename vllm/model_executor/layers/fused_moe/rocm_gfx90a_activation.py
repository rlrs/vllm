# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MoE activations tuned for AMD gfx90a."""

import torch

from vllm.triton_utils import tl, triton

# The fused kernel becomes faster than separate ReLU and square kernels once
# the activation is large enough to amortize its additional store. Triton uses
# 32-bit offsets here, so retain the eager implementation for larger tensors.
_MIN_RELU2_ELEMENTS = 30_000_000
_MAX_RELU2_ELEMENTS = torch.iinfo(torch.int32).max
_EP_RELU2_PROGRAMS = 8192


@triton.jit
def _relu2_kernel(
    input_ptr,
    output_ptr,
    elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < elements
    values = tl.load(input_ptr + offsets, mask=mask)
    activated = tl.maximum(values, 0.0)
    tl.store(input_ptr + offsets, activated, mask=mask)
    tl.store(output_ptr + offsets, activated * activated, mask=mask)


@triton.jit
def _ep_relu2_kernel(
    input_ptr,
    output_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    total_rows,
    width: tl.constexpr,
    block_size_m: tl.constexpr,
    block_n: tl.constexpr,
    num_column_blocks: tl.constexpr,
):
    task = tl.program_id(0)
    task_count = tl.load(num_tokens_post_padded_ptr) * num_column_blocks
    stride = tl.num_programs(0)

    while task < task_count:
        sorted_position = task // num_column_blocks
        column_block = task % num_column_blocks
        expert = tl.load(expert_ids_ptr + sorted_position // block_size_m)

        if expert >= 0:
            row = tl.load(sorted_token_ids_ptr + sorted_position)
            columns = column_block * block_n + tl.arange(0, block_n)
            mask = (row < total_rows) & (columns < width)
            offsets = row * width + columns
            values = tl.load(input_ptr + offsets, mask=mask)
            activated = tl.maximum(values, 0.0)
            tl.store(input_ptr + offsets, activated, mask=mask)
            tl.store(output_ptr + offsets, activated * activated, mask=mask)

        task += stride


def can_use_fused_relu2(output: torch.Tensor, input: torch.Tensor) -> bool:
    """Return whether the gfx90a fused ReLU-squared kernel supports the tensors."""
    elements = input.numel()
    return (
        input.dtype == torch.bfloat16
        and output.dtype == input.dtype
        and output.shape == input.shape
        and input.is_cuda
        and input.is_contiguous()
        and output.is_contiguous()
        and input.device == output.device
        and input.data_ptr() != output.data_ptr()
        and _MIN_RELU2_ELEMENTS <= elements <= _MAX_RELU2_ELEMENTS
    )


def can_use_ep_fused_relu2(
    output: torch.Tensor,
    input: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    block_size_m: int,
) -> bool:
    """Return whether expert assignment can limit the fused activation."""
    return (
        can_use_fused_relu2(output, input)
        and isinstance(block_size_m, int)
        and block_size_m > 0
        and sorted_token_ids.dtype == torch.int32
        and sorted_token_ids.ndim == 1
        and sorted_token_ids.is_contiguous()
        and expert_ids.dtype == torch.int32
        and expert_ids.ndim == 1
        and expert_ids.is_contiguous()
        and num_tokens_post_padded.dtype == torch.int32
        and num_tokens_post_padded.shape == (1,)
        and num_tokens_post_padded.is_contiguous()
        and sorted_token_ids.device == input.device
        and expert_ids.device == input.device
        and num_tokens_post_padded.device == input.device
    )


def fused_relu2(output: torch.Tensor, input: torch.Tensor) -> None:
    """Compute ReLU-squared while preserving the eager path in-place ReLU."""
    elements = input.numel()
    _relu2_kernel[(triton.cdiv(elements, 1024),)](
        input,
        output,
        elements,
        BLOCK_SIZE=1024,
        num_warps=4,
    )


def ep_fused_relu2(
    output: torch.Tensor,
    input: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    block_size_m: int,
) -> None:
    """Apply ReLU-squared only to rows assigned to local experts."""
    width = input.shape[1]
    block_n = 1024
    num_column_blocks = triton.cdiv(width, block_n)
    max_tasks = sorted_token_ids.numel() * num_column_blocks
    programs = min(_EP_RELU2_PROGRAMS, max_tasks)
    _ep_relu2_kernel[(programs,)](
        input,
        output,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        input.shape[0],
        width=width,
        block_size_m=block_size_m,
        block_n=block_n,
        num_column_blocks=num_column_blocks,
        num_warps=4,
    )
