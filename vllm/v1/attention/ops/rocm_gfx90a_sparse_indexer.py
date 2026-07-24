# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx90a-only sparse-indexer integration and short-context fast path."""

import functools

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

# Keep in sync with kSplitWorkThreshold in csrc/libtorch_stable/sampler.cu.
_MULTI_BLOCK_TOPK_THRESHOLD = 200 * 1000


@functools.cache
def _require_gfx90a(device_index: int) -> None:
    if torch.version.hip is None:
        raise RuntimeError("gfx90a sparse indexer requires a ROCm PyTorch build")
    properties = torch.cuda.get_device_properties(device_index)
    architecture = str(getattr(properties, "gcnArchName", "")).split(":")[0]
    if architecture != "gfx90a":
        raise RuntimeError(
            "ROCm sparse-indexer fallback is validated only on gfx90a; "
            f"device {device_index} reports {architecture or 'unknown'}"
        )


@functools.cache
def register_gfx90a_sparse_indexer_op() -> None:
    """Register the non-AITER ROCm indexer under a gfx90a-specific name."""
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        rocm_aiter_sparse_attn_indexer,
        rocm_aiter_sparse_attn_indexer_fake,
    )

    direct_register_custom_op(
        op_name="rocm_gfx90a_sparse_attn_indexer",
        op_func=rocm_aiter_sparse_attn_indexer,
        mutates_args=["kv_cache", "topk_indices_buffer"],
        fake_impl=rocm_aiter_sparse_attn_indexer_fake,
        dispatch_key=current_platform.dispatch_key,
    )


@triton.jit
def _fill_short_context_topk_indices_gfx90a_kernel(
    output_ptr,
    output_stride_row: tl.int64,
    output_stride_col: tl.int64,
    seq_lens_ptr,
    seq_lens_stride_batch: tl.int64,
    seq_lens_stride_token: tl.int64,
    NEXT_N: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    SEQ_LENS_2D: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    batch_idx = row // NEXT_N
    token_idx = row % NEXT_N

    if SEQ_LENS_2D:
        context_len = tl.load(
            seq_lens_ptr
            + batch_idx * seq_lens_stride_batch
            + token_idx * seq_lens_stride_token
        )
    else:
        request_len = tl.load(seq_lens_ptr + batch_idx * seq_lens_stride_batch)
        context_len = request_len - NEXT_N + token_idx + 1
    context_len = tl.maximum(context_len, 0)

    values = tl.where(column < context_len, column, -1)
    tl.store(
        output_ptr + row * output_stride_row + column * output_stride_col,
        values,
        mask=column < TOPK,
    )


def try_fill_short_context_topk_indices_gfx90a(
    output: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    next_n: int,
    max_context_len: int,
    max_model_len: int,
    topk_tokens: int,
    global_seq_lens: torch.Tensor | None,
    full_cudagraph: bool,
) -> bool:
    """Fill the exact identity top-k result when every candidate is selected.

    The native selector preserves identity order below its multi-block
    threshold. At or above that threshold it merges score-bearing partial
    results, so this path fails closed to preserve output order as well as the
    selected set.
    """
    if (
        global_seq_lens is not None
        or full_cudagraph
        or type(next_n) is not int
        or next_n <= 0
        or type(max_context_len) is not int
        or max_context_len < 0
        or type(max_model_len) is not int
        or max_model_len <= 0
        or max_model_len >= _MULTI_BLOCK_TOPK_THRESHOLD
        or type(topk_tokens) is not int
        or topk_tokens <= 0
        or max_context_len > topk_tokens
    ):
        return False
    if (
        not isinstance(output, torch.Tensor)
        or not isinstance(seq_lens, torch.Tensor)
        or output.device.type != "cuda"
        or seq_lens.device != output.device
        or output.dtype != torch.int32
        or seq_lens.dtype != torch.int32
        or output.ndim != 2
        or output.shape[0] == 0
        or output.shape[1] < topk_tokens
        or output.shape[0] % next_n != 0
        or not output.is_contiguous()
        or not seq_lens.is_contiguous()
    ):
        return False

    batch_size = output.shape[0] // next_n
    if seq_lens.ndim == 1:
        if seq_lens.shape[0] != batch_size:
            return False
        seq_lens_stride_token = 0
    elif seq_lens.ndim == 2:
        if tuple(seq_lens.shape) != (batch_size, next_n):
            return False
        seq_lens_stride_token = seq_lens.stride(1)
    else:
        return False

    device_index = output.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    _require_gfx90a(device_index)

    block = 256
    grid = (output.shape[0], triton.cdiv(topk_tokens, block))
    _fill_short_context_topk_indices_gfx90a_kernel[grid](
        output,
        output.stride(0),
        output.stride(1),
        seq_lens,
        seq_lens.stride(0),
        seq_lens_stride_token,
        NEXT_N=next_n,
        TOPK=topk_tokens,
        BLOCK=block,
        SEQ_LENS_2D=seq_lens.ndim == 2,
        num_warps=4,
    )
    return True
