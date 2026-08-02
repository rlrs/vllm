# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx90a-only Triton FP8 paged-MQA decode fallback.

The query/key tiling and packed-cache interpretation follow ROCm/AITER's
``pa_mqa_logits`` operator:
https://github.com/ROCm/aiter/blob/main/aiter/ops/triton/_triton_kernels/attention/pa_mqa_logits.py
The adapted portions retain the following MIT-license notice:

Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

CDNA2 has no native FP8 matrix instruction. OCP E4M3 values are converted
exactly to FP16 before an FP16 MFMA with FP32 accumulation.
"""

import functools

import torch

from vllm.triton_utils import tl, triton


@functools.cache
def _require_gfx90a(device_index: int) -> None:
    if torch.version.hip is None:
        raise RuntimeError("gfx90a FP8 paged MQA requires a ROCm PyTorch build")
    properties = torch.cuda.get_device_properties(device_index)
    architecture = str(getattr(properties, "gcnArchName", "")).split(":")[0]
    if architecture != "gfx90a":
        raise RuntimeError(
            "ROCm FP8 paged MQA is validated only on gfx90a; "
            f"device {device_index} reports {architecture or 'unknown'}"
        )


@triton.jit
def _fp8_paged_mqa_logits_gfx90a_kernel(
    q_ptr,
    q_stride_batch: tl.int64,
    q_stride_head: tl.int64,
    q_stride_dim: tl.int64,
    cache_values_ptr,
    cache_values_stride_block: tl.int64,
    cache_values_stride_element: tl.int64,
    cache_scales_ptr,
    cache_scales_stride_block: tl.int64,
    cache_scales_stride_token: tl.int64,
    weights_ptr,
    weights_stride_batch: tl.int64,
    weights_stride_head: tl.int64,
    context_lens_ptr,
    context_lens_stride_batch: tl.int64,
    context_lens_stride_token: tl.int64,
    block_tables_ptr,
    block_tables_stride_batch: tl.int64,
    block_tables_stride_page: tl.int64,
    logits_ptr,
    logits_stride_batch: tl.int64,
    logits_stride_token: tl.int64,
    num_cache_blocks,
    max_model_len,
    NEXT_N: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SEQ_LENS_2D: tl.constexpr,
):
    logical_page = tl.program_id(0)
    query_idx = tl.program_id(1)
    batch_idx = query_idx // NEXT_N
    token_idx = query_idx % NEXT_N

    head_offsets = tl.arange(0, HEADS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    token_offsets = tl.arange(0, BLOCK_SIZE)
    logical_tokens = logical_page * BLOCK_SIZE + token_offsets
    if SEQ_LENS_2D:
        context_len = tl.load(
            context_lens_ptr
            + batch_idx * context_lens_stride_batch
            + token_idx * context_lens_stride_token
        )
    else:
        request_len = tl.load(context_lens_ptr + batch_idx * context_lens_stride_batch)
        context_len = request_len - NEXT_N + token_idx + 1
    context_len = tl.maximum(context_len, 0)
    # During CUDA graph capture the host-side grid bound is max_model_len.
    # Return before loading q/cache or issuing an MFMA for inactive pages.
    if logical_page * BLOCK_SIZE >= context_len:
        return
    valid_tokens = (logical_tokens < context_len) & (logical_tokens < max_model_len)

    physical_block = tl.load(
        block_tables_ptr
        + batch_idx * block_tables_stride_batch
        + logical_page * block_tables_stride_page,
        mask=(logical_page * BLOCK_SIZE < context_len)
        & (logical_page * BLOCK_SIZE < max_model_len),
        other=0,
    ).to(tl.int64)
    valid_block = (physical_block >= 0) & (physical_block < num_cache_blocks)
    cache_mask = valid_tokens[:, None] & valid_block

    q = tl.load(
        q_ptr
        + query_idx * q_stride_batch
        + head_offsets[:, None] * q_stride_head
        + dim_offsets[None, :] * q_stride_dim
    ).to(tl.float16)

    # vLLM's ROCm indexer cache writer uses
    # [token_tile, head_tile, token_in_tile, byte_in_head_tile] for block
    # sizes above one. Both tile dimensions are fixed at 16.
    token_tile_size: tl.constexpr = 16
    head_tile_size: tl.constexpr = 16
    shuffled_offsets = (
        (token_offsets[:, None] // token_tile_size) * token_tile_size * HEAD_DIM
        + (dim_offsets[None, :] // head_tile_size) * token_tile_size * head_tile_size
        + (token_offsets[:, None] % token_tile_size) * head_tile_size
        + dim_offsets[None, :] % head_tile_size
    )
    cache_values = tl.load(
        cache_values_ptr
        + physical_block * cache_values_stride_block
        + shuffled_offsets * cache_values_stride_element,
        mask=cache_mask,
        other=0.0,
    ).to(tl.float16)

    per_head_scores = tl.dot(
        q,
        tl.trans(cache_values),
        out_dtype=tl.float32,
    )
    per_head_scores = tl.maximum(per_head_scores, 0.0)
    weights = tl.load(
        weights_ptr
        + query_idx * weights_stride_batch
        + head_offsets * weights_stride_head
    )
    logits = tl.sum(per_head_scores * weights[:, None], axis=0)
    scales = tl.load(
        cache_scales_ptr
        + physical_block * cache_scales_stride_block
        + token_offsets * cache_scales_stride_token,
        mask=valid_tokens & valid_block,
        other=0.0,
    )
    logits *= scales
    logits = tl.where(valid_tokens & valid_block, logits, float("-inf"))
    tl.store(
        logits_ptr
        + query_idx * logits_stride_batch
        + logical_tokens * logits_stride_token,
        logits,
        mask=logical_tokens < max_model_len,
    )


@triton.jit
def _fp8_token_paged_mqa_logits_gfx90a_kernel(
    q_ptr,
    q_stride_batch: tl.int64,
    q_stride_head: tl.int64,
    q_stride_dim: tl.int64,
    cache_values_ptr,
    cache_values_stride_block: tl.int64,
    cache_values_stride_element: tl.int64,
    cache_scales_ptr,
    cache_scales_stride_block: tl.int64,
    weights_ptr,
    weights_stride_batch: tl.int64,
    weights_stride_head: tl.int64,
    context_lens_ptr,
    context_lens_stride_batch: tl.int64,
    context_lens_stride_token: tl.int64,
    block_tables_ptr,
    block_tables_stride_batch: tl.int64,
    block_tables_stride_page: tl.int64,
    logits_ptr,
    logits_stride_batch: tl.int64,
    logits_stride_token: tl.int64,
    num_cache_blocks,
    max_model_len,
    NEXT_N: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TOKENS_PER_PROGRAM: tl.constexpr,
    SEQ_LENS_2D: tl.constexpr,
):
    token_tile = tl.program_id(0)
    query_idx = tl.program_id(1)
    batch_idx = query_idx // NEXT_N
    token_idx = query_idx % NEXT_N

    head_offsets = tl.arange(0, HEADS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    token_offsets = tl.arange(0, TOKENS_PER_PROGRAM)
    logical_tokens = token_tile * TOKENS_PER_PROGRAM + token_offsets
    if SEQ_LENS_2D:
        context_len = tl.load(
            context_lens_ptr
            + batch_idx * context_lens_stride_batch
            + token_idx * context_lens_stride_token
        )
    else:
        request_len = tl.load(context_lens_ptr + batch_idx * context_lens_stride_batch)
        context_len = request_len - NEXT_N + token_idx + 1
    context_len = tl.maximum(context_len, 0)
    # Keep captured full-capacity grids cheap for short active contexts.
    if token_tile * TOKENS_PER_PROGRAM >= context_len:
        return
    valid_tokens = (logical_tokens < context_len) & (logical_tokens < max_model_len)

    # With one token per physical page, adjacent logical tokens may map to
    # arbitrary blocks. Gather 16 pages to keep the MFMA tile useful.
    physical_blocks = tl.load(
        block_tables_ptr
        + batch_idx * block_tables_stride_batch
        + logical_tokens * block_tables_stride_page,
        mask=valid_tokens,
        other=0,
    ).to(tl.int64)
    valid_blocks = (physical_blocks >= 0) & (physical_blocks < num_cache_blocks)
    cache_mask = valid_tokens[:, None] & valid_blocks[:, None]

    q = tl.load(
        q_ptr
        + query_idx * q_stride_batch
        + head_offsets[:, None] * q_stride_head
        + dim_offsets[None, :] * q_stride_dim
    ).to(tl.float16)
    cache_values = tl.load(
        cache_values_ptr
        + physical_blocks[:, None] * cache_values_stride_block
        + dim_offsets[None, :] * cache_values_stride_element,
        mask=cache_mask,
        other=0.0,
    ).to(tl.float16)

    per_head_scores = tl.dot(
        q,
        tl.trans(cache_values),
        out_dtype=tl.float32,
    )
    per_head_scores = tl.maximum(per_head_scores, 0.0)
    weights = tl.load(
        weights_ptr
        + query_idx * weights_stride_batch
        + head_offsets * weights_stride_head
    )
    logits = tl.sum(per_head_scores * weights[:, None], axis=0)
    scales = tl.load(
        cache_scales_ptr + physical_blocks * cache_scales_stride_block,
        mask=valid_tokens & valid_blocks,
        other=0.0,
    )
    logits *= scales
    logits = tl.where(valid_tokens & valid_blocks, logits, float("-inf"))
    tl.store(
        logits_ptr
        + query_idx * logits_stride_batch
        + logical_tokens * logits_stride_token,
        logits,
        mask=logical_tokens < max_model_len,
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def can_use_fp8_paged_mqa_gfx90a(
    q: object,
    kv_cache: object,
    weights: object,
    context_lens: object,
    block_tables: object,
    max_model_len: object,
) -> bool:
    """Return whether inputs match the complete measured decode contract."""
    tensors = (q, kv_cache, weights, context_lens, block_tables)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        return False
    assert isinstance(q, torch.Tensor)
    assert isinstance(kv_cache, torch.Tensor)
    assert isinstance(weights, torch.Tensor)
    assert isinstance(context_lens, torch.Tensor)
    assert isinstance(block_tables, torch.Tensor)

    if q.device.type != "cuda" or q.dtype != torch.float8_e4m3fn or q.ndim != 4:
        return False
    batch_size, next_n, heads, head_dim = q.shape
    if next_n not in (1, 2, 3, 4) or (heads, head_dim) != (32, 128):
        return False
    if not q.is_contiguous():
        return False

    if (
        kv_cache.device != q.device
        or kv_cache.dtype != torch.uint8
        or kv_cache.ndim != 4
    ):
        return False
    block_size = kv_cache.shape[1]
    if block_size not in (1, 16, 32, 64):
        return False
    if tuple(kv_cache.shape[2:]) != (1, head_dim + 4):
        return False
    if not kv_cache.is_contiguous():
        return False

    if (
        weights.device != q.device
        or weights.dtype != torch.float32
        or tuple(weights.shape) != (batch_size * next_n, heads)
        or not weights.is_contiguous()
    ):
        return False
    if (
        context_lens.device != q.device
        or context_lens.dtype != torch.int32
        or not context_lens.is_contiguous()
    ):
        return False
    if context_lens.ndim == 1:
        if context_lens.shape[0] != batch_size:
            return False
    elif context_lens.ndim == 2:
        if tuple(context_lens.shape) != (batch_size, next_n):
            return False
    else:
        return False
    if (
        block_tables.device != q.device
        or block_tables.dtype != torch.int32
        or block_tables.ndim != 2
        or block_tables.shape[0] != batch_size
        or not block_tables.is_contiguous()
    ):
        return False
    return (
        type(max_model_len) is int
        and max_model_len > 0
        and max_model_len <= block_tables.shape[1] * block_size
    )


def _validate_fp8_paged_mqa_inputs(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
) -> tuple[int, int, int, int, int, torch.Tensor]:
    _require(q.device.type == "cuda", "q must be on a ROCm GPU")
    _require(
        q.dtype == torch.float8_e4m3fn,
        "q must use OCP torch.float8_e4m3fn",
    )
    _require(
        q.ndim == 4,
        "q must have shape [batch, next_n, heads, head_dim]",
    )
    batch_size, next_n, heads, head_dim = q.shape
    _require(
        next_n in (1, 2, 3, 4),
        "only next_n in {1, 2, 3, 4} decode is supported",
    )
    _require(heads == 32, "only 32 indexer heads are supported")
    _require(
        head_dim == 128,
        "only indexer head dimension 128 is supported",
    )
    _require(q.is_contiguous(), "q must be contiguous")

    _require(
        kv_cache.device == q.device,
        "kv_cache must be on the same device as q",
    )
    _require(
        kv_cache.dtype == torch.uint8,
        "kv_cache must use packed uint8 storage",
    )
    block_size = kv_cache.shape[1] if kv_cache.ndim == 4 else 0
    packed_row_shape = tuple(kv_cache.shape[2:])
    _require(
        block_size in (1, 16, 32, 64) and packed_row_shape == (1, head_dim + 4),
        "kv_cache must have shape [num_blocks, block_size, 1, 132] "
        "with block_size in "
        f"{{1, 16, 32, 64}}; got {tuple(kv_cache.shape)}",
    )
    _require(kv_cache.is_contiguous(), "kv_cache must be contiguous")

    _require(
        weights.device == q.device,
        "weights must be on the same device as q",
    )
    _require(weights.dtype == torch.float32, "weights must use torch.float32")
    _require(
        tuple(weights.shape) == (batch_size * next_n, heads),
        "weights must have shape [batch * next_n, 32]",
    )
    _require(weights.is_contiguous(), "weights must be contiguous")

    _require(
        context_lens.device == q.device,
        "context_lens must remain on the same GPU as q",
    )
    _require(
        context_lens.dtype == torch.int32,
        "context_lens must use torch.int32",
    )
    _require(
        context_lens.is_contiguous(),
        "context_lens must be contiguous",
    )
    _require(
        (context_lens.ndim == 1 and context_lens.shape[0] == batch_size)
        or (
            context_lens.ndim == 2 and tuple(context_lens.shape) == (batch_size, next_n)
        ),
        "context_lens must have shape [batch] or [batch, next_n]",
    )

    _require(
        block_tables.device == q.device,
        "block_tables must be on the same device as q",
    )
    _require(
        block_tables.dtype == torch.int32,
        "block_tables must use torch.int32",
    )
    _require(
        block_tables.ndim == 2 and block_tables.shape[0] == batch_size,
        "block_tables must have shape [batch, max_pages]",
    )
    _require(block_tables.is_contiguous(), "block_tables must be contiguous")
    _require(isinstance(max_model_len, int), "max_model_len must be an integer")
    _require(max_model_len > 0, "max_model_len must be positive")
    _require(
        max_model_len <= block_tables.shape[1] * block_size,
        "block_tables do not cover max_model_len",
    )
    return (
        batch_size,
        next_n,
        heads,
        head_dim,
        block_size,
        context_lens,
    )


def fp8_paged_mqa_logits_gfx90a(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    max_context_len: int | None = None,
) -> torch.Tensor:
    """Compute sparse-indexer decode logits on gfx90a.

    ``max_context_len`` must be a CPU-side upper bound for every value in
    ``context_lens``. The caller may omit it to launch for ``max_model_len``.
    """
    (
        batch_size,
        next_n,
        heads,
        head_dim,
        block_size,
        context_lens,
    ) = _validate_fp8_paged_mqa_inputs(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        max_model_len,
    )
    if max_context_len is None:
        max_context_len = max_model_len
    _require(
        type(max_context_len) is int,
        "max_context_len must be an integer",
    )
    _require(max_context_len > 0, "max_context_len must be positive")
    _require(
        max_context_len <= max_model_len,
        "max_context_len must not exceed max_model_len",
    )
    device_index = q.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    _require_gfx90a(device_index)

    packed_cache = kv_cache.view(kv_cache.shape[0], -1)
    value_width = block_size * head_dim
    cache_values = packed_cache[:, :value_width].view(torch.float8_e4m3fn)
    cache_scales = packed_cache[:, value_width:].view(torch.float32)
    num_queries = batch_size * next_n
    q_decode = q.reshape(num_queries, heads, head_dim)
    logits = torch.full(
        (num_queries, max_model_len),
        float("-inf"),
        device=q.device,
        dtype=torch.float32,
    )

    if block_size == 1:
        tokens_per_program = 16
        grid = (
            triton.cdiv(max_context_len, tokens_per_program),
            num_queries,
        )
        _fp8_token_paged_mqa_logits_gfx90a_kernel[grid](
            q_decode,
            q_decode.stride(0),
            q_decode.stride(1),
            q_decode.stride(2),
            cache_values,
            cache_values.stride(0),
            cache_values.stride(1),
            cache_scales,
            cache_scales.stride(0),
            weights,
            weights.stride(0),
            weights.stride(1),
            context_lens,
            context_lens.stride(0),
            context_lens.stride(1) if context_lens.ndim == 2 else 0,
            block_tables,
            block_tables.stride(0),
            block_tables.stride(1),
            logits,
            logits.stride(0),
            logits.stride(1),
            kv_cache.shape[0],
            max_model_len=max_model_len,
            NEXT_N=next_n,
            HEADS=heads,
            HEAD_DIM=head_dim,
            TOKENS_PER_PROGRAM=tokens_per_program,
            SEQ_LENS_2D=context_lens.ndim == 2,
            num_warps=4,
            waves_per_eu=2,
        )
    else:
        grid = (
            triton.cdiv(max_context_len, block_size),
            num_queries,
        )
        launch_config = {
            "num_warps": 4,
            "waves_per_eu": 2,
        }
        if next_n > 1 and block_size == 16:
            launch_config = {
                "num_warps": 2,
                "num_stages": 1,
                "waves_per_eu": 4,
                "matrix_instr_nonkdim": 16,
                "kpack": 1,
            }
        _fp8_paged_mqa_logits_gfx90a_kernel[grid](
            q_decode,
            q_decode.stride(0),
            q_decode.stride(1),
            q_decode.stride(2),
            cache_values,
            cache_values.stride(0),
            cache_values.stride(1),
            cache_scales,
            cache_scales.stride(0),
            cache_scales.stride(1),
            weights,
            weights.stride(0),
            weights.stride(1),
            context_lens,
            context_lens.stride(0),
            context_lens.stride(1) if context_lens.ndim == 2 else 0,
            block_tables,
            block_tables.stride(0),
            block_tables.stride(1),
            logits,
            logits.stride(0),
            logits.stride(1),
            kv_cache.shape[0],
            max_model_len=max_model_len,
            NEXT_N=next_n,
            HEADS=heads,
            HEAD_DIM=head_dim,
            BLOCK_SIZE=block_size,
            SEQ_LENS_2D=context_lens.ndim == 2,
            **launch_config,
        )
    return logits


def try_fp8_paged_mqa_logits_gfx90a(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    max_context_len: int | None = None,
) -> torch.Tensor | None:
    """Run the gfx90a kernel when the full measured contract matches."""
    if not can_use_fp8_paged_mqa_gfx90a(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        max_model_len,
    ):
        return None
    if max_context_len is not None and (
        type(max_context_len) is not int
        or max_context_len <= 0
        or max_context_len > max_model_len
    ):
        return None
    return fp8_paged_mqa_logits_gfx90a(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        max_model_len,
        max_context_len=max_context_len,
    )
