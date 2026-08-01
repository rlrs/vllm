# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx90a-only Triton FP8 MQA prefill fallback.

CDNA2 has no native FP8 matrix instruction. OCP E4M3 values are converted
exactly to FP16 before an FP16 MFMA with FP32 accumulation. Unlike the generic
PyTorch fallback, the kernel reduces the 32 indexer heads inside each token
tile and never materializes the ``[heads, queries, keys]`` score tensor.
"""

import functools

import torch

from vllm.triton_utils import tl, triton

_HEADS = 32
_HEAD_DIM = 128
_XLARGE_BLOCK_M = 16
_LARGE_BLOCK_M = 8
_BLOCK_M = 4
_SMALL_BLOCK_M = 2
_BLOCK_N = 64


@functools.cache
def _require_gfx90a(device_index: int) -> None:
    if torch.version.hip is None:
        raise RuntimeError("gfx90a FP8 MQA requires a ROCm PyTorch build")
    properties = torch.cuda.get_device_properties(device_index)
    architecture = str(getattr(properties, "gcnArchName", "")).split(":")[0]
    if architecture != "gfx90a":
        raise RuntimeError(
            "ROCm FP8 MQA is validated only on gfx90a; "
            f"device {device_index} reports {architecture or 'unknown'}"
        )


@triton.jit
def _fp8_mqa_logits_gfx90a_kernel(
    q_ptr,
    q_stride_query: tl.int64,
    q_stride_head: tl.int64,
    q_stride_dim: tl.int64,
    k_ptr,
    k_stride_token: tl.int64,
    k_stride_dim: tl.int64,
    scales_ptr,
    scales_stride_token: tl.int64,
    weights_ptr,
    weights_stride_query: tl.int64,
    weights_stride_head: tl.int64,
    row_starts_ptr,
    row_ends_ptr,
    logits_ptr,
    logits_stride_query: tl.int64,
    logits_stride_token: tl.int64,
    num_queries,
    num_keys,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    key_tile = tl.program_id(0)
    query_tile = tl.program_id(1)

    key_offsets = key_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    query_head_offsets = tl.arange(0, BLOCK_M * HEADS)
    query_offsets = query_tile * BLOCK_M + query_head_offsets // HEADS
    head_offsets = query_head_offsets % HEADS
    dim_offsets = tl.arange(0, HEAD_DIM)
    valid_query = query_offsets < num_queries
    valid_key = key_offsets < num_keys

    q = tl.load(
        q_ptr
        + query_offsets[:, None] * q_stride_query
        + head_offsets[:, None] * q_stride_head
        + dim_offsets[None, :] * q_stride_dim,
        mask=valid_query[:, None],
        other=0.0,
    ).to(tl.float16)
    k = tl.load(
        k_ptr
        + key_offsets[:, None] * k_stride_token
        + dim_offsets[None, :] * k_stride_dim,
        mask=valid_key[:, None],
        other=0.0,
    ).to(tl.float16)

    per_head_scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
    scales = tl.load(
        scales_ptr + key_offsets * scales_stride_token,
        mask=valid_key,
        other=0.0,
    )
    per_head_scores *= scales[None, :]
    per_head_scores = tl.maximum(per_head_scores, 0.0)
    weights = tl.load(
        weights_ptr
        + query_offsets * weights_stride_query
        + head_offsets * weights_stride_head,
        mask=valid_query,
        other=0.0,
    )
    weighted_scores = tl.reshape(
        per_head_scores * weights[:, None],
        (BLOCK_M, HEADS, BLOCK_N),
    )
    logits = tl.sum(weighted_scores, axis=1)

    tile_queries = query_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    valid_tile_query = tile_queries < num_queries
    row_start = tl.load(
        row_starts_ptr + tile_queries,
        mask=valid_tile_query,
        other=0,
    )
    row_end = tl.load(
        row_ends_ptr + tile_queries,
        mask=valid_tile_query,
        other=0,
    )
    valid = (
        valid_tile_query[:, None]
        & valid_key[None, :]
        & (key_offsets[None, :] >= row_start[:, None])
        & (key_offsets[None, :] < row_end[:, None])
    )
    logits = tl.where(valid, logits, float("-inf"))
    tl.store(
        logits_ptr
        + tile_queries[:, None] * logits_stride_query
        + key_offsets[None, :] * logits_stride_token,
        logits,
        mask=valid_tile_query[:, None] & valid_key[None, :],
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _select_block_m(num_queries: int) -> int:
    """Select the largest measured query-reuse tile without excess padding."""
    if num_queries == 1:
        return 1
    if num_queries < _BLOCK_M:
        return _SMALL_BLOCK_M
    if num_queries < _LARGE_BLOCK_M:
        return _BLOCK_M
    if num_queries < _XLARGE_BLOCK_M:
        return _LARGE_BLOCK_M
    return _XLARGE_BLOCK_M


def _select_launch_config(block_m: int) -> tuple[int, int]:
    """Return the measured wave count and occupancy target for a query tile."""
    if block_m == _XLARGE_BLOCK_M:
        return 8, 1
    return 4, 2


def can_use_fp8_mqa_gfx90a(
    q: object,
    k_fp8: object,
    scales: object,
    weights: object,
    row_starts: object,
    row_ends: object,
) -> bool:
    """Return whether inputs match the complete measured GLM indexer contract."""
    tensors = (q, k_fp8, scales, weights, row_starts, row_ends)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        return False
    assert isinstance(q, torch.Tensor)
    assert isinstance(k_fp8, torch.Tensor)
    assert isinstance(scales, torch.Tensor)
    assert isinstance(weights, torch.Tensor)
    assert isinstance(row_starts, torch.Tensor)
    assert isinstance(row_ends, torch.Tensor)

    if q.device.type != "cuda" or q.dtype != torch.float8_e4m3fn or q.ndim != 3:
        return False
    num_queries, heads, head_dim = q.shape
    if (heads, head_dim) != (_HEADS, _HEAD_DIM) or not q.is_contiguous():
        return False

    if (
        k_fp8.device != q.device
        or k_fp8.dtype != torch.float8_e4m3fn
        or k_fp8.ndim != 2
        or k_fp8.shape[1] != head_dim
        or not k_fp8.is_contiguous()
    ):
        return False
    num_keys = k_fp8.shape[0]
    if num_queries <= 0 or num_keys <= 0:
        return False

    if (
        scales.device != q.device
        or scales.dtype != torch.float32
        or scales.numel() != num_keys
        or not scales.is_contiguous()
    ):
        return False
    if (
        weights.device != q.device
        or weights.dtype != torch.float32
        or tuple(weights.shape) != (num_queries, heads)
        or not weights.is_contiguous()
    ):
        return False
    for bounds in (row_starts, row_ends):
        if (
            bounds.device != q.device
            or bounds.dtype != torch.int32
            or tuple(bounds.shape) != (num_queries,)
            or not bounds.is_contiguous()
        ):
            return False
    return True


def _validate_fp8_mqa_inputs(
    q: torch.Tensor,
    k_fp8: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
) -> tuple[int, int]:
    _require(q.device.type == "cuda", "q must be on a ROCm GPU")
    _require(q.dtype == torch.float8_e4m3fn, "q must use OCP float8_e4m3fn")
    _require(q.ndim == 3, "q must have shape [queries, heads, head_dim]")
    num_queries, heads, head_dim = q.shape
    _require(heads == _HEADS, "only 32 indexer heads are supported")
    _require(head_dim == _HEAD_DIM, "only indexer head dimension 128 is supported")
    _require(num_queries > 0, "q must contain at least one query")
    _require(q.is_contiguous(), "q must be contiguous")

    _require(k_fp8.device == q.device, "k_fp8 must be on the same device as q")
    _require(
        k_fp8.dtype == torch.float8_e4m3fn,
        "k_fp8 must use OCP float8_e4m3fn",
    )
    _require(
        k_fp8.ndim == 2 and k_fp8.shape[1] == head_dim,
        "k_fp8 must have shape [keys, 128]",
    )
    num_keys = k_fp8.shape[0]
    _require(num_keys > 0, "k_fp8 must contain at least one key")
    _require(k_fp8.is_contiguous(), "k_fp8 must be contiguous")

    _require(scales.device == q.device, "scales must be on the same device as q")
    _require(scales.dtype == torch.float32, "scales must use torch.float32")
    _require(scales.numel() == num_keys, "scales must contain one value per key")
    _require(scales.is_contiguous(), "scales must be contiguous")
    _require(weights.device == q.device, "weights must be on the same device as q")
    _require(weights.dtype == torch.float32, "weights must use torch.float32")
    _require(
        tuple(weights.shape) == (num_queries, heads),
        "weights must have shape [queries, 32]",
    )
    _require(weights.is_contiguous(), "weights must be contiguous")

    for name, bounds in (("row_starts", row_starts), ("row_ends", row_ends)):
        _require(bounds.device == q.device, f"{name} must be on the same device as q")
        _require(bounds.dtype == torch.int32, f"{name} must use torch.int32")
        _require(
            tuple(bounds.shape) == (num_queries,),
            f"{name} must have shape [queries]",
        )
        _require(bounds.is_contiguous(), f"{name} must be contiguous")
    return num_queries, num_keys


def fp8_mqa_logits_gfx90a(
    q: torch.Tensor,
    k_fp8: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
) -> torch.Tensor:
    """Compute sparse-indexer prefill logits without a head-sized workspace."""
    num_queries, num_keys = _validate_fp8_mqa_inputs(
        q,
        k_fp8,
        scales,
        weights,
        row_starts,
        row_ends,
    )
    device_index = q.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    _require_gfx90a(device_index)

    scales = scales.reshape(num_keys)
    logits = torch.empty(
        (num_queries, num_keys),
        device=q.device,
        dtype=torch.float32,
    )
    block_m = _select_block_m(num_queries)
    grid = (
        triton.cdiv(num_keys, _BLOCK_N),
        triton.cdiv(num_queries, block_m),
    )
    num_warps, waves_per_eu = _select_launch_config(block_m)
    _fp8_mqa_logits_gfx90a_kernel[grid](
        q,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_fp8,
        k_fp8.stride(0),
        k_fp8.stride(1),
        scales,
        scales.stride(0),
        weights,
        weights.stride(0),
        weights.stride(1),
        row_starts,
        row_ends,
        logits,
        logits.stride(0),
        logits.stride(1),
        num_queries,
        num_keys,
        HEADS=_HEADS,
        HEAD_DIM=_HEAD_DIM,
        BLOCK_M=block_m,
        BLOCK_N=_BLOCK_N,
        num_warps=num_warps,
        num_stages=1,
        waves_per_eu=waves_per_eu,
    )
    return logits


def try_fp8_mqa_logits_gfx90a(
    q: torch.Tensor,
    k_fp8: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
) -> torch.Tensor | None:
    """Run the gfx90a kernel only when the full measured contract matches."""
    if not can_use_fp8_mqa_gfx90a(
        q,
        k_fp8,
        scales,
        weights,
        row_starts,
        row_ends,
    ):
        return None
    return fp8_mqa_logits_gfx90a(
        q,
        k_fp8,
        scales,
        weights,
        row_starts,
        row_ends,
    )
