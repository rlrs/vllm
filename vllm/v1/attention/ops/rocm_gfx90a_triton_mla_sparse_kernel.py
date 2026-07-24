# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx90a-only Triton sparse MLA entry point.

The SM80/SM121 NVIDIA-owned parent remains unchanged. This module owns the
CDNA2 launch configuration and fails closed on every direct call made on
another architecture.
"""

import functools

import torch

from vllm.triton_utils import LOG2E, LOGE2, tl, triton
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.ops.triton_mla_sparse_kernel import (
    _BLOCK_DMODEL,
    _BLOCK_DPE,
    _BLOCK_DV,
    _BLOCK_H,
    _DIM_QK,
    _MERGE_BLOCK_DV_TILE,
    _MERGE_BLOCK_H,
    _MIN_BLOCK_N,
    _NUM_MERGE_DV_TILES,
    _choose_num_kv_splits,
    _sparse_mla_compute_tile,
    _sparse_mla_merge_kernel,
)

_GFX90A_FINAL_BLOCK_N = 16
_GFX90A_FINAL_NUM_WARPS = 4
_GFX90A_FINAL_NUM_STAGES = 1
_GFX90A_SPLIT_BLOCK_N = 32
_GFX90A_SPLIT_NUM_WARPS = 4
_GFX90A_SPLIT_NUM_STAGES = 1
_GFX90A_ACTIVE_TOPK_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048)


@functools.cache
def _require_gfx90a(device_index: int) -> None:
    if torch.version.hip is None:
        raise RuntimeError("gfx90a sparse MLA requires a ROCm PyTorch build")
    properties = torch.cuda.get_device_properties(device_index)
    architecture = str(getattr(properties, "gcnArchName", "")).split(":")[0]
    if architecture != "gfx90a":
        raise RuntimeError(
            "ROCm Triton sparse MLA is validated only on gfx90a; "
            f"device {device_index} reports {architecture or 'unknown'}"
        )


def _gfx90a_active_topk_bucket(
    index_topk: int,
    max_num_selected: int | None,
) -> int:
    """Return a proven selected-slot bound or fail closed to the full top-k."""
    if (
        type(max_num_selected) is not int
        or max_num_selected < 0
        or max_num_selected > index_topk
    ):
        return index_topk
    for bucket in _GFX90A_ACTIVE_TOPK_BUCKETS:
        if max_num_selected <= bucket <= index_topk:
            return bucket
    return index_topk


def _gfx90a_kernel_topk(
    index_topk: int,
    max_num_selected: int | None,
    num_kv_splits: int,
) -> int:
    if num_kv_splits != 1:
        return index_topk
    return _gfx90a_active_topk_bucket(index_topk, max_num_selected)


@triton.jit
def _gfx90a_sparse_mla_kernel_final(
    q_buffer,
    k_buffer,
    indices_ptr,
    out_ptr,
    seq_kv,
    h_q,
    stride_q_token,
    stride_q_head,
    stride_kv_token,
    stride_kv_head,
    stride_out_token,
    stride_out_head,
    stride_indices_token,
    stride_indices_head,
    sm_scale,
    index_topk: tl.constexpr,
    kv_group_num: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
):
    """Single-pass sparse MLA using the measured CDNA2 launch shape."""
    cur_q = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    cur_kv_head_id = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)

    VALID_BLOCK_H: tl.constexpr = BLOCK_H if kv_group_num > BLOCK_H else kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = (cur_head < (cur_head_id + 1) * VALID_BLOCK_H) & (cur_head < h_q)

    acc, e_max, e_sum = _sparse_mla_compute_tile(
        q_buffer,
        k_buffer,
        indices_ptr,
        cur_q,
        cur_head,
        cur_kv_head_id,
        mask_h,
        0,
        index_topk,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_kv_head,
        stride_indices_token,
        stride_indices_head,
        sm_scale,
        BLOCK_H,
        BLOCK_N,
        BLOCK_DV,
        BLOCK_DMODEL,
        BLOCK_DPE,
    )

    e_sum_safe = tl.where(e_sum > 0, e_sum, 1.0)
    offs_dv = tl.arange(0, BLOCK_DV)
    tl.store(
        out_ptr
        + cur_q * stride_out_token
        + cur_head[:, None] * stride_out_head
        + offs_dv[None, :],
        (acc / e_sum_safe[:, None]).to(tl.bfloat16),
        mask=mask_h[:, None],
    )


@triton.jit
def _gfx90a_sparse_mla_kernel_split(
    q_buffer,
    k_buffer,
    indices_ptr,
    mid_out_ptr,
    seq_kv,
    h_q,
    stride_q_token,
    stride_q_head,
    stride_kv_token,
    stride_kv_head,
    stride_mid_token,
    stride_mid_head,
    stride_mid_split,
    stride_indices_token,
    stride_indices_head,
    sm_scale,
    index_topk: tl.constexpr,
    NUM_KV_SPLITS: tl.constexpr,
    kv_group_num: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    LOGE2: tl.constexpr,
):
    """Split-KV stage 1 using a CDNA2-safe one-stage pipeline."""
    cur_q = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    split_kv_id = tl.program_id(2)
    cur_kv_head_id = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)

    VALID_BLOCK_H: tl.constexpr = BLOCK_H if kv_group_num > BLOCK_H else kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = (cur_head < (cur_head_id + 1) * VALID_BLOCK_H) & (cur_head < h_q)

    split_topk: tl.constexpr = tl.cdiv(index_topk, NUM_KV_SPLITS)
    split_start = split_kv_id * split_topk
    split_end = tl.minimum(split_start + split_topk, index_topk)

    acc, e_max, e_sum = _sparse_mla_compute_tile(
        q_buffer,
        k_buffer,
        indices_ptr,
        cur_q,
        cur_head,
        cur_kv_head_id,
        mask_h,
        split_start,
        split_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_kv_head,
        stride_indices_token,
        stride_indices_head,
        sm_scale,
        BLOCK_H,
        BLOCK_N,
        BLOCK_DV,
        BLOCK_DMODEL,
        BLOCK_DPE,
    )

    e_sum_safe = tl.where(e_sum > 0, e_sum, 1.0)
    offs_dv = tl.arange(0, BLOCK_DV)
    mid_base_2d = (
        mid_out_ptr
        + cur_q * stride_mid_token
        + cur_head[:, None] * stride_mid_head
        + split_kv_id * stride_mid_split
    )
    tl.store(
        mid_base_2d + offs_dv[None, :],
        acc / e_sum_safe[:, None],
        mask=mask_h[:, None],
    )
    mid_lse_ptr = (
        mid_out_ptr
        + cur_q * stride_mid_token
        + cur_head * stride_mid_head
        + split_kv_id * stride_mid_split
        + BLOCK_DV
    )
    tl.store(
        mid_lse_ptr,
        (e_max + tl.log2(e_sum)) * LOGE2,
        mask=mask_h,
    )


def rocm_gfx90a_triton_mla_sparse_attention(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    num_kv_splits: int | None = None,
    sm_count: int | None = None,
    max_num_selected: int | None = None,
) -> torch.Tensor:
    """Run the sparse MLA kernel only for its validated gfx90a contract.

    ``max_num_selected`` may bound the compact valid prefix of every indices
    row. Invalid or unproven bounds fail closed to the full indices width.
    """
    if q.device.type != "cuda":
        raise ValueError("gfx90a sparse MLA inputs must be on a ROCm GPU")
    device_index = q.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    _require_gfx90a(device_index)

    if kv.device != q.device or indices.device != q.device:
        raise ValueError("q, kv, and indices must be on the same ROCm GPU")
    if q.dtype != torch.bfloat16:
        raise ValueError(f"q must use torch.bfloat16, got {q.dtype}")
    if kv.dtype != torch.bfloat16:
        raise ValueError(f"kv must use torch.bfloat16, got {kv.dtype}")
    if indices.dtype != torch.int32:
        raise ValueError(f"indices must use torch.int32, got {indices.dtype}")
    if q.ndim != 3:
        raise ValueError(
            "gfx90a sparse MLA requires q shape [num_tokens, num_heads, 576], "
            f"got {tuple(q.shape)}"
        )
    num_tokens, num_heads_q, dim_qk = q.shape
    if dim_qk != _DIM_QK:
        raise ValueError(f"gfx90a sparse MLA requires dim_qk={_DIM_QK}, got {dim_qk}")
    if kv.ndim != 3 or kv.shape[1:] != (1, _DIM_QK):
        raise ValueError(
            "gfx90a sparse MLA requires kv shape [seq_kv, 1, 576], "
            f"got {tuple(kv.shape)}"
        )
    if indices.ndim != 3 or indices.shape[:2] != (num_tokens, 1):
        raise ValueError(
            "gfx90a sparse MLA requires indices shape [num_tokens, 1, topk], "
            f"got {tuple(indices.shape)}"
        )
    index_topk = indices.shape[2]
    if index_topk % _MIN_BLOCK_N != 0:
        raise ValueError(f"topk ({index_topk}) must be a multiple of {_MIN_BLOCK_N}")

    kv_group_num = num_heads_q
    num_head_groups = triton.cdiv(num_heads_q, min(_BLOCK_H, kv_group_num))
    if num_kv_splits is None or num_kv_splits == 0:
        if sm_count is None:
            sm_count = num_compute_units(device_index)
        num_kv_splits = _choose_num_kv_splits(
            num_tokens,
            num_head_groups,
            index_topk,
            sm_count,
        )

    if (
        type(num_kv_splits) is not int
        or num_kv_splits < 1
        or index_topk % num_kv_splits != 0
    ):
        raise ValueError(
            "num_kv_splits must be a positive divisor of topk; "
            f"got num_kv_splits={num_kv_splits}, topk={index_topk}"
        )

    kernel_topk = _gfx90a_kernel_topk(
        index_topk,
        max_num_selected,
        num_kv_splits,
    )

    out = torch.empty(
        (num_tokens, num_heads_q, _BLOCK_DV),
        dtype=torch.bfloat16,
        device=q.device,
    )
    if num_kv_splits != 1:
        mid_out = torch.empty(
            (num_tokens, num_heads_q, num_kv_splits, _BLOCK_DV + 1),
            dtype=torch.float32,
            device=q.device,
        )
        _gfx90a_sparse_mla_kernel_split[(num_tokens, num_head_groups, num_kv_splits)](
            q_buffer=q,
            k_buffer=kv,
            indices_ptr=indices,
            mid_out_ptr=mid_out,
            seq_kv=kv.shape[0],
            h_q=num_heads_q,
            stride_q_token=q.stride(0),
            stride_q_head=q.stride(1),
            stride_kv_token=kv.stride(0),
            stride_kv_head=kv.stride(1),
            stride_mid_token=mid_out.stride(0),
            stride_mid_head=mid_out.stride(1),
            stride_mid_split=mid_out.stride(2),
            stride_indices_token=indices.stride(0),
            stride_indices_head=indices.stride(1),
            sm_scale=sm_scale * LOG2E,
            index_topk=index_topk,
            NUM_KV_SPLITS=num_kv_splits,
            kv_group_num=kv_group_num,
            BLOCK_H=_BLOCK_H,
            BLOCK_N=_GFX90A_SPLIT_BLOCK_N,
            BLOCK_DV=_BLOCK_DV,
            BLOCK_DMODEL=_BLOCK_DMODEL,
            BLOCK_DPE=_BLOCK_DPE,
            LOGE2=LOGE2,
            num_warps=_GFX90A_SPLIT_NUM_WARPS,
            num_stages=_GFX90A_SPLIT_NUM_STAGES,
        )
        _sparse_mla_merge_kernel[(num_tokens, num_heads_q, _NUM_MERGE_DV_TILES)](
            mid_out_ptr=mid_out,
            out_ptr=out,
            h_q=num_heads_q,
            stride_mid_token=mid_out.stride(0),
            stride_mid_head=mid_out.stride(1),
            stride_mid_split=mid_out.stride(2),
            stride_out_token=out.stride(0),
            stride_out_head=out.stride(1),
            NUM_KV_SPLITS=num_kv_splits,
            kv_group_num=kv_group_num,
            BLOCK_H=_MERGE_BLOCK_H,
            BLOCK_DV=_BLOCK_DV,
            BLOCK_DV_TILE=_MERGE_BLOCK_DV_TILE,
            num_warps=2,
        )
        return out

    _gfx90a_sparse_mla_kernel_final[(num_tokens, num_head_groups)](
        q_buffer=q,
        k_buffer=kv,
        indices_ptr=indices,
        out_ptr=out,
        seq_kv=kv.shape[0],
        h_q=num_heads_q,
        stride_q_token=q.stride(0),
        stride_q_head=q.stride(1),
        stride_kv_token=kv.stride(0),
        stride_kv_head=kv.stride(1),
        stride_out_token=out.stride(0),
        stride_out_head=out.stride(1),
        stride_indices_token=indices.stride(0),
        stride_indices_head=indices.stride(1),
        sm_scale=sm_scale * LOG2E,
        index_topk=kernel_topk,
        kv_group_num=kv_group_num,
        BLOCK_H=_BLOCK_H,
        BLOCK_N=_GFX90A_FINAL_BLOCK_N,
        BLOCK_DV=_BLOCK_DV,
        BLOCK_DMODEL=_BLOCK_DMODEL,
        BLOCK_DPE=_BLOCK_DPE,
        num_warps=_GFX90A_FINAL_NUM_WARPS,
        num_stages=_GFX90A_FINAL_NUM_STAGES,
    )
    return out
