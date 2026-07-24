# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Sequence

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _smallest_positive(dtype: torch.dtype) -> float:
    zero = torch.tensor(0, dtype=dtype)
    one = torch.tensor(1, dtype=dtype)
    return float(torch.nextafter(zero, one).item())


def _on_gfx90a() -> bool:
    if not current_platform.is_rocm():
        return False

    from vllm.platforms.rocm import on_gfx90a

    return on_gfx90a()


def _require_gfx90a() -> None:
    if not _on_gfx90a():
        raise NotImplementedError(
            "accelerator FP8-to-INT8 requantization is only supported on ROCm gfx90a"
        )


def _validate_inputs(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    source_block_size: Sequence[int],
    target_group_size: int,
    output_scale_dtype: torch.dtype,
    eps: float,
    chunk_rows: int,
) -> tuple[int, int, int, tuple[int, int]]:
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError("weight must use OCP torch.float8_e4m3fn")
    if weight.ndim not in (2, 3):
        raise ValueError("weight must have shape [N, K] or [B, N, K]")
    if any(size <= 0 for size in weight.shape):
        raise ValueError("weight dimensions must be positive")
    if (
        not isinstance(source_block_size, Sequence)
        or len(source_block_size) != 2
        or any(
            not isinstance(size, int) or isinstance(size, bool) or size <= 0
            for size in source_block_size
        )
    ):
        raise ValueError("source_block_size must contain two positive integers")
    if (
        not isinstance(target_group_size, int)
        or isinstance(target_group_size, bool)
        or target_group_size <= 0
    ):
        raise ValueError("target_group_size must be a positive integer")
    if target_group_size > 256:
        raise ValueError("target_group_size must not exceed 256")
    if output_scale_dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError(
            "output_scale_dtype must be torch.float16, torch.bfloat16, or torch.float32"
        )
    if (
        not isinstance(eps, (int, float))
        or isinstance(eps, bool)
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("eps must be finite and positive")
    if (
        not isinstance(chunk_rows, int)
        or isinstance(chunk_rows, bool)
        or chunk_rows <= 0
    ):
        raise ValueError("chunk_rows must be a positive integer")
    if weight_scale.device != weight.device:
        raise ValueError("weight_scale must be on the same device as weight")
    if weight_scale.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("weight_scale must use a floating-point dtype")
    if weight_scale.ndim != weight.ndim:
        raise ValueError("weight_scale must have the same rank as weight")

    source_block_n, source_block_k = source_block_size
    batches = 1 if weight.ndim == 2 else weight.shape[0]
    out_features, in_features = weight.shape[-2:]
    expected_scale_shape = weight.shape[:-2] + (
        _ceil_div(out_features, source_block_n),
        _ceil_div(in_features, source_block_k),
    )
    if tuple(weight_scale.shape) != expected_scale_shape:
        raise ValueError(
            f"weight_scale must have shape {expected_scale_shape} for weight "
            f"shape {tuple(weight.shape)}"
        )
    if weight.device.type == "cpu":
        valid_scales = torch.isfinite(weight_scale) & (weight_scale > 0)
        if not bool(torch.all(valid_scales)):
            raise ValueError("weight_scale values must be finite and positive")
    elif weight.device.type != current_platform.device_type:
        raise ValueError(
            f"weight must be on CPU or a {current_platform.device_type} device"
        )

    return (
        batches,
        out_features,
        in_features,
        (source_block_n, source_block_k),
    )


@torch.no_grad()
def _requantize_reference(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    source_block_size: tuple[int, int],
    target_group_size: int,
    output_scale_dtype: torch.dtype,
    eps: float,
    chunk_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    source_block_n, source_block_k = source_block_size
    batched_weight = weight.unsqueeze(0) if weight.ndim == 2 else weight
    batched_scale = (
        weight_scale.unsqueeze(0) if weight_scale.ndim == 2 else weight_scale
    )
    batches, out_features, in_features = batched_weight.shape
    target_k_tiles = _ceil_div(in_features, target_group_size)
    padded_in_features = target_k_tiles * target_group_size

    quantized = torch.empty(
        batched_weight.shape,
        device=weight.device,
        dtype=torch.int8,
    )
    output_scale = torch.empty(
        (batches, out_features, target_k_tiles),
        device=weight.device,
        dtype=output_scale_dtype,
    )
    output_scale_min = _smallest_positive(output_scale_dtype)
    output_scale_max = torch.finfo(output_scale_dtype).max

    source_columns = torch.arange(in_features, device=weight.device) // source_block_k
    for batch in range(batches):
        for row_start in range(0, out_features, chunk_rows):
            row_end = min(row_start + chunk_rows, out_features)
            source_rows = (
                torch.arange(row_start, row_end, device=weight.device) // source_block_n
            )
            scales = batched_scale[batch].index_select(0, source_rows)
            scales = scales.index_select(1, source_columns).float()
            source = batched_weight[batch, row_start:row_end].float()
            if not bool(torch.all(torch.isfinite(source))):
                raise ValueError("weight values must be finite")
            decoded = source * scales
            if not bool(torch.all(torch.isfinite(decoded))):
                raise ValueError("dequantized weight values must be finite")

            if padded_in_features != in_features:
                decoded = torch.nn.functional.pad(
                    decoded,
                    (0, padded_in_features - in_features),
                )

            groups = decoded.reshape(
                row_end - row_start,
                target_k_tiles,
                target_group_size,
            )
            ideal_scale = groups.abs().amax(dim=-1).clamp_min(eps) / 127.0
            ideal_scale.clamp_min_(output_scale_min)
            if not bool(
                torch.all(
                    torch.isfinite(ideal_scale) & (ideal_scale <= output_scale_max)
                )
            ):
                raise ValueError(f"requantized scales must fit {output_scale_dtype}")

            stored_scale = ideal_scale.to(output_scale_dtype)
            if not bool(torch.all(torch.isfinite(stored_scale) & (stored_scale > 0))):
                raise ValueError(
                    f"requantized scales must remain finite and positive in "
                    f"{output_scale_dtype}"
                )

            scaled = groups / stored_scale.float().unsqueeze(-1)
            rounded = torch.sign(scaled) * torch.floor(torch.abs(scaled) + 0.5)
            rounded = rounded.clamp_(-127, 127).to(torch.int8)
            flattened = rounded.flatten(1)
            quantized[batch, row_start:row_end].copy_(flattened[:, :in_features])
            output_scale[batch, row_start:row_end].copy_(stored_scale)

    if weight.ndim == 2:
        return quantized[0], output_scale[0]
    return quantized, output_scale


@triton.jit
def _round_int8(x):
    return tl.extra.hip.libdevice.round(x).to(tl.int8)


@triton.jit
def _requantize_kernel(
    weight_ptr,
    source_scale_ptr,
    output_ptr,
    output_scale_ptr,
    invalid_ptr,
    out_features,
    in_features,
    target_k_tiles,
    total_rows,
    eps,
    weight_stride_batch: tl.int64,
    weight_stride_n: tl.int64,
    weight_stride_k: tl.int64,
    source_scale_stride_batch: tl.int64,
    source_scale_stride_n: tl.int64,
    source_scale_stride_k: tl.int64,
    output_stride_batch: tl.int64,
    output_stride_n: tl.int64,
    output_stride_k: tl.int64,
    output_scale_stride_batch: tl.int64,
    output_scale_stride_n: tl.int64,
    output_scale_stride_k: tl.int64,
    SOURCE_BLOCK_N: tl.constexpr,
    SOURCE_BLOCK_K: tl.constexpr,
    TARGET_GROUP_SIZE: tl.constexpr,
    TARGET_GROUP_BLOCK: tl.constexpr,
    OUTPUT_SCALE_MIN: tl.constexpr,
    OUTPUT_SCALE_MAX: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    row_block = tl.program_id(0)
    group_block = tl.program_id(1)
    flat_rows = row_block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    batches = flat_rows // out_features
    rows = flat_rows % out_features
    row_mask = flat_rows < total_rows

    groups = group_block * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
    elements = tl.arange(0, TARGET_GROUP_BLOCK)
    columns = groups[:, None] * TARGET_GROUP_SIZE + elements[None, :]
    group_mask = groups < target_k_tiles
    element_mask = (
        row_mask[:, None, None]
        & group_mask[None, :, None]
        & (elements[None, None, :] < TARGET_GROUP_SIZE)
        & (columns[None, :, :] < in_features)
    )

    weight = tl.load(
        weight_ptr
        + batches[:, None, None] * weight_stride_batch
        + rows[:, None, None] * weight_stride_n
        + columns[None, :, :] * weight_stride_k,
        mask=element_mask,
        other=0.0,
    ).to(tl.float32)
    source_scale = tl.load(
        source_scale_ptr
        + batches[:, None, None] * source_scale_stride_batch
        + (rows[:, None, None] // SOURCE_BLOCK_N) * source_scale_stride_n
        + (columns[None, :, :] // SOURCE_BLOCK_K) * source_scale_stride_k,
        mask=element_mask,
        other=1.0,
    ).to(tl.float32)

    float32_max = 3.4028234663852886e38
    weight_is_finite = (weight == weight) & (tl.abs(weight) <= float32_max)
    source_scale_is_valid = (
        (source_scale == source_scale)
        & (source_scale > 0.0)
        & (source_scale <= float32_max)
    )
    decoded_raw = weight * source_scale
    decoded_is_finite = (decoded_raw == decoded_raw) & (
        tl.abs(decoded_raw) <= float32_max
    )
    input_is_valid = weight_is_finite & source_scale_is_valid & decoded_is_finite
    decoded = tl.where(input_is_valid, decoded_raw, 0.0)

    absmax = tl.max(tl.abs(decoded), axis=2)
    ideal_scale = tl.maximum(
        tl.maximum(absmax, eps) / 127.0,
        OUTPUT_SCALE_MIN,
    )
    stored_scale = ideal_scale.to(output_scale_ptr.dtype.element_ty)
    stored_scale_f32 = stored_scale.to(tl.float32)
    invalid_inputs = tl.max(
        tl.where(element_mask & ~input_is_valid, 1, 0),
        axis=2,
    )
    scale_mask = row_mask[:, None] & group_mask[None, :]
    scale_is_valid = (
        scale_mask
        & (invalid_inputs == 0)
        & (ideal_scale == ideal_scale)
        & (ideal_scale > 0.0)
        & (ideal_scale <= OUTPUT_SCALE_MAX)
        & (stored_scale_f32 == stored_scale_f32)
        & (stored_scale_f32 > 0.0)
        & (stored_scale_f32 <= OUTPUT_SCALE_MAX)
    )
    program_invalid = tl.max(
        tl.max(tl.where(scale_mask & ~scale_is_valid, 1, 0), axis=1),
        axis=0,
    )
    tl.atomic_or(invalid_ptr, program_invalid, mask=program_invalid != 0)

    quantization_scale = tl.where(scale_is_valid, stored_scale_f32, 1.0)
    scaled = tl.clamp(
        decoded / quantization_scale[:, :, None],
        -127.0,
        127.0,
    )
    quantized = _round_int8(scaled)
    tl.store(
        output_ptr
        + batches[:, None, None] * output_stride_batch
        + rows[:, None, None] * output_stride_n
        + columns[None, :, :] * output_stride_k,
        quantized,
        mask=element_mask,
    )
    tl.store(
        output_scale_ptr
        + batches[:, None] * output_scale_stride_batch
        + rows[:, None] * output_scale_stride_n
        + groups[None, :] * output_scale_stride_k,
        tl.where(scale_is_valid, stored_scale, 1.0),
        mask=scale_mask,
    )


@torch.no_grad()
def requantize_block_fp8_to_int8(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    source_block_size: Sequence[int],
    *,
    target_group_size: int = 32,
    output_scale_dtype: torch.dtype = torch.float16,
    eps: float = 1.0e-12,
    chunk_rows: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Experimentally requantize block-scaled OCP E4M3FN weights for gfx90a.

    CPU inputs use the reference implementation. Accelerator inputs are
    accepted only on ROCm gfx90a. This module is intentionally not registered
    in shared quantization dispatch until a gfx90a consumer is added.

    Args:
        weight: OCP E4M3FN tensor with shape ``[N, K]`` or ``[B, N, K]``.
        weight_scale: Source scales with ceil-shaped trailing dimensions.
        source_block_size: Source scale block shape ``[block_n, block_k]``.
        target_group_size: Number of K elements per output scale.
        output_scale_dtype: Floating-point dtype for output scales.
        eps: Positive lower bound used when deriving scales.
        chunk_rows: Rows converted at once by the CPU reference.

    Returns:
        Signed INT8 weights and per-row, per-group scales.

    Raises:
        NotImplementedError: If an accelerator input is not on gfx90a.
        ValueError: If inputs violate the conversion contract.
    """
    (
        batches,
        out_features,
        in_features,
        normalized_source_block_size,
    ) = _validate_inputs(
        weight,
        weight_scale,
        source_block_size,
        target_group_size,
        output_scale_dtype,
        eps,
        chunk_rows,
    )
    if weight.device.type == "cpu":
        return _requantize_reference(
            weight,
            weight_scale,
            source_block_size=normalized_source_block_size,
            target_group_size=target_group_size,
            output_scale_dtype=output_scale_dtype,
            eps=float(eps),
            chunk_rows=chunk_rows,
        )

    _require_gfx90a()

    batched_weight = weight.unsqueeze(0) if weight.ndim == 2 else weight
    batched_scale = (
        weight_scale.unsqueeze(0) if weight_scale.ndim == 2 else weight_scale
    )
    target_k_tiles = _ceil_div(in_features, target_group_size)
    quantized = torch.empty(
        batched_weight.shape,
        device=weight.device,
        dtype=torch.int8,
    )
    output_scale = torch.empty(
        (batches, out_features, target_k_tiles),
        device=weight.device,
        dtype=output_scale_dtype,
    )
    invalid = torch.zeros((), device=weight.device, dtype=torch.int32)

    target_group_block = _next_power_of_2(target_group_size)
    block_rows = min(16, max(1, 4096 // target_group_block))
    block_groups = min(
        8,
        max(1, 4096 // (block_rows * target_group_block)),
    )
    grid = (
        triton.cdiv(batches * out_features, block_rows),
        triton.cdiv(target_k_tiles, block_groups),
    )
    source_block_n, source_block_k = normalized_source_block_size
    _requantize_kernel[grid](
        batched_weight,
        batched_scale,
        quantized,
        output_scale,
        invalid,
        out_features,
        in_features,
        target_k_tiles,
        batches * out_features,
        float(eps),
        batched_weight.stride(0),
        batched_weight.stride(1),
        batched_weight.stride(2),
        batched_scale.stride(0),
        batched_scale.stride(1),
        batched_scale.stride(2),
        quantized.stride(0),
        quantized.stride(1),
        quantized.stride(2),
        output_scale.stride(0),
        output_scale.stride(1),
        output_scale.stride(2),
        SOURCE_BLOCK_N=source_block_n,
        SOURCE_BLOCK_K=source_block_k,
        TARGET_GROUP_SIZE=target_group_size,
        TARGET_GROUP_BLOCK=target_group_block,
        OUTPUT_SCALE_MIN=_smallest_positive(output_scale_dtype),
        OUTPUT_SCALE_MAX=torch.finfo(output_scale_dtype).max,
        BLOCK_ROWS=block_rows,
        BLOCK_GROUPS=block_groups,
        num_warps=8 if target_group_block >= 32 else 4,
        num_stages=1,
    )
    if invalid.item() != 0:
        raise ValueError(
            "weight and weight_scale values must be finite, weight_scale "
            f"values must be positive, and requantized scales must fit "
            f"{output_scale_dtype}"
        )

    if weight.ndim == 2:
        return quantized[0], output_scale[0]
    return quantized, output_scale
