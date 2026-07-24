# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.rocm_gfx90a_fp8_int8 import (
    _on_gfx90a,
    _require_gfx90a,
    requantize_block_fp8_to_int8,
)
from vllm.platforms import current_platform

_MODULE = "vllm.model_executor.layers.quantization.utils.rocm_gfx90a_fp8_int8"


def _make_block_fp8_weight(
    out_features: int,
    in_features: int,
    source_block_size: tuple[int, int],
    *,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    block_n, block_k = source_block_size
    padded_n = (out_features + block_n - 1) // block_n * block_n
    padded_k = (in_features + block_k - 1) // block_k * block_k
    weight = torch.zeros((padded_n, padded_k), dtype=torch.float32)
    weight[:out_features, :in_features] = torch.randn(
        (out_features, in_features),
        generator=generator,
    )
    blocks = weight.reshape(
        padded_n // block_n,
        block_n,
        padded_k // block_k,
        block_k,
    )
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scale = blocks.abs().amax(dim=(1, 3)).clamp_min(1.0e-12) / fp8_max
    quantized = (
        (blocks / scale[:, None, :, None])
        .clamp(-fp8_max, fp8_max)
        .to(torch.float8_e4m3fn)
        .reshape(padded_n, padded_k)
    )
    return (
        quantized[:out_features, :in_features].contiguous(),
        scale.contiguous(),
    )


def _dequantize_blocks(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: tuple[int, int],
) -> torch.Tensor:
    block_n, block_k = block_size
    expanded_scale = scale.float().repeat_interleave(block_n, dim=-2)
    expanded_scale = expanded_scale.repeat_interleave(block_k, dim=-1)
    return weight.float() * expanded_scale[..., : weight.shape[-2], : weight.shape[-1]]


def test_reference_handles_partial_and_crossing_groups():
    source_block_size = (4, 8)
    target_group_size = 5
    weight, source_scale = _make_block_fp8_weight(
        7,
        19,
        source_block_size,
        seed=11,
    )

    quantized, target_scale = requantize_block_fp8_to_int8(
        weight,
        source_scale,
        source_block_size,
        target_group_size=target_group_size,
    )

    assert quantized.dtype == torch.int8
    assert quantized.shape == weight.shape
    assert target_scale.dtype == torch.float16
    assert target_scale.shape == (7, 4)
    expected = _dequantize_blocks(weight, source_scale, source_block_size)
    actual = _dequantize_blocks(
        quantized,
        target_scale,
        (1, target_group_size),
    )
    relative_l2 = torch.linalg.vector_norm(
        actual - expected
    ) / torch.linalg.vector_norm(expected)
    assert relative_l2.item() < 0.01


def test_reference_supports_batched_strided_inputs():
    source_block_size = (4, 8)
    matrices = [
        _make_block_fp8_weight(7, 19, source_block_size, seed=seed) for seed in (21, 22)
    ]
    contiguous_weight = torch.stack([item[0] for item in matrices])
    contiguous_scale = torch.stack([item[1] for item in matrices])
    weight_storage = torch.empty(
        (*contiguous_weight.shape[:-1], contiguous_weight.shape[-1] * 2),
        dtype=contiguous_weight.dtype,
    )
    scale_storage = torch.empty(
        (*contiguous_scale.shape[:-1], contiguous_scale.shape[-1] * 2),
        dtype=contiguous_scale.dtype,
    )
    weight = weight_storage[..., ::2]
    source_scale = scale_storage[..., ::2]
    weight.copy_(contiguous_weight)
    source_scale.copy_(contiguous_scale)

    batched_weight, batched_scale = requantize_block_fp8_to_int8(
        weight,
        source_scale,
        source_block_size,
        target_group_size=5,
        chunk_rows=3,
    )
    expected = [
        requantize_block_fp8_to_int8(
            matrix,
            scale,
            source_block_size,
            target_group_size=5,
        )
        for matrix, scale in zip(
            contiguous_weight,
            contiguous_scale,
            strict=True,
        )
    ]

    assert torch.equal(
        batched_weight,
        torch.stack([item[0] for item in expected]),
    )
    assert torch.equal(
        batched_scale,
        torch.stack([item[1] for item in expected]),
    )


def test_reference_preserves_zero_groups_and_half_ties():
    weight = torch.zeros((1, 32), dtype=torch.float8_e4m3fn)
    weight[0, :3] = torch.tensor(
        [0.00390625, 0.001953125, -0.001953125],
        dtype=torch.float8_e4m3fn,
    )
    source_scale = torch.tensor([[31.75]], dtype=torch.float32)

    quantized, target_scale = requantize_block_fp8_to_int8(
        weight,
        source_scale,
        (128, 128),
    )

    assert target_scale[0, 0].item() == 2.0**-10
    assert quantized[0, :3].tolist() == [127, 64, -64]
    assert torch.count_nonzero(quantized[0, 3:]).item() == 0


@pytest.mark.parametrize("invalid_scale", [0.0, -1.0, float("nan"), float("inf")])
def test_reference_rejects_invalid_source_scales(invalid_scale: float):
    weight = torch.ones((2, 8), dtype=torch.float8_e4m3fn)
    source_scale = torch.full((1, 1), invalid_scale, dtype=torch.float32)

    with pytest.raises(ValueError, match="finite and positive"):
        requantize_block_fp8_to_int8(weight, source_scale, (4, 8))


@pytest.mark.parametrize(
    ("weight", "scale", "source_block_size", "kwargs", "message"),
    [
        (
            torch.zeros((3, 8), dtype=torch.float32),
            torch.ones((1, 1)),
            (4, 8),
            {},
            "OCP torch.float8_e4m3fn",
        ),
        (
            torch.zeros((3, 8), dtype=torch.float8_e4m3fn),
            torch.ones((2, 1)),
            (4, 8),
            {},
            "weight_scale must have shape",
        ),
        (
            torch.zeros((3, 8), dtype=torch.float8_e4m3fn),
            torch.ones((1, 1)),
            (0, 8),
            {},
            "two positive integers",
        ),
        (
            torch.zeros((3, 8), dtype=torch.float8_e4m3fn),
            torch.ones((1, 1)),
            (4, 8),
            {"target_group_size": 257},
            "target_group_size must not exceed 256",
        ),
        (
            torch.zeros((3, 8), dtype=torch.float8_e4m3fn),
            torch.ones((1, 1)),
            (4, 8),
            {"output_scale_dtype": torch.int32},
            "output_scale_dtype",
        ),
    ],
)
def test_reference_rejects_invalid_contracts(
    weight: torch.Tensor,
    scale: torch.Tensor,
    source_block_size: tuple[int, int],
    kwargs: dict,
    message: str,
):
    with pytest.raises(ValueError, match=message):
        requantize_block_fp8_to_int8(
            weight,
            scale,
            source_block_size,
            **kwargs,
        )


def test_reference_rejects_fp16_scale_overflow():
    weight = torch.full((1, 32), 448.0, dtype=torch.float8_e4m3fn)
    source_scale = torch.full((1, 1), 65504.0, dtype=torch.float32)

    with pytest.raises(ValueError, match="must fit torch.float16"):
        requantize_block_fp8_to_int8(weight, source_scale, (128, 128))


def test_architecture_check_stops_before_rocm_import_on_other_platforms():
    with patch.object(current_platform, "is_rocm", return_value=False):
        assert not _on_gfx90a()


def test_accelerator_gate_is_exactly_gfx90a():
    with (
        patch(f"{_MODULE}._on_gfx90a", return_value=False),
        pytest.raises(NotImplementedError, match="only supported on ROCm gfx90a"),
    ):
        _require_gfx90a()

    with patch(f"{_MODULE}._on_gfx90a", return_value=True):
        _require_gfx90a()


def _is_gfx90a_gpu() -> bool:
    if not torch.cuda.is_available() or not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx90a

    return on_gfx90a()


@pytest.mark.skipif(
    not torch.cuda.is_available() or _is_gfx90a_gpu(),
    reason="requires a non-gfx90a CUDA-alike GPU",
)
def test_accelerator_path_rejects_non_gfx90a():
    weight = torch.zeros((4, 8), dtype=torch.float8_e4m3fn, device="cuda")
    source_scale = torch.ones((1, 1), device="cuda")

    with pytest.raises(NotImplementedError, match="only supported on ROCm gfx90a"):
        requantize_block_fp8_to_int8(weight, source_scale, (4, 8))


@pytest.mark.skipif(not _is_gfx90a_gpu(), reason="requires a gfx90a GPU")
@pytest.mark.parametrize(
    "shape,source_block_size,target_group_size",
    [
        ((7, 19), (4, 8), 5),
        ((256, 6144), (128, 128), 32),
    ],
)
def test_gfx90a_kernel_matches_reference(
    shape: tuple[int, int],
    source_block_size: tuple[int, int],
    target_group_size: int,
):
    weight, source_scale = _make_block_fp8_weight(
        *shape,
        source_block_size,
        seed=31,
    )
    expected_weight, expected_scale = requantize_block_fp8_to_int8(
        weight,
        source_scale,
        source_block_size,
        target_group_size=target_group_size,
    )
    weight_storage = torch.empty(
        (shape[0], shape[1] * 2),
        dtype=weight.dtype,
        device="cuda",
    )
    scale_storage = torch.empty(
        (source_scale.shape[0], source_scale.shape[1] * 2),
        dtype=source_scale.dtype,
        device="cuda",
    )
    gpu_weight = weight_storage[:, ::2]
    gpu_scale = scale_storage[:, ::2]
    gpu_weight.copy_(weight)
    gpu_scale.copy_(source_scale)

    actual_weight, actual_scale = requantize_block_fp8_to_int8(
        gpu_weight,
        gpu_scale,
        source_block_size,
        target_group_size=target_group_size,
    )

    assert torch.equal(actual_weight.cpu(), expected_weight)
    assert torch.equal(actual_scale.cpu(), expected_scale)
