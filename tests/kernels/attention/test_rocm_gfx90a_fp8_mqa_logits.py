# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm.v1.attention.ops import rocm_gfx90a_fp8_mqa_logits as mqa
from vllm.v1.attention.ops.rocm_gfx90a_fp8_mqa_logits import (
    _validate_fp8_mqa_inputs,
    can_use_fp8_mqa_gfx90a,
    fp8_mqa_logits_gfx90a,
)


def make_fake_inputs(
    *,
    q_shape=(4, 32, 128),
    q_dtype=torch.float8_e4m3fn,
    k_shape=(257, 128),
):
    num_queries = q_shape[0]
    num_keys = k_shape[0]
    with FakeTensorMode():
        q = torch.empty(q_shape, device="cuda", dtype=q_dtype)
        k = torch.empty(k_shape, device="cuda", dtype=torch.float8_e4m3fn)
        scales = torch.empty((num_keys, 1), device="cuda", dtype=torch.float32)
        weights = torch.empty((num_queries, 32), device="cuda", dtype=torch.float32)
        starts = torch.empty((num_queries,), device="cuda", dtype=torch.int32)
        ends = torch.empty((num_queries,), device="cuda", dtype=torch.int32)
    return q, k, scales, weights, starts, ends


def test_validate_accepts_exact_contract():
    inputs = make_fake_inputs()

    assert _validate_fp8_mqa_inputs(*inputs) == (4, 257)
    assert can_use_fp8_mqa_gfx90a(*inputs)


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"q_shape": (4, 16, 128)}, "only 32 indexer heads"),
        ({"q_shape": (4, 32, 64)}, "head dimension 128"),
        ({"q_dtype": torch.float8_e4m3fnuz}, "OCP float8_e4m3fn"),
        ({"k_shape": (257, 64)}, r"shape \[keys, 128\]"),
    ),
)
def test_validate_rejects_other_contracts(overrides, message):
    inputs = make_fake_inputs(**overrides)

    with pytest.raises(ValueError, match=message):
        _validate_fp8_mqa_inputs(*inputs)
    assert not can_use_fp8_mqa_gfx90a(*inputs)


def test_can_use_is_total_for_unsupported_inputs():
    inputs = make_fake_inputs()

    assert not can_use_fp8_mqa_gfx90a(object(), *inputs[1:])


@pytest.mark.parametrize(
    ("num_queries", "expected"),
    (
        (1, 1),
        (2, 2),
        (3, 2),
        (4, 4),
        (7, 4),
        (8, 8),
        (15, 8),
        (16, 16),
        (31, 16),
        (128, 16),
    ),
)
def test_query_tile_selection(num_queries, expected):
    assert mqa._select_block_m(num_queries) == expected


@pytest.mark.parametrize(
    ("block_m", "expected"),
    ((1, (4, 2)), (2, (4, 2)), (4, (4, 2)), (8, (4, 2)), (16, (8, 1))),
)
def test_launch_config_selection(block_m, expected):
    assert mqa._select_launch_config(block_m) == expected


def test_launch_allocates_only_reduced_logits(monkeypatch):
    inputs = make_fake_inputs()
    with FakeTensorMode():
        output = torch.empty((4, 257), device="cuda", dtype=torch.float32)
    empty = MagicMock(return_value=output)
    launch = MagicMock()
    kernel = MagicMock()
    kernel.__getitem__.return_value = launch
    monkeypatch.setattr(mqa.torch, "empty", empty)
    monkeypatch.setattr(mqa, "_require_gfx90a", lambda _device: None)
    monkeypatch.setattr(mqa, "_fp8_mqa_logits_gfx90a_kernel", kernel)

    actual = fp8_mqa_logits_gfx90a(*inputs)

    assert actual is output
    empty.assert_called_once_with(
        (4, 257),
        device=inputs[0].device,
        dtype=torch.float32,
    )
    kernel.__getitem__.assert_called_once_with((5, 1))
    launch.assert_called_once()


def test_direct_call_rejects_non_gfx90a(monkeypatch):
    inputs = make_fake_inputs()
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _index: SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-"),
    )
    mqa._require_gfx90a.cache_clear()

    with pytest.raises(RuntimeError, match="validated only on gfx90a"):
        fp8_mqa_logits_gfx90a(*inputs)

    mqa._require_gfx90a.cache_clear()


def test_rocm_dispatch_selects_only_exact_gfx90a_contract(monkeypatch):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse

    inputs = make_fake_inputs()
    result = object()
    custom = MagicMock(return_value=result)
    mock_aiter_module = MagicMock()

    monkeypatch.setattr(rocm_aiter_mla_sparse, "_ON_GFX90A", True)
    monkeypatch.setattr(mqa, "try_fp8_mqa_logits_gfx90a", custom)

    with patch.dict(sys.modules, {"vllm._aiter_ops": mock_aiter_module}):
        actual = rocm_aiter_mla_sparse.rocm_fp8_mqa_logits(
            inputs[0],
            (inputs[1], inputs[2]),
            *inputs[3:],
        )

    assert actual is result
    custom.assert_called_once_with(*inputs)


def test_rocm_dispatch_preserves_existing_fallback(monkeypatch):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse

    inputs = make_fake_inputs(q_shape=(4, 16, 128))
    result = object()
    fallback = MagicMock(return_value=result)
    mock_rocm_ops = MagicMock()
    mock_rocm_ops.is_enabled.return_value = False
    mock_aiter_module = SimpleNamespace(rocm_aiter_ops=mock_rocm_ops)

    monkeypatch.setattr(rocm_aiter_mla_sparse, "_ON_GFX90A", True)
    monkeypatch.setattr(rocm_aiter_mla_sparse, "fp8_mqa_logits_torch", fallback)

    with patch.dict(sys.modules, {"vllm._aiter_ops": mock_aiter_module}):
        actual = rocm_aiter_mla_sparse.rocm_fp8_mqa_logits(
            inputs[0],
            (inputs[1], inputs[2]),
            *inputs[3:],
        )

    assert actual is result
    fallback.assert_called_once_with(
        inputs[0],
        (inputs[1], inputs[2]),
        *inputs[3:],
    )


def _is_gfx90a() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return str(getattr(properties, "gcnArchName", "")).split(":")[0] == "gfx90a"


@pytest.mark.skipif(not _is_gfx90a(), reason="requires a gfx90a ROCm GPU")
@pytest.mark.parametrize(
    ("num_queries", "num_keys"),
    (
        (1, 65),
        (2, 257),
        (3, 257),
        (4, 257),
        (7, 257),
        (8, 257),
        (15, 257),
        (16, 257),
        (31, 257),
    ),
)
def test_kernel_matches_torch(num_queries, num_keys):
    torch.manual_seed(91 + num_queries)
    q = (
        torch.randn(
            (num_queries, 32, 128),
            device="cuda",
            dtype=torch.float32,
        )
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    k = (
        torch.randn(
            (num_keys, 128),
            device="cuda",
            dtype=torch.float32,
        )
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    scales = torch.rand((num_keys, 1), device="cuda", dtype=torch.float32)
    weights = torch.randn(
        (num_queries, 32),
        device="cuda",
        dtype=torch.float32,
    )
    starts = torch.arange(num_queries, device="cuda", dtype=torch.int32)
    ends = torch.full(
        (num_queries,),
        num_keys - 1,
        device="cuda",
        dtype=torch.int32,
    )

    actual = fp8_mqa_logits_gfx90a(q, k, scales, weights, starts, ends)
    score = torch.einsum("mhd,nd->hmn", q.float(), k.float())
    score *= scales.reshape(1, 1, -1)
    expected = (score.relu() * weights.T[:, :, None]).sum(dim=0)
    columns = torch.arange(num_keys, device="cuda")
    valid = (columns[None, :] >= starts[:, None]) & (columns[None, :] < ends[:, None])
    expected.masked_fill_(~valid, float("-inf"))

    torch.testing.assert_close(actual, expected, rtol=5.0e-5, atol=5.0e-5)
