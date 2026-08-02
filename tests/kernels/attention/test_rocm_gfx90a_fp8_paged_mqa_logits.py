# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm.v1.attention.ops import rocm_gfx90a_fp8_paged_mqa_logits as paged_mqa
from vllm.v1.attention.ops.rocm_gfx90a_fp8_paged_mqa_logits import (
    _validate_fp8_paged_mqa_inputs,
    can_use_fp8_paged_mqa_gfx90a,
    fp8_paged_mqa_logits_gfx90a,
    try_fp8_paged_mqa_logits_gfx90a,
)


def make_fake_inputs(
    *,
    q_shape=(2, 1, 32, 128),
    q_dtype=torch.float8_e4m3fn,
    cache_shape=(32, 64, 1, 132),
    table_width=None,
    context_lens_shape=None,
):
    batch_size = q_shape[0]
    next_n = q_shape[1]
    block_size = cache_shape[1]
    if table_width is None:
        table_width = 32768 // block_size
    with FakeTensorMode():
        q = torch.empty(q_shape, device="cuda", dtype=q_dtype)
        kv_cache = torch.empty(
            cache_shape,
            device="cuda",
            dtype=torch.uint8,
        )
        weights = torch.empty(
            (batch_size * next_n, 32),
            device="cuda",
            dtype=torch.float32,
        )
        context_lens = torch.empty(
            context_lens_shape or (batch_size,),
            device="cuda",
            dtype=torch.int32,
        )
        block_tables = torch.empty(
            (batch_size, table_width),
            device="cuda",
            dtype=torch.int32,
        )
    return q, kv_cache, weights, context_lens, block_tables


@pytest.mark.parametrize("block_size", (1, 16, 32, 64))
def test_validate_accepts_measured_page_sizes(block_size):
    inputs = make_fake_inputs(cache_shape=(32, block_size, 1, 132))

    batch_size, next_n, heads, head_dim, actual_block_size, context_lens = (
        _validate_fp8_paged_mqa_inputs(*inputs, 32768)
    )

    assert (batch_size, next_n, heads, head_dim) == (2, 1, 32, 128)
    assert actual_block_size == block_size
    assert context_lens.shape == (2,)


@pytest.mark.parametrize(
    ("input_overrides", "message"),
    (
        (
            {"q_shape": (2, 5, 32, 128)},
            r"only next_n in \{1, 2, 3, 4\}",
        ),
        ({"q_shape": (2, 1, 16, 128)}, "only 32 indexer heads"),
        ({"q_shape": (2, 1, 32, 64)}, "head dimension 128"),
        ({"q_dtype": torch.float8_e4m3fnuz}, "OCP torch.float8_e4m3fn"),
        (
            {"cache_shape": (32, 8, 1, 132)},
            r"block_size in \{1, 16, 32, 64\}",
        ),
    ),
)
def test_validate_rejects_other_contracts(input_overrides, message):
    inputs = make_fake_inputs(**input_overrides)

    with pytest.raises(ValueError, match=message):
        _validate_fp8_paged_mqa_inputs(*inputs, 32768)


def test_validate_rejects_short_block_table():
    inputs = make_fake_inputs(table_width=511)

    with pytest.raises(ValueError, match="do not cover max_model_len"):
        _validate_fp8_paged_mqa_inputs(*inputs, 32768)


def test_can_use_is_total_for_unsupported_inputs():
    inputs = make_fake_inputs(q_shape=(2, 5, 32, 128))

    assert not can_use_fp8_paged_mqa_gfx90a(*inputs, 32768)
    assert not can_use_fp8_paged_mqa_gfx90a(
        object(),
        *inputs[1:],
        32768,
    )


@pytest.mark.parametrize("next_n", (2, 3, 4))
@pytest.mark.parametrize("explicit_token_lens", (False, True))
def test_validate_accepts_small_multi_token_decode(next_n, explicit_token_lens):
    context_lens_shape = (2, next_n) if explicit_token_lens else (2,)
    inputs = make_fake_inputs(
        q_shape=(2, next_n, 32, 128),
        context_lens_shape=context_lens_shape,
    )

    batch_size, next_n, heads, head_dim, block_size, context_lens = (
        _validate_fp8_paged_mqa_inputs(*inputs, 32768)
    )

    assert (batch_size, next_n, heads, head_dim, block_size) == (
        2,
        next_n,
        32,
        128,
        64,
    )
    assert context_lens.shape == context_lens_shape


@pytest.mark.parametrize("max_context_len", (0, 32769, 1.5))
def test_try_rejects_invalid_max_context_len(max_context_len):
    inputs = make_fake_inputs()

    assert (
        try_fp8_paged_mqa_logits_gfx90a(
            *inputs,
            32768,
            max_context_len=max_context_len,
        )
        is None
    )


@pytest.mark.parametrize(
    ("block_size", "expected_grid", "kernel_name"),
    (
        (1, (9, 2), "_fp8_token_paged_mqa_logits_gfx90a_kernel"),
        (64, (3, 2), "_fp8_paged_mqa_logits_gfx90a_kernel"),
    ),
)
def test_launch_grid_uses_active_context_bound(
    monkeypatch,
    block_size,
    expected_grid,
    kernel_name,
):
    inputs = make_fake_inputs(cache_shape=(32, block_size, 1, 132))
    with FakeTensorMode():
        output = torch.empty((2, 32768), device="cuda", dtype=torch.float32)
    full = MagicMock(return_value=output)
    launch = MagicMock()
    kernel = MagicMock()
    kernel.__getitem__.return_value = launch
    monkeypatch.setattr(paged_mqa.torch, "full", full)
    monkeypatch.setattr(paged_mqa, "_require_gfx90a", lambda _device: None)
    monkeypatch.setattr(
        paged_mqa,
        kernel_name,
        kernel,
    )

    actual = fp8_paged_mqa_logits_gfx90a(
        *inputs,
        32768,
        max_context_len=129,
    )

    assert actual is output
    kernel.__getitem__.assert_called_once_with(expected_grid)
    full.assert_called_once_with(
        (2, 32768),
        float("-inf"),
        device=inputs[0].device,
        dtype=torch.float32,
    )
    launch.assert_called_once()


def test_two_token_launch_flattens_query_rows(monkeypatch):
    inputs = make_fake_inputs(
        q_shape=(2, 2, 32, 128),
        context_lens_shape=(2, 2),
    )
    with FakeTensorMode():
        output = torch.empty((4, 32768), device="cuda", dtype=torch.float32)
    full = MagicMock(return_value=output)
    launch = MagicMock()
    kernel = MagicMock()
    kernel.__getitem__.return_value = launch
    monkeypatch.setattr(paged_mqa.torch, "full", full)
    monkeypatch.setattr(paged_mqa, "_require_gfx90a", lambda _device: None)
    monkeypatch.setattr(
        paged_mqa,
        "_fp8_paged_mqa_logits_gfx90a_kernel",
        kernel,
    )

    actual = fp8_paged_mqa_logits_gfx90a(
        *inputs,
        32768,
        max_context_len=129,
    )

    assert actual is output
    kernel.__getitem__.assert_called_once_with((3, 4))
    full.assert_called_once_with(
        (4, 32768),
        float("-inf"),
        device=inputs[0].device,
        dtype=torch.float32,
    )
    launch.assert_called_once()
    assert launch.call_args.kwargs["num_warps"] == 4
    assert launch.call_args.kwargs["waves_per_eu"] == 2


@pytest.mark.parametrize("next_n", (2, 3, 4))
def test_multi_token_production_pages_use_measured_launch(monkeypatch, next_n):
    inputs = make_fake_inputs(
        q_shape=(2, next_n, 32, 128),
        cache_shape=(32, 16, 1, 132),
        context_lens_shape=(2, next_n),
    )
    with FakeTensorMode():
        output = torch.empty(
            (2 * next_n, 32768), device="cuda", dtype=torch.float32
        )
    full = MagicMock(return_value=output)
    launch = MagicMock()
    kernel = MagicMock()
    kernel.__getitem__.return_value = launch
    monkeypatch.setattr(paged_mqa.torch, "full", full)
    monkeypatch.setattr(paged_mqa, "_require_gfx90a", lambda _device: None)
    monkeypatch.setattr(
        paged_mqa,
        "_fp8_paged_mqa_logits_gfx90a_kernel",
        kernel,
    )

    actual = fp8_paged_mqa_logits_gfx90a(
        *inputs,
        32768,
        max_context_len=129,
    )

    assert actual is output
    kernel.__getitem__.assert_called_once_with((9, 2 * next_n))
    assert launch.call_args.kwargs["num_warps"] == 2
    assert launch.call_args.kwargs["num_stages"] == 1
    assert launch.call_args.kwargs["waves_per_eu"] == 4
    assert launch.call_args.kwargs["matrix_instr_nonkdim"] == 16
    assert launch.call_args.kwargs["kpack"] == 1


def test_direct_call_rejects_non_gfx90a(monkeypatch):
    inputs = make_fake_inputs()
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _index: SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-"),
    )
    paged_mqa._require_gfx90a.cache_clear()

    with pytest.raises(RuntimeError, match="validated only on gfx90a"):
        fp8_paged_mqa_logits_gfx90a(*inputs, 32768)

    paged_mqa._require_gfx90a.cache_clear()


def test_rocm_dispatch_selects_only_exact_gfx90a_contract(monkeypatch):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse

    inputs = make_fake_inputs()
    result = object()
    custom = MagicMock(return_value=result)
    mock_aiter_module = MagicMock()

    monkeypatch.setattr(rocm_aiter_mla_sparse, "_ON_GFX90A", True)
    monkeypatch.setattr(
        paged_mqa,
        "try_fp8_paged_mqa_logits_gfx90a",
        custom,
    )

    with patch.dict(
        sys.modules,
        {"vllm._aiter_ops": mock_aiter_module},
    ):
        actual = rocm_aiter_mla_sparse.rocm_fp8_paged_mqa_logits(
            *inputs,
            schedule_metadata=torch.empty(0),
            max_model_len=32768,
        )

    assert actual is result
    custom.assert_called_once_with(*inputs, 32768, max_context_len=None)


def test_rocm_dispatch_preserves_existing_fallback(monkeypatch):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse

    inputs = make_fake_inputs(q_shape=(2, 5, 32, 128))
    result = object()
    fallback = MagicMock(return_value=result)
    mock_rocm_ops = MagicMock()
    mock_rocm_ops.is_enabled.return_value = False
    mock_aiter_module = SimpleNamespace(rocm_aiter_ops=mock_rocm_ops)

    monkeypatch.setattr(rocm_aiter_mla_sparse, "_ON_GFX90A", True)
    monkeypatch.setattr(
        rocm_aiter_mla_sparse,
        "fp8_paged_mqa_logits_torch",
        fallback,
    )

    with patch.dict(
        sys.modules,
        {"vllm._aiter_ops": mock_aiter_module},
    ):
        actual = rocm_aiter_mla_sparse.rocm_fp8_paged_mqa_logits(
            *inputs,
            schedule_metadata=torch.empty(0),
            max_model_len=32768,
        )

    assert actual is result
    fallback.assert_called_once_with(*inputs, 32768)


def _is_gfx90a() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return str(getattr(properties, "gcnArchName", "")).split(":")[0] == "gfx90a"


@pytest.mark.skipif(not _is_gfx90a(), reason="requires a gfx90a ROCm GPU")
@pytest.mark.parametrize("block_size", (1, 16, 32, 64))
@pytest.mark.parametrize("scale_fmt", ("float32", "ue8m0"))
def test_kernel_reads_vllm_preshuffled_cache(block_size, scale_fmt):
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        indexer_k_quant_and_cache_triton,
    )

    torch.manual_seed(83 + block_size)
    batch_size = 2
    head_dim = 128
    max_model_len = max(2 * block_size, 32)
    num_pages = max_model_len // block_size
    num_blocks = 2 * num_pages
    num_physical_tokens = num_blocks * block_size

    source_k = torch.randn(
        (num_physical_tokens, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    cache_storage = torch.empty(
        (num_blocks, block_size, head_dim + 4),
        device="cuda",
        dtype=torch.uint8,
    )
    slot_mapping = torch.arange(
        num_physical_tokens,
        device="cuda",
        dtype=torch.int64,
    )
    indexer_k_quant_and_cache_triton(
        source_k,
        cache_storage,
        slot_mapping,
        quant_block_size=128,
        scale_fmt=scale_fmt,
    )
    cache = cache_storage.unsqueeze(-2)

    # Decode the writer's output independently of the reader under test.
    # Recomputing the FP8 conversion with PyTorch is not exact for float32
    # scales: Triton's division can place values on the other side of an FP8
    # rounding boundary.
    packed_cache = cache.view(num_blocks, -1)
    value_width = block_size * head_dim
    if block_size == 1:
        quantized_k = packed_cache[:, :value_width].view(torch.float8_e4m3fn)
    else:
        quantized_k = (
            packed_cache[:, :value_width]
            .view(torch.float8_e4m3fn)
            .reshape(num_blocks, block_size // 16, head_dim // 16, 16, 16)
            .permute(0, 1, 3, 2, 4)
            .reshape(num_physical_tokens, head_dim)
        )
    scale = packed_cache[:, value_width:].view(torch.float32).reshape(-1)

    q = (
        torch.randn(
            (batch_size, 1, 32, head_dim),
            device="cuda",
            dtype=torch.bfloat16,
        )
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    weights = torch.randn(
        (batch_size, 32),
        device="cuda",
        dtype=torch.float32,
    )
    context_lens = torch.tensor(
        [max_model_len - 3, min(max_model_len, block_size + 1)],
        device="cuda",
        dtype=torch.int32,
    )
    block_tables = torch.stack(
        (
            torch.arange(0, num_blocks, 2, device="cuda", dtype=torch.int32),
            torch.arange(1, num_blocks, 2, device="cuda", dtype=torch.int32).flip(0),
        )
    )

    if block_size in (1, 64) and scale_fmt == "ue8m0":
        fp8_paged_mqa_logits_gfx90a(
            q,
            cache,
            weights,
            context_lens,
            block_tables,
            max_model_len,
            max_context_len=max_model_len,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = fp8_paged_mqa_logits_gfx90a(
                q,
                cache,
                weights,
                context_lens,
                block_tables,
                max_model_len,
                max_context_len=max_model_len,
            )
        graph.replay()
    else:
        actual = fp8_paged_mqa_logits_gfx90a(
            q,
            cache,
            weights,
            context_lens,
            block_tables,
            max_model_len,
            max_context_len=int(context_lens.max().item()),
        )

    expected = torch.full_like(actual, float("-inf"))
    for batch_idx in range(batch_size):
        physical_tokens = torch.cat(
            [
                torch.arange(
                    int(block_tables[batch_idx, page].item()) * block_size,
                    (int(block_tables[batch_idx, page].item()) + 1) * block_size,
                    device="cuda",
                )
                for page in range(block_tables.shape[1])
            ]
        )
        context_len = int(context_lens[batch_idx].item())
        physical_tokens = physical_tokens[:context_len]
        scores = torch.relu(
            q[batch_idx, 0].float() @ quantized_k[physical_tokens].float().T
        )
        scores = (scores * weights[batch_idx, :, None]).sum(dim=0)
        scores *= scale[physical_tokens]
        expected[batch_idx, :context_len] = scores

    torch.testing.assert_close(
        actual,
        expected,
        rtol=5.0e-5,
        atol=5.0e-5,
    )


@pytest.mark.skipif(not _is_gfx90a(), reason="requires a gfx90a ROCm GPU")
@pytest.mark.parametrize("block_size", (16, 64))
@pytest.mark.parametrize("explicit_token_lens", (False, True))
@pytest.mark.parametrize("next_n", (2, 3, 4))
def test_multi_token_kernel_matches_causal_reference(
    block_size, explicit_token_lens, next_n
):
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        indexer_k_quant_and_cache_triton,
    )

    torch.manual_seed(149)
    batch_size = 2
    heads = 32
    head_dim = 128
    max_model_len = 256
    pages_per_request = max_model_len // block_size
    num_blocks = batch_size * pages_per_request
    num_physical_tokens = num_blocks * block_size

    source_k = torch.randn(
        (num_physical_tokens, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    cache_storage = torch.empty(
        (num_blocks, block_size, head_dim + 4),
        device="cuda",
        dtype=torch.uint8,
    )
    slot_mapping = torch.arange(
        num_physical_tokens,
        device="cuda",
        dtype=torch.int64,
    )
    indexer_k_quant_and_cache_triton(
        source_k,
        cache_storage,
        slot_mapping,
        quant_block_size=128,
        scale_fmt="ue8m0",
    )
    cache = cache_storage.unsqueeze(-2)

    packed_cache = cache.view(num_blocks, -1)
    value_width = block_size * head_dim
    quantized_k = (
        packed_cache[:, :value_width]
        .view(torch.float8_e4m3fn)
        .reshape(num_blocks, block_size // 16, head_dim // 16, 16, 16)
        .permute(0, 1, 3, 2, 4)
        .reshape(num_physical_tokens, head_dim)
    )
    scale = packed_cache[:, value_width:].view(torch.float32).reshape(-1)

    q = (
        torch.randn(
            (batch_size, next_n, heads, head_dim),
            device="cuda",
            dtype=torch.bfloat16,
        )
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    weights = torch.randn(
        (batch_size * next_n, heads),
        device="cuda",
        dtype=torch.float32,
    )
    request_lens = torch.tensor(
        [253, 191],
        device="cuda",
        dtype=torch.int32,
    )
    token_lens = torch.stack(
        tuple(request_lens - next_n + token_idx + 1 for token_idx in range(next_n)),
        dim=1,
    )
    context_lens = token_lens if explicit_token_lens else request_lens
    block_tables = torch.arange(
        num_blocks,
        device="cuda",
        dtype=torch.int32,
    ).reshape(batch_size, pages_per_request)

    actual = fp8_paged_mqa_logits_gfx90a(
        q,
        cache,
        weights,
        context_lens,
        block_tables,
        max_model_len,
        max_context_len=int(token_lens.max().item()),
    )

    expected = torch.full_like(actual, float("-inf"))
    for batch_idx in range(batch_size):
        physical_tokens = torch.cat(
            [
                torch.arange(
                    int(block_tables[batch_idx, page].item()) * block_size,
                    (int(block_tables[batch_idx, page].item()) + 1) * block_size,
                    device="cuda",
                )
                for page in range(pages_per_request)
            ]
        )
        for token_idx in range(next_n):
            context_len = int(token_lens[batch_idx, token_idx].item())
            active_tokens = physical_tokens[:context_len]
            scores = torch.relu(
                q[batch_idx, token_idx].float() @ quantized_k[active_tokens].float().T
            )
            query_idx = batch_idx * next_n + token_idx
            scores = (scores * weights[query_idx, :, None]).sum(dim=0)
            scores *= scale[active_tokens]
            expected[query_idx, :context_len] = scores

    torch.testing.assert_close(
        actual,
        expected,
        rtol=5.0e-5,
        atol=5.0e-5,
    )
