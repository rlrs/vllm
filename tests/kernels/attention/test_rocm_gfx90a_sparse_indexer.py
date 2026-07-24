# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.v1.attention.ops import (
    rocm_gfx90a_sparse_indexer as gfx90a_indexer,
)
from vllm.v1.attention.ops.rocm_gfx90a_sparse_indexer import (
    _require_gfx90a,
    try_fill_short_context_topk_indices_gfx90a,
)


def _is_gfx90a() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return str(getattr(properties, "gcnArchName", "")).split(":")[0] == "gfx90a"


def _make_fake_fill_inputs(
    *,
    rows: int = 4,
    topk_tokens: int = 2048,
    seq_lens_shape: tuple[int, ...] = (2,),
    output_dtype: torch.dtype = torch.int32,
    seq_lens_dtype: torch.dtype = torch.int32,
):
    with FakeTensorMode():
        output = torch.empty(
            (rows, topk_tokens),
            device="cuda",
            dtype=output_dtype,
        )
        seq_lens = torch.empty(
            seq_lens_shape,
            device="cuda",
            dtype=seq_lens_dtype,
        )
    return output, seq_lens


@pytest.mark.parametrize(
    ("seq_lens_shape", "seq_lens_2d", "seq_lens_stride_token"),
    (
        ((2,), False, 0),
        ((2, 2), True, 1),
    ),
)
def test_short_context_fill_launch_contract(
    monkeypatch,
    seq_lens_shape,
    seq_lens_2d,
    seq_lens_stride_token,
):
    output, seq_lens = _make_fake_fill_inputs(seq_lens_shape=seq_lens_shape)
    launch = MagicMock()
    kernel = MagicMock()
    kernel.__getitem__.return_value = launch
    monkeypatch.setattr(gfx90a_indexer, "_require_gfx90a", lambda _device: None)
    monkeypatch.setattr(
        gfx90a_indexer,
        "_fill_short_context_topk_indices_gfx90a_kernel",
        kernel,
    )

    used = try_fill_short_context_topk_indices_gfx90a(
        output,
        seq_lens,
        next_n=2,
        max_context_len=64,
        max_model_len=32768,
        topk_tokens=2048,
        global_seq_lens=None,
        full_cudagraph=False,
    )

    assert used
    kernel.__getitem__.assert_called_once_with((4, 8))
    launch.assert_called_once()
    args = launch.call_args.args
    kwargs = launch.call_args.kwargs
    assert args == (
        output,
        output.stride(0),
        output.stride(1),
        seq_lens,
        seq_lens.stride(0),
        seq_lens_stride_token,
    )
    assert kwargs == {
        "NEXT_N": 2,
        "TOPK": 2048,
        "BLOCK": 256,
        "SEQ_LENS_2D": seq_lens_2d,
        "num_warps": 4,
    }


def test_short_context_fill_fails_closed(monkeypatch):
    output, seq_lens = _make_fake_fill_inputs()
    monkeypatch.setattr(gfx90a_indexer, "_require_gfx90a", lambda _device: None)
    common = {
        "output": output,
        "seq_lens": seq_lens,
        "next_n": 2,
        "max_context_len": 64,
        "max_model_len": 32768,
        "topk_tokens": 2048,
        "global_seq_lens": None,
        "full_cudagraph": False,
    }

    assert not try_fill_short_context_topk_indices_gfx90a(
        **(common | {"max_context_len": 2049})
    )
    assert not try_fill_short_context_topk_indices_gfx90a(
        **(common | {"max_model_len": 200000})
    )
    assert not try_fill_short_context_topk_indices_gfx90a(**(common | {"next_n": 0}))
    assert not try_fill_short_context_topk_indices_gfx90a(
        **(common | {"global_seq_lens": seq_lens})
    )
    assert not try_fill_short_context_topk_indices_gfx90a(
        **(common | {"full_cudagraph": True})
    )

    wrong_output, _ = _make_fake_fill_inputs(output_dtype=torch.int64)
    assert not try_fill_short_context_topk_indices_gfx90a(
        **(common | {"output": wrong_output})
    )
    _, wrong_seq_lens = _make_fake_fill_inputs(seq_lens_dtype=torch.int64)
    assert not try_fill_short_context_topk_indices_gfx90a(
        **(common | {"seq_lens": wrong_seq_lens})
    )
    _, wrong_shape = _make_fake_fill_inputs(seq_lens_shape=(4,))
    assert not try_fill_short_context_topk_indices_gfx90a(
        **(common | {"seq_lens": wrong_shape})
    )
    with FakeTensorMode():
        noncontiguous_output = torch.empty(
            (4, 4096),
            device="cuda",
            dtype=torch.int32,
        )[:, ::2]
    assert not try_fill_short_context_topk_indices_gfx90a(
        **(common | {"output": noncontiguous_output})
    )
    empty_output, empty_seq_lens = _make_fake_fill_inputs(
        rows=0,
        seq_lens_shape=(0,),
    )
    assert not try_fill_short_context_topk_indices_gfx90a(
        **(
            common
            | {
                "output": empty_output,
                "seq_lens": empty_seq_lens,
                "next_n": 1,
            }
        )
    )


def test_architecture_guard_rejects_other_rocm_gpu(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _index: SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-"),
    )
    _require_gfx90a.cache_clear()

    with pytest.raises(RuntimeError, match="validated only on gfx90a"):
        _require_gfx90a(0)

    _require_gfx90a.cache_clear()


def test_gfx90a_op_is_a_piecewise_attention_boundary():
    assert "vllm::rocm_gfx90a_sparse_attn_indexer" in CompilationConfig._attention_ops


@pytest.mark.parametrize("aiter_enabled", (True, False))
def test_forward_hip_preserves_aiter_precedence(monkeypatch, aiter_enabled):
    from vllm.model_executor.layers import (
        sparse_attn_indexer as sparse_layer,
    )

    with FakeTensorMode():
        hidden_states = torch.empty((2, 64), device="cuda", dtype=torch.bfloat16)
        kv_cache = torch.empty((128, 1, 132), device="cuda", dtype=torch.uint8)
        q_fp8 = torch.empty(
            (2, 32, 128),
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )
        k = torch.empty((2, 128), device="cuda", dtype=torch.bfloat16)
        weights = torch.empty((2, 32), device="cuda", dtype=torch.float32)
        topk_indices_buffer = torch.empty(
            (2, 2048),
            device="cuda",
            dtype=torch.int32,
        )

    layer = object.__new__(sparse_layer.SparseAttnIndexer)
    torch.nn.Module.__init__(layer)
    layer.use_fp4_cache = False
    layer.k_cache = SimpleNamespace(prefix="layer", kv_cache=kv_cache)
    layer.quant_block_size = 128
    layer.scale_fmt = "float32"
    layer.topk_tokens = 2048
    layer.head_dim = 128
    layer.max_model_len = 32768
    layer.max_total_seq_len = 32768
    layer.topk_indices_buffer = topk_indices_buffer
    layer.skip_k_cache_insert = False

    aiter_result = object()
    gfx90a_result = object()
    aiter_op = MagicMock(return_value=aiter_result)
    gfx90a_op = MagicMock(return_value=gfx90a_result)
    monkeypatch.setattr(sparse_layer, "_ON_GFX90A", True)
    monkeypatch.setattr(
        sparse_layer.rocm_aiter_ops,
        "is_enabled",
        lambda: aiter_enabled,
    )

    with (
        patch.object(
            sparse_layer.torch.ops.vllm,
            "rocm_aiter_sparse_attn_indexer",
            aiter_op,
            create=True,
        ),
        patch.object(
            sparse_layer.torch.ops.vllm,
            "rocm_gfx90a_sparse_attn_indexer",
            gfx90a_op,
            create=True,
        ),
    ):
        actual = layer.forward_hip(hidden_states, q_fp8, k, weights)

    assert actual is (aiter_result if aiter_enabled else gfx90a_result)
    assert aiter_op.call_count == int(aiter_enabled)
    assert gfx90a_op.call_count == int(not aiter_enabled)


def _make_fake_indexer_inputs(fake_mode: FakeTensorMode):
    from vllm.v1.attention.backends.mla.indexer import (
        DeepSeekV32IndexerDecodeMetadata,
        DeepseekV32IndexerMetadata,
    )

    with fake_mode:
        hidden_states = torch.empty((2, 64), device="cuda", dtype=torch.bfloat16)
        kv_cache = torch.empty((128, 1, 132), device="cuda", dtype=torch.uint8)
        q_fp8 = torch.empty(
            (2, 32, 128),
            device="cuda",
            dtype=torch.float8_e4m3fn,
        )
        k = torch.empty((2, 128), device="cuda", dtype=torch.bfloat16)
        weights = torch.empty((2, 32), device="cuda", dtype=torch.float32)
        seq_lens = torch.empty((2,), device="cuda", dtype=torch.int32)
        decode_lens = torch.ones((2,), device="cuda", dtype=torch.int32)
        block_table = torch.empty((2, 64), device="cuda", dtype=torch.int32)
        schedule_metadata = torch.empty((0,), device="cuda", dtype=torch.int32)
        slot_mapping = torch.empty((2,), device="cuda", dtype=torch.int64)
        topk_indices_buffer = torch.empty(
            (2, 2048),
            device="cuda",
            dtype=torch.int32,
        )

    decode = DeepSeekV32IndexerDecodeMetadata(
        block_table=block_table,
        seq_lens=seq_lens,
        decode_lens=decode_lens,
        requires_padding=False,
        schedule_metadata=schedule_metadata,
    )
    metadata = DeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        max_seq_len=64,
        slot_mapping=slot_mapping,
        num_decodes=2,
        num_decode_tokens=2,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode,
    )
    return (
        hidden_states,
        kv_cache,
        q_fp8,
        k,
        weights,
        topk_indices_buffer,
        metadata,
    )


@pytest.mark.parametrize("use_short_context_path", (True, False))
def test_decode_dispatch_skips_or_runs_scoring_once(
    monkeypatch,
    use_short_context_path,
):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as rocm_sparse

    fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
    (
        hidden_states,
        kv_cache,
        q_fp8,
        k,
        weights,
        topk_indices_buffer,
        metadata,
    ) = _make_fake_indexer_inputs(fake_mode)
    with fake_mode:
        logits = torch.empty((2, 32768), device="cuda", dtype=torch.float32)

    fill = MagicMock(return_value=use_short_context_path)
    cache_insert = MagicMock()
    paged_mqa = MagicMock(return_value=logits)
    topk = MagicMock()
    monkeypatch.setattr(rocm_sparse, "_ON_GFX90A", True)
    monkeypatch.setattr(
        gfx90a_indexer, "try_fill_short_context_topk_indices_gfx90a", fill
    )
    monkeypatch.setattr(
        rocm_sparse,
        "indexer_k_quant_and_cache_triton",
        cache_insert,
    )
    monkeypatch.setattr(rocm_sparse, "rocm_fp8_paged_mqa_logits", paged_mqa)
    monkeypatch.setattr(
        rocm_sparse.current_platform,
        "fp8_dtype",
        lambda: torch.float8_e4m3fn,
    )
    monkeypatch.setattr(
        rocm_sparse,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"layer": metadata},
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
        ),
    )

    with (
        fake_mode,
        patch.object(
            rocm_sparse.torch.ops._C,
            "top_k_per_row_decode",
            topk,
            create=True,
        ),
    ):
        actual = rocm_sparse.rocm_aiter_sparse_attn_indexer(
            hidden_states,
            "layer",
            kv_cache,
            q_fp8,
            k,
            weights,
            128,
            "float32",
            2048,
            128,
            32768,
            32768,
            topk_indices_buffer,
            skip_k_cache_insert=False,
        )

    assert actual is topk_indices_buffer
    cache_insert.assert_called_once()
    fill.assert_called_once()
    assert paged_mqa.call_count == (0 if use_short_context_path else 1)
    assert topk.call_count == (0 if use_short_context_path else 1)


@pytest.mark.skipif(not _is_gfx90a(), reason="requires a gfx90a ROCm GPU")
@pytest.mark.parametrize(
    ("seq_lens", "next_n"),
    (
        ([0, 1, 15, 16, 17, 64, 2047, 2048], 1),
        ([17, 64], 2),
        ([[1, 16], [17, 2048]], 2),
    ),
)
def test_short_context_fill_matches_topk_operator(seq_lens, next_n):
    seq_lens_tensor = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    rows = seq_lens_tensor.shape[0] * next_n
    topk_tokens = 2048
    logits = torch.empty((rows, topk_tokens), device="cuda", dtype=torch.float32)
    expected = torch.empty((rows, topk_tokens), device="cuda", dtype=torch.int32)
    actual = torch.empty_like(expected)

    torch.ops._C.top_k_per_row_decode(
        logits,
        next_n,
        seq_lens_tensor,
        expected,
        rows,
        logits.stride(0),
        logits.stride(1),
        topk_tokens,
    )
    used = try_fill_short_context_topk_indices_gfx90a(
        actual,
        seq_lens_tensor,
        next_n=next_n,
        max_context_len=2048,
        max_model_len=32768,
        topk_tokens=topk_tokens,
        global_seq_lens=None,
        full_cudagraph=False,
    )

    assert used
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not _is_gfx90a(), reason="requires a gfx90a ROCm GPU")
def test_short_context_fill_piecewise_graph_replay():
    topk_tokens = 2048
    seq_lens = torch.tensor([64, 128], device="cuda", dtype=torch.int32)
    actual = torch.empty((2, topk_tokens), device="cuda", dtype=torch.int32)

    assert try_fill_short_context_topk_indices_gfx90a(
        actual,
        seq_lens,
        next_n=1,
        max_context_len=topk_tokens,
        max_model_len=32768,
        topk_tokens=topk_tokens,
        global_seq_lens=None,
        full_cudagraph=False,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert try_fill_short_context_topk_indices_gfx90a(
            actual,
            seq_lens,
            next_n=1,
            max_context_len=topk_tokens,
            max_model_len=32768,
            topk_tokens=topk_tokens,
            global_seq_lens=None,
            full_cudagraph=False,
        )

    seq_lens.copy_(torch.tensor([1, 2048], device="cuda", dtype=torch.int32))
    graph.replay()

    columns = torch.arange(topk_tokens, device="cuda", dtype=torch.int32)
    expected = torch.where(
        columns.unsqueeze(0) < seq_lens.unsqueeze(1),
        columns.unsqueeze(0),
        -1,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
