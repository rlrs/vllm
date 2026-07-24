# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm.config import CUDAGraphMode
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.ops import (
    rocm_gfx90a_triton_mla_sparse_kernel as gfx90a_sparse_mla,
)
from vllm.v1.attention.ops.rocm_gfx90a_triton_mla_sparse_kernel import (
    _DIM_QK,
    _GFX90A_ACTIVE_TOPK_BUCKETS,
    _GFX90A_FINAL_BLOCK_N,
    _GFX90A_FINAL_NUM_STAGES,
    _GFX90A_FINAL_NUM_WARPS,
    _GFX90A_SPLIT_BLOCK_N,
    _GFX90A_SPLIT_NUM_STAGES,
    _GFX90A_SPLIT_NUM_WARPS,
    _gfx90a_active_topk_bucket,
    _gfx90a_kernel_topk,
    _require_gfx90a,
    rocm_gfx90a_triton_mla_sparse_attention,
)
from vllm.v1.attention.ops.triton_mla_sparse_kernel import (
    _choose_num_kv_splits,
    triton_mla_sparse_attention,
)


def _is_gfx90a() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return str(getattr(properties, "gcnArchName", "")).split(":")[0] == "gfx90a"


def test_gfx90a_launch_configuration_is_isolated():
    assert _GFX90A_FINAL_BLOCK_N == 16
    assert _GFX90A_FINAL_NUM_WARPS == 4
    assert _GFX90A_FINAL_NUM_STAGES == 1
    assert _GFX90A_SPLIT_BLOCK_N == 32
    assert _GFX90A_SPLIT_NUM_WARPS == 4
    assert _GFX90A_SPLIT_NUM_STAGES == 1
    assert _GFX90A_ACTIVE_TOPK_BUCKETS == (
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
        2048,
    )


@pytest.mark.parametrize(
    ("max_num_selected", "expected"),
    (
        (0, 16),
        (16, 16),
        (17, 32),
        (97, 128),
        (128, 128),
        (129, 256),
        (1025, 2048),
        (2048, 2048),
        (None, 2048),
        (True, 2048),
        (-1, 2048),
        (2049, 2048),
    ),
)
def test_active_topk_bucket_fails_closed(max_num_selected, expected):
    assert _gfx90a_active_topk_bucket(2048, max_num_selected) == expected


def test_active_topk_bucket_keeps_split_kv_full_width():
    assert _gfx90a_kernel_topk(2048, 97, num_kv_splits=1) == 128
    assert _gfx90a_kernel_topk(2048, 97, num_kv_splits=2) == 2048


def test_c128_auto_dispatch_launches_active_bucket(monkeypatch):
    class LaunchRecorder:
        def __init__(self):
            self.grid = None
            self.kwargs = None

        def __getitem__(self, grid):
            self.grid = grid

            def launch(**kwargs):
                self.kwargs = kwargs

            return launch

    recorder = LaunchRecorder()
    monkeypatch.setattr(gfx90a_sparse_mla, "_require_gfx90a", lambda _index: None)
    monkeypatch.setattr(
        gfx90a_sparse_mla,
        "_gfx90a_sparse_mla_kernel_final",
        recorder,
    )
    with FakeTensorMode():
        q = torch.empty((64, 8, _DIM_QK), dtype=torch.bfloat16, device="cuda")
        kv = torch.empty((4096, 1, _DIM_QK), dtype=torch.bfloat16, device="cuda")
        indices = torch.empty((64, 1, 2048), dtype=torch.int32, device="cuda")
        output = rocm_gfx90a_triton_mla_sparse_attention(
            q,
            kv,
            indices,
            sm_scale=0.1,
            sm_count=110,
            max_num_selected=97,
        )

    assert output.shape == (64, 8, 512)
    assert recorder.grid == (64, 1)
    assert recorder.kwargs["index_topk"] == 128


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


def test_backend_advertises_only_proven_bf16_contract():
    from vllm.v1.attention.backends.mla.rocm_gfx90a_triton_mla_sparse import (
        ROCMGFX90ATritonMLASparseBackend,
    )

    assert ROCMGFX90ATritonMLASparseBackend.supported_dtypes == [torch.bfloat16]
    assert ROCMGFX90ATritonMLASparseBackend.supported_kv_cache_dtypes == [
        "auto",
        "bfloat16",
    ]


@pytest.mark.parametrize(
    ("wrong_tensor", "wrong_dtype", "message"),
    (
        ("q", torch.float16, "q must use torch.bfloat16"),
        ("kv", torch.float16, "kv must use torch.bfloat16"),
        ("indices", torch.int64, "indices must use torch.int32"),
    ),
)
def test_direct_entry_rejects_wrong_dtypes(
    wrong_tensor,
    wrong_dtype,
    message,
    monkeypatch,
):
    dtypes = {
        "q": torch.bfloat16,
        "kv": torch.bfloat16,
        "indices": torch.int32,
    }
    dtypes[wrong_tensor] = wrong_dtype
    with FakeTensorMode():
        q = torch.empty(
            (1, 16, _DIM_QK),
            device="cuda",
            dtype=dtypes["q"],
        )
        kv = torch.empty(
            (256, 1, _DIM_QK),
            device="cuda",
            dtype=dtypes["kv"],
        )
        indices = torch.empty(
            (1, 1, 256),
            device="cuda",
            dtype=dtypes["indices"],
        )
    monkeypatch.setattr(gfx90a_sparse_mla, "_require_gfx90a", lambda _index: None)

    with pytest.raises(ValueError, match=message):
        rocm_gfx90a_triton_mla_sparse_attention(
            q,
            kv,
            indices,
            sm_scale=0.1,
        )


def _make_inputs(topk=256):
    torch.manual_seed(17)
    q = torch.randn(
        2,
        16,
        _DIM_QK,
        dtype=torch.bfloat16,
        device="cuda",
    )
    kv = torch.randn(
        4096,
        1,
        _DIM_QK,
        dtype=torch.bfloat16,
        device="cuda",
    )
    indices = torch.randint(
        0,
        kv.shape[0],
        (q.shape[0], 1, topk),
        dtype=torch.int32,
        device="cuda",
    )
    return q, kv, indices


@pytest.mark.skipif(not _is_gfx90a(), reason="requires a gfx90a ROCm GPU")
def test_active_topk_bucket_is_bitwise_equal_to_full_width():
    q, kv, indices = _make_inputs(topk=2048)
    max_num_selected = 97
    indices[:, :, max_num_selected:] = -1
    expected = rocm_gfx90a_triton_mla_sparse_attention(
        q,
        kv,
        indices,
        sm_scale=0.1,
        num_kv_splits=1,
    )
    actual = rocm_gfx90a_triton_mla_sparse_attention(
        q,
        kv,
        indices,
        sm_scale=0.1,
        num_kv_splits=1,
        max_num_selected=max_num_selected,
    )

    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("cudagraph_runtime_mode", "expected_bound"),
    (
        (CUDAGraphMode.NONE, 97),
        (CUDAGraphMode.PIECEWISE, 97),
        (CUDAGraphMode.FULL, None),
    ),
)
def test_backend_disables_active_bound_for_full_graphs(
    cudagraph_runtime_mode,
    expected_bound,
    monkeypatch,
):
    from vllm.v1.attention.backends.mla import (
        rocm_gfx90a_triton_mla_sparse as backend,
    )

    captured = {}

    def fake_sparse_attention(q, _kv, _indices, **kwargs):
        captured.update(kwargs)
        return torch.empty(
            q.shape[0],
            q.shape[1],
            512,
            dtype=torch.bfloat16,
            device=q.device,
        )

    monkeypatch.setattr(
        backend,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=cudagraph_runtime_mode),
    )
    monkeypatch.setattr(backend, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        backend,
        "rocm_gfx90a_triton_mla_sparse_attention",
        fake_sparse_attention,
    )
    impl = SimpleNamespace(
        num_heads=8,
        softmax_scale=0.1,
        _cu_count=110,
    )
    with FakeTensorMode():
        q = torch.empty((64, 8, _DIM_QK), dtype=torch.bfloat16, device="cuda")
        kv = torch.empty((4096, _DIM_QK), dtype=torch.bfloat16, device="cuda")
        indices = torch.empty((64, 2048), dtype=torch.int32, device="cuda")
        metadata = SimpleNamespace(max_seq_len=97)
        backend.ROCMGFX90ATritonMLASparseImpl._forward_bf16_kv(
            impl,
            q,
            kv,
            indices,
            metadata,
        )

    assert captured["max_num_selected"] == expected_bound


@pytest.mark.skipif(not _is_gfx90a(), reason="requires a gfx90a ROCm GPU")
@pytest.mark.parametrize("num_kv_splits", (None, 1, 2, 4, 8, 16))
def test_all_dispatch_paths_match_single_pass(num_kv_splits):
    q, kv, indices = _make_inputs()
    expected = triton_mla_sparse_attention(
        q,
        kv,
        indices,
        sm_scale=0.1,
        num_kv_splits=1,
    )
    actual = rocm_gfx90a_triton_mla_sparse_attention(
        q,
        kv,
        indices,
        sm_scale=0.1,
        num_kv_splits=num_kv_splits,
    )

    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        atol=5e-2,
        rtol=5e-3,
    )


@pytest.mark.skipif(not _is_gfx90a(), reason="requires a gfx90a ROCm GPU")
def test_auto_split_hip_graph_replay():
    q, kv, indices = _make_inputs(topk=2048)
    sm_count = num_compute_units(q.device.index)
    assert (
        _choose_num_kv_splits(
            q.shape[0],
            1,
            indices.shape[2],
            sm_count,
        )
        > 1
    )
    expected = triton_mla_sparse_attention(
        q,
        kv,
        indices,
        sm_scale=0.1,
        num_kv_splits=1,
    )
    rocm_gfx90a_triton_mla_sparse_attention(
        q,
        kv,
        indices,
        sm_scale=0.1,
        num_kv_splits=None,
        sm_count=sm_count,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = rocm_gfx90a_triton_mla_sparse_attention(
            q,
            kv,
            indices,
            sm_scale=0.1,
            num_kv_splits=None,
            sm_count=sm_count,
        )
    graph.replay()

    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        atol=5e-2,
        rtol=5e-3,
    )
