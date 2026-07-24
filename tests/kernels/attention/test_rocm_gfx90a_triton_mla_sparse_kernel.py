# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.ops import (
    rocm_gfx90a_triton_mla_sparse_kernel as gfx90a_sparse_mla,
)
from vllm.v1.attention.ops.rocm_gfx90a_triton_mla_sparse_kernel import (
    _DIM_QK,
    _GFX90A_FINAL_BLOCK_N,
    _GFX90A_FINAL_NUM_STAGES,
    _GFX90A_FINAL_NUM_WARPS,
    _GFX90A_SPLIT_BLOCK_N,
    _GFX90A_SPLIT_NUM_STAGES,
    _GFX90A_SPLIT_NUM_WARPS,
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
