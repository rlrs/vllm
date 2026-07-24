# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the gfx90a BF16-to-FP32 router GEMM."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.router.rocm.gfx90a_router_gemm import (
    GFX90A_ROUTER_GEMM_CONFIGS,
    GFX90A_ROUTER_HIDDEN_SIZE,
    GFX90A_ROUTER_MAX_TOKENS,
    GFX90A_ROUTER_NUM_EXPERTS,
    gfx90a_router_gemm_dispatch_impl,
    gfx90a_router_gemm_impl,
    select_gfx90a_router_gemm_config,
)
from vllm.platforms import current_platform


def _require_gfx90a() -> None:
    if not current_platform.is_rocm():
        pytest.skip("ROCm required")

    from vllm.platforms.rocm import on_gfx90a

    if not on_gfx90a():
        pytest.skip("gfx90a required")


def _make_gate_linear(monkeypatch, out_dtype: torch.dtype | None):
    monkeypatch.setattr(
        "vllm.model_executor.layers.linear.get_tensor_model_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
        lambda: 1,
    )

    from vllm.model_executor.layers.fused_moe import GateLinear

    return GateLinear(
        input_size=GFX90A_ROUTER_HIDDEN_SIZE,
        output_size=GFX90A_ROUTER_NUM_EXPERTS,
        out_dtype=out_dtype,
        params_dtype=torch.bfloat16,
    ).cuda()


@pytest.mark.parametrize(
    "num_tokens,expected_bucket",
    [
        (1, 1),
        (2, 2),
        (3, 4),
        (16, 16),
        (17, 32),
        (63, 64),
        (129, 256),
        (513, 1024),
        (2048, 2048),
    ],
)
def test_config_selection(num_tokens: int, expected_bucket: int):
    assert (
        select_gfx90a_router_gemm_config(num_tokens)
        == GFX90A_ROUTER_GEMM_CONFIGS[expected_bucket]
    )


@pytest.mark.parametrize("num_tokens", [0, GFX90A_ROUTER_MAX_TOKENS + 1])
def test_config_selection_rejects_unsupported_tokens(num_tokens: int):
    with pytest.raises(ValueError, match="num_tokens"):
        select_gfx90a_router_gemm_config(num_tokens)


@pytest.mark.parametrize(
    "num_tokens",
    [1, 2, 4, 8, 16, 17, 32, 64, 128, 256, 512, 1024, 2048],
)
def test_gfx90a_router_gemm(num_tokens: int):
    _require_gfx90a()
    torch.manual_seed(0)
    hidden_states = torch.randn(
        num_tokens,
        GFX90A_ROUTER_HIDDEN_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    weight = torch.randn(
        GFX90A_ROUTER_NUM_EXPERTS,
        GFX90A_ROUTER_HIDDEN_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )

    output = gfx90a_router_gemm_impl(hidden_states, weight)
    reference = hidden_states.float() @ weight.float().T

    assert output.shape == (num_tokens, GFX90A_ROUTER_NUM_EXPERTS)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, reference, atol=0.04, rtol=2e-4)


def test_gfx90a_router_gemm_is_deterministic():
    _require_gfx90a()
    hidden_states = torch.randn(
        17,
        GFX90A_ROUTER_HIDDEN_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    weight = torch.randn(
        GFX90A_ROUTER_NUM_EXPERTS,
        GFX90A_ROUTER_HIDDEN_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )

    first = gfx90a_router_gemm_impl(hidden_states, weight)
    second = gfx90a_router_gemm_impl(hidden_states, weight)
    torch.testing.assert_close(first, second, atol=0, rtol=0)


def test_gfx90a_router_gemm_graph_replay():
    _require_gfx90a()
    hidden_states = torch.randn(
        32,
        GFX90A_ROUTER_HIDDEN_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    weight = torch.randn(
        GFX90A_ROUTER_NUM_EXPERTS,
        GFX90A_ROUTER_HIDDEN_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    torch.ops.vllm.gfx90a_router_gemm_dispatch(hidden_states, weight)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = torch.ops.vllm.gfx90a_router_gemm_dispatch(hidden_states, weight)

    hidden_states.copy_(torch.randn_like(hidden_states))
    graph.replay()
    reference = hidden_states.float() @ weight.float().T
    torch.testing.assert_close(output, reference, atol=0.04, rtol=2e-4)


def test_gate_linear_dispatch_and_delayed_out_dtype(monkeypatch):
    _require_gfx90a()
    from vllm.model_executor.layers.fused_moe.router.rocm.gfx90a_gate_linear import (
        Gfx90aGateLinear,
    )

    gate = _make_gate_linear(monkeypatch, out_dtype=None)
    assert type(gate) is Gfx90aGateLinear
    with torch.no_grad():
        gate.weight.normal_()

    hidden_states = torch.randn(
        17,
        GFX90A_ROUTER_HIDDEN_SIZE,
        dtype=torch.bfloat16,
        device="cuda",
    )
    initial_output, initial_output_bias = gate(hidden_states)
    assert initial_output_bias is None
    assert initial_output.dtype == torch.bfloat16

    gate.set_out_dtype(torch.float32)
    output, output_bias = gate(hidden_states)
    reference = hidden_states.float() @ gate.weight.float().T

    assert output_bias is None
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, reference, atol=0.04, rtol=2e-4)


def test_dispatch_falls_back_above_tuned_range(monkeypatch):
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.router."
        "rocm.gfx90a_router_gemm.GFX90A_ROUTER_MAX_TOKENS",
        2,
    )
    hidden_states = torch.randn(3, GFX90A_ROUTER_HIDDEN_SIZE).to(torch.bfloat16)
    weight = torch.randn(
        GFX90A_ROUTER_NUM_EXPERTS,
        GFX90A_ROUTER_HIDDEN_SIZE,
    ).to(torch.bfloat16)

    output = gfx90a_router_gemm_dispatch_impl(hidden_states, weight)
    reference = torch.nn.functional.linear(
        hidden_states.float(),
        weight.float(),
    )
    torch.testing.assert_close(output, reference)


@pytest.mark.parametrize("input_kind", ["float32", "noncontiguous", "rank3"])
def test_dispatch_falls_back_for_unsupported_runtime_input(input_kind: str):
    if input_kind == "float32":
        hidden_states = torch.randn(3, GFX90A_ROUTER_HIDDEN_SIZE)
    elif input_kind == "noncontiguous":
        hidden_states = torch.randn(
            GFX90A_ROUTER_HIDDEN_SIZE,
            3,
            dtype=torch.bfloat16,
        ).T
        assert not hidden_states.is_contiguous()
    else:
        hidden_states = torch.randn(
            2,
            3,
            GFX90A_ROUTER_HIDDEN_SIZE,
            dtype=torch.bfloat16,
        )
    weight = torch.randn(
        GFX90A_ROUTER_NUM_EXPERTS,
        GFX90A_ROUTER_HIDDEN_SIZE,
        dtype=torch.bfloat16,
    )

    output = gfx90a_router_gemm_dispatch_impl(hidden_states, weight)
    reference = torch.nn.functional.linear(hidden_states.float(), weight.float())
    torch.testing.assert_close(output, reference)
