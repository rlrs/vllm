# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import builtins
import sys
from types import ModuleType

import pytest
import torch

from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fused_moe.router.platform_gate_linear import (
    resolve_platform_gate_linear,
)
from vllm.platforms import current_platform

GFX90A_GATE_MODULE = (
    "vllm.model_executor.layers.fused_moe.router.rocm.gfx90a_gate_linear"
)
GFX90A_HIDDEN_SIZE = 6144
GFX90A_NUM_EXPERTS = 256


@pytest.fixture(autouse=True)
def clear_platform_layer_cache():
    resolve_platform_gate_linear.cache_clear()
    yield
    resolve_platform_gate_linear.cache_clear()


def _fake_rocm_platform(*, is_gfx90a: bool) -> ModuleType:
    module = ModuleType("vllm.platforms.rocm")
    module.on_gfx90a = lambda: is_gfx90a
    return module


def _patch_linear_distributed_state(monkeypatch) -> None:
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


def _make_gate_linear():
    return GateLinear(
        input_size=GFX90A_HIDDEN_SIZE,
        output_size=GFX90A_NUM_EXPERTS,
        out_dtype=torch.float32,
        params_dtype=torch.bfloat16,
    )


def test_non_rocm_resolves_base_without_rocm_or_gfx_import(monkeypatch):
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    imported_modules = []
    original_import = builtins.__import__

    def track_import(name, *args, **kwargs):
        imported_modules.append(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", track_import)

    assert resolve_platform_gate_linear(GateLinear) is GateLinear
    assert "vllm.platforms.rocm" not in imported_modules
    assert GFX90A_GATE_MODULE not in imported_modules


def test_newer_rocm_resolves_base_without_gfx_import(monkeypatch):
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms.rocm",
        _fake_rocm_platform(is_gfx90a=False),
    )
    imported_modules = []
    original_import = builtins.__import__

    def track_import(name, *args, **kwargs):
        imported_modules.append(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", track_import)

    assert resolve_platform_gate_linear(GateLinear) is GateLinear
    assert GFX90A_GATE_MODULE not in imported_modules


def test_gfx90a_resolves_dedicated_subclass(monkeypatch):
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms.rocm",
        _fake_rocm_platform(is_gfx90a=True),
    )

    from vllm.model_executor.layers.fused_moe.router.rocm.gfx90a_gate_linear import (
        Gfx90aGateLinear,
    )

    assert resolve_platform_gate_linear(GateLinear) is Gfx90aGateLinear


def test_package_exports_dynamic_base_class():
    from vllm.model_executor.layers.fused_moe import GateLinear as ExportedGateLinear

    assert ExportedGateLinear is GateLinear


def test_late_oot_override_replaces_cached_gfx90a_class(monkeypatch):
    _patch_linear_distributed_state(monkeypatch)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms.rocm",
        _fake_rocm_platform(is_gfx90a=True),
    )

    from vllm.model_executor.layers.fused_moe.router.rocm.gfx90a_gate_linear import (
        Gfx90aGateLinear,
    )

    first_gate = _make_gate_linear()
    assert type(first_gate) is Gfx90aGateLinear

    class LateOotGateLinear(GateLinear):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.oot_initialized = True

    monkeypatch.setitem(op_registry_oot, "GateLinear", LateOotGateLinear)

    second_gate = _make_gate_linear()

    assert type(second_gate) is LateOotGateLinear
    assert second_gate.oot_initialized
    assert second_gate.weight.shape == (GFX90A_NUM_EXPERTS, GFX90A_HIDDEN_SIZE)
