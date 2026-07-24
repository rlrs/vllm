# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache
from typing import TYPE_CHECKING

from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear


@cache
def resolve_platform_gate_linear(
    base_layer_cls: type["GateLinear"],
) -> type["GateLinear"]:
    if not current_platform.is_rocm():
        return base_layer_cls

    from vllm.platforms.rocm import on_gfx90a

    if not on_gfx90a():
        return base_layer_cls

    from vllm.model_executor.layers.fused_moe.router.rocm.gfx90a_gate_linear import (
        Gfx90aGateLinear,
    )

    return Gfx90aGateLinear
