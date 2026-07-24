# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
        GroupedTopKRouter,
    )


def resolve_platform_grouped_topk_router(
    base_router_cls: type["GroupedTopKRouter"],
) -> type["GroupedTopKRouter"]:
    if not current_platform.is_rocm():
        return base_router_cls

    from vllm.platforms.rocm import on_gfx90a

    if not on_gfx90a():
        return base_router_cls

    from vllm.model_executor.layers.fused_moe.router.rocm_gfx90a_single_group_topk import (  # noqa: E501
        Gfx90aGroupedTopKRouter,
    )

    return Gfx90aGroupedTopKRouter
