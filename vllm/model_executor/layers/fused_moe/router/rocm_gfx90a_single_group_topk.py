# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    fused_topk_bias,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopKRouter,
)
from vllm.platforms import current_platform


def _on_gfx90a() -> bool:
    if not current_platform.is_rocm():
        return False

    from vllm.platforms.rocm import on_gfx90a

    return on_gfx90a()


def _can_use_single_group_topk(
    *,
    num_expert_group: int,
    topk_group: int,
    num_fused_shared_experts: int,
) -> bool:
    return (
        _on_gfx90a()
        and num_expert_group == 1
        and topk_group == 1
        and num_fused_shared_experts == 0
        and not envs.VLLM_BATCH_INVARIANT
        and not rocm_aiter_ops.is_fused_moe_enabled()
    )


def try_rocm_gfx90a_single_group_topk(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    topk: int,
    renormalize: bool,
    num_expert_group: int,
    topk_group: int,
    scoring_func: str,
    routed_scaling_factor: float,
    e_score_correction_bias: torch.Tensor | None,
    num_fused_shared_experts: int,
    indices_type: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Use standard top-k when grouped routing has one group on gfx90a.

    The standard top-k operators intentionally retain their padding contract:
    when ``VLLM_MOE_SKIP_PADDING`` is enabled and a forward context supplies a
    padding mask, padded rows receive zero weights and sentinel expert IDs.
    """
    if not _can_use_single_group_topk(
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        num_fused_shared_experts=num_fused_shared_experts,
    ):
        return None

    if e_score_correction_bias is not None:
        return fused_topk_bias(
            hidden_states=hidden_states,
            gating_output=router_logits,
            scoring_func=scoring_func,
            e_score_correction_bias=e_score_correction_bias,
            topk=topk,
            renormalize=renormalize,
            indices_type=indices_type,
            routed_scaling_factor=routed_scaling_factor,
        )

    topk_weights, topk_ids, _ = fused_topk(
        hidden_states=hidden_states,
        gating_output=router_logits,
        topk=topk,
        renormalize=renormalize,
        indices_type=indices_type,
        scoring_func=scoring_func,
    )
    if routed_scaling_factor != 1.0:
        topk_weights *= routed_scaling_factor
    return topk_weights, topk_ids


class Gfx90aGroupedTopKRouter(GroupedTopKRouter):
    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result = try_rocm_gfx90a_single_group_topk(
            hidden_states,
            router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
            num_expert_group=self.num_expert_group,
            topk_group=self.topk_group,
            scoring_func=self.scoring_func,
            routed_scaling_factor=self.routed_scaling_factor,
            e_score_correction_bias=self.e_score_correction_bias,
            num_fused_shared_experts=self.num_fused_shared_experts,
            indices_type=indices_type,
        )
        if result is not None:
            return result
        return super()._compute_routing(
            hidden_states,
            router_logits,
            indices_type,
            input_ids=input_ids,
        )
