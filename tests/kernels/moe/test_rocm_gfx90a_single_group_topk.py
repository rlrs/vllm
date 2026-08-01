# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import builtins
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.router import router_factory
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    _get_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopKRouter,
)
from vllm.model_executor.layers.fused_moe.router.platform_grouped_topk_router import (
    resolve_platform_grouped_topk_router,
)
from vllm.model_executor.layers.fused_moe.router.rocm_gfx90a_single_group_topk import (
    Gfx90aGroupedTopKRouter,
    _on_gfx90a,
    try_rocm_gfx90a_single_group_topk,
)
from vllm.platforms import current_platform

_HELPER_MODULE = (
    "vllm.model_executor.layers.fused_moe.router.rocm_gfx90a_single_group_topk"
)


def _fake_rocm_platform(*, is_gfx90a: bool) -> ModuleType:
    module = ModuleType("vllm.platforms.rocm")
    module.on_gfx90a = lambda: is_gfx90a
    return module


def _reference_single_group_topk(
    router_logits: torch.Tensor,
    *,
    topk: int,
    scoring_func: str,
    correction_bias: torch.Tensor | None,
    renormalize: bool,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if scoring_func == "softmax":
        scores = torch.softmax(router_logits, dim=-1)
    else:
        scores = torch.sigmoid(router_logits)

    selection_scores = scores
    if correction_bias is not None:
        selection_scores = selection_scores + correction_bias
    topk_ids = torch.topk(selection_scores, topk, dim=-1, sorted=False).indices
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
    topk_weights *= routed_scaling_factor
    return topk_weights.float(), topk_ids


def _mock_fused_topk(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    indices_type: torch.dtype | None,
    scoring_func: str,
):
    topk_weights, topk_ids = _reference_single_group_topk(
        gating_output,
        topk=topk,
        scoring_func=scoring_func,
        correction_bias=None,
        renormalize=renormalize,
        routed_scaling_factor=1.0,
    )
    return (
        topk_weights,
        topk_ids.to(indices_type or torch.int32),
        torch.empty(0, dtype=torch.int32),
    )


def _mock_fused_topk_bias(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    scoring_func: str,
    e_score_correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    indices_type: torch.dtype | None,
    routed_scaling_factor: float,
):
    topk_weights, topk_ids = _reference_single_group_topk(
        gating_output,
        topk=topk,
        scoring_func=scoring_func,
        correction_bias=e_score_correction_bias,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
    )
    return topk_weights, topk_ids.to(indices_type or torch.int32)


def _call_fast_path(
    *,
    num_expert_group: int = 1,
    topk_group: int = 1,
    num_fused_shared_experts: int = 0,
    correction_bias: torch.Tensor | None = None,
    indices_type: torch.dtype | None = torch.int32,
):
    hidden_states = torch.zeros(3, 4)
    router_logits = torch.tensor(
        [
            [4.0, 4.0, 1.0, 0.0],
            [3.0, 2.0, 2.0, 0.0],
            [-1.0, 0.0, 1.0, 1.0],
        ]
    )
    return try_rocm_gfx90a_single_group_topk(
        hidden_states,
        router_logits,
        topk=2,
        renormalize=True,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        scoring_func="sigmoid",
        routed_scaling_factor=1.5,
        e_score_correction_bias=correction_bias,
        num_fused_shared_experts=num_fused_shared_experts,
        indices_type=indices_type,
    )


def test_architecture_check_stops_before_rocm_import_on_other_platforms():
    with patch.object(current_platform, "is_rocm", return_value=False):
        assert not _on_gfx90a()


def test_platform_resolver_keeps_non_rocm_on_base_without_gfx_import():
    imported_modules = []
    original_import = builtins.__import__

    def tracked_import(name, *args, **kwargs):
        imported_modules.append(name)
        return original_import(name, *args, **kwargs)

    with (
        patch.object(current_platform, "is_rocm", return_value=False),
        patch("builtins.__import__", side_effect=tracked_import),
    ):
        resolved_cls = resolve_platform_grouped_topk_router(GroupedTopKRouter)

    assert resolved_cls is GroupedTopKRouter
    assert _HELPER_MODULE not in imported_modules


def test_platform_resolver_keeps_newer_rocm_on_base_without_gfx_import():
    imported_modules = []
    original_import = builtins.__import__

    def tracked_import(name, *args, **kwargs):
        imported_modules.append(name)
        return original_import(name, *args, **kwargs)

    with (
        patch.object(current_platform, "is_rocm", return_value=True),
        patch.dict(
            sys.modules,
            {"vllm.platforms.rocm": _fake_rocm_platform(is_gfx90a=False)},
        ),
        patch("builtins.__import__", side_effect=tracked_import),
    ):
        resolved_cls = resolve_platform_grouped_topk_router(GroupedTopKRouter)

    assert resolved_cls is GroupedTopKRouter
    assert _HELPER_MODULE not in imported_modules


def test_platform_resolver_selects_gfx90a_subclass():
    with (
        patch.object(current_platform, "is_rocm", return_value=True),
        patch.dict(
            sys.modules,
            {"vllm.platforms.rocm": _fake_rocm_platform(is_gfx90a=True)},
        ),
    ):
        resolved_cls = resolve_platform_grouped_topk_router(GroupedTopKRouter)

    assert resolved_cls is Gfx90aGroupedTopKRouter


@pytest.mark.parametrize(
    "router_cls",
    [GroupedTopKRouter, Gfx90aGroupedTopKRouter],
)
def test_factory_uses_resolved_grouped_router_class(router_cls):
    with patch.object(router_factory, "_GROUPED_TOPK_ROUTER_CLS", router_cls):
        router = router_factory.create_fused_moe_router(
            top_k=2,
            global_num_experts=4,
            use_grouped_topk=True,
            num_expert_group=1,
            topk_group=1,
            scoring_func="sigmoid",
            e_score_correction_bias=torch.zeros(4),
        )

    assert type(router) is router_cls


@pytest.mark.parametrize(
    (
        "on_gfx90a",
        "num_expert_group",
        "topk_group",
        "num_fused_shared_experts",
        "batch_invariant",
        "aiter_enabled",
    ),
    [
        (False, 1, 1, 0, False, False),
        (True, 2, 1, 0, False, False),
        (True, 1, 2, 0, False, False),
        (True, 1, 1, 1, False, False),
        (True, 1, 1, 0, True, False),
        (True, 1, 1, 0, False, True),
    ],
)
def test_fast_path_fails_closed(
    on_gfx90a: bool,
    num_expert_group: int,
    topk_group: int,
    num_fused_shared_experts: int,
    batch_invariant: bool,
    aiter_enabled: bool,
):
    with (
        patch(f"{_HELPER_MODULE}._on_gfx90a", return_value=on_gfx90a),
        patch.object(envs, "VLLM_BATCH_INVARIANT", batch_invariant),
        patch.object(
            rocm_aiter_ops,
            "is_fused_moe_enabled",
            return_value=aiter_enabled,
        ),
        patch(f"{_HELPER_MODULE}.fused_topk") as fused_topk_mock,
        patch(f"{_HELPER_MODULE}.fused_topk_bias") as fused_topk_bias_mock,
    ):
        result = _call_fast_path(
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            num_fused_shared_experts=num_fused_shared_experts,
        )

    assert result is None
    fused_topk_mock.assert_not_called()
    fused_topk_bias_mock.assert_not_called()


@pytest.mark.parametrize(
    "scoring_func,has_bias,renormalize,indices_type",
    [
        ("softmax", False, False, torch.int32),
        ("softmax", True, True, torch.int64),
        ("sigmoid", False, True, torch.int64),
        ("sigmoid", True, False, torch.int32),
    ],
)
def test_fast_path_matches_single_group_reference_with_ties(
    scoring_func: str,
    has_bias: bool,
    renormalize: bool,
    indices_type: torch.dtype,
):
    hidden_states = torch.zeros(3, 4)
    router_logits = torch.tensor(
        [
            [4.0, 4.0, 1.0, 0.0],
            [3.0, 2.0, 2.0, 0.0],
            [-1.0, 0.0, 1.0, 1.0],
        ]
    )
    correction_bias = torch.tensor([0.0, 0.25, -0.25, 0.0]) if has_bias else None
    routed_scaling_factor = 1.5
    expected_weights, expected_ids = _reference_single_group_topk(
        router_logits,
        topk=2,
        scoring_func=scoring_func,
        correction_bias=correction_bias,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
    )

    with (
        patch(f"{_HELPER_MODULE}._on_gfx90a", return_value=True),
        patch.object(envs, "VLLM_BATCH_INVARIANT", False),
        patch.object(rocm_aiter_ops, "is_fused_moe_enabled", return_value=False),
        patch(f"{_HELPER_MODULE}.fused_topk", side_effect=_mock_fused_topk),
        patch(
            f"{_HELPER_MODULE}.fused_topk_bias",
            side_effect=_mock_fused_topk_bias,
        ),
    ):
        result = try_rocm_gfx90a_single_group_topk(
            hidden_states,
            router_logits,
            topk=2,
            renormalize=renormalize,
            num_expert_group=1,
            topk_group=1,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            e_score_correction_bias=correction_bias,
            num_fused_shared_experts=0,
            indices_type=indices_type,
        )

    assert result is not None
    actual_weights, actual_ids = result
    assert actual_ids.dtype == indices_type
    torch.testing.assert_close(actual_weights, expected_weights)
    torch.testing.assert_close(actual_ids, expected_ids.to(indices_type))


def test_fast_path_retains_standard_topk_padding_contract():
    padded_result = (
        torch.tensor([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]),
        torch.tensor([[0, 1], [-1, -1], [2, 3]], dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
    )
    expected_weights = padded_result[0] * 1.5
    with (
        patch(f"{_HELPER_MODULE}._on_gfx90a", return_value=True),
        patch.object(envs, "VLLM_BATCH_INVARIANT", False),
        patch.object(envs, "VLLM_MOE_SKIP_PADDING", True),
        patch.object(rocm_aiter_ops, "is_fused_moe_enabled", return_value=False),
        patch(
            f"{_HELPER_MODULE}.fused_topk",
            return_value=padded_result,
        ) as fused_topk_mock,
    ):
        result = _call_fast_path()

    assert result is not None
    torch.testing.assert_close(result[0], expected_weights)
    torch.testing.assert_close(result[1], padded_result[1])
    fused_topk_mock.assert_called_once()


def test_padding_mask_ignores_short_local_mask_after_ep_gather():
    local_mask = torch.zeros(512, dtype=torch.bool)
    module = "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router"
    with (
        patch.object(envs, "VLLM_MOE_SKIP_PADDING", True),
        patch(f"{module}.is_forward_context_available", return_value=True),
        patch(
            f"{module}.get_forward_context",
            return_value=SimpleNamespace(is_padding=local_mask),
        ),
    ):
        assert _get_padding_mask(8192) is None


def test_base_grouped_router_preserves_existing_routing():
    router = GroupedTopKRouter(
        top_k=2,
        global_num_experts=4,
        num_expert_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        renormalize=True,
    )
    hidden_states = torch.zeros(2, 4)
    router_logits = torch.zeros(2, 4)
    expected = (
        torch.ones(2, 2),
        torch.zeros(2, 2, dtype=torch.int32),
    )

    with (
        patch.object(rocm_aiter_ops, "is_fused_moe_enabled", return_value=False),
        patch(
            "vllm.model_executor.layers.fused_moe.router."
            "grouped_topk_router.grouped_topk",
            return_value=expected,
        ) as grouped_topk_mock,
    ):
        actual = router.select_experts(hidden_states, router_logits)

    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])
    grouped_topk_mock.assert_called_once()


def test_gfx90a_router_preserves_existing_fallback_when_fast_path_declines():
    router = Gfx90aGroupedTopKRouter(
        top_k=2,
        global_num_experts=4,
        num_expert_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        renormalize=True,
    )
    hidden_states = torch.zeros(2, 4)
    router_logits = torch.zeros(2, 4)
    expected = (
        torch.ones(2, 2),
        torch.zeros(2, 2, dtype=torch.int32),
    )

    with (
        patch(
            f"{_HELPER_MODULE}.try_rocm_gfx90a_single_group_topk",
            return_value=None,
        ) as helper_mock,
        patch.object(rocm_aiter_ops, "is_fused_moe_enabled", return_value=False),
        patch(
            "vllm.model_executor.layers.fused_moe.router."
            "grouped_topk_router.grouped_topk",
            return_value=expected,
        ) as grouped_topk_mock,
    ):
        actual = router.select_experts(hidden_states, router_logits)

    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])
    helper_mock.assert_called_once()
    grouped_topk_mock.assert_called_once()


def _is_gfx90a_gpu() -> bool:
    if not torch.cuda.is_available() or not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx90a

    return on_gfx90a()


@pytest.mark.skipif(not _is_gfx90a_gpu(), reason="requires a gfx90a GPU")
def test_fast_path_gpu_preserves_padding_ties_and_index_dtype():
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context

    hidden_states = torch.zeros(4, 8, device="cuda")
    router_logits = torch.tensor(
        [
            [4.0, 4.0, 1.0, 0.0],
            [3.0, 2.0, 1.0, 0.0],
            [3.0, 3.0, 2.0, 0.0],
            [2.0, 1.0, 0.0, -1.0],
        ],
        device="cuda",
    )
    is_padding = torch.tensor([False, True, False, True], device="cuda")
    scale = 1.5

    with (
        patch.object(rocm_aiter_ops, "is_fused_moe_enabled", return_value=False),
        patch.object(envs, "VLLM_BATCH_INVARIANT", False),
        patch.object(envs, "VLLM_MOE_SKIP_PADDING", True),
        set_forward_context({}, VllmConfig(), is_padding=is_padding),
    ):
        result = try_rocm_gfx90a_single_group_topk(
            hidden_states,
            router_logits,
            topk=2,
            renormalize=True,
            num_expert_group=1,
            topk_group=1,
            scoring_func="sigmoid",
            routed_scaling_factor=scale,
            e_score_correction_bias=None,
            num_fused_shared_experts=0,
            indices_type=torch.int64,
        )

    assert result is not None
    actual_weights, actual_ids = result
    assert actual_ids.dtype == torch.int64
    assert torch.equal(actual_ids[is_padding], torch.full((2, 2), -1, device="cuda"))
    assert torch.equal(actual_weights[is_padding], torch.zeros(2, 2, device="cuda"))

    real_rows = ~is_padding
    selected_scores = torch.sigmoid(router_logits[real_rows]).gather(
        1, actual_ids[real_rows]
    )
    expected_weights = selected_scores / selected_scores.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(actual_weights[real_rows], expected_weights * scale)
    assert torch.equal(
        actual_ids[real_rows].sort(dim=-1).values,
        torch.tensor([[0, 1], [0, 1]], device="cuda"),
    )
