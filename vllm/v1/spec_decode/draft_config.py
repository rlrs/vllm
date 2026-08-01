# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config import VllmConfig, replace


def create_draft_vllm_config(vllm_config: VllmConfig) -> VllmConfig:
    """Build the kernel-level config used while constructing a draft model."""
    spec_config = vllm_config.speculative_config
    assert spec_config is not None
    draft_config = vllm_config

    if spec_config.method == "mtp":
        quant_config = VllmConfig.get_quantization_config(
            spec_config.draft_model_config,
            spec_config.draft_load_config or vllm_config.load_config,
        )
        draft_config = replace(draft_config, quant_config=quant_config)

    if spec_config.draft_expert_parallel is False:
        draft_config = replace(
            draft_config,
            parallel_config=replace(
                draft_config.parallel_config,
                enable_expert_parallel=False,
                enable_ep_weight_filter=False,
                enable_eplb=False,
            ),
        )

    if spec_config.moe_backend is not None:
        draft_config = replace(
            draft_config,
            kernel_config=replace(
                draft_config.kernel_config,
                moe_backend=spec_config.moe_backend,
            ),
        )

    # A target-selected attention backend may not support the draft model.
    # Autoselect independently unless the speculative config requests one.
    draft_config = replace(
        draft_config,
        attention_config=replace(
            draft_config.attention_config,
            backend=spec_config.attention_backend,
        ),
    )

    if spec_config.kv_cache_dtype is not None:
        draft_config = replace(
            draft_config,
            cache_config=replace(
                draft_config.cache_config,
                cache_dtype=spec_config.kv_cache_dtype,
            ),
        )

    return draft_config
