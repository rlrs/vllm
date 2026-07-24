# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm Triton sparse MLA backend restricted to gfx90a."""

from typing import ClassVar

import torch

from vllm.config import CUDAGraphMode
from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.platforms.interface import DeviceCapability
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport
from vllm.v1.attention.backends.mla.xpu_mla_sparse import (
    XPUMLASparseImpl,
    XPUMLASparseMetadata,
    XPUMLASparseMetadataBuilder,
)
from vllm.v1.attention.ops.rocm_gfx90a_triton_mla_sparse_kernel import (
    rocm_gfx90a_triton_mla_sparse_attention,
)
from vllm.v1.attention.ops.triton_mla_sparse_kernel import (
    _DIM_QK,
    KV_SPLITS_CANDIDATES,
)


class ROCMGFX90ATritonMLASparseMetadataBuilder(XPUMLASparseMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH


class ROCMGFX90ATritonMLASparseImpl(XPUMLASparseImpl):
    """CDNA2 sparse MLA implementation with no NVIDIA-indexer warmups."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._cu_count: int | None = None
        if self.topk_indices_buffer is not None:
            self._cu_count = num_compute_units(self.topk_indices_buffer.device.index)
        self._warmup_sparse_attention()

    def _warmup_sparse_attention(self) -> None:
        if self.topk_indices_buffer is None:
            return
        device = self.topk_indices_buffer.device
        topk = self.topk_indices_buffer.shape[-1]
        q = torch.empty(
            1,
            self.num_heads,
            _DIM_QK,
            dtype=torch.bfloat16,
            device=device,
        )
        kv = torch.empty(
            64,
            1,
            _DIM_QK,
            dtype=torch.bfloat16,
            device=device,
        )
        indices = torch.zeros(
            1,
            1,
            topk,
            dtype=torch.int32,
            device=device,
        )
        for splits in KV_SPLITS_CANDIDATES:
            rocm_gfx90a_triton_mla_sparse_attention(
                q,
                kv,
                indices,
                sm_scale=self.softmax_scale,
                num_kv_splits=splits,
                sm_count=self._cu_count,
            )

    def _forward_bf16_kv(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: XPUMLASparseMetadata,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]
        kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(
            -1,
            1,
            kv_c_and_k_pe_cache.shape[-1],
        )
        topk_indices = topk_indices.view(num_tokens, 1, -1)
        max_num_selected = None
        if (
            is_forward_context_available()
            and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
        ):
            max_num_selected = attn_metadata.max_seq_len
        output = rocm_gfx90a_triton_mla_sparse_attention(
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            sm_scale=self.softmax_scale,
            sm_count=self._cu_count,
            max_num_selected=max_num_selected,
        )
        return output[:, : self.num_heads, :]


class ROCMGFX90ATritonMLASparseBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
    ]

    @staticmethod
    def get_name() -> str:
        return "ROCM_GFX90A_TRITON_MLA_SPARSE"

    @staticmethod
    def get_metadata_cls() -> type[XPUMLASparseMetadata]:
        return XPUMLASparseMetadata

    @staticmethod
    def get_builder_cls() -> type["ROCMGFX90ATritonMLASparseMetadataBuilder"]:
        return ROCMGFX90ATritonMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["ROCMGFX90ATritonMLASparseImpl"]:
        return ROCMGFX90ATritonMLASparseImpl

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        return (num_blocks, block_size, head_size)

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [_DIM_QK]

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        if torch.version.hip is None or capability.major != 9 or capability.minor != 0:
            return False
        from vllm.platforms.rocm import on_gfx90a

        return on_gfx90a()
