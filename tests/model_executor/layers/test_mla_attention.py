# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.attention.mla_attention import (
    _get_num_decode_tokens_for_pcp,
)
from vllm.v1.attention.backends.mla.xpu_mla_sparse import (
    XPUMLASparseBackend,
    XPUMLASparseMetadataBuilder,
)


def test_non_pcp_metadata_does_not_require_num_decode_tokens() -> None:
    metadata = SimpleNamespace(num_actual_tokens=4)

    assert _get_num_decode_tokens_for_pcp(metadata, use_pcp=False) is None


def test_pcp_metadata_requires_num_decode_tokens() -> None:
    metadata = SimpleNamespace(num_decode_tokens=3)

    assert _get_num_decode_tokens_for_pcp(metadata, use_pcp=True) == 3
    with pytest.raises(AttributeError):
        _get_num_decode_tokens_for_pcp(SimpleNamespace(), use_pcp=True)


def test_xpu_sparse_metadata_marks_the_whole_batch_as_mqa() -> None:
    builder = XPUMLASparseMetadataBuilder.__new__(XPUMLASparseMetadataBuilder)
    builder.req_id_per_token_buffer = torch.empty(8, dtype=torch.int32)
    builder.kv_cache_spec = SimpleNamespace(block_size=1)
    builder.topk_tokens = 4
    metadata = builder.build(
        0,
        SimpleNamespace(
            num_reqs=2,
            max_query_len=3,
            max_seq_len=5,
            num_actual_tokens=4,
            query_start_loc_cpu=torch.tensor([0, 1, 4]),
            query_start_loc=torch.tensor([0, 1, 4], dtype=torch.int32),
            slot_mapping=torch.arange(4),
            block_table_tensor=torch.zeros((2, 5), dtype=torch.int32),
        ),
    )

    assert metadata.num_decodes == metadata.num_reqs == 2
    assert metadata.num_prefills == 0
    assert metadata.num_decode_tokens == metadata.num_actual_tokens == 4
    assert metadata.prefill_max_seq_len == 0
    assert metadata.prefill is None
    assert not XPUMLASparseBackend.supports_pcp()
