# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.model_executor.layers.attention.mla_attention import (
    _get_num_decode_tokens_for_pcp,
)


def test_non_pcp_metadata_does_not_require_num_decode_tokens() -> None:
    metadata = SimpleNamespace(num_actual_tokens=4)

    assert _get_num_decode_tokens_for_pcp(metadata, use_pcp=False) is None


def test_pcp_metadata_requires_num_decode_tokens() -> None:
    metadata = SimpleNamespace(num_decode_tokens=3)

    assert _get_num_decode_tokens_for_pcp(metadata, use_pcp=True) == 3
    with pytest.raises(AttributeError):
        _get_num_decode_tokens_for_pcp(SimpleNamespace(), use_pcp=True)
