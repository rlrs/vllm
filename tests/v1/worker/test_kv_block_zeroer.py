# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.worker.utils import KVBlockZeroer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_block_ids_are_not_overwritten_while_copy_is_in_flight():
    device = torch.device("cuda")
    num_blocks = 4
    page_size_el = 4
    storage = torch.ones((num_blocks, page_size_el), dtype=torch.int32, device=device)

    # Build the minimal zeroer state directly so the test can focus on the
    # in-flight copy behavior without constructing model attention groups.
    zeroer = KVBlockZeroer.__new__(KVBlockZeroer)
    zeroer.device = device
    zeroer._metas = (
        (
            torch.tensor([storage.data_ptr()], dtype=torch.uint64, device=device),
            page_size_el,
            page_size_el,
            1,
        ),
    )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        # Keep the first nonblocking H2D copy pending while the host submits the
        # second call. Each call must stage from its own pinned source so the
        # first copy is not corrupted before it runs.
        torch.cuda._sleep(10_000_000)
        zeroer.zero_block_ids([1])
        zeroer.zero_block_ids([2])
    stream.synchronize()

    assert torch.all(storage[0] == 1)
    assert torch.all(storage[1] == 0)
    assert torch.all(storage[2] == 0)
    assert torch.all(storage[3] == 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nonuniform_page_sizes_are_zeroed_in_separate_launches():
    device = torch.device("cuda")
    num_blocks = 4
    small_storage = torch.ones((num_blocks, 4), dtype=torch.int32, device=device)
    large_storage = torch.ones((num_blocks, 8), dtype=torch.int32, device=device)

    class FakeBackend:
        @staticmethod
        def get_kv_cache_block_dim(*_args, **_kwargs):
            return 0

    def make_group(group_id, layer_name, head_size):
        spec = FullAttentionSpec(
            block_size=1,
            num_kv_heads=1,
            head_size=head_size,
            dtype=torch.int32,
        )
        return type(
            "AttentionGroup",
            (),
            {
                "backend": FakeBackend,
                "kv_cache_group_id": group_id,
                "kv_cache_spec": spec,
                "layer_names": [layer_name],
            },
        )()

    groups = [make_group(0, "small", 2), make_group(1, "large", 4)]
    forward_context = {
        "small": type("Context", (), {"kv_cache": small_storage})(),
        "large": type("Context", (), {"kv_cache": large_storage})(),
    }
    zeroer = KVBlockZeroer(
        device,
        groups,
        kernel_block_sizes=[1, 1],
        cache_dtype="auto",
        static_forward_context=forward_context,
    )
    zeroer.zero_block_ids([1])
    torch.cuda.synchronize()

    assert torch.all(small_storage[0] == 1)
    assert torch.all(small_storage[1] == 0)
    assert torch.all(small_storage[2:] == 1)
    assert torch.all(large_storage[0] == 1)
    assert torch.all(large_storage[1] == 0)
    assert torch.all(large_storage[2:] == 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_kv_views_zero_physical_block_once():
    device = torch.device("cuda")
    num_blocks = 4
    backing = torch.ones((num_blocks, 12), dtype=torch.int32, device=device)
    small_view = backing[:, :4]
    large_view = backing[:, 4:]

    class FakeBackend:
        @staticmethod
        def get_kv_cache_block_dim(*_args, **_kwargs):
            return 0

    def make_group(group_id, layer_name, head_size):
        spec = FullAttentionSpec(
            block_size=1,
            num_kv_heads=1,
            head_size=head_size,
            dtype=torch.int32,
        )
        return type(
            "AttentionGroup",
            (),
            {
                "backend": FakeBackend,
                "kv_cache_group_id": group_id,
                "kv_cache_spec": spec,
                "layer_names": [layer_name],
            },
        )()

    groups = [make_group(0, "small", 2), make_group(1, "large", 4)]
    forward_context = {
        "small": type("Context", (), {"kv_cache": small_view})(),
        "large": type("Context", (), {"kv_cache": large_view})(),
    }
    zeroer = KVBlockZeroer(
        device,
        groups,
        kernel_block_sizes=[1, 1],
        cache_dtype="auto",
        static_forward_context=forward_context,
    )
    zeroer.zero_block_ids([1])
    torch.cuda.synchronize()

    assert len(zeroer._metas) == 1
    assert zeroer._metas[0][3] == 1
    assert torch.all(backing[0] == 1)
    assert torch.all(backing[1] == 0)
    assert torch.all(backing[2:] == 1)
