# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.fused_moe.router.rocm.gfx90a_router_gemm import (
    GFX90A_ROUTER_HIDDEN_SIZE,
    GFX90A_ROUTER_MAX_TOKENS,
    GFX90A_ROUTER_NUM_EXPERTS,
    gfx90a_router_gemm_impl,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.argparse_utils import FlexibleArgumentParser


def get_batch_size_range(max_batch_size: int) -> list[int]:
    return [2**power for power in range(12) if 2**power <= max_batch_size]


def require_gfx90a() -> None:
    if not current_platform.is_rocm():
        raise RuntimeError("This benchmark requires a gfx90a ROCm GPU")

    from vllm.platforms.rocm import on_gfx90a

    if not on_gfx90a():
        raise RuntimeError("This benchmark requires a gfx90a ROCm GPU")


def get_benchmark(max_batch_size: int):
    @triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=["batch_size"],
            x_vals=get_batch_size_range(max_batch_size),
            x_log=False,
            line_arg="provider",
            line_vals=["torch", "vllm"],
            line_names=["PyTorch FP32", "vLLM gfx90a"],
            styles=[("blue", "-"), ("red", "-")],
            ylabel="TFLOPs",
            plot_name="gfx90a router gemm throughput",
            args={},
        )
    )
    def benchmark(batch_size: int, provider: str):
        hidden_states = torch.randn(
            (batch_size, GFX90A_ROUTER_HIDDEN_SIZE),
            dtype=torch.bfloat16,
            device="cuda",
        )
        weight = torch.randn(
            (GFX90A_ROUTER_NUM_EXPERTS, GFX90A_ROUTER_HIDDEN_SIZE),
            dtype=torch.bfloat16,
            device="cuda",
        )
        weight_fp32 = weight.float()

        if provider == "torch":

            def runner():
                F.linear(hidden_states.float(), weight_fp32)

        else:

            def runner():
                gfx90a_router_gemm_impl(hidden_states, weight)

        quantiles = [0.5, 0.2, 0.8]
        ms, min_ms, max_ms = triton.testing.do_bench_cudagraph(
            runner,
            quantiles=quantiles,
        )

        def tflops(time_ms: float) -> float:
            flops = (
                2 * batch_size * GFX90A_ROUTER_HIDDEN_SIZE * GFX90A_ROUTER_NUM_EXPERTS
            )
            return flops / (time_ms * 1e-3) / 1e12

        return tflops(ms), tflops(max_ms), tflops(min_ms)

    return benchmark


if __name__ == "__main__":
    parser = FlexibleArgumentParser()
    parser.add_argument(
        "--max-batch-size",
        default=GFX90A_ROUTER_MAX_TOKENS,
        type=int,
    )
    args = parser.parse_args()

    require_gfx90a()
    benchmark = get_benchmark(args.max_batch_size)
    benchmark.run(print_data=True)
