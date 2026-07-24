# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch.nn.parameter import Parameter

from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fused_moe.router.rocm.gfx90a_router_gemm import (
    is_gfx90a_router_gemm_supported,
)


class Gfx90aGateLinear(GateLinear):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        out_dtype: torch.dtype | None = None,
        params_dtype: torch.dtype | None = None,
        force_fp32_compute: bool = False,
        prefix: str = "",
    ):
        super().__init__(
            input_size=input_size,
            output_size=output_size,
            bias=bias,
            out_dtype=out_dtype,
            params_dtype=params_dtype,
            force_fp32_compute=force_fp32_compute,
            prefix=prefix,
        )
        self._update_gfx90a_router_gemm()

    def set_out_dtype(self, out_dtype: torch.dtype) -> None:
        super().set_out_dtype(out_dtype)
        self._update_gfx90a_router_gemm()

    def _update_gfx90a_router_gemm(self) -> None:
        self._allow_gfx90a_router_gemm = is_gfx90a_router_gemm_supported(
            input_size=self.input_size,
            output_size=self.output_size,
            weight_dtype=self.weight.dtype,
            out_dtype=self.out_dtype,
            bias=self.has_bias,
        )

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        if self._allow_gfx90a_router_gemm:
            output = torch.ops.vllm.gfx90a_router_gemm_dispatch(x, self.weight)
            return output, None
        return super().forward(x)
