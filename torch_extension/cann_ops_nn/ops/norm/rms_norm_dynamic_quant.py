# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
import torch_npu
from torch.library import impl
from cann_ops_nn.op_builder import OpBuilder, get_as_library
from typing import Optional, Tuple


class RmsNormDynamicQuantOpBuilder(OpBuilder):
    """
    RmsNormDynamicQuant 算子构建器

    统一 INT8/MX 量化接口。通过 dst_type 区分：
      dst_type=2  → INT8 量化 (当前实现)
      dst_type=35, 36, 40, 41 → MX 量化 (预留)
    输出并集: y, scale, rstd (3 个)
    """

    def __init__(self):
        super().__init__("rms_norm_dynamic_quant")

    def sources(self) -> list:
        return ['csrc/norm/rms_norm_dynamic_quant.cpp']

    def schema(self) -> str:
        return (
            "rms_norm_dynamic_quant("
            "Tensor x, "
            "Tensor gamma, "
            "Tensor? smooth_scales=None, "
            "Tensor? beta=None, "
            "float epsilon=1e-6, "
            "int dst_type=2, "
            "int scale_alg=0, "
            "str round_mode=\"rint\", "
            "bool output_rstd=False"
            ") -> (Tensor y, Tensor scale, Tensor rstd)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def rms_norm_dynamic_quant_meta(
            x: torch.Tensor,
            gamma: torch.Tensor,
            smooth_scales: Optional[torch.Tensor] = None,
            beta: Optional[torch.Tensor] = None,
            epsilon: float = 1e-6,
            dst_type: int = 2,
            scale_alg: int = 0,
            round_mode: str = "rint",
            output_rstd: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            torch._check(x.dim() >= 2 and x.dim() <= 8,
                         lambda: f"x must be 2-8 dimensional, but got {x.dim()}-d")
            torch._check(gamma.dim() == 1,
                         lambda: f"gamma must be 1-dimensional, but got {gamma.dim()}-d")
            torch._check(gamma.shape[0] == x.shape[-1],
                         lambda: f"gamma size mismatch: {gamma.shape[0]} vs {x.shape[-1]}")
            torch._check(x.dtype in (torch.float16, torch.bfloat16),
                         lambda: f"x dtype must be float16 or bfloat16, but got {x.dtype}")
            torch._check(gamma.dtype == x.dtype,
                         lambda: f"gamma dtype mismatch: {x.dtype} vs {gamma.dtype}")

            scale_shape = x.shape[:-1]
            y = torch.empty(x.shape, dtype=torch.int8, device="meta")
            scale = torch.empty(scale_shape, dtype=torch.float32, device="meta")
            rstd = torch.empty(scale_shape, dtype=torch.float32, device="meta")
            return y, scale, rstd


rms_norm_dynamic_quant_builder = RmsNormDynamicQuantOpBuilder()
op_module_norm = rms_norm_dynamic_quant_builder.load()


@impl(get_as_library(), rms_norm_dynamic_quant_builder.name, "PrivateUse1")
def rms_norm_dynamic_quant(
    x: torch.Tensor,
    gamma: torch.Tensor,
    smooth_scales: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    epsilon: float = 1e-6,
    dst_type: int = 2,
    scale_alg: int = 0,
    round_mode: str = "rint",
    output_rstd: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    NPU 上的 RmsNormDynamicQuant — 统一量化入口，通过 dst_type 分流：
      dst_type=2  → INT8: 返回 (y:int8, scale:fp32, rstd:unused)
      dst_type>=40 → MX:  返回 (y, scale:unused, rstd) [预留]
    """
    if dst_type == 2:
        y, scale = op_module_norm.rms_norm_dynamic_quant(
            x, gamma, smooth_scales, beta, epsilon, dst_type,
            scale_alg, round_mode, output_rstd
        )
        # INT8 路径 rstd 占位，补齐 schema 的 3 输出
        scale_shape = x.shape[:-1]
        rstd = torch.empty(scale_shape, dtype=torch.float32, device=x.device)
        return y, scale, rstd

    # ==== MX 路径 ====
    # dst_type=35/36/40/41 走 MX 量化
    y_mx, mxscale, rstd_mx = op_module_norm.rms_norm_dynamic_quant_mx(
        x, gamma, beta, epsilon, dst_type,
        scale_alg, round_mode, output_rstd
    )
    scale_shape = x.shape[:-1]
    scale = torch.empty(scale_shape, dtype=torch.float32, device=x.device)  # MX 无 scale，占位
    return y_mx, scale, rstd_mx
