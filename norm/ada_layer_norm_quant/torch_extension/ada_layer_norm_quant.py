# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Optional, Tuple

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library

# dst_type 码表与仓内 dynamic_quant / situ_glu_group_quant golden 一致；hifloat8(34) 无 torch dtype，不支持
_DST_TYPE_TO_DTYPE = {2: torch.int8, 35: torch.float8_e5m2, 36: torch.float8_e4m3fn}


def _check_scale_shift(name: str, t: torch.Tensor, x: torch.Tensor):
    # 形如 [B..., 1, H]（与 x 同维，倒数第二维为广播维）或 [B..., H]；两种情况下前 x_dim-2 维都须与 x 一致
    x_dim = x.dim()
    t_dim = t.dim()
    ok = (t_dim == x_dim and t.shape[x_dim - 2] == 1) or t_dim == x_dim - 1
    ok = ok and all(t.shape[i] == x.shape[i] for i in range(x_dim - 2))
    torch._check(
        ok and t.shape[-1] == x.shape[-1],
        lambda: (
            f"{name} shape {tuple(t.shape)} must match x leading dims with last dim [{x.shape[-1]}], x = {tuple(x.shape)}"
        ),
    )


def _check_optional(
    name: str, t: Optional[torch.Tensor], dtype: torch.dtype, hidden: int
):
    if t is None:
        return
    torch._check(
        t.dtype == dtype,
        lambda: f"{name} dtype must match x dtype: {dtype} vs {t.dtype}",
    )
    torch._check(
        t.dim() == 1 and t.shape[0] == hidden,
        lambda: f"{name} must have shape [{hidden}], but got {tuple(t.shape)}",
    )


class AdaLayerNormQuantOpBuilder(OpBuilder):
    """
    AdaLayerNormQuant 算子的构建器

    基于 aclnnAdaLayerNormQuant API 实现，融合自适应 LayerNorm 与 INT8 / FP8 动态量化（quantMode 固定 "dynamic"）。
    """

    def __init__(self):
        super().__init__("ada_layer_norm_quant")

    def sources(self) -> list:
        return [self.resolve_source("ada_layer_norm_quant.cpp")]

    def schema(self) -> str:
        return (
            "ada_layer_norm_quant("
            "Tensor x, "
            "Tensor scale, "
            "Tensor shift, "
            "Tensor? weight=None, "
            "Tensor? bias=None, "
            "Tensor? smooth_scales=None, "
            "*, "
            "float epsilon=1e-5, "
            "int dst_type=2"
            ") -> (Tensor out, Tensor quant_scale)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def ada_layer_norm_quant_meta(
            x: torch.Tensor,
            scale: torch.Tensor,
            shift: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
            bias: Optional[torch.Tensor] = None,
            smooth_scales: Optional[torch.Tensor] = None,
            *,
            epsilon: float = 1e-5,
            dst_type: int = 2,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            # 与 csrc/ada_layer_norm_quant.cpp 的 TORCH_CHECK 保持同口径（stay in lockstep）
            torch._check(
                x.dim() >= 2 and x.dim() <= 8,
                lambda: f"x must be 2-8 dimensional, but got {x.dim()}-d",
            )
            hidden = x.shape[-1]
            _check_scale_shift("scale", scale, x)
            _check_scale_shift("shift", shift, x)
            torch._check(
                x.dtype in (torch.float16, torch.bfloat16),
                lambda: f"x dtype must be float16 or bfloat16, but got {x.dtype}",
            )
            torch._check(
                scale.dtype == x.dtype,
                lambda: f"scale dtype must match x dtype: {x.dtype} vs {scale.dtype}",
            )
            torch._check(
                shift.dtype == x.dtype,
                lambda: f"shift dtype must match x dtype: {x.dtype} vs {shift.dtype}",
            )
            _check_optional("weight", weight, x.dtype, hidden)
            _check_optional("bias", bias, x.dtype, hidden)
            _check_optional("smooth_scales", smooth_scales, x.dtype, hidden)
            torch._check(
                dst_type in _DST_TYPE_TO_DTYPE,
                lambda: (
                    f"unsupported dst_type {dst_type} (hifloat8 has no torch dtype); "
                    "expected 2 (int8) / 35 (float8_e5m2) / 36 (float8_e4m3fn)"
                ),
            )

            out = torch.empty(
                x.shape, dtype=_DST_TYPE_TO_DTYPE[dst_type], device="meta"
            )
            quant_scale = torch.empty(x.shape[:-1], dtype=torch.float32, device="meta")
            return out, quant_scale


ada_layer_norm_quant_builder = AdaLayerNormQuantOpBuilder()
ada_layer_norm_quant_builder._ensure_initialized()


@impl(get_as_library(), ada_layer_norm_quant_builder.name, "PrivateUse1")
def ada_layer_norm_quant(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    smooth_scales: Optional[torch.Tensor] = None,
    *,
    epsilon: float = 1e-5,
    dst_type: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    NPU 上的 AdaLayerNormQuant — 融合自适应 LayerNorm 与 INT8 / FP8 动态量化
    """
    op_module_norm = ada_layer_norm_quant_builder.load()
    return op_module_norm.ada_layer_norm_quant(
        x, scale, shift, weight, bias, smooth_scales, epsilon, dst_type
    )
