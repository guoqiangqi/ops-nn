#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""TTK golden + third_party for add_layer_norm_quant.

语义（输入/输出顺序与 add_layer_norm_quant_def.cpp 一致）:
  x = x1 + x2 + biasOptional
  y = (x - mean) / sqrt(var + epsilon) * gamma + beta

  quant_mode == "static":
    div_mode == True  -> q = round(y / scales + zero_points)
    div_mode == False -> q = round(y * scales + zero_points)
    out_scales1/out_scales2 无实际意义，返回 None 跳过比较。

  quant_mode == "dynamic"（div_mode/zero_points 无效）:
    tmp = y * scalesOptional
    os  = row_max(abs(tmp)) * (1/127)   # 内核 Muls 0.0078740157，非除法
    q   = round(tmp / os)
    未提供 scales2 时 y2/out_scales2 为占位输出，返回 None 跳过比较。
    归一化轴为 0 的空输入：out_scales 由 empty kernel 写 -inf。

round 采用 RNE（对齐内核 CAST_RINT），NaN 归 0，再饱和到 int8 [-128, 127]。
计算精度：fp32/fp64 输入用 float64 累积，fp16/bf16 用 float32；x 输出 cast 回输入 dtype。
"""

import numpy as np

__golden__ = {"kernel": {"add_layer_norm_quant": "add_layer_norm_quant_golden"}}

__spec__ = {"add_layer_norm_quant": "AddLayerNormQuantTestSpec"}

_INT8_MIN = -128
_INT8_MAX = 127


def _quant_mode_str(quant_mode):
    return str(quant_mode).strip().strip('"').strip("'")


def _round_i8(q):
    import torch

    q = torch.round(q)
    q = torch.nan_to_num(q, nan=0.0)
    return torch.clamp(q, _INT8_MIN, _INT8_MAX).to(torch.int8)


def _quant_static(y, scale, zero_point, div_mode):
    import torch

    s = scale.to(torch.float32)
    q = y / s if div_mode else y * s
    if zero_point is not None:
        q = q + zero_point.to(torch.float32)
    return _round_i8(q)


def _quant_dynamic(y, scale, row, os_shape):
    import torch

    yr = y.reshape(-1, row)
    # scales 可能是标量、[W] 或 gamma 的多维形状，统一展平后按最后一维广播。
    tmp = yr if scale is None else yr * scale.to(torch.float32).reshape(-1)
    # 内核是 Muls(outScale, rowMax, 1/127f)，不是除法（两者差 <=1 ULP）。
    out_scale = tmp.abs().amax(dim=-1).to(torch.float32) * (1.0 / 127.0)
    denom = out_scale.clone()
    denom[denom == 0] = 1.0
    yq = _round_i8(tmp / denom.unsqueeze(-1)).reshape(y.shape)
    return yq, out_scale.reshape(os_shape)


def _forward(
    x1,
    x2,
    gamma,
    beta,
    bias,
    scales1,
    scales2,
    zero_points1,
    zero_points2,
    quant_mode,
    epsilon,
    div_mode,
):
    """x1/x2/gamma/beta/bias 已转为计算精度；返回 (y1, y2, x, os1, os2)。"""
    import torch

    x = x1 + x2
    if bias is not None:
        x = x + bias
    normalized_shape = list(gamma.shape)

    if 0 in normalized_shape:
        # 950 空归一化维度：归一化输出无有效值，量化 y 不参与比较；dynamic 的
        # out_scales 由 empty kernel 写 -inf（add_layer_norm_quant_empty_input_kernel），
        # 这里同口径写出以便比对；static 下 out_scales 无意义，跳过。
        empty = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        y2 = empty.clone() if scales2 is not None else None
        os1 = os2 = None
        if _quant_mode_str(quant_mode) != "static":
            lead = tuple(x.shape[: x.dim() - len(normalized_shape)])
            os_shape = lead if lead else (1,)
            os1 = torch.full(os_shape, float("-inf"), dtype=torch.float32, device=x.device)
            os2 = os1.clone() if scales2 is not None else None
        return empty, y2, x, os1, os2

    y = torch.ops.aten.native_layer_norm(
        x, normalized_shape, weight=gamma, bias=beta, eps=float(epsilon)
    )[0]

    os1 = os2 = None
    if _quant_mode_str(quant_mode) == "static":
        y1 = _quant_static(y, scales1, zero_points1, bool(div_mode))
        y2 = (
            _quant_static(y, scales2, zero_points2, bool(div_mode))
            if scales2 is not None
            else None
        )
    else:
        row = 1
        for dim in normalized_shape:
            row *= dim
        lead = tuple(x1.shape[: x1.dim() - len(normalized_shape)])
        os_shape = lead if lead else (1,)
        y1, os1 = _quant_dynamic(
            y, None if scales1 is None else scales1, row, os_shape
        )
        if scales2 is not None:
            y2, os2 = _quant_dynamic(y, scales2, row, os_shape)
        else:
            y2 = None
    return y1, y2, x, os1, os2


def add_layer_norm_quant_golden(
    x1,
    x2,
    gamma,
    beta,
    bias=None,
    scales1=None,
    scales2=None,
    zero_points1=None,
    zero_points2=None,
    quant_mode: str = "dynamic",
    epsilon: float = 1e-5,
    additional_output: bool = False,
    div_mode: bool = True,
    **kwargs,
):
    """
    Golden function for add_layer_norm_quant.
    All the parameters (names and order) follow @add_layer_norm_quant_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        (y1, y2, x_out, out_scales1, out_scales2)，未启用的输出为 None。
    """
    import torch

    # fp32/fp64 输入用 float64 累积，fp16/bf16 用 float32。
    wide = x1.dtype.itemsize >= 4 or x2.dtype.itemsize >= 4
    calc_dtype = np.float64 if wide else np.float32
    calc_torch_dtype = torch.float64 if wide else torch.float32
    out_dtype = (
        np.float64
        if x1.dtype == np.float64 or x2.dtype == np.float64
        else np.float32
        if wide
        else x1.dtype
    )

    def _to_calc(arr):
        return torch.from_numpy(arr.astype(calc_dtype))

    def _to_param(arr):
        return None if arr is None else torch.from_numpy(arr.astype(np.float32))

    y1, y2, x, os1, os2 = _forward(
        _to_calc(x1),
        _to_calc(x2),
        _to_calc(gamma),
        _to_calc(beta),
        _to_calc(bias) if bias is not None else None,
        _to_param(scales1),
        _to_param(scales2),
        _to_param(zero_points1),
        _to_param(zero_points2),
        quant_mode,
        epsilon,
        div_mode,
    )

    return (
        y1.numpy(),
        None if y2 is None else y2.numpy(),
        x.numpy().astype(out_dtype) if additional_output else None,
        None if os1 is None else os1.numpy(),
        None if os2 is None else os2.numpy(),
    )


class AddLayerNormQuantTorchThirdParty:
    """Torch 三方对照，低精度输入用 FP32 累积。"""

    def __call__(
        self,
        x1,
        x2,
        gamma,
        beta,
        bias=None,
        scales1=None,
        scales2=None,
        zero_points1=None,
        zero_points2=None,
        quant_mode="dynamic",
        epsilon=1e-5,
        additional_output=False,
        div_mode=True,
        **kwargs,
    ):
        import torch

        out_dtype = torch.promote_types(x1.dtype, x2.dtype)
        calc = torch.float64 if out_dtype == torch.float64 else torch.float32

        y1, y2, x, os1, os2 = _forward(
            x1.to(calc),
            x2.to(calc),
            gamma.to(calc),
            beta.to(calc),
            bias.to(calc) if bias is not None else None,
            scales1,
            scales2,
            zero_points1,
            zero_points2,
            quant_mode,
            epsilon,
            div_mode,
        )
        x_out = x.to(out_dtype) if additional_output else None
        return y1, y2, x_out, os1, os2


class AddLayerNormQuantTestSpec:
    # y1/y2 为 int8 量化输出，按 |a-g|<=1 的量化判据比较（不被 CLI 浮点判据覆盖）。
    # ptol 取 0.1%：量化末步是阶跃函数，(x-mean) 在一侧恰为 0 时两侧必然 0 vs ±127，
    # 任何 fp32 实现都无法规避（对齐 add_layer_norm_quant_v2 golden 的取值）。
    # x（浮点）与 out_scales1/2（fp32）按相对误差统计判（同 add_rms_norm_quant）；
    # 本机无 XPU 三方腿，不用 cross_check。
    tolerance = {
        "int8": {"standard": "quant", "ptol": 0.001},
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
    golden = staticmethod(add_layer_norm_quant_golden)
    third_party = {"torch": AddLayerNormQuantTorchThirdParty}
