#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK golden for QuantizeAddLayerNorm(torch 原生统计,numpy 进出接口)。

契约要点(与 SE 规格及 910 系 single_row_kernel 量化段一致):
  1. 残差次序固定左结合:x = (x1 + x2) + bias,加法在 float32 域;
  2. 统计与归一化用 torch 原生 F.layer_norm(数值配方与 282 条 TTK 验证轮一致,
     相对 numpy 成对求和,与设备的取整边界噪声低一个数量级以上);
  3. 量化前低精度回转:norm 按 RTNE 舍入到逻辑类型 t(fp16/bf16)再回 float32
     (fp32 恒等)——950 arch35 曾缺失该步导致 22 条 binary_equal 失败,本 golden
     即该契约的仓内回归锚点;
  4. y = clip(round(norm' / scales + zero_points)) 到 int8(最近偶取整)。

Promote 模式:TTK st 通道会把输入提升一级送入(fp16 行 -> f32/f64,bf16 行 ->
全 f32,kwargs golden_mode == "Promote"),逻辑 t 按 SE 联合 dtype 表反查;x 侧按
设备实收的 t 输入做 cast 逐位仿真,Promote 时容器上转回收到的 dtype。

配套用例:tests/st/arch35/ttk_kernel_quantize_add_layer_norm_st.csv
(y 判据 binary_equal 严格比对;x 输出按 dtype 给容差)。
"""

import numpy as np
import torch
import torch.nn.functional as F

__golden__ = {"kernel": {"quantize_add_layer_norm": "quantize_add_layer_norm_golden"}}

try:
    import ml_dtypes

    _BF16_NP = ml_dtypes.bfloat16
except ImportError:  # 无 ml_dtypes 环境仍可跑 f16/f32 及 Promote-bf16 路径
    _BF16_NP = None


def _to_torch(value):
    """numpy(含 ml_dtypes bfloat16)-> torch;None 透传。"""
    if value is None or isinstance(value, torch.Tensor):
        return value
    arr = np.ascontiguousarray(value)
    if "bfloat16" in str(arr.dtype):
        if _BF16_NP is None:
            raise TypeError("bfloat16 输入需要 ml_dtypes")
        return torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16)
    return torch.from_numpy(arr)


def _to_np(value):
    """torch -> numpy(含 bfloat16 -> ml_dtypes)。"""
    if value is None:
        return None
    if value.dtype == torch.bfloat16:
        if _BF16_NP is None:
            raise TypeError("bfloat16 输出需要 ml_dtypes")
        return value.detach().cpu().float().numpy().astype(_BF16_NP)
    return value.detach().cpu().numpy()


# SE 联合 dtype 表:(x1 实收 dtype, scales 实收 dtype) -> 逻辑低精度类型 t。
# torch.dtype 是单例对象可安全作 dict 键(numpy 的 dtype 实例与类型哈希不同,不可)。
_PROMOTE_TABLE = {
    (torch.float32, torch.float64): torch.float16,
    (torch.float64, torch.float64): torch.float32,
    (torch.float32, torch.float32): torch.bfloat16,
}
_DIRECT_TABLE = {
    (torch.float16, torch.float32): torch.float16,
    (torch.float16, torch.float16): torch.float16,
    (torch.float32, torch.float32): torch.float32,
    (torch.bfloat16, torch.bfloat16): torch.bfloat16,
    (torch.bfloat16, torch.float32): torch.bfloat16,
}


def _logical_t(x1, scales, promote):
    table = _PROMOTE_TABLE if promote else _DIRECT_TABLE
    t = table.get((x1.dtype, scales.dtype))
    if t is None:
        raise ValueError(
            "输入 (x1=%s, scales=%s) 不符合 SE 联合 dtype 表(promote=%s)"
            % (x1.dtype, scales.dtype, promote)
        )
    return t


def _compute(
    x1,
    x2,
    gamma,
    beta,
    bias,
    scales,
    zero_points,
    *,
    dtype,
    axis,
    epsilon,
    additional_output,
    promote,
):
    t = _logical_t(x1, scales, promote)
    if dtype != 2 or axis != -1:
        raise ValueError("公开正常域要求 dtype=2(int8)、axis=-1(per-channel div)")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon 必须为有限正数")
    d = x1.shape[-1]
    if x1.ndim < 1 or x1.numel() == 0 or x2.shape != x1.shape:
        raise ValueError("主输入必须非空且同 shape")
    for name, v in (("gamma", gamma), ("beta", beta), ("scales", scales)):
        if v.shape != (d,):
            raise ValueError("%s shape 必须为 (D,)" % name)
    if bias.shape != (d,) and bias.shape != x1.shape:
        raise ValueError("bias shape 必须为 (D,) 或与 x1 同形(elewise)")
    if zero_points is not None and zero_points.shape != (d,):
        raise ValueError("zero_points shape 必须为 (D,)")
    for v in (x1, x2, gamma, beta, bias, scales, zero_points):
        if v is not None and not bool(torch.isfinite(v.float()).all()):
            raise ValueError("非有限输入没有公开 INT8 验收契约")
    if bool((scales == 0).any()):
        raise ValueError("scales 不得为零")

    summed = (x1.float() + x2.float()) + bias.float()  # 统计路径:实收值左结合求和
    # x 侧设备逐位仿真:按设备实收的 t 输入(Promote 时源值 RTNE 落 t)求和再
    # CAST_RINT 落 t——实测与设备 x 逐位一致;Promote 时容器上转回收到的 dtype。
    x1d, x2d, bd = (v.to(t) for v in (x1, x2, bias))
    x = ((x1d.float() + x2d.float()) + bd.float()).to(t)  # 设备 x 以 t 写出
    if promote:
        x = x.to(x1.dtype)  # Promote 容器上转回收到的 dtype
    norm = F.layer_norm(
        summed.float(), (d,), weight=gamma.float(), bias=beta.float(), eps=epsilon
    )
    if t is not torch.float32:
        norm = norm.to(t).float()  # 契约步:量化前低精度回转(fp32 恒等)
    q = norm / scales.float()
    if zero_points is not None:
        q = q + zero_points.float()
    if not bool(torch.isfinite(q).all()) or bool((q.abs() >= 2147483520).any()):
        raise ValueError("超出有限 INT32 安全转换域")
    y = torch.round(q).clamp(-128, 127).to(torch.int8)
    return [y, x if additional_output else None]


def quantize_add_layer_norm_golden(
    x1,
    x2,
    gamma,
    beta,
    bias,
    scales,
    zero_points=None,  # inputs(optional)
    dtype=2,  # attrs
    axis=-1,
    epsilon=1e-5,
    additional_output=True,
    **kwargs,
):
    """
    Golden function for QuantizeAddLayerNorm.
    All the parameters (names and order) follow @quantize_add_layer_norm_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name, golden_mode

    Returns:
        [y(int8), x(实收 dtype 容器;数值为 t 舍入后的残差和)]
    """
    promote = str(kwargs.get("golden_mode", "")).strip().lower() == "promote"
    args = [_to_torch(v) for v in (x1, x2, gamma, beta, bias, scales, zero_points)]
    y, x = _compute(
        *args,
        dtype=dtype,
        axis=axis,
        epsilon=epsilon,
        additional_output=additional_output,
        promote=promote,
    )
    return [_to_np(y), _to_np(x)]


__spec__ = {"quantize_add_layer_norm": "QuantizeAddLayerNormTestSpec"}


class QuantizeAddLayerNormTestSpec:
    """TTK kernel 模式 --plugin 接口(双接口:与上方 __golden__ 共用同一实现)。

    y 判据 binary_equal 是回转契约的护栏本体;x 为 float 输出按 dtype 给容差。
    """

    tolerance = {
        "int8": {"standard": "binary_equal"},
        "float16": {"standard": "mix_tolerance", "rtol": 1e-3, "atol": 1e-3},
        "float32": {"standard": "mix_tolerance", "rtol": 1e-5, "atol": 1e-5},
        "bfloat16": {"standard": "mix_tolerance", "rtol": 1e-3, "atol": 1e-3},
    }

    @staticmethod
    def golden(
        x1,
        x2,
        gamma,
        beta,
        bias,
        scales,
        zero_points=None,
        *,
        dtype=2,
        axis=-1,
        epsilon=1e-5,
        additional_output=True,
        **kwargs,
    ):
        y, x = quantize_add_layer_norm_golden(
            x1,
            x2,
            gamma,
            beta,
            bias,
            scales,
            zero_points,
            dtype=dtype,
            axis=axis,
            epsilon=epsilon,
            additional_output=additional_output,
            **kwargs,
        )
        return [y, x]
