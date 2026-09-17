#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Torch 原生 LayerNorm 与残差、量化组合；INT8 精确，关闭的 x 返回 None。"""
import math
import numpy as np
import torch
import torch.nn.functional as F
import ml_dtypes

__spec__ = {"quantize_add_layer_norm": "QuantizeAddLayerNormTestSpec"}


def _tensor(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value
    value = np.ascontiguousarray(value)
    if value.dtype.name == "bfloat16":
        return torch.from_numpy(value.astype(np.float32)).to(torch.bfloat16)
    return torch.from_numpy(value)


def _array(value):
    if value is None:
        return None
    if value.dtype == torch.bfloat16:
        return value.detach().cpu().float().numpy().astype(ml_dtypes.bfloat16)
    return value.detach().cpu().numpy()


def _logical_dtype(x1, scales, promote):
    # 三组联合 dtype 在 Promote 后仍为一一映射，禁止根据单一输入猜测。
    table = ({(torch.float32, torch.float64): torch.float16,
              (torch.float64, torch.float64): torch.float32,
              (torch.float32, torch.float32): torch.bfloat16} if promote else
             {(torch.float16, torch.float32): torch.float16,
              (torch.float32, torch.float32): torch.float32,
              (torch.bfloat16, torch.bfloat16): torch.bfloat16})
    try:
        return table[(x1.dtype, scales.dtype)]
    except KeyError as exc:
        raise ValueError("输入不符合 SE 三组联合 dtype 或其 Promote 映射") from exc


def _torch_compute(x1, x2, gamma, beta, bias, scales, zero_points=None, *,
                   dtype, axis=-1, epsilon=1e-5, additional_output=False, promote=False):
    """拼接 Torch 原生算子，保留公开 axis=-1/div 的 dtype 与输出契约。

    SE §5.2 的 FP32 加法、仿射/量化 dtype 和量化前低精度回转仍适用，
    属于 golden.md §0.6 第 6 条的固定内部 dtype 例外。
    按用户要求，归一化调用原生 F.layer_norm，不复刻设备或旧 SE 的归约顺序。
    x 的输出 dtype 随 Promote 元信息提升，但其数值仍来自契约的 FP32 加法。
    """
    t = _logical_dtype(x1, scales, promote)
    if dtype != 2 or axis != -1 or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("公开正常域要求 dtype=2、axis=-1、有限正 epsilon")
    if x1.ndim < 1 or x1.numel() == 0 or x2.shape != x1.shape:
        raise ValueError("主输入必须非空且同 shape")
    if any(v.dtype != x1.dtype for v in (x2, gamma, beta, bias)):
        raise ValueError("主输入及仿射参数 dtype 必须一致")
    if zero_points is not None and zero_points.dtype != scales.dtype:
        raise ValueError("zero_points 必须与 scales 同 dtype")
    d = x1.shape[-1]
    for value in (gamma, beta, bias, scales, zero_points):
        if value is not None and value.shape != (d,):
            raise ValueError("向量 shape 必须为 (D,)")
    for value in (x1, x2, gamma, beta, bias, scales, zero_points):
        if value is not None and not bool(torch.isfinite(value).all()):
            raise ValueError("非有限输入没有公开 INT8 验收契约")
    if bool((scales == 0).any()):
        raise ValueError("scales 不得为零")
    summed = (x1.float() + x2.float()) + bias.float()
    x = summed.to(x1.dtype if promote else t)
    norm = F.layer_norm(summed.float(), (d,), weight=gamma.float(),
                        bias=beta.float(), eps=epsilon)
    if t != torch.float32:
        norm = norm.to(t).float()
    # 量化顺序：norm / scales + zero_points，再最近偶数取整并饱和到 INT8。
    q = norm / scales.float()
    if zero_points is not None:
        q = q + zero_points.float()
    if not bool(torch.isfinite(q).all()) or bool((q.abs() >= 2147483520).any()):
        raise ValueError("超出有限 INT32 安全转换域")
    y = torch.round(q).clamp(-128, 127).to(torch.int8)
    return [y, x if additional_output else None]


class QuantizeAddLayerNormTestSpec:
    def golden(x1, x2, gamma, beta, bias, scales, zero_points=None, *,
               dtype, axis=-1, epsilon=1e-5, additional_output=False, **kwargs):
        values = [_tensor(v) for v in (x1, x2, gamma, beta, bias, scales, zero_points)]
        result = _torch_compute(*values, dtype=dtype, axis=axis, epsilon=epsilon,
                                additional_output=additional_output,
                                promote=kwargs.get("golden_mode") == "Promote")
        return [_array(v) for v in result]

    class ThirdPartyImpl:
        """TTK provider 包装：执行同一原生组合，不构成独立算法交叉验证。"""

        def __init__(self, dtype, axis=-1, epsilon=1e-5, additional_output=False, **kwargs):
            self.attrs = dict(dtype=dtype, axis=axis, epsilon=epsilon,
                              additional_output=additional_output)

        def __call__(self, x1, x2, gamma, beta, bias, scales, zero_points=None, **kwargs):
            return _torch_compute(x1, x2, gamma, beta, bias, scales, zero_points, **self.attrs)

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "int8": {"standard": "binary_equal"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }
