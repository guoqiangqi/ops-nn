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
"""SyncBatchNormBackwardReduce 的 aclnn golden（TTK TestSpec）。

只登记 aclnn 可达入口 aclnnBatchNormReduceBackward
（op_api/aclnn_batch_norm_backward_reduce.h）。该入口把 gradOut/input/mean/invstd/weight
统一 Cast 到 FP32 计算，再把结果按各输出张量的 dtype 回写
（aclnn_batch_norm_backward_reduce.cpp:309-352、OutputParamCastAndViewCopy:362-380）。
golden 与算子同精度层级：先 to(float32) 计算，输出再 cast 回目标 dtype。

语义（README 公式 + aclnn 实现拆分）：
    sum_dy      = Σ grad_out                  （除 channel 轴外的全部轴）
    sum_dy_x    = Σ grad_out * input          （同上）
    sum_dy_xmu  = sum_dy_x - sum_dy * mean
    grad_weight = sum_dy_xmu * invstd
    grad_bias   = sum_dy
weight 只参与接口形状约束，不进入上述公式（l0op 调用未传 weight）。
"""

import numpy as np
import torch

__spec__ = {"aclnnBatchNormReduceBackward": "AclnnBatchNormReduceBackwardTestSpec"}


_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
}


def _flatten_dtype(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    name = str(value).lower().strip().strip("'\"() ")
    return _TORCH_DTYPE.get(name)


def _resolve_out_dtype(kwargs, fallback):
    """输出 dtype：优先 TTK 下发的 output_dtypes，缺失时回退输入 dtype。

    TTK 的 aclnn/kernel 通路不一定给 out 张量，此时 golden 必须按声明输出 dtype
    做一次正确舍入，否则返回未量化 fp32，与设备 fp16/bf16 输出差半个 ulp 即判 FAIL。
    """
    for key in ("output_dtypes", "output_dtype", "out_dtypes", "out_dtype"):
        dtype = _flatten_dtype(kwargs.get(key))
        if dtype is not None:
            return dtype
    declared = kwargs.get("tensor_dtypes")
    if declared:
        if isinstance(declared, (list, tuple)) and declared:
            return _flatten_dtype(declared[-1]) or fallback
        return _flatten_dtype(declared) or fallback
    return fallback


def _quantize(result, out, out_dtype):
    # TTK 的 out 张量是 fp32 占位（Promote），不能按其 dtype 回写；必须用声明 dtype。
    return result.to(out_dtype)


def _as_torch(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value
    return torch.from_numpy(np.asarray(value))


def _reduce_dims(tensor):
    return [d for d in range(tensor.dim()) if d != 1]


def _cast_like(result, out):
    if out is None:
        return result
    return result.to(out.dtype)


class ThirdPartyImpl:
    """torch 三方标杆：与 aclnn 同精度层级（FP32 计算后按输出 dtype 回写）。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, grad_out, input, mean, invstd, weight=None, input_g=True, weight_g=True, bias_g=True,
                 **kwargs):
        grad_out = _as_torch(grad_out).to(torch.float32)
        input = _as_torch(input).to(torch.float32)
        mean = _as_torch(mean).to(torch.float32)
        invstd = _as_torch(invstd).to(torch.float32)
        dims = _reduce_dims(grad_out)
        sum_dy = grad_out.sum(dim=dims)
        sum_dy_xmu = (grad_out * input).sum(dim=dims) - sum_dy * mean
        out_dtype = _resolve_out_dtype(
            {"output_dtypes": kwargs.get("output_dtypes"), "input_dtypes": kwargs.get("input_dtypes")},
            grad_out.dtype,
        )
        return [
            sum_dy.to(out_dtype),
            sum_dy_xmu.to(out_dtype),
            (sum_dy_xmu * invstd).to(out_dtype),
            sum_dy.to(out_dtype),
        ]


class AclnnBatchNormReduceBackwardTestSpec:
    """aclnnBatchNormReduceBackward：参数名与顺序取自 aclnn_batch_norm_backward_reduce.h。"""

    @staticmethod
    def golden(grad_out, input, mean, invstd, weight, input_g=None, weight_g=None, bias_g=None,
               sum_dy=None, sum_dy_xmu=None, grad_weight=None, grad_bias=None, **kwargs):
        if input_g is None:
            input_g = kwargs.get("inputG", True)
        if weight_g is None:
            weight_g = kwargs.get("weightG", True)
        if bias_g is None:
            bias_g = kwargs.get("biasG", True)
        sum_dy = sum_dy if sum_dy is not None else kwargs.get("sumDy")
        sum_dy_xmu = sum_dy_xmu if sum_dy_xmu is not None else kwargs.get("sumDyXmu")
        grad_weight = grad_weight if grad_weight is not None else kwargs.get("gradWeight")
        grad_bias = grad_bias if grad_bias is not None else kwargs.get("gradBias")

        grad_out_t = _as_torch(grad_out).to(torch.float32)
        input_t = _as_torch(input).to(torch.float32)
        mean_t = _as_torch(mean).to(torch.float32)
        invstd_t = _as_torch(invstd).to(torch.float32)
        dims = _reduce_dims(grad_out_t)
        sum_dy_val = grad_out_t.sum(dim=dims)
        sum_dy_xmu_val = (grad_out_t * input_t).sum(dim=dims) - sum_dy_val * mean_t
        grad_weight_val = sum_dy_xmu_val * invstd_t
        out_dtype = _resolve_out_dtype(kwargs, grad_out_t.dtype)
        return [
            _quantize(sum_dy_val, sum_dy, out_dtype) if bool(input_g) else None,
            _quantize(sum_dy_xmu_val, sum_dy_xmu, out_dtype) if bool(input_g) else None,
            _quantize(grad_weight_val, grad_weight, out_dtype) if bool(weight_g) else None,
            _quantize(sum_dy_val, grad_bias, out_dtype) if bool(bias_g) else None,
        ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float32": {"standard": "mix_tolerance"},
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
    }
