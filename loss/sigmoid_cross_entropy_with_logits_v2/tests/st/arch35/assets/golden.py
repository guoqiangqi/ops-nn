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

"""TTK golden for sigmoid_cross_entropy_with_logits_v2 (arch35 / Ascend950)。

参数名与顺序遵循 sigmoid_cross_entropy_with_logits_v2_def.cpp（不含输出）：
    predict   : 必选
    target    : 必选，shape 与 predict 一致
    weight    : 可选，可 broadcast 到 predict
    pos_weight: 可选，可 broadcast 到 predict
    reduction : 属性（string），kernel 侧仅实现 "none"（mean/sum 由 aclnn 层
                调 reduce 算子实现），golden 按 none 语义计算，mean/sum 仅作兼容。

计算公式（镜像 op_kernel/arch35/sigmoid_cross_entropy_with_logits_v2_dag.h 的
CalcBCEWithLogitsV2 计算序）：
    logsigmoid(x) = min(x, 0) - log(1 + exp(-|x|))
    loss = (1 - target) * x - logsigmoid(x) * ((pos_weight - 1) * target + 1)
    loss = loss * weight
与 torch.nn.functional.binary_cross_entropy_with_logits(reduction='none') 数学等价。

kernel 通路 golden 收发 numpy.ndarray（边界必须用 numpy），计算全程用 torch
（fp16/bf16 先抬 fp32 计算，再按输出 dtype 舍入，与 kernel 的 CAST_RINT 一致）。
"""

import numpy
import torch

__golden__ = {"kernel": {"sigmoid_cross_entropy_with_logits_v2": "sigmoid_cross_entropy_with_logits_v2_golden"}}

_TORCH_DTYPE_MAP = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def _numpy_bfloat16():
    """ml_dtypes.bfloat16（优先复用 ttk 的 dtype 解析，失败则直接取 ml_dtypes）。"""
    try:
        from ttk.utilities.dtypes import resolve_numpy_dtype

        return resolve_numpy_dtype("bfloat16")
    except Exception:
        from ml_dtypes import bfloat16

        return bfloat16


def _to_torch(array):
    """numpy.ndarray -> torch.Tensor（bfloat16 走 bit-view 转换）。"""
    if array is None:
        return None
    if isinstance(array, torch.Tensor):
        return array
    array = numpy.asarray(array)
    if array.dtype == _numpy_bfloat16():
        return torch.from_numpy(array.view(numpy.int16)).view(torch.bfloat16)
    return torch.from_numpy(numpy.ascontiguousarray(array))


def _to_numpy(tensor):
    """torch.Tensor -> numpy.ndarray（bfloat16 走 bit-view 转换）。"""
    if tensor.dtype == torch.bfloat16:
        return tensor.contiguous().view(torch.int16).numpy().view(_numpy_bfloat16())
    return tensor.numpy()


def sigmoid_cross_entropy_with_logits_v2_golden(predict, target, weight=None, pos_weight=None, *,
                                                reduction="none", **kwargs):
    """
    Golden for sigmoid_cross_entropy_with_logits_v2.

    Args:
        predict:   numpy.ndarray, fp16/fp32/bf16
        target:    numpy.ndarray, 与 predict 同 dtype 同 shape
        weight:    numpy.ndarray/None, 可 broadcast 到 predict
        pos_weight: numpy.ndarray/None, 可 broadcast 到 predict
        reduction: 属性，string，"none"/"mean"/"sum"（kernel 侧仅支持 none）
        **kwargs:  {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                   full_soc_version, short_soc_version, testcase_name

    Returns:
        [loss]: 输出 tensor 列表（单输出）
    """
    predict_t = _to_torch(predict).to(torch.float32)
    target_t = _to_torch(target).to(torch.float32)
    weight_t = None if weight is None else _to_torch(weight).to(torch.float32)
    pos_weight_t = None if pos_weight is None else _to_torch(pos_weight).to(torch.float32)

    # 镜像 kernel DAG 的计算序：Mins/Abs/Neg/Exp/Adds/Log/Sub/Mul
    zeros = torch.zeros_like(predict_t)
    log_sigmoid = torch.minimum(predict_t, zeros) - torch.log(1.0 + torch.exp(-torch.abs(predict_t)))
    if pos_weight_t is not None:
        log_sigmoid = log_sigmoid * ((pos_weight_t - 1.0) * target_t + 1.0)
    loss = (1.0 - target_t) * predict_t - log_sigmoid
    if weight_t is not None:
        loss = loss * weight_t

    reduction_str = str(reduction)
    if reduction_str == "mean":
        loss = torch.mean(loss)
    elif reduction_str == "sum":
        loss = torch.sum(loss)

    # 按输出 dtype 舍入（与 kernel 的 CAST_MODE_RINT 一致：round-to-nearest-even）
    output_dtypes = kwargs.get("output_dtypes") or []
    if output_dtypes:
        out_dtype = _TORCH_DTYPE_MAP.get(str(output_dtypes[0]).lower(), torch.float32)
        loss = loss.to(out_dtype)

    return [_to_numpy(loss)]
