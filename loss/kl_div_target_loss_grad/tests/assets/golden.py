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

import numpy as np

__golden__ = {"kernel": {"kl_div_target_loss_grad": "kl_div_target_loss_grad_golden"}}


def _broadcast_to_maxshape(shapes: list):
    def _max(_shape):
        no_one_shape = [s for s in _shape if s != 1]
        if len(no_one_shape) == 0:
            max_value = 1
        else:
            max_value = no_one_shape[0]
        return max_value

    max_dim_length = max(len(list(shape)) for shape in shapes)
    input_shapes = []
    for shape in shapes:
        input_shapes.append(
            [1 for _ in range(max_dim_length - len(shape))] + list(shape)
        )
    input_shapes = list(map(list, zip(*input_shapes)))
    max_shape = [_max(shape) for shape in input_shapes]
    input_shapes = list(map(list, zip(*input_shapes)))
    return (*input_shapes, max_shape)


def kl_div_target_loss_grad_golden(
    grad, input_, target, *, reduction="mean", log_target=False, **kwargs
):
    """
    Golden function for kl_div_target_loss_grad.
    All the parameters (names and order) follow @kl_div_target_loss_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    grad_shape = grad.shape
    input_shape = input_.shape
    target_shape = target.shape
    dtype = input_.dtype

    shape_list = _broadcast_to_maxshape([grad_shape, input_shape, target_shape])

    grad = np.broadcast_to(grad, shape_list[-1])
    input_ = np.broadcast_to(input_, shape_list[-1])

    if dtype.name == "float16" or dtype.name == "bfloat16":
        grad = grad.astype("float32")
        input_ = input_.astype("float32")
        target = target.astype("float32")

    # 用 double 计算参考值：本算子的精度标准是双精度融合基准(cv_fused_double_benchmark)，
    # 且 gradTarget 在 (target - self) + 1 的抵消点附近对舍入极敏感，
    # 单精度计算会引入 ~2^-12 的绝对误差，无法作为可靠参考
    grad = grad.astype("float64")
    input_ = input_.astype("float64")
    target = target.astype("float64")

    # 先处理reduction
    Element_total = target.size
    batch_size = target.shape[0]

    if reduction == "mean":
        grad = grad / Element_total
    elif reduction == "batchmean":
        grad = grad / batch_size
    # reduction为"sum"或"none"时不需要处理

    if not log_target:
        # log_target=False时: gradTarget = gradOutput * ((log(target) - self) + 1)
        term_sub_self = (np.log(target) - input_) + 1.0
        res = grad * term_sub_self
    else:
        # log_target=True时: gradTarget = gradOutput * exp(target) * ((target - self) + 1)
        # 保持 (target - self) 先整体算出再 +1 的结合顺序，避免 target + 1 在大 target 处丢有效位
        term_sub_self = (target - input_) + 1.0
        res = grad * np.exp(target) * term_sub_self

    return res.astype(dtype, copy=False)
