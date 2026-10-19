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

import math
import numpy as np

__golden__ = {
    "kernel": {"binary_cross_entropy_grad": "binary_cross_entropy_grad_golden"},
    "aclnn": {"aclnnBinaryCrossEntropyBackward": "binary_cross_entropy_grad_golden"},
}

__third_party__ = {"torch": "binary_cross_entropy_grad_torch"}

__tolerance__ = {
    "float32": {"rtol": 1e-4, "atol": 1e-5},
    "float16": {"rtol": 1e-3, "atol": 1e-3},
    "bfloat16": {"rtol": 1e-2, "atol": 1e-2},
}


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


class Constant:
    SCALAR_ONE = 1
    SCALAR_NEGATIVE_ONE = -1
    SCALAR_EPS = 1e-12


def binary_cross_entropy_grad_golden(
    x, y, grad_output, weight=None, *, reduction="mean", **kwargs
):
    """
    Golden function for binary_cross_entropy_grad.
    All the parameters (names and order) follow @binary_cross_entropy_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    x_shape = x.shape
    y_shape = y.shape
    grad_shape = grad_output.shape
    shape_list = _broadcast_to_maxshape([x_shape, y_shape, grad_shape])
    x = np.broadcast_to(x, shape_list[-1])
    y = np.broadcast_to(y, shape_list[-1])
    grad_output = np.broadcast_to(grad_output, shape_list[-1])
    if weight is not None:
        weight = np.broadcast_to(weight, shape_list[-1])
    ori_dtype = x.dtype
    if ori_dtype.name == "float16" or ori_dtype.name == "bfloat16":
        x = x.astype("float32")
        y = y.astype("float32")
        grad_output = grad_output.astype("float32")
        if weight is not None:
            weight = weight.astype("float32")

    val1 = np.subtract(x, y)
    minus_predict = np.multiply(x, Constant.SCALAR_NEGATIVE_ONE)
    val2_tmp = np.add(minus_predict, Constant.SCALAR_ONE)
    val2 = np.multiply(x, val2_tmp)
    val2 = np.maximum(val2, Constant.SCALAR_EPS)
    grad_val = np.multiply(grad_output, val1)
    result = np.divide(grad_val, val2)
    if weight is not None:
        result = np.multiply(weight, result)

    if reduction == "mean":
        reduce_elts = 1.0
        for i in shape_list[-1]:
            reduce_elts *= i
        cof = reduce_elts if math.isclose(reduce_elts, 0.0) else reduce_elts ** (-1)
        result = np.multiply(result, cof)

    return result.astype(ori_dtype, copy=False)


def binary_cross_entropy_grad_torch(
    x, y, grad_output, weight=None, *, reduction="mean", **kwargs
):
    """
    PyTorch reference implementation for binary_cross_entropy_grad.
    Uses torch.nn.functional.binary_cross_entropy with backward pass.

    Args:
        x: prediction tensor (requires_grad=True for backward)
        y: target tensor
        grad_output: gradient from upstream
        weight: optional weight tensor
        reduction: 'none', 'mean', or 'sum'
        **kwargs: additional context (dtypes, shapes, etc.)

    Returns:
        Gradient with respect to x
    """
    try:
        import torch
        import torch.nn.functional as F

        # Convert numpy to torch if needed
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        if isinstance(y, np.ndarray):
            y = torch.from_numpy(y)
        if isinstance(grad_output, np.ndarray):
            grad_output = torch.from_numpy(grad_output)
        if weight is not None and isinstance(weight, np.ndarray):
            weight = torch.from_numpy(weight)

        ori_dtype = x.dtype
        # Upcast to float32 for stability
        if x.dtype in [torch.float16, torch.bfloat16]:
            x = x.to(torch.float32)
            y = y.to(torch.float32)
            grad_output = grad_output.to(torch.float32)
            if weight is not None:
                weight = weight.to(torch.float32)

        x.requires_grad_(True)

        # Forward pass
        loss = F.binary_cross_entropy(x, y, weight=weight, reduction=reduction)

        # Backward pass
        loss.backward(
            grad_output if reduction == "none" else torch.ones_like(loss) * grad_output
        )

        result = x.grad

        # Handle special values (NaN/Inf)
        # When x is exactly 0 or 1, gradient should be clamped
        result = torch.where(torch.isnan(result), torch.zeros_like(result), result)
        result = torch.where(torch.isinf(result), torch.sign(result) * 1e10, result)

        return result.to(ori_dtype).numpy()

    except ImportError:
        # Fallback to numpy implementation if torch not available
        return binary_cross_entropy_grad_golden(
            x, y, grad_output, weight, reduction=reduction, **kwargs
        )
