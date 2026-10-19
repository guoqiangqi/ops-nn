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


__golden__ = {
    "kernel": {"binary_cross_entropy": "binary_cross_entropy_golden"},
    "aclnn": {"aclnnBinaryCrossEntropy": "aclnn_binary_cross_entropy_golden"},
}

__third_party__ = {
    "aclnnBinaryCrossEntropy": "torch.nn.functional.binary_cross_entropy",
    "binary_cross_entropy": "torch.nn.functional.binary_cross_entropy",
}

__tolerance__ = {
    "aclnnBinaryCrossEntropy": {"rtol": 1e-3, "atol": 1e-3},
    "binary_cross_entropy": {"rtol": 1e-3, "atol": 1e-3},
}

_REDUCTION_INT_TO_STR = {0: "none", 1: "mean", 2: "sum"}


def aclnn_binary_cross_entropy_golden(
    self_t, target_t, weight_t, reduction, out_t=None, **kwargs
):
    """
    Golden function for aclnnBinaryCrossEntropy.
    Uses torch.nn.functional.binary_cross_entropy as reference.

    Args:
        self_t: Input tensor (predicted probability)
        target_t: Target tensor
        weight_t: Optional weight tensor (can be None)
        reduction: Reduction mode (0: none, 1: mean, 2: sum)
        out_t: Optional output tensor for dtype reference
        **kwargs: Additional arguments from test framework

    Returns:
        Output tensor with same dtype as out_t or original dtype
    """
    import torch
    import torch.nn.functional as F

    red = _REDUCTION_INT_TO_STR.get(int(reduction), "mean")
    self_f = self_t.to(torch.float32)
    target_f = target_t.to(torch.float32)
    weight_f = weight_t.to(torch.float32) if weight_t is not None else None

    result = F.binary_cross_entropy(self_f, target_f, weight=weight_f, reduction=red)

    if out_t is not None and hasattr(out_t, "dtype"):
        result = result.to(out_t.dtype)
    return result


def binary_cross_entropy_golden(
    input_data_x1, input_data_x2, input_data_weight=None, *, reduction="mean", **kwargs
):
    """
    Golden function for binary_cross_entropy kernel.
    Uses torch.nn.functional.binary_cross_entropy as reference.
    All the parameters (names and order) follow @binary_cross_entropy_def.cpp without outputs.
    Input tensors are numpy.ndarray, converted to torch tensors internally.

    Args:
        input_data_x1: Input tensor x (predicted probability), numpy.ndarray
        input_data_x2: Target tensor y, numpy.ndarray
        input_data_weight: Optional weight tensor, numpy.ndarray or None
        reduction: Reduction mode string ("none", "mean", "sum")
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor as numpy.ndarray
    """
    import torch
    import torch.nn.functional as F

    ori_dtype = input_data_x1.dtype

    # Convert numpy arrays to torch tensors
    x_torch = torch.from_numpy(input_data_x1).to(torch.float32)
    y_torch = torch.from_numpy(input_data_x2).to(torch.float32)
    weight_torch = (
        torch.from_numpy(input_data_weight).to(torch.float32)
        if input_data_weight is not None
        else None
    )

    # Use torch reference implementation
    result = F.binary_cross_entropy(
        x_torch, y_torch, weight=weight_torch, reduction=reduction
    )

    # Convert back to numpy with original dtype
    result_np = result.cpu().numpy()
    return result_np.astype(ori_dtype)
