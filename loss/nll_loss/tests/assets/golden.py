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

__golden__ = {"kernel": {"nll_loss": "nll_loss_golden"}}


def _nll_loss_1d_golden(x, target, weight, ignore_index, reduction):
    output = np.zeros((), dtype=x.dtype)
    total_weight_out = np.zeros((), dtype=x.dtype)
    index = int(target.item())
    if index == ignore_index:
        return output, total_weight_out

    current_weight = 1 if weight is None else weight[index]
    total_weight_out = np.asarray(current_weight, dtype=x.dtype)
    if reduction == "mean":
        output = np.asarray(np.nan if current_weight == 0 else -x[index], dtype=x.dtype)
    else:
        compute_dtype = (
            np.float32 if x.dtype.name in {"float16", "bfloat16"} else x.dtype
        )
        output = np.asarray(
            -np.asarray(current_weight, dtype=compute_dtype)
            * np.asarray(x[index], dtype=compute_dtype),
            dtype=x.dtype,
        )
    return output, total_weight_out


def nll_loss_golden(
    x, target, weight=None, *, ignore_index=-100, reduction="mean", **kwargs
):
    """
    Golden function for nll_loss.
    All the parameters (names and order) follow @nll_loss_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    if len(x.shape) == 1:
        return _nll_loss_1d_golden(x, target, weight, ignore_index, reduction)
    else:
        input_type = x.dtype
        if "bfloat16" in str(x.dtype) or "float16" in str(x.dtype):
            x = x.astype(np.float32)
            target = target.astype(np.int64)
            if weight is not None:
                weight = weight.astype(np.float32)

        weight_tensor = torch.from_numpy(weight) if weight is not None else None
        x_tensor = torch.from_numpy(x)
        target_tensor = torch.from_numpy(target.astype("int64"))

        if reduction == "none":
            reduction_int = int(0)
        elif reduction == "sum":
            reduction_int = int(2)
        elif reduction == "mean":
            reduction_int = int(1)

        output, total_weight_out = torch.ops.aten.nll_loss_forward(
            x_tensor, target_tensor, weight_tensor, reduction_int, ignore_index
        )

        if reduction_int == 0:
            return output.numpy().astype(input_type)
        else:
            total_weight_out = total_weight_out.numpy()
            return output.numpy().astype(input_type), total_weight_out.astype(
                input_type
            )
