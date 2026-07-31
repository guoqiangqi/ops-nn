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

__golden__ = {"kernel": {"layer_norm_grad_v3": "layer_norm_grad_v3_golden"}}


def _np_dtype(dtype_str):
    if dtype_str in ("bfloat16", "bf16"):
        return "float32"
    return dtype_str


def layer_norm_grad_v3_golden(dy, x, rstd, mean, gamma, *, output_mask=None, **kwargs):
    import torch

    if output_mask is None:
        output_mask = [True, True, True]
    output_mask = [bool(m) for m in output_mask]

    tensor_dy = torch.from_numpy(dy.astype(np.float64))
    tensor_x = torch.from_numpy(x.astype(np.float64))
    tensor_rstd = torch.from_numpy(rstd.astype(np.float64))
    tensor_mean = torch.from_numpy(mean.astype(np.float64))
    tensor_gamma = torch.from_numpy(gamma.astype(np.float64))
    normalized_shape = tensor_gamma.shape

    tensor_dx, tensor_dw, tensor_db = torch.ops.aten.native_layer_norm_backward(
        tensor_dy,
        tensor_x,
        normalized_shape,
        tensor_mean,
        tensor_rstd,
        tensor_gamma,
        tensor_gamma,
        output_mask,
    )

    out_dtypes = kwargs.get("output_dtypes", ["float32", "float32", "float32"])
    convert_to_float = any("bfloat16" in str(dtype) for dtype in out_dtypes)

    def process_output(tensor, index):
        if tensor is None:
            return None
        if convert_to_float:
            tensor = tensor.float()
        numpy_arr = tensor.numpy()
        if index < len(out_dtypes):
            return numpy_arr.astype(_np_dtype(out_dtypes[index]), copy=False)
        return numpy_arr

    numpy_dx = process_output(tensor_dx, 0)
    numpy_dw = process_output(tensor_dw, 1)
    numpy_db = process_output(tensor_db, 2)

    return numpy_dx, numpy_dw, numpy_db
