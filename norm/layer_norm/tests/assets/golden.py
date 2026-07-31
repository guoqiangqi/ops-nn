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

__golden__ = {"kernel": {"layer_norm": "layer_norm_golden"}}


def _np_dtype(dtype_str):
    if dtype_str in ("bfloat16", "bf16"):
        return "float32"
    return dtype_str


def layer_norm_golden(
    x, gamma, beta, *, begin_norm_axis=0, begin_params_axis=0, epsilon=1e-12, **kwargs
):
    import torch

    tensor_x = torch.from_numpy(x.astype(np.float64))
    tensor_gamma = torch.from_numpy(gamma.astype(np.float64))
    tensor_beta = torch.from_numpy(beta.astype(np.float64))
    normalized_shape = tensor_gamma.shape

    tensor_out, tensor_mean, tensor_rstd = torch.ops.aten.native_layer_norm(
        tensor_x, normalized_shape, tensor_gamma, tensor_beta, epsilon
    )

    numpy_out = tensor_out.numpy()
    numpy_mean = tensor_mean.numpy()
    numpy_rstd = tensor_rstd.numpy()

    numpy_variance = 1.0 / (numpy_rstd * numpy_rstd)

    out_dtypes = kwargs.get("output_dtypes", ["float32", "float32", "float32"])
    numpy_out = numpy_out.astype(_np_dtype(out_dtypes[0]), copy=False)
    numpy_mean = numpy_mean.astype(_np_dtype(out_dtypes[1]), copy=False)
    numpy_variance = numpy_variance.astype(_np_dtype(out_dtypes[2]), copy=False)

    return numpy_out, numpy_mean, numpy_variance
