# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""BatchNormGradV3 fp64 reference and TTK output-mask sentinel checks.

Run TTK kernel cases with --plugin <operator>/tests/assets/golden.py.

TTK initializes output buffers to ones. Disabled outputs must keep that value.
Inference dweight/dbias follow the operator's existing invalid-output contract.
"""

import numpy as np


def golden_batch_norm_grad_v3(
    dy,
    x,
    weight,
    running_mean,
    running_var,
    save_mean,
    save_rstd,
    is_training=True,
    epsilon=1e-5,
    output_mask=(True, True, True),
    input_formats=None,
    output_dtypes=None,
):
    c = weight.shape[0]
    if input_formats and input_formats[0] in ("NCHW", "NCDHW", "NHWC", "NDHWC"):
        last = input_formats[0] in ("NHWC", "NDHWC")
    else:
        last, first = dy.shape[-1] == c, dy.ndim > 1 and dy.shape[1] == c
        assert (last != first) or (c == 1 and last and first), "Ambiguous channel axis"
    dtypes = (
        [np.dtype(dtype) for dtype in output_dtypes]
        if output_dtypes
        else [dy.dtype, weight.dtype, weight.dtype]
    )

    def view(a):
        return a.reshape(-1, c) if last else np.moveaxis(a, 1, -1).reshape(-1, c)

    dy2, x2 = view(dy), view(x)
    n = dy2.shape[0]
    mean = (save_mean if is_training else running_mean).astype(np.float64)
    rstd = (
        save_rstd.astype(np.float64)
        if is_training
        else (1.0 / np.sqrt(running_var.astype(np.float64) + epsilon))
    )
    gamma = weight.astype(np.float64)
    dbeta, dgamma = np.zeros(c, np.float64), np.zeros(c, np.float64)
    block = 16384
    for start in range(0, n, block):
        d = dy2[start : start + block].astype(np.float64)
        xhat = (x2[start : start + block].astype(np.float64) - mean) * rstd
        dbeta += d.sum(axis=0, dtype=np.float64)
        dgamma += (d * xhat).sum(axis=0, dtype=np.float64)
    dx = np.empty(dy2.shape, dtype=dtypes[0])
    for start in range(0, n, block):
        d = dy2[start : start + block].astype(np.float64)
        if is_training:
            xhat = (x2[start : start + block].astype(np.float64) - mean) * rstd
            d = d - (dbeta + xhat * dgamma) / n
        dx[start : start + block] = gamma * rstd * d
    if last:
        dx = dx.reshape(dy.shape)
    else:
        shape = list(dy.shape[:1]) + list(dy.shape[2:]) + [c]
        dx = np.moveaxis(dx.reshape(shape), -1, 1)
    outputs = [dx, dgamma.astype(dtypes[1]), dbeta.astype(dtypes[2])]
    # TTK initializes output buffers to ones. Masked buffers must stay unchanged.
    for i, enabled in enumerate(output_mask):
        if not enabled or (not is_training and i > 0):
            outputs[i] = np.ones_like(outputs[i])
    return tuple(outputs)


__golden__ = {"kernel": {"batch_norm_grad_v3": "golden_batch_norm_grad_v3"}}
