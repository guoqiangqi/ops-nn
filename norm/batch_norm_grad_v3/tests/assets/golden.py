# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""BatchNormGradV3 CPU Torch fp64 reference and TTK output-mask sentinel checks.

Run TTK kernel cases with --plugin <operator>/tests/assets/golden.py.

TTK initializes output buffers to ones. Disabled outputs must keep that value.
Inference dweight/dbias follow the operator's existing invalid-output contract.
"""

import numpy as np
import torch


def _as_cpu_tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    array = np.asarray(value)
    # torch.from_numpy does not accept ml_dtypes.bfloat16; fp32 is lossless here.
    if array.dtype.name == "bfloat16":
        array = array.astype(np.float32)
        return torch.from_numpy(array).to(torch.bfloat16)
    return torch.from_numpy(array)


def _torch_dtype(dtype):
    return (
        dtype
        if isinstance(dtype, torch.dtype)
        else getattr(torch, np.dtype(dtype).name)
    )


def _as_numpy(value):
    if value.dtype == torch.bfloat16:
        import ml_dtypes

        return value.float().numpy().astype(ml_dtypes.bfloat16)
    return value.numpy()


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
    dy, x, weight, running_mean, running_var, save_mean, save_rstd = (
        _as_cpu_tensor(value)
        for value in (dy, x, weight, running_mean, running_var, save_mean, save_rstd)
    )
    c = weight.shape[0]
    if input_formats and input_formats[0] in ("NCHW", "NCDHW", "NHWC", "NDHWC"):
        last = input_formats[0] in ("NHWC", "NDHWC")
    else:
        last, first = dy.shape[-1] == c, dy.ndim > 1 and dy.shape[1] == c
        assert (last != first) or (c == 1 and last and first), "Ambiguous channel axis"
    dtypes = (
        [_torch_dtype(dtype) for dtype in output_dtypes]
        if output_dtypes
        else [dy.dtype, weight.dtype, weight.dtype]
    )

    def view(a):
        return a.reshape(-1, c) if last else a.movedim(1, -1).reshape(-1, c)

    dy2, x2 = view(dy), view(x)
    n = dy2.shape[0]
    mean = (save_mean if is_training else running_mean).to(torch.float64)
    rstd = (
        save_rstd.to(torch.float64)
        if is_training
        else torch.rsqrt(running_var.to(torch.float64) + epsilon)
    )
    gamma = weight.to(torch.float64)
    dbeta = torch.zeros(c, dtype=torch.float64)
    dgamma = torch.zeros(c, dtype=torch.float64)
    block = 16384
    for start in range(0, n, block):
        d = dy2[start : start + block].to(torch.float64)
        xhat = (x2[start : start + block].to(torch.float64) - mean) * rstd
        dbeta += d.sum(dim=0)
        dgamma += (d * xhat).sum(dim=0)
    dx = torch.empty(dy2.shape, dtype=dtypes[0])
    for start in range(0, n, block):
        d = dy2[start : start + block].to(torch.float64)
        if is_training:
            xhat = (x2[start : start + block].to(torch.float64) - mean) * rstd
            d = d - (dbeta + xhat * dgamma) / n
        dx[start : start + block] = gamma * rstd * d
    if last:
        dx = dx.reshape(dy.shape)
    else:
        shape = list(dy.shape[:1]) + list(dy.shape[2:]) + [c]
        dx = dx.reshape(shape).movedim(-1, 1)
    outputs = [dx, dgamma.to(dtypes[1]), dbeta.to(dtypes[2])]
    # TTK initializes output buffers to ones. Masked buffers must stay unchanged.
    for i, enabled in enumerate(output_mask):
        if not enabled or (not is_training and i > 0):
            outputs[i] = torch.ones_like(outputs[i])
    return tuple(_as_numpy(value) for value in outputs)


__golden__ = {"kernel": {"batch_norm_grad_v3": "golden_batch_norm_grad_v3"}}
