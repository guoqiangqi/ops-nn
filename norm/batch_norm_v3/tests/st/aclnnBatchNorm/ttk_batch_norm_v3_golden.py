#!/usr/bin/env python3
# -*- coding: UTF-8 -*-

import torch


def batch_norm_v3_golden(*args, **kwargs):
    x, weight, bias = args[:3]
    eps = kwargs.get("eps", 1e-5)
    reduce_dims = tuple(i for i in range(x.dim()) if i != 1)

    x_fp32 = x.to(torch.float32)
    weight_fp32 = weight.to(torch.float32)
    bias_fp32 = bias.to(torch.float32)
    mean = x_fp32.mean(dim=reduce_dims)
    var = x_fp32.var(dim=reduce_dims, unbiased=False)
    invstd = torch.rsqrt(var + eps)

    view_shape = [1] * x.dim()
    view_shape[1] = x.shape[1]
    y = (x_fp32 - mean.reshape(view_shape)) * invstd.reshape(view_shape)
    y = y * weight_fp32.reshape(view_shape) + bias_fp32.reshape(view_shape)
    return y.to(x.dtype), mean, invstd


__golden__ = {
    "aclnn": {
        "aclnnBatchNorm": "batch_norm_v3_golden",
    },
}
