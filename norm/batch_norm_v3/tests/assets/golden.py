#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You can redistribute it and/or modify it under the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""BatchNormV3 算子测试规范（TTK TestSpec）。

kernel = batch_norm_v3（numpy 入/出，is_training=True）：
  y = (x - batch_mean) * batch_rstd * weight + bias
  running_mean = (1 - momentum) * running_mean + momentum * batch_mean
  running_var  = (1 - momentum) * running_var  + momentum * batch_var * n / (n - 1)
  save_mean/batch_rstd 为 batch 统计量（save_rstd = 1 / sqrt(batch_var + epsilon)）
语义来源：op_graph/batch_norm_v3_proto.h；op_host/batch_norm_v3_tiling_base.cpp:269
（momentumReverse = 1 - momentum）；op_kernel/arch35/batch_norm_v3_block_split_r.h:44-47
（unbiasedEstimationCoeff = n / (n - 1)，n == 1 时为 NaN）。
通道轴按 weight 长度推断（NCHW/NCDHW -> 1，NHWC/NDHWC -> 末轴），与 kernel 的格式处理一致。
"""

import numpy

try:
    import ml_dtypes  # noqa: F401  让 numpy 识别 bfloat16
except ImportError:  # pragma: no cover
    ml_dtypes = None


def _numpy_dtype(name):
    name = str(name).lower()
    if name == "bfloat16":
        return ml_dtypes.bfloat16
    return numpy.dtype(name)


def _cast(value, dtype_name):
    """按声明 dtype 回转；int8/uint8 走 round-to-nearest 并截断（对齐 kernel 的 CAST_MODE_RINT）。"""
    dt = _numpy_dtype(dtype_name)
    arr = numpy.asarray(value)
    if str(dtype_name).lower() == "bfloat16":
        return arr.astype(numpy.float32).astype(dt)
    if str(dtype_name).lower() in ("int8", "uint8"):
        info = numpy.iinfo(dt)
        return numpy.clip(numpy.rint(arr), info.min, info.max).astype(dt)
    return arr.astype(dt)


def _channel_axis(shape, weight):
    size = int(numpy.asarray(weight).size)
    if len(shape) >= 2 and shape[1] == size:
        return 1
    if shape[-1] == size:
        return len(shape) - 1
    return 1


def batch_norm_v3_golden(
    x, weight, bias, running_mean, running_var,
    epsilon=1e-5, momentum=0.1, is_training=True, **kwargs
):
    x = numpy.asarray(x)
    w = numpy.asarray(weight, dtype=numpy.float64)
    b = numpy.asarray(bias, dtype=numpy.float64)
    rm = numpy.asarray(running_mean, dtype=numpy.float64)
    rv = numpy.asarray(running_var, dtype=numpy.float64)
    axis = _channel_axis(x.shape, weight)
    xf = numpy.moveaxis(x.astype(numpy.float64), axis, 1)
    reduce_axes = (0,) + tuple(range(2, xf.ndim))
    count = 1
    for dim in reduce_axes:
        count *= xf.shape[dim]
    mean = xf.mean(axis=reduce_axes)
    var = xf.var(axis=reduce_axes)
    rstd = 1.0 / numpy.sqrt(var + float(epsilon))
    shape = [1] * xf.ndim
    shape[1] = -1
    y = (xf - mean.reshape(shape)) * rstd.reshape(shape) * w.reshape(shape) + b.reshape(shape)
    y = numpy.moveaxis(y, 1, axis)
    rm_out = (1.0 - float(momentum)) * rm + float(momentum) * mean
    if count > 1:
        unbiased = var * (count / (count - 1.0))
    else:
        unbiased = numpy.full_like(var, numpy.nan)
    rv_out = (1.0 - float(momentum)) * rv + float(momentum) * unbiased
    out_dtypes = kwargs.get("output_dtypes") or ()
    def _dt(i, fallback):
        if len(out_dtypes) > i and out_dtypes[i] is not None:
            return str(out_dtypes[i])
        return fallback
    return [
        _cast(y, _dt(0, str(x.dtype))),
        _cast(rm_out, _dt(1, str(x.dtype))),
        _cast(rv_out, _dt(2, str(x.dtype))),
        _cast(mean, _dt(3, "float32")),
        _cast(rstd, _dt(4, "float32")),
    ]


class BatchNormV3TestSpec:
    golden = staticmethod(batch_norm_v3_golden)


__spec__ = {"batch_norm_v3": "BatchNormV3TestSpec"}
