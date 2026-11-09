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

kernel = batch_norm_v3（numpy 入/出）：
训练态（is_training=True）：
  y = (x - batch_mean) * batch_rstd * weight + bias
  running_mean = (1 - momentum) * running_mean + momentum * batch_mean
  running_var  = (1 - momentum) * running_var  + momentum * batch_var * n / (n - 1)
  save_mean = batch_mean，save_rstd = 1 / sqrt(batch_var + epsilon)
推理态（is_training=False）：
  y = (x - running_mean) * (1 / sqrt(running_var + epsilon)) * weight + bias
  running_mean/running_var 原样透传；kernel 推理通路不写出 save_mean/save_rstd，golden 按推理
  实际使用的统计量给出（save_mean=running_mean，save_rstd=1/sqrt(running_var+eps)），
  该两路输出在推理用例的比对中不具判定意义。
通道轴：优先取 CSV 下发的 input_formats（或 tensor_formats）中 x 的格式，NHWC/NDHWC 取末轴、
其余取 1；格式缺失时才回退 weight 长度推断。
语义来源：op_graph/batch_norm_v3_proto.h；op_host/batch_norm_v3_tiling_base.cpp:269
（momentumReverse = 1 - momentum）；op_host/batch_norm_v3_tiling_infer_arch35.cpp:189-194
（is_training=False 为独立推理通路）；op_kernel/arch35/batch_norm_v3_block_split_r.h:44-47
（unbiasedEstimationCoeff = n/(n-1)，n == 1 为 NaN）。
"""

import numpy

try:
    import ml_dtypes  # noqa: F401  让 numpy 识别 bfloat16
except ImportError:  # pragma: no cover
    ml_dtypes = None


def _numpy_dtype(name):
    name = str(name).lower()
    if name == "bfloat16":
        if ml_dtypes is None:
            raise RuntimeError("bfloat16 输出需要 ml_dtypes，请安装 ml_dtypes")
        return ml_dtypes.bfloat16
    return numpy.dtype(name)


def _cast(value, dtype_name):
    dt = _numpy_dtype(dtype_name)
    arr = numpy.asarray(value)
    name = str(dtype_name).lower()
    if name == "bfloat16":
        return arr.astype(numpy.float32).astype(dt)
    if name in ("int8", "uint8"):
        info = numpy.iinfo(dt)
        return numpy.clip(numpy.rint(arr), info.min, info.max).astype(dt)
    return arr.astype(dt)


def _input_format(kwargs, index=0):
    """从 CSV 下发的 input_formats / tensor_formats 取第 index 个输入的声明格式。"""
    fmts = kwargs.get("input_formats")
    if fmts is None:
        fmts = kwargs.get("tensor_formats")
    if not fmts:
        return ""
    if isinstance(fmts, str):
        fmts = (fmts,)
    try:
        return str(fmts[index]).upper() if fmts[index] is not None else ""
    except (IndexError, TypeError):
        return ""


def _channel_axis(shape, weight, fmt=""):
    fmt = (fmt or "").upper()
    if fmt in ("NHWC", "NDHWC", "NLC"):
        return len(shape) - 1
    if fmt in ("NCHW", "NCDHW", "NC"):
        return 1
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
    x_arr = numpy.asarray(x)
    w = numpy.asarray(weight, dtype=numpy.float64)
    b = numpy.asarray(bias, dtype=numpy.float64)
    rm = numpy.asarray(running_mean, dtype=numpy.float64)
    rv = numpy.asarray(running_var, dtype=numpy.float64)
    orig = {
        "x": str(x_arr.dtype),
        "running": str(numpy.asarray(running_mean).dtype),
    }
    axis = _channel_axis(x_arr.shape, weight, _input_format(kwargs, 0))
    xf = numpy.moveaxis(x_arr.astype(numpy.float64), axis, 1)
    shape = [1] * xf.ndim
    shape[1] = -1
    if is_training:
        reduce_axes = (0,) + tuple(range(2, xf.ndim))
        count = 1
        for dim in reduce_axes:
            count *= xf.shape[dim]
        mean = xf.mean(axis=reduce_axes)
        var = xf.var(axis=reduce_axes)
        rstd = 1.0 / numpy.sqrt(var + float(epsilon))
        y = (xf - mean.reshape(shape)) * rstd.reshape(shape) * w.reshape(shape) + b.reshape(shape)
        rm_out = (1.0 - float(momentum)) * rm + float(momentum) * mean
        if count > 1:
            unbiased = var * (count / (count - 1.0))
        else:
            unbiased = numpy.full_like(var, numpy.nan)
        rv_out = (1.0 - float(momentum)) * rv + float(momentum) * unbiased
        save_mean = mean
        save_rstd = rstd
    else:
        mean = rm.reshape(shape)
        var = rv.reshape(shape)
        rstd = 1.0 / numpy.sqrt(var + float(epsilon))
        y = (xf - mean) * rstd * w.reshape(shape) + b.reshape(shape)
        rm_out = rm
        rv_out = rv
        # kernel 推理通路（apt.cpp INFER 分支）只写 y，running_mean/running_var 为原地输出
        # （output_inplace_indexes=(None,3,4,None,None)，缓冲仍为输入值，照常比较）；
        # save_mean/save_rstd 不写、缓冲保持框架初值，TTK 只有 golden=None 才跳过
        # （comparison.validate_outputs: SUPPRESSED+PASS），故推理态返回 None
        # （review bartonfang 2026-11-06 20:35）。
        save_mean = None
        save_rstd = None
    y = numpy.moveaxis(y, 1, axis)
    out_dtypes = kwargs.get("output_dtypes") or ()

    def _dt(i, fallback):
        if len(out_dtypes) > i and out_dtypes[i] is not None:
            return str(out_dtypes[i])
        return fallback

    return [
        _cast(y, _dt(0, orig["x"])),
        _cast(rm_out, _dt(1, orig["running"])),
        _cast(rv_out, _dt(2, orig["running"])),
        None if save_mean is None else _cast(save_mean, _dt(3, "float32")),
        None if save_rstd is None else _cast(save_rstd, _dt(4, "float32")),
    ]


class BatchNormV3TestSpec:
    golden = staticmethod(batch_norm_v3_golden)


__spec__ = {"batch_norm_v3": "BatchNormV3TestSpec"}
