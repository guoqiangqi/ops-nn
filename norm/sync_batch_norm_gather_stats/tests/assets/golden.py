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
"""SyncBatchNormGatherStats 算子测试规范（TTK TestSpec）。

kernel = sync_batch_norm_gather_stats（numpy 入/出）：
  n            = sum(sample_count)
  batch_mean   = sum(total_sum, axis=0) / n
  batch_var    = sum(total_square_sum, axis=0) / n - batch_mean^2
  batch_invstd = 1 / sqrt(batch_var + eps)
  running_mean = (1 - momentum) * mean + momentum * batch_mean
  running_var  = (1 - momentum) * variance + momentum * batch_var * n / (n - 1)
语义来源：op_graph/sync_batch_norm_gather_stats_proto.h；
op_kernel/arch35/sync_batch_norm_gather_stats_n_full_load.h:194-241
（reciCountAll / invCountAllMom / oneSubMomentum 的逐式实现）。
注意：kernel 对 batch_var 结果直接 Sqrt(var + eps)，不做非负截断；fp32 舍入导致 batch_var 略负时
kernel 得到 NaN，golden 保持同一行为，不额外 clamp。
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


def sync_batch_norm_gather_stats_golden(
    total_sum, total_square_sum, sample_count, mean, variance,
    momentum=0.1, eps=1e-5, **kwargs
):
    mean_dtype = str(numpy.asarray(mean).dtype)
    ts = numpy.asarray(total_sum, dtype=numpy.float64)
    tss = numpy.asarray(total_square_sum, dtype=numpy.float64)
    cnt = numpy.asarray(sample_count, dtype=numpy.float64)
    rm = numpy.asarray(mean, dtype=numpy.float64)
    rv = numpy.asarray(variance, dtype=numpy.float64)
    n = float(cnt.sum())
    batch_mean = ts.sum(axis=0) / n
    batch_square_mean = tss.sum(axis=0) / n
    batch_var = batch_square_mean - batch_mean * batch_mean
    batch_invstd = 1.0 / numpy.sqrt(batch_var + float(eps))
    rm_out = (1.0 - float(momentum)) * rm + float(momentum) * batch_mean
    if n > 1:
        unbiased = batch_var * (n / (n - 1.0))
    else:
        unbiased = numpy.full_like(batch_var, numpy.nan)
    rv_out = (1.0 - float(momentum)) * rv + float(momentum) * unbiased
    out_dtypes = kwargs.get("output_dtypes") or ()

    def _dt(i, fallback):
        if len(out_dtypes) > i and out_dtypes[i] is not None:
            return str(out_dtypes[i])
        return fallback

    return [
        _cast(batch_mean, _dt(0, mean_dtype)),
        _cast(batch_invstd, _dt(1, mean_dtype)),
        _cast(rm_out, _dt(2, mean_dtype)),
        _cast(rv_out, _dt(3, mean_dtype)),
    ]


class SyncBatchNormGatherStatsTestSpec:
    golden = staticmethod(sync_batch_norm_gather_stats_golden)


__spec__ = {"sync_batch_norm_gather_stats": "SyncBatchNormGatherStatsTestSpec"}
