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
注意：kernel 全链 fp32（Muls/Sub/Adds/Sqrt/Div 逐步舍入），golden 按同一链路复现：
batch_mean 与 batch_square_mean 各自在 fp32 内乘 reciCountAll，平方与减法也在 fp32 内做，
再 Sqrt(var + eps)。这样「平方舍入导致 var 抵消为 0 / 略负」的合法场景与 kernel 判读一致
（含 4097^2 类抵消例：kernel 得 invstd≈316.23，旧 float64 实现会得 NaN）。
kernel 不做非负截断，golden 不额外 clamp。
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
    # kernel 全链在 float32 寄存器内逐步舍入（arch35 NFullLoadBatchNormVF：
    # Muls/Sub/Adds/Sqrt/Div 均为 fp32），golden 必须同链路舍入，否则可被
    # 合法统计量构造出「kernel 有限、golden NaN」的抵消场景（review 2026-11-06）。
    ts = numpy.asarray(total_sum, dtype=numpy.float32)
    tss = numpy.asarray(total_square_sum, dtype=numpy.float32)
    cnt = numpy.asarray(sample_count)
    rm = numpy.asarray(mean, dtype=numpy.float32)
    rv = numpy.asarray(variance, dtype=numpy.float32)
    n = int(cnt.sum())
    n32 = numpy.float32(n)
    reci_count_all = numpy.float32(1.0) / n32
    # ReduceSum 按 rank 维（axis=0）在 float32 内累加
    sum_all = numpy.sum(ts, axis=0, dtype=numpy.float32)
    square_sum_all = numpy.sum(tss, axis=0, dtype=numpy.float32)
    batch_mean = (sum_all * reci_count_all).astype(numpy.float32)
    batch_mean_sq = (batch_mean * batch_mean).astype(numpy.float32)
    batch_square_mean = (square_sum_all * reci_count_all).astype(numpy.float32)
    batch_var = (batch_square_mean - batch_mean_sq).astype(numpy.float32)
    eps32 = numpy.float32(eps)
    batch_invstd = (numpy.float32(1.0)
                    / numpy.sqrt((batch_var + eps32).astype(numpy.float32))).astype(numpy.float32)
    momentum32 = numpy.float32(momentum)
    one_sub_momentum = numpy.float32(1.0) - momentum32
    rm_out = (one_sub_momentum * rm + momentum32 * batch_mean).astype(numpy.float32)
    if n > 1:
        inv_count_all_mom = ((n32 / (n32 - numpy.float32(1.0))) * momentum32).astype(numpy.float32)
        rv_out = (batch_var * inv_count_all_mom
                  + one_sub_momentum * rv).astype(numpy.float32)
    else:
        rv_out = numpy.full_like(batch_var, numpy.nan)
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
