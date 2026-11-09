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
"""SyncBatchNormBackwardReduce 算子测试规范（TTK TestSpec）。

kernel = sync_batch_norm_backward_reduce（numpy 入/出）：
  sum_dy_xmu = sum_dy_dx_pad - mean * sum_dy
  y          = sum_dy_xmu * invert_std
语义来源：op_graph/sync_batch_norm_backward_reduce_proto.h；
op_kernel/arch35/sync_batch_norm_backward_reduce_dag.h:37-41
（OpTMul = In2 * In0；OpResult0 = In1 - OpTMul；OpResult1 = OpResult0 * In3）。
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


def sync_batch_norm_backward_reduce_golden(
    sum_dy, sum_dy_dx_pad, mean, invert_std, **kwargs
):
    # kernel dag（arch35 sync_batch_norm_backward_reduce_dag.h:37-39）为
    # OpTMul = Mul<float>(mu, sd) → OpResult0 = Sub<float>(sd_pad, OpTMul)
    # → OpResult1 = Mul<float>(OpResult0, inv)，每步 fp32 舍入；golden 同链路，
    # 否则乘积舍入与减法抵消场景会与 kernel 判读不一致（review 2026-11-06）。
    sd = numpy.asarray(sum_dy, dtype=numpy.float32)
    sd_pad = numpy.asarray(sum_dy_dx_pad, dtype=numpy.float32)
    mu = numpy.asarray(mean, dtype=numpy.float32)
    inv = numpy.asarray(invert_std, dtype=numpy.float32)
    sum_dy_xmu = (sd_pad - (mu * sd).astype(numpy.float32)).astype(numpy.float32)
    y = (sum_dy_xmu * inv).astype(numpy.float32)
    out_dtypes = kwargs.get("output_dtypes") or ()
    def _dt(i, fallback):
        if len(out_dtypes) > i and out_dtypes[i] is not None:
            return str(out_dtypes[i])
        return fallback
    return [
        _cast(sum_dy_xmu, _dt(0, str(sum_dy.dtype))),
        _cast(y, _dt(1, str(sum_dy.dtype))),
    ]


class SyncBatchNormBackwardReduceTestSpec:
    golden = staticmethod(sync_batch_norm_backward_reduce_golden)


__spec__ = {"sync_batch_norm_backward_reduce": "SyncBatchNormBackwardReduceTestSpec"}
