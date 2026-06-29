#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import numpy as np
from ml_dtypes import bfloat16

__golden__ = {
    "kernel": {
        "gemm_v3": "gemm_v3_golden"
    }
}


def customize_inputs(a, b, c=None, *, transpose_a=False, transpose_b=False,
                     alpha=1.0, beta=1.0, opImplMode=0, **kwargs):
    return a, b, c


def pre_compare(*outputs, **kwargs):
    return list(outputs)


def gemm_v3_golden(a, b, c=None, *, transpose_a=False, transpose_b=False,
                   alpha=1.0, beta=1.0, opImplMode=0, **kwargs):
    a, b, c = customize_inputs(
        a, b, c,
        transpose_a=transpose_a, transpose_b=transpose_b,
        alpha=alpha, beta=beta, opImplMode=opImplMode, **kwargs)

    a_dtype = a.dtype

    if opImplMode == 64 and a_dtype == np.float32:
        a = _hf32_truncate(a)
        b = _hf32_truncate(b)

    if a_dtype in (np.float16, bfloat16):
        a = a.astype(np.float32)
        b = b.astype(np.float32)
        comp_dtype = np.float32
    elif a_dtype == np.float32:
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        comp_dtype = np.float64
    else:
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        comp_dtype = np.float64

    if transpose_a:
        a = np.swapaxes(a, -2, -1)
    if transpose_b:
        b = np.swapaxes(b, -2, -1)

    out = np.matmul(a, b) * alpha

    if c is not None:
        out = out + beta * c.astype(comp_dtype)
    else:
        out = out + beta
    else:
        out = out + beta

    output_dtypes = kwargs.get("output_dtypes", None)
    if output_dtypes is not None:
        out = _cast_output_dtype(out, output_dtypes[0])

    return [out]


class GemmV3Assets:

    golden = gemm_v3_golden
    customize_inputs = customize_inputs
    pre_compare = pre_compare

    tolerance = {
        "float32": {"standard": "IsClose", "rtol": 1e-4, "atol": 1e-4},
        "float16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0,
            "max_re_rtol": 10.0,
            "rmse_rtol": 2.0,
            "small_value": 0.001,
            "small_value_atol": 1e-5,
        },
        "bfloat16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0,
            "max_re_rtol": 10.0,
            "rmse_rtol": 2.0,
            "small_value": 0.001,
            "small_value_atol": 1e-5,
        },
    }


def _hf32_truncate(arr):
    int_view = arr.view(np.int32)
    truncated = (((int_view >> 11) + 1) >> 1) << 12
    return truncated.view(np.float32)


def _cast_output_dtype(arr, dtype_name):
    dtype_map = {"float16": np.float16, "float32": np.float32, "bfloat16": bfloat16}
    target = dtype_map.get(dtype_name)
    if target is not None:
        return arr.astype(target)
    return arr.astype(dtype_name)
