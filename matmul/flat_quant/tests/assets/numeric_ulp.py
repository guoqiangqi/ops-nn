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
"""
numeric ULP comparison (standalone, no ttk dependency).
"""

import os
import sys
from importlib import import_module

import numpy as np

_common = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../../../common/tests/st/arch35"
)
if _common not in sys.path:
    sys.path.insert(0, _common)

_util = import_module("matmul_golden_util")
torch_to_numpy = _util.torch_to_numpy


def _to_float(arr):
    dtype_str = str(arr.dtype).split(".")[-1]
    if "float4" in dtype_str:
        # float4 arrays are unpacked (one value per byte, low nibble used).
        # astype(float32) yields the real numeric value via ml_dtypes / en_dtypes.
        return arr.astype(np.float32, copy=False)
    if "float8_e8m0" in dtype_str:
        # e8m0 is a pure exponent (bias 127). Compare the raw exponent bits as
        # integers: a difference of 1 in the exponent means a 2x factor in the
        # scale, so "numeric diff > 1" here is the exponent (uint8) difference.
        return arr.view(np.uint8).astype(np.float32, copy=False)
    return arr.astype(np.float32, copy=False)


def numeric_ulp_compare(npu_out, golden_out, compare_context=None, **kwargs):
    """基于 ULP 的自定义精度比较。

    将输出转为 float32 后逐元素比较绝对误差，阈值默认 1.0。
    可通过 CSV 的 absolute_precision 字段自定义阈值。

    Args:
        npu_out: NPU 输出数组
        golden_out: golden 参考数组
        compare_context: ttk 注入的 CompareContext，通过 csv_fields 访问 CSV 字段
        **kwargs: 吸收 ttk 传入的额外参数

    Returns:
        dict: {"pass": bool, "precision": float}
    """
    if hasattr(npu_out, "detach"):
        npu_out = torch_to_numpy(npu_out)
    if hasattr(golden_out, "detach"):
        golden_out = torch_to_numpy(golden_out)

    csv = compare_context.csv_fields if compare_context else {}
    threshold = 1.0
    atol_raw = csv.get("absolute_precision", "")
    if atol_raw:
        try:
            threshold = float(atol_raw)
        except (TypeError, ValueError):
            pass

    output = _to_float(npu_out)
    golden = _to_float(golden_out)

    diff_results = np.abs(np.subtract(output, golden))
    diff_indices = np.where(diff_results > threshold)[0]

    npu_nan, golden_nan = np.isnan(output), np.isnan(golden)
    diff_nan = np.logical_and(npu_nan, golden_nan)
    both_nan_idx = np.where(diff_nan)
    diff_indices = np.setdiff1d(diff_indices, both_nan_idx)

    golden_size = golden.size
    diff_size = diff_indices.size
    if golden_size == 0:
        return {"pass": diff_size == 0, "precision": 100.0}
    precision = (golden_size - diff_size) / golden_size
    is_pass = diff_size == 0
    return {"pass": bool(is_pass), "precision": round(precision * 100, 4)}
