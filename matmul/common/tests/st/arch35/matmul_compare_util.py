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
数据对比（ttk 自定义比较器）。

matmul golden 公共 util 的 compare 分类模块，包含：
  - isclose_compare：基于 np.isclose 的通用比较器（CSV rtol/atol/ptol 驱动）
  - numeric_ulp_compare：基于 ULP / 绝对误差（阈值 1.0）的比较器
    （原 numeric_ulp.py，供 flat_quant 使用）

golden 资产请统一从总入口 ``matmul_golden_util`` 引用。
"""

import ast
import math

import numpy as np


def _to_numpy(tensor):
    """torch tensor -> numpy。延迟导入总入口，避免与主模块循环依赖。"""
    from matmul_golden_util import torch_to_numpy

    return torch_to_numpy(tensor)


# ============================================================================
# isclose compare
# ============================================================================


def isclose_compare(npu_out, golden_out, compare_context=None, **kwargs):
    """基于 np.isclose 的自定义精度比较，复现 ttk --compare close 的行为。

    从 CSV 的 precision_tolerances 和 absolute_precision 字段读取精度配置，
    使用 np.isclose(rtol, atol) 逐元素比较，按 ptol 判定通过比例。

    整数输出采用严格判定：所有数据点绝对误差 <= 1 才算 PASS。

    Args:
        npu_out: NPU 输出数组
        golden_out: golden 参考数组
        compare_context: ttk 注入的 CompareContext，通过 csv_fields 访问 CSV 字段
        **kwargs: 吸收 ttk 传入的额外参数

    Returns:
        dict: {"pass": bool, "precision": float}
    """
    if hasattr(npu_out, "detach"):
        npu_out = _to_numpy(npu_out)
    if hasattr(golden_out, "detach"):
        golden_out = _to_numpy(golden_out)

    # 空张量短路（对齐 ttk 内置比对语义）：都空→PASS；仅一方空→FAIL
    if npu_out.size == 0 and golden_out.size == 0:
        return {"pass": True, "precision": 100.0}
    if npu_out.size == 0 or golden_out.size == 0:
        return {"pass": False, "precision": 0.0}

    csv = compare_context.csv_fields if compare_context else {}

    if np.issubdtype(npu_out.dtype, np.integer):
        match = np.abs(npu_out.astype(np.int64) - golden_out.astype(np.int64)) <= 1
        precision = match.sum() / match.size
        return {"pass": bool(match.all()), "precision": round(precision * 100, 4)}

    ptol_raw = csv.get("precision_tolerances", "")
    atol_raw = csv.get("absolute_precision", "")

    if ptol_raw:
        rtol, ptol = ast.literal_eval(ptol_raw)[0]
    else:
        dtype_str = str(npu_out.dtype).split(".")[-1]
        rtol = ptol = 0.0001 if dtype_str == "float32" else 0.001

    atol = ast.literal_eval(atol_raw) if atol_raw else 1e-8

    match = np.isclose(npu_out, golden_out, rtol=rtol, atol=atol, equal_nan=True)
    precision = match.sum() / match.size
    return {
        "pass": bool((1 - precision) <= ptol),
        "precision": round(precision * 100, 4),
    }


# ============================================================================
# numeric ULP compare (standalone, no ttk dependency)
# ============================================================================


def _to_float(arr):
    dtype_str = str(arr.dtype).split(".")[-1]
    if "float4" in dtype_str:
        return arr.astype(np.float32, copy=False)
    if "float8_e8m0" in dtype_str:
        return arr.view(np.uint8).astype(np.float32, copy=False)
    return arr.astype(np.float32, copy=False)


def numeric_ulp_compare(npu_out, golden_out, compare_context=None, **kwargs):
    """基于 ULP 的自定义精度比较。

    将输出转为 float32 后逐元素比较绝对误差，阈值固定 1.0。

    Args:
        npu_out: NPU 输出数组
        golden_out: golden 参考数组
        compare_context: ttk 注入的 CompareContext（保留用于签名兼容，当前未使用）
        **kwargs: 吸收 ttk 传入的额外参数

    Returns:
        dict: {"pass": bool, "precision": float}
    """
    if hasattr(npu_out, "detach"):
        npu_out = _to_numpy(npu_out)
    if hasattr(golden_out, "detach"):
        golden_out = _to_numpy(golden_out)

    output = _to_float(npu_out)
    golden = _to_float(golden_out)

    output_flat = output.ravel()
    golden_flat = golden.ravel()
    diff_flat = np.abs(np.subtract(output_flat, golden_flat))
    diff_mask = diff_flat > 1.0
    diff_indices = np.where(diff_mask)[0]

    npu_nan = np.isnan(output_flat)
    golden_nan = np.isnan(golden_flat)
    both_nan = np.logical_and(npu_nan, golden_nan)
    diff_indices = np.setdiff1d(diff_indices, np.where(both_nan)[0])

    golden_size = golden_flat.size
    diff_size = diff_indices.size
    if golden_size == 0:
        return {"pass": diff_size == 0, "precision": 100.0}

    csv = compare_context.csv_fields if compare_context else {}
    ptol_raw = csv.get("precision_tolerances", "")
    if ptol_raw:
        _, ptol = ast.literal_eval(ptol_raw)[0]
    else:
        dtype_str = str(npu_out.dtype).split(".")[-1]
        ptol = 0.001 if dtype_str != "float32" else 0.0001

    precision = math.floor((golden_size - diff_size) / golden_size * 10000) / 100
    is_pass = diff_size / golden_size <= ptol
    return {"pass": bool(is_pass), "precision": precision}
