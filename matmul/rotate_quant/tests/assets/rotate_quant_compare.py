#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""RotateQuant-only output checks: exact E8M0 codes and target-format ULPs."""

import ast
from functools import lru_cache

import numpy as np


def _as_numpy(value):
    if hasattr(value, "detach"):
        # Keep low-precision dtype information using the existing test conversion.
        from matmul_golden_util import torch_to_numpy

        return torch_to_numpy(value)
    return np.asarray(value)


def _result(mismatch):
    count = int(np.count_nonzero(mismatch))
    size = mismatch.size
    return {
        "pass": count == 0,
        "precision": 100.0 * (size - count) / size if size else 100.0,
    }


@lru_cache(maxsize=4)
def _finite_values(dtype_name):
    """Sorted representable values; adjacent entries are one target-format ULP apart."""
    if dtype_name in ("float4_e2m1", "float4_e2m1fn"):
        positive = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    elif dtype_name in ("float8_e4m3fn", "float8_e5m2"):
        mantissa_bits, bias, max_code = (
            (3, 7, 126) if dtype_name == "float8_e4m3fn" else (2, 15, 123)
        )
        code = np.arange(max_code + 1, dtype=np.int32)
        exponent = code >> mantissa_bits
        fraction = (code & ((1 << mantissa_bits) - 1)) / float(1 << mantissa_bits)
        positive = np.where(
            exponent == 0,
            fraction * 2.0 ** (1 - bias),
            (1 + fraction) * np.exp2(exponent - bias),
        ).astype(np.float32)
    else:
        raise ValueError(f"Unsupported RotateQuant output dtype: {dtype_name}")
    return np.concatenate((-positive[:0:-1], positive))


def compare_quantized(output, golden, compare_context=None):
    output, golden = _as_numpy(output), _as_numpy(golden)
    if output.shape != golden.shape or output.dtype != golden.dtype:
        return {"pass": False, "precision": 0.0}
    values = _finite_values(golden.dtype.name)
    actual, expected = output.astype(np.float32), golden.astype(np.float32)
    # Single-sided NaN and differing infinities always fail, regardless of tolerance.
    special_mismatch = (np.isnan(actual) != np.isnan(expected)) | (
        (np.isinf(actual) | np.isinf(expected)) & (actual != expected)
    )
    if np.any(special_mismatch):
        return _result(special_mismatch)
    finite = np.isfinite(actual) & np.isfinite(expected)
    actual_rank = np.searchsorted(values, actual[finite])
    expected_rank = np.searchsorted(values, expected[finite])
    mismatch = np.zeros(actual.shape, dtype=bool)
    mismatch[finite] = np.abs(actual_rank - expected_rank) > 1
    result = _result(mismatch)
    fields = (
        getattr(compare_context, "csv_fields", {})
        if compare_context is not None
        else {}
    )
    tolerances = fields.get("precision_tolerances", "")
    allowed_fraction = float(ast.literal_eval(tolerances)[0][1]) if tolerances else 0.0
    if not 0 <= allowed_fraction <= 1:
        raise ValueError(
            "precision_tolerances must specify a failure fraction in [0, 1]"
        )
    result["pass"] = bool(
        np.count_nonzero(mismatch) <= allowed_fraction * mismatch.size
    )
    return result


def compare_scale(output, golden):
    output, golden = _as_numpy(output), _as_numpy(golden)
    if output.shape != golden.shape or output.dtype != golden.dtype:
        return {"pass": False, "precision": 0.0}
    if "float8_e8m0" not in golden.dtype.name or golden.dtype.itemsize != 1:
        raise ValueError("RotateQuant scales must retain their E8M0 dtype")
    # Includes padding and NaN codes. A code delta of one is never tolerated.
    return _result(output.view(np.uint8) != golden.view(np.uint8))


def compare_outputs(*outputs, compare_context=None, **kwargs):
    """TTK order: y, scale, golden_y, golden_scale."""
    if len(outputs) != 4:
        raise ValueError(
            "RotateQuant comparison requires two actual and two golden outputs"
        )
    return [
        compare_quantized(outputs[0], outputs[2], compare_context),
        compare_scale(outputs[1], outputs[3]),
    ]
