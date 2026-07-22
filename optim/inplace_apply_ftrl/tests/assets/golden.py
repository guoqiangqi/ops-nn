#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""TTK golden for InplaceApplyFtrl.

The operator widens fp16/bf16 inputs to fp32, performs every intermediate
operation in fp32, and casts the three results back to the input dtype.  Keep
the reference in the same compute domain; running TensorFlow's FTRL kernel in
the original fp16 dtype causes intermediate overflow that the operator is
explicitly designed to avoid.

Large L1 cases contain hundreds of millions of elements.  Processing them in
fixed-size chunks bounds the temporary memory without changing this
elementwise operation's result.
"""

import numpy as np


__golden__ = {
    "kernel": {
        "inplace_apply_ftrl": "inplace_apply_ftrl_golden",
    }
}


_CHUNK_ELEMENTS = 1 << 20


def _power_fp32(value, exponent):
    """Compute the common FTRL power terms in the fp32 compute domain."""
    # TensorFlow's FTRL reference has an exact sqrt path for the overwhelmingly
    # common lr_power == -0.5 case.  The identity case avoids approximation and
    # preserves the expected Inf/NaN propagation for lr_power == -1.
    if exponent == np.float32(0.5):
        return np.sqrt(value, dtype=np.float32)
    if exponent == np.float32(1.0):
        return value.copy()
    return np.power(value, exponent, dtype=np.float32)


def inplace_apply_ftrl_golden(var, accum, linear, grad, lr, l1, l2, lr_power, **kwargs):
    """Return ``[var_new, accum_new, linear_new]`` using the FTRL V1 formula."""
    multiply_linear_by_lr = bool(kwargs.get("multiply_linear_by_lr", False))

    input_dtype = np.asarray(var).dtype
    var_shape = np.asarray(var).shape
    element_count = np.asarray(var).size
    if element_count == 0:
        return [np.array(var, copy=True), np.array(accum, copy=True), np.array(linear, copy=True)]

    lr_value = np.float32(np.asarray(lr).reshape(-1)[0])
    l1_value = np.float32(np.asarray(l1).reshape(-1)[0])
    l2_value = np.float32(np.asarray(l2).reshape(-1)[0])
    exponent = np.float32(-np.float32(np.asarray(lr_power).reshape(-1)[0]))

    var_flat = np.asarray(var).reshape(-1)
    accum_flat = np.asarray(accum).reshape(-1)
    linear_flat = np.asarray(linear).reshape(-1)
    grad_flat = np.asarray(grad).reshape(-1)

    var_out = np.empty(element_count, dtype=input_dtype)
    accum_out = np.empty(element_count, dtype=input_dtype)
    linear_out = np.empty(element_count, dtype=input_dtype)

    # Invalid/special floating-point inputs intentionally follow IEEE
    # propagation.  TTK compares the resulting Inf/NaN categories.
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        for begin in range(0, element_count, _CHUNK_ELEMENTS):
            end = min(begin + _CHUNK_ELEMENTS, element_count)

            var_fp32 = np.asarray(var_flat[begin:end], dtype=np.float32)
            accum_fp32 = np.asarray(accum_flat[begin:end], dtype=np.float32)
            linear_fp32 = np.asarray(linear_flat[begin:end], dtype=np.float32)
            grad_fp32 = np.asarray(grad_flat[begin:end], dtype=np.float32)

            grad_square = np.multiply(grad_fp32, grad_fp32, dtype=np.float32)
            accum_new = np.add(accum_fp32, grad_square, dtype=np.float32)
            abs_accum = np.abs(accum_fp32)
            abs_accum_new = np.abs(accum_new)
            power = _power_fp32(abs_accum, exponent)
            new_power = _power_fp32(abs_accum_new, exponent)
            delta_power = np.subtract(new_power, power, dtype=np.float32)

            # Generic powf values for two nearby accumulators can round to
            # either side of a one-ULP boundary.  Their direct subtraction is
            # then dominated by implementation-specific rounding and is
            # catastrophically amplified by var/lr.  For |r| <= 0.25 use a
            # seventh-order binomial difference.  Here r is formed from the
            # effective FP32 accumulator change so that an update rounded
            # away by accum + grad^2 also produces an exact zero delta.  The
            # omitted relative term is below 1e-5 over the supported exponent
            # range.  Keep the exact identity/sqrt paths intact.
            if exponent != np.float32(0.5) and exponent != np.float32(1.0):
                effective_delta = np.subtract(abs_accum_new, abs_accum, dtype=np.float32)
                ratio = np.divide(effective_delta, abs_accum, dtype=np.float32)
                stable_delta = np.multiply(power, ratio, dtype=np.float32)
                stable_delta = np.multiply(stable_delta, exponent, dtype=np.float32)

                c2 = np.float32(
                    np.float32(exponent - np.float32(1.0)) * np.float32(0.5)
                )
                c3 = np.float32(
                    np.float32(c2 * np.float32(exponent - np.float32(2.0))) / np.float32(3.0)
                )
                c4 = np.float32(
                    np.float32(c3 * np.float32(exponent - np.float32(3.0))) / np.float32(4.0)
                )
                c5 = np.float32(
                    np.float32(c4 * np.float32(exponent - np.float32(4.0))) / np.float32(5.0)
                )
                c6 = np.float32(
                    np.float32(c5 * np.float32(exponent - np.float32(5.0))) / np.float32(6.0)
                )
                c7 = np.float32(
                    np.float32(c6 * np.float32(exponent - np.float32(6.0))) / np.float32(7.0)
                )
                correction_factor = np.multiply(ratio, c7, dtype=np.float32)
                for coefficient in (c6, c5, c4, c3, c2):
                    correction_factor = np.add(
                        correction_factor, coefficient, dtype=np.float32
                    )
                    correction_factor = np.multiply(
                        correction_factor, ratio, dtype=np.float32
                    )
                stable_delta = np.add(
                    stable_delta,
                    np.multiply(stable_delta, correction_factor, dtype=np.float32),
                    dtype=np.float32,
                )
                use_stable_delta = np.isfinite(ratio) & (np.abs(ratio) <= np.float32(0.25))
                delta_power = np.where(use_stable_delta, stable_delta, delta_power)

            if multiply_linear_by_lr:
                grad_term = np.multiply(grad_fp32, lr_value, dtype=np.float32)
                delta_term = np.multiply(delta_power, var_fp32, dtype=np.float32)
                linear_new = np.add(
                    linear_fp32,
                    np.subtract(grad_term, delta_term, dtype=np.float32),
                    dtype=np.float32,
                )
                threshold = np.float32(l1_value * lr_value)
                numerator = np.subtract(
                    np.multiply(threshold, np.sign(linear_new), dtype=np.float32),
                    linear_new,
                    dtype=np.float32,
                )
                denominator = np.add(
                    new_power,
                    np.float32(np.float32(2.0) * l2_value * lr_value),
                    dtype=np.float32,
                )
            else:
                reciprocal_lr = np.float32(np.float32(1.0) / lr_value)
                delta_term = np.multiply(
                    np.multiply(delta_power, var_fp32, dtype=np.float32),
                    reciprocal_lr,
                    dtype=np.float32,
                )
                linear_new = np.add(
                    linear_fp32,
                    np.subtract(grad_fp32, delta_term, dtype=np.float32),
                    dtype=np.float32,
                )
                threshold = l1_value
                numerator = np.subtract(
                    np.multiply(l1_value, np.sign(linear_new), dtype=np.float32),
                    linear_new,
                    dtype=np.float32,
                )
                denominator = np.add(
                    np.multiply(new_power, reciprocal_lr, dtype=np.float32),
                    np.float32(np.float32(2.0) * l2_value),
                    dtype=np.float32,
                )

            candidate = np.divide(numerator, denominator, dtype=np.float32)
            var_new = np.where(np.abs(linear_new) > threshold, candidate, np.float32(0.0))

            var_out[begin:end] = var_new
            accum_out[begin:end] = accum_new
            linear_out[begin:end] = linear_new

    return [
        var_out.reshape(var_shape),
        accum_out.reshape(var_shape),
        linear_out.reshape(var_shape),
    ]
