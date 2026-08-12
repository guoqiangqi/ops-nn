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
"""Kernel-level golden for TransposeQuantBatchMatMul.

op: transpose_quant_batch_mat_mul
formula:
  - FP8/MXFP8: y = perm_y((perm_x1(x1) @ perm_x2(x2)) * x2_scale * x1_scale)
  - HIFP8:     y = perm_y((perm_x1(x1) @ perm_x2(x2)) * x2_scale)

Three quantization modes:
  - FP8 (K-C): x1/x2 float8, scales float32 1-D
  - MXFP8:     x1/x2 float8_e4m3fn, scales e8m0 4-D, group_size_k=32
  - HIFP8:     x1/x2 hifloat8, x2_scale uint64 (via SetQuantVector)
"""

import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)
import matmul_golden_util as _util
import matmul_quant_util as _quant


def _is_mxfp8_mode(x1_scale, x2_scale):
    if x1_scale is None or x2_scale is None:
        return False
    return x1_scale.dtype == _util.np_mx_scale and x2_scale.dtype == _util.np_mx_scale


def _kc_matmul(x1, x2, x1_scale, x2_scale, is_hifp8_mode):
    mm_out = np.matmul(x1, x2)

    if is_hifp8_mode:
        if x2_scale is not None:
            if x2_scale.dtype in (np.int64, np.uint64):
                x2_scale = _quant.u64_to_deq_scale(x2_scale)
            mm_out = mm_out * x2_scale.astype(np.float32).reshape(1, 1, -1)
    else:
        if x2_scale is not None:
            mm_out = mm_out * x2_scale.astype(np.float32).reshape(1, 1, -1)
        if x1_scale is not None:
            mm_out = mm_out * x1_scale.astype(np.float32).reshape(1, -1, 1)

    return mm_out


def _mxfp8_matmul(x1, x2, x1_scale, x2_scale):
    """MXFP8 matmul: pre-multiply e8m0 scales to inputs, then matmul.

    x1: (B, M, K) after perm_x1 transpose
    x2: (B, K, N) after perm_x2 transpose
    x1_scale: (M, B, K/64, 2) -> reshape to (M, B, K/32) -> transpose to (B, M, K/32)
    x2_scale: (B, K/64, N, 2) -> transpose to (B, N, K/64, 2) -> reshape to (B, N, K/32) -> transpose to (B, K/32, N)
    """
    B, M, K = x1.shape
    N = x2.shape[2]
    group_size_k = 32
    num_groups = K // group_size_k

    x1_scale_f = x1_scale.astype(np.float32)
    x2_scale_f = x2_scale.astype(np.float32)

    x1_scale_flat = x1_scale_f.reshape(M, B, num_groups)
    x1_scale_flat = np.transpose(x1_scale_flat, (1, 0, 2))

    x2_scale_flat = np.transpose(x2_scale_f, (0, 2, 1, 3)).reshape(B, N, num_groups)
    x2_scale_flat = np.transpose(x2_scale_flat, (0, 2, 1))

    x1_scale_broadcast = np.repeat(x1_scale_flat, group_size_k, axis=-1)
    x2_scale_broadcast = np.repeat(x2_scale_flat, group_size_k, axis=-2)

    x1_dequant = x1 * x1_scale_broadcast
    x2_dequant = x2 * x2_scale_broadcast

    out = np.matmul(x1_dequant, x2_dequant)

    return out


def _kernel_compute(
    x1,
    x2,
    bias=None,
    x1_scale=None,
    x2_scale=None,
    *,
    dtype=1,
    group_size=0,
    perm_x1=(1, 0, 2),
    perm_x2=(0, 1, 2),
    perm_y=(1, 0, 2),
    batch_split_factor=1,
    **kwargs,
):
    """Core transpose_quant_batch_mat_mul numpy simulation. x1 and x2 are already in ND format."""
    is_hifp8_mode = x1.dtype == _util.np_hif8 and x2.dtype == _util.np_hif8

    x1_f32 = x1.astype(np.float32)
    x2_f32 = x2.astype(np.float32)

    x1_t = np.transpose(x1_f32, axes=list(perm_x1))

    if tuple(perm_x2) == (0, 2, 1):
        x2_t = np.swapaxes(x2_f32, -2, -1)
        if x2_scale is not None and x2_scale.ndim == 4:
            x2_scale = np.transpose(x2_scale, (0, 2, 1, 3))
    else:
        x2_t = x2_f32

    is_mx = _is_mxfp8_mode(x1_scale, x2_scale)

    if is_mx:
        mm_out = _mxfp8_matmul(x1_t, x2_t, x1_scale, x2_scale)
    else:
        mm_out = _kc_matmul(x1_t, x2_t, x1_scale, x2_scale, is_hifp8_mode)

    mm_out = np.transpose(mm_out, axes=list(perm_y))

    output_dtypes = kwargs.get("output_dtypes", None)
    if output_dtypes is not None:
        mm_out = _util.to_dtype(mm_out, output_dtypes[0])
    else:
        mm_out = _util.to_dtype(mm_out, dtype)

    return [mm_out]


class TransposeQuantBatchMatMulTestSpec:
    @staticmethod
    def golden(
        x1,
        x2,
        bias=None,
        x1_scale=None,
        x2_scale=None,
        *,
        dtype=1,
        group_size=0,
        perm_x1=(1, 0, 2),
        perm_x2=(0, 1, 2),
        perm_y=(1, 0, 2),
        batch_split_factor=1,
        **kwargs,
    ):
        """Kernel golden: NZ->ND conversion + core computation."""
        input_formats = kwargs.get("input_formats", ())
        input_ori_shapes = kwargs.get("input_ori_shapes", ())

        if len(input_formats) > 1 and input_formats[1] == "FRACTAL_NZ":
            ori_shape = input_ori_shapes[1] if len(input_ori_shapes) > 1 else None
            if ori_shape is not None and tuple(x2.shape) != tuple(ori_shape):
                x2 = _util.nz_to_nd(x2, ori_shape)

        return _kernel_compute(
            x1,
            x2,
            bias,
            x1_scale,
            x2_scale,
            dtype=dtype,
            group_size=group_size,
            perm_x1=perm_x1,
            perm_x2=perm_x2,
            perm_y=perm_y,
            batch_split_factor=batch_split_factor,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        bias=None,
        x1_scale=None,
        x2_scale=None,
        *,
        dtype=1,
        group_size=0,
        perm_x1=(1, 0, 2),
        perm_x2=(0, 1, 2),
        perm_y=(1, 0, 2),
        batch_split_factor=1,
        **kwargs,
    ):
        """Input preprocessing: e8m0 sanitization + uint64 scale generation."""
        if x1_scale is not None:
            x1_scale = _quant.sanitize_e8m0_scale(
                x1_scale, 0, kwargs.get("input_ranges"), kwargs.get("testcase_name", "")
            )
        if x2_scale is not None:
            x2_scale = _quant.sanitize_e8m0_scale(
                x2_scale, 1, kwargs.get("input_ranges"), kwargs.get("testcase_name", "")
            )

        if x2_scale is not None and x2_scale.dtype in (np.int64, np.uint64):
            fp32_scale = (
                np.random.RandomState(42)
                .uniform(-5, 5, x2_scale.shape)
                .astype(np.float32)
            )
            x2_scale = _quant.pack_u64_scale(fp32_scale).astype(x2_scale.dtype)

        if x1_scale is not None and x1_scale.dtype in (np.int64, np.uint64):
            fp32_scale = (
                np.random.RandomState(42)
                .uniform(-5, 5, x1_scale.shape)
                .astype(np.float32)
            )
            x1_scale = _quant.pack_u64_scale(fp32_scale).astype(x1_scale.dtype)

        return x1, x2, bias, x1_scale, x2_scale


__spec__ = {
    "transpose_quant_batch_mat_mul": "TransposeQuantBatchMatMulTestSpec",
}
