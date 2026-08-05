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
"""Kernel-level golden for MatMulV3.

op: mat_mul_v3   formula: y = x1 @ x2 (+ bias)
"""

import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)
import matmul_golden_util as _util

_AIC_NUM_ARCH35 = 24


def _get_streamk_k_split(M, N, K, dtype_size, aic_num=_AIC_NUM_ARCH35):
    """判断是否触发 streamK SK 模式，返回 (k_cnt, single_core_k) 或 None。

    对齐 CheckStreamKSKTilingDav3510 + DoOpTiling SK 分支。
    """
    k_threshold = max(8192, aic_num * 256) // dtype_size
    if ((K + 255) // 256 * 256) < k_threshold:
        return None

    align_value = 256 if dtype_size != 4 else 32
    m_cnt = (M + align_value - 1) // align_value
    n_cnt = (N + align_value - 1) // align_value
    if m_cnt * n_cnt > aic_num // 2:
        return None

    if aic_num // 3 < m_cnt < aic_num // 2:
        m_cnt = aic_num // 2
    if aic_num // 3 < n_cnt < aic_num // 2:
        n_cnt = aic_num // 2

    total_mn_cnt = m_cnt * n_cnt
    k_cnt = aic_num // total_mn_cnt
    single_core_k = (K + k_cnt - 1) // k_cnt
    return k_cnt, single_core_k


def _kernel_compute(
    x1, x2, bias=None, *, transpose_x1=False, transpose_x2=False, opImplMode=0, **kwargs
):
    """Core mat_mul_v3 numpy simulation."""
    x1_dtype = x1.dtype

    if opImplMode == 64 and x1_dtype == np.float32:
        x1 = _util.hf32_truncate_np(x1)
        x2 = _util.hf32_truncate_np(x2)

    if x1_dtype in (np.float16, _util.np_bfloat16):
        x1 = x1.astype(np.float32)
        x2 = x2.astype(np.float32)
        bias_comp_dtype = np.float32
    else:
        x1 = x1.astype(np.float64)
        x2 = x2.astype(np.float64)
        bias_comp_dtype = np.float64

    if transpose_x1:
        x1 = np.swapaxes(x1, -2, -1)
    if transpose_x2:
        x2 = np.swapaxes(x2, -2, -1)

    M = x1.shape[-2]
    K_dim = x1.shape[-1]
    N = x2.shape[-1]
    dtype_size = 2 if x1_dtype in (np.float16, _util.np_bfloat16) else 4

    sk_split = _get_streamk_k_split(M, N, K_dim, dtype_size)

    if sk_split is not None:
        k_cnt, single_core_k = sk_split
        out = None
        for i in range(k_cnt):
            k_start = i * single_core_k
            k_end = min(k_start + single_core_k, K_dim)
            if k_start >= K_dim:
                break
            chunk = np.matmul(x1[..., :, k_start:k_end], x2[..., k_start:k_end, :])
            if i == 0 and bias is not None:
                chunk = chunk + bias.astype(bias_comp_dtype)
            out = chunk if out is None else out + chunk
        if out is None:
            out = np.zeros((*x1.shape[:-2], M, N), dtype=bias_comp_dtype)
    else:
        out = np.matmul(x1, x2)
        if bias is not None:
            bias = bias.astype(bias_comp_dtype)
            out = out + bias

    output_dtypes = kwargs.get("output_dtypes", None)
    if output_dtypes is not None:
        out = _util.cast_output_dtype(out, output_dtypes[0])

    return [out]


class MatMulV3TestSpec:
    @staticmethod
    def golden(
        x1,
        x2,
        bias=None,
        offset_w=None,
        *,
        transpose_x1=False,
        transpose_x2=False,
        offset_x=0,
        opImplMode=0,
        **kwargs,
    ):
        """Kernel golden: NZ→ND conversion + core matmul computation."""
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
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            opImplMode=opImplMode,
            **kwargs,
        )


__spec__ = {
    "mat_mul_v3": "MatMulV3TestSpec",
}
