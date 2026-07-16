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
weight_quant_batch_matmul_v2 ACLNN golden implementation.

V2/Nz 和 V3 拆分为两个 class，因为 V3 API 比 V2 多一个 innerPrecise 位置参数。
"""

import os
import sys
import numpy as np

_ASSETS_DIR = os.path.dirname(os.path.abspath(__file__))
_COMMON_DIR = os.path.join(_ASSETS_DIR, "../../../common/tests/st")

if _COMMON_DIR not in sys.path:
    sys.path.insert(0, _COMMON_DIR)
if _ASSETS_DIR not in sys.path:
    sys.path.insert(0, _ASSETS_DIR)

from matmul_golden_util import (  # noqa: E402
    torch_to_numpy,
    torch_dtype_to_str,
    np_mx_scale,
    sanitize_e8m0_scale,
    detect_transpose_from_strides,
    nz_2d_to_nd,
    unpack_int32_to_int4,
    unpack_float_to_fp4,
)

from wqbmmv2_kernel_golden import wqbmm_kernel_compute  # noqa: E402


def _common_golden(
    x,
    weight,
    antiquantScale,
    antiquantOffsetOptional,
    quantScaleOptional,
    quantOffsetOptional,
    biasOptional,
    antiquantGroupSize,
    y,
    kwargs,
):
    """V2/V3/Nz 公共 golden 逻辑：torch输入转换 → 调用kernel计算 → 返回结果。"""
    if antiquantGroupSize is None:
        antiquantGroupSize = kwargs.get("antiquant_group_size", 0)

    transpose_x = kwargs.get("transpose_x", False) or kwargs.get("transposeX", False)
    transpose_weight = kwargs.get("transpose_weight", False) or kwargs.get(
        "transposeWeight", False
    )
    if not transpose_weight:
        transpose_weight = detect_transpose_from_strides(weight)
    if not transpose_x:
        transpose_x = detect_transpose_from_strides(x)

    tensor_formats = kwargs.get("tensor_formats", None)
    if tensor_formats and len(tensor_formats) >= 7:
        input_formats = tuple(tensor_formats[:7])
    else:
        input_formats = ("ND",) * 7

    np_args = [
        torch_to_numpy(t)
        for t in (
            x,
            weight,
            antiquantScale,
            antiquantOffsetOptional,
            quantScaleOptional,
            quantOffsetOptional,
            biasOptional,
        )
    ]

    tensor_dtypes = kwargs.get("tensor_dtypes", None)
    weight_dtype_str = (
        tensor_dtypes[1] if tensor_dtypes and len(tensor_dtypes) > 1 else None
    )

    _preprocess_nz_weight(np_args, input_formats, weight_dtype_str)
    _preprocess_scale_dtype(np_args, tensor_dtypes, kwargs)
    _unpack_packed_weight(np_args, weight_dtype_str, transpose_weight)

    input_ori_shapes_out = tuple(a.shape if a is not None else None for a in np_args)
    out_dtype_str = torch_dtype_to_str(y.dtype)

    result = wqbmm_kernel_compute(
        *np_args,
        antiquant_group_size=antiquantGroupSize,
        transpose_x=transpose_x,
        transpose_weight=False,
        output_dtypes=[out_dtype_str],
        input_formats=input_formats,
        input_ori_shapes=input_ori_shapes_out,
        **kwargs,
    )
    return result[0]


def _preprocess_nz_weight(np_args, input_formats, weight_dtype_str):
    weight_format = input_formats[1] if len(input_formats) > 1 else "ND"
    if (
        weight_format == "FRACTAL_NZ"
        and np_args[1] is not None
        and np_args[1].ndim == 2
    ):
        np_args[1] = nz_2d_to_nd(np_args[1], weight_dtype_str)


def _preprocess_scale_dtype(np_args, tensor_dtypes, kwargs):
    scale_dtype_str = (
        tensor_dtypes[2] if tensor_dtypes and len(tensor_dtypes) > 2 else None
    )
    if scale_dtype_str == "float8_e8m0" and np_args[2] is not None:
        np_args[2] = np_args[2].astype(np_mx_scale)
        np_args[2] = sanitize_e8m0_scale(
            np_args[2],
            2,
            kwargs.get("input_ranges", None),
            kwargs.get("testcase_name", "unknown"),
        )


def _unpack_packed_weight(np_args, weight_dtype_str, transpose_weight):
    if np_args[1] is None:
        return
    if weight_dtype_str == "int32":
        if transpose_weight:
            np_args[1] = np.ascontiguousarray(np_args[1].T)
        np_args[1] = unpack_int32_to_int4(np_args[1], axis=-1)
        if transpose_weight:
            np_args[1] = np.swapaxes(np_args[1], -2, -1)
    elif weight_dtype_str in ("float32", "float64"):
        if transpose_weight:
            np_args[1] = np.ascontiguousarray(np_args[1].T)
        np_args[1] = unpack_float_to_fp4(np_args[1].astype(np.float32), axis=-1)
        if transpose_weight:
            np_args[1] = np.swapaxes(np_args[1], -2, -1)


class AclnnWeightQuantBatchMatmulV2TestSpec:
    """ACLNN golden for V2/Nz: antiquantGroupSize 后直接是 y。"""

    @staticmethod
    def golden(
        x,
        weight,
        antiquantScale,
        antiquantOffsetOptional,
        quantScaleOptional,
        quantOffsetOptional,
        biasOptional,
        antiquantGroupSize=None,
        y=None,
        **kwargs,
    ):
        return _common_golden(
            x,
            weight,
            antiquantScale,
            antiquantOffsetOptional,
            quantScaleOptional,
            quantOffsetOptional,
            biasOptional,
            antiquantGroupSize,
            y,
            kwargs,
        )


class AclnnWeightQuantBatchMatmulV3TestSpec:
    """ACLNN golden for V3: antiquantGroupSize 后是 innerPrecise，再是 y。"""

    @staticmethod
    def golden(
        x,
        weight,
        antiquantScale,
        antiquantOffsetOptional,
        quantScaleOptional,
        quantOffsetOptional,
        biasOptional,
        antiquantGroupSize=None,
        innerPrecise=None,
        y=None,
        **kwargs,
    ):
        return _common_golden(
            x,
            weight,
            antiquantScale,
            antiquantOffsetOptional,
            quantScaleOptional,
            quantOffsetOptional,
            biasOptional,
            antiquantGroupSize,
            y,
            kwargs,
        )


__spec__ = {
    "aclnnWeightQuantBatchMatmulV2": "AclnnWeightQuantBatchMatmulV2TestSpec",
    "aclnnWeightQuantBatchMatmulV3": "AclnnWeightQuantBatchMatmulV3TestSpec",
    "aclnnWeightQuantBatchMatmulNz": "AclnnWeightQuantBatchMatmulV2TestSpec",
}
