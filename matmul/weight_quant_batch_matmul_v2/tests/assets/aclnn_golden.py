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

This module contains V2 ACLNN TestSpec class.
"""

import os
import sys
import numpy as np

# Import common utilities
sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../common/tests/st"
    ),
)
from matmul_golden_util import (
    torch_to_numpy,
    torch_dtype_to_str,
)

# Import kernel compute
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kernel_golden import wqbmm_kernel_compute


def unpack_int32_to_int4(weight_int32):
    """将 INT32 (INT4Pack) 解包为 INT4，每个 int32 包含 8 个 int4 值。

    INT4Pack 格式：每个 int32 存储 8 个 4-bit 有符号整数（-8 到 7）
    解包后最后一维从 n/8 扩展为 n。
    """
    if weight_int32 is None:
        return None

    # 获取原始 shape
    orig_shape = weight_int32.shape
    if len(orig_shape) < 2:
        return weight_int32

    # 最后一维是打包维度，需要解包为 8 倍
    n_packed = orig_shape[-1]
    n_unpacked = n_packed * 8

    # 展平前面的维度，只处理最后一维
    flat_shape = (-1, n_packed)
    weight_flat = weight_int32.reshape(flat_shape)

    # 解包每个 int32 为 8 个 int4
    # 每个 int4 占 4 bits，从低位到高位依次提取
    result = np.zeros((weight_flat.shape[0], n_unpacked), dtype=np.int8)
    for i in range(8):
        # 提取第 i 个 int4（从低位开始）
        shift = i * 4
        mask = 0xF
        int4_val = (weight_flat >> shift) & mask
        # 转换为有符号 int4（-8 到 7）
        int4_val = np.where(int4_val >= 8, int4_val - 16, int4_val)
        result[:, i::8] = int4_val

    # 恢复原始维度（最后一维扩展为 8 倍）
    new_shape = list(orig_shape)
    new_shape[-1] = n_unpacked
    return result.reshape(new_shape)


class AclnnWeightQuantBatchMatmulTestSpec:
    """ACLNN golden for V2/V3/Nz: torch输入转换 → 调用kernel计算 → torch输出转换。

    V2/Nz 不传 innerPrecise，V3 传 innerPrecise，统一为可选参数。
    """

    @staticmethod
    def golden(
        x,
        weight,
        antiquantScale,
        antiquantOffsetOptional,
        quantScaleOptional,
        quantOffsetOptional,
        biasOptional,
        antiquantGroupSize,
        y,
        **kwargs,
    ):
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

        # INT32 weight 解包：ACLNN API 使用 INT4Pack (int32, n/8)，需要解包为 int4 (n)
        # 解包后 weight shape 与 scale/offset/bias 的 n 维度一致
        if np_args[1] is not None and np_args[1].dtype == np.int32:
            np_args[1] = unpack_int32_to_int4(np_args[1])

        input_ori_shapes = tuple(a.shape if a is not None else None for a in np_args)
        out_dtype_str = torch_dtype_to_str(y.dtype)

        tensor_formats = kwargs.get("tensor_formats", None)
        if tensor_formats and len(tensor_formats) >= 7:
            input_formats = tuple(tensor_formats[:7])
        else:
            input_formats = ("ND",) * 7

        result = wqbmm_kernel_compute(
            *np_args,
            antiquant_group_size=antiquantGroupSize,
            transpose_x=False,
            transpose_weight=False,
            output_dtypes=[out_dtype_str],
            input_formats=input_formats,
            input_ori_shapes=input_ori_shapes,
            **kwargs,
        )
        return result[0]


__spec__ = {
    "aclnnWeightQuantBatchMatmulV2": AclnnWeightQuantBatchMatmulTestSpec,
    "aclnnWeightQuantBatchMatmulV3": AclnnWeightQuantBatchMatmulTestSpec,
    "aclnnWeightQuantBatchMatmulNz": AclnnWeightQuantBatchMatmulTestSpec,
}
