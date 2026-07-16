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
weight_quant_batch_matmul_v2 E2E golden implementation.

This module contains V2 E2E TestSpec class.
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
    unpack_int32_to_int4,
)

from wqbmmv2_kernel_golden import wqbmm_kernel_compute  # noqa: E402


class WeightQuantBatchMatmulV2TorchApiTestSpec:
    @staticmethod
    def golden(
        x,
        weight,
        antiquant_scale,
        antiquant_offset=None,
        quant_scale=None,
        quant_offset=None,
        bias=None,
        antiquant_group_size=0,
        inner_precise=0,
        weight_dtype=None,
        **kwargs,
    ):
        """E2E golden: torch输入转换 → 调用kernel计算 → torch输出转换。"""
        np_args = [
            torch_to_numpy(t)
            for t in (
                x,
                weight,
                antiquant_scale,
                antiquant_offset,
                quant_scale,
                quant_offset,
                bias,
            )
        ]

        # INT32 weight 解包：ACLNN API 使用 INT4Pack (int32, n/8)，需要解包为 int4 (n)
        # 解包后 weight shape 与 scale/offset/bias 的 n 维度一致
        if np_args[1] is not None and np_args[1].dtype == np.int32:
            np_args[1] = unpack_int32_to_int4(np_args[1])

        input_ori_shapes = tuple(a.shape if a is not None else None for a in np_args)
        out_dtype_str = torch_dtype_to_str(x.dtype)

        tensor_formats = kwargs.get("tensor_formats", None)
        if tensor_formats and len(tensor_formats) >= 7:
            input_formats = tuple(tensor_formats[:7])
        else:
            input_formats = ("ND",) * 7

        result = wqbmm_kernel_compute(
            *np_args,
            antiquant_group_size=antiquant_group_size,
            transpose_x=False,
            transpose_weight=False,
            output_dtypes=[out_dtype_str],
            input_formats=input_formats,
            input_ori_shapes=input_ori_shapes,
            inner_precise=inner_precise,
            **kwargs,
        )
        return result[0]


__spec__ = {
    "torch_npu.npu_weight_quant_batchmatmul": "WeightQuantBatchMatmulV2TorchApiTestSpec",
}
