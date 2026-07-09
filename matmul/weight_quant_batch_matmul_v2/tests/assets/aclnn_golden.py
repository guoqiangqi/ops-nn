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

# Import common utilities
sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../common/tests/st"
    ),
)
from matmul_golden_util import (
    torch_to_numpy,
    numpy_to_torch,
    torch_dtype_to_str,
    _get_torch_dtype_map,
)

# Import kernel compute
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kernel_golden import wqbmm_kernel_compute


class AclnnWeightQuantBatchMatmulTestSpec:
    """ACLNN golden for V2/V3/Nz: torch输入转换 → 调用kernel计算 → torch输出转换。

    V2/Nz 不传 innerPrecise，V3 传 innerPrecise，统一为可选参数。
    """

    @staticmethod
    def golden(
        x,
        weight,
        antiquantScale,
        antiquantOffsetOptional=None,
        quantScaleOptional=None,
        quantOffsetOptional=None,
        biasOptional=None,
        antiquantGroupSize=0,
        innerPrecise=0,
        y=None,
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
        input_ori_shapes = tuple(a.shape if a is not None else None for a in np_args)
        out_dtype_str = (
            torch_dtype_to_str(y.dtype)
            if y is not None
            else torch_dtype_to_str(x.dtype)
        )
        result = wqbmm_kernel_compute(
            *np_args,
            antiquant_group_size=antiquantGroupSize,
            output_dtypes=[out_dtype_str],
            input_formats=("ND",) * 7,
            input_ori_shapes=input_ori_shapes,
            inner_precise=innerPrecise,
            **kwargs,
        )
        return numpy_to_torch(result[0], _get_torch_dtype_map().get(out_dtype_str))


__spec__ = {
    "aclnnWeightQuantBatchMatmulV2": AclnnWeightQuantBatchMatmulTestSpec,
    "aclnnWeightQuantBatchMatmulV3": AclnnWeightQuantBatchMatmulTestSpec,
    "aclnnWeightQuantBatchMatmulNz": AclnnWeightQuantBatchMatmulTestSpec,
}
