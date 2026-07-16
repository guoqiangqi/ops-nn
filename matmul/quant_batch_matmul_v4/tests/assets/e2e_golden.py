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
quant_batch_matmul_v4 E2E golden implementation.

This module contains V4 E2E TestSpec class.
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

# Import ACLNN compute
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aclnn_golden import _aclnn_qbmm_compute


class QuantBatchMatmulV4TorchApiTestSpec:
    @staticmethod
    def golden(
        x1,
        x2,
        bias=None,
        x1_scale=None,
        x2_scale=None,
        y_scale=None,
        x1_offset=None,
        x2_offset=None,
        y_offset=None,
        transpose_x1=False,
        transpose_x2=False,
        group_size=0,
        **kwargs,
    ):
        """E2E golden for torch_npu.npu_quant_batch_matmul: torch输入转换 → 全模式计算 → torch输出转换。

        覆盖 V3 + V4 全部路径，根据输入参数自动判断量化模式。
        """
        np_args = [
            torch_to_numpy(t)
            for t in (
                x1,
                x2,
                x1_scale,
                x2_scale,
                y_scale,
                x1_offset,
                x2_offset,
                y_offset,
                bias,
            )
        ]
        np_x1, np_x2, np_x1s, np_x2s, np_ys = np_args[:5]
        np_x1off, np_x2off, np_yoff, np_bias = np_args[5:]

        out_dtype_str = torch_dtype_to_str(x1.dtype)

        result = _aclnn_qbmm_compute(
            np_x1,
            np_x2,
            np_x1s,
            np_x2s,
            np_ys,
            np_x1off,
            np_x2off,
            np_yoff,
            np_bias,
            transpose_x1,
            transpose_x2,
            group_size,
            out_dtype_str,
            **kwargs,
        )

        return numpy_to_torch(result, _get_torch_dtype_map().get(out_dtype_str))


__spec__ = {
    "torch_npu.npu_quant_batch_matmul": QuantBatchMatmulV4TorchApiTestSpec,
}
