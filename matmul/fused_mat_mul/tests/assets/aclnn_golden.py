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
"""ACLNN-level golden for FusedMatMul.

C: (x1, x2, bias, x3, fusedOpType, cubeMathType, y)
bias/x3 may be None.  fusedOpType is a str.  y is the output tensor.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden_util import torch_fused_matmul_core


class AclnnFusedMatmulTestSpec:
    @staticmethod
    def golden(
        x1, x2, bias=None, x3=None, fusedOpType="", cubeMathType=0, y=None, **kwargs
    ):
        """aclnnFusedMatmul: y = FUSED_OP(x1 @ x2 + bias, x3)."""
        out_dtype = y.dtype if y is not None else x1.dtype
        return torch_fused_matmul_core(
            x1,
            x2,
            bias,
            x3,
            fused_op_type=fusedOpType,
            out_dtype=out_dtype,
            cube_math_type=cubeMathType,
        )


__spec__ = {
    "aclnnFusedMatmul": "AclnnFusedMatmulTestSpec",
}
