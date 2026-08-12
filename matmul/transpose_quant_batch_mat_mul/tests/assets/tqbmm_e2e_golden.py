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
"""E2E-level golden for TransposeQuantBatchMatMul.

Delegates core computation to ``tqbmm_aclnn_golden``.
Handles torch API parameter name mapping (perm_x1 -> permX1, group_sizes -> groupSize, etc.)
and group_sizes list -> packed int64 conversion.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)

import matmul_golden_util as _util
import matmul_quant_util as _quant
import tqbmm_aclnn_golden as _aclnn


_TORCH_DTYPE_TO_INT = {
    "float16": 1,
    "bfloat16": 27,
    "hifloat8": 34,
}

_TORCH_SCALAR_TO_ACL_DTYPE = {
    5: 1,  # ScalarType::Half -> DT_FLOAT16
    15: 27,  # ScalarType::BFloat16 -> DT_BFLOAT16
}


def _group_sizes_to_packed(group_sizes):
    """Convert group_sizes list [M, N, K] to packed int64 (M<<32 | N<<16 | K).

    Matches op_plugin's check_and_get_group_size logic.
    """
    if group_sizes is None:
        return 0
    if isinstance(group_sizes, (int, np.integer)):
        return int(group_sizes)
    if len(group_sizes) == 0:
        return 0
    group_m = int(group_sizes[0])
    group_n = int(group_sizes[1])
    group_k = int(group_sizes[2])
    return (group_m << 32) | (group_n << 16) | group_k


class TorchNpuNpuTransposeQuantBatchmatmulTestSpec:
    @staticmethod
    def customize_inputs(
        x1,
        x2,
        dtype,
        *,
        bias=None,
        x1_scale=None,
        x2_scale=None,
        group_sizes=None,
        perm_x1=None,
        perm_x2=None,
        perm_y=None,
        batch_split_factor=1,
        x1_dtype=None,
        x2_dtype=None,
        **kwargs,
    ):
        import torch

        for scale in (x1_scale, x2_scale):
            if (
                scale is not None
                and hasattr(scale, "dtype")
                and scale.dtype in (torch.int64, torch.int32)
            ):
                fp32_scale = (
                    np.random.RandomState(42)
                    .uniform(-5, 5, scale.shape)
                    .astype(np.float32)
                )
                new_scale = _quant.pack_u64_scale(fp32_scale).astype(np.int64)
                _util.write_back(scale, new_scale)

    @staticmethod
    def golden(
        x1,
        x2,
        dtype,
        *,
        bias=None,
        x1_scale=None,
        x2_scale=None,
        group_sizes=None,
        perm_x1=None,
        perm_x2=None,
        perm_y=None,
        batch_split_factor=1,
        x1_dtype=None,
        x2_dtype=None,
        **kwargs,
    ):
        if isinstance(dtype, (int, np.integer)):
            dtype_int = int(dtype)
            # torch API passes ScalarType enum, convert to aclDataType for kernel golden
            dtype_int = _TORCH_SCALAR_TO_ACL_DTYPE.get(dtype_int, dtype_int)
        else:
            dtype_str = str(dtype).replace("torch.", "").strip("'")
            dtype_int = _TORCH_DTYPE_TO_INT.get(dtype_str, 1)

        group_size_packed = _group_sizes_to_packed(group_sizes)

        perm_x1_val = list(perm_x1) if perm_x1 is not None else [1, 0, 2]
        perm_x2_val = list(perm_x2) if perm_x2 is not None else [0, 1, 2]
        perm_y_val = list(perm_y) if perm_y is not None else [1, 0, 2]

        return _aclnn.AclnnTransposeQuantBatchMatMulTestSpec.golden(
            x1,
            x2,
            bias=bias,
            x1Scale=x1_scale,
            x2Scale=x2_scale,
            dtype=dtype_int,
            groupSize=group_size_packed,
            permX1=perm_x1_val,
            permX2=perm_x2_val,
            permY=perm_y_val,
            batchSplitFactor=batch_split_factor
            if batch_split_factor is not None
            else 1,
            **kwargs,
        )


__spec__ = {
    "torch_npu.npu_transpose_quant_batchmatmul": "TorchNpuNpuTransposeQuantBatchmatmulTestSpec",
}
