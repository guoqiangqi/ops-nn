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
"""CPU reference adapter for the cann_ops_nn Torch extension.

Output dtype uses the ACL enum (1/27/34), unlike the torch_npu API.
Native FP8/MXFP8 and HIFP8 carriers reuse the existing operator goldens.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import tqbmm_aclnn_golden as _aclnn
import tqbmm_e2e_golden as _e2e
import matmul_golden_util as _util


_ACL_OUTPUT_DTYPES = {1: "float16", 27: "bfloat16", 34: "hifloat8"}


def _normalize_override(code):
    if code is None:
        return None
    return code + 256 if code < 256 else code


class CannOpsNnTransposeQuantBatchMatMulTestSpec:
    compare = _aclnn.AclnnTransposeQuantBatchMatMulTestSpec.compare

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
        x1_scale_dtype=None,
        x2_scale_dtype=None,
        **kwargs,
    ):
        out_dtype = _ACL_OUTPUT_DTYPES.get(dtype)
        if out_dtype is None:
            raise NotImplementedError(f"Unsupported ACL output dtype: {dtype}")
        if x1_scale_dtype is not None or x2_scale_dtype is not None:
            raise NotImplementedError("Scale dtype overrides are not supported by this golden")

        # The extension accepts raw ACL codes as well as ACL+256 overrides.
        overrides = [_normalize_override(x1_dtype), _normalize_override(x2_dtype)]
        x1 = _e2e._apply_npu_dtype_view(x1, overrides[0], "x1_dtype")
        x2 = _e2e._apply_npu_dtype_view(x2, overrides[1], "x2_dtype")
        kwargs["output_dtypes"] = [out_dtype]
        return _aclnn.AclnnTransposeQuantBatchMatMulTestSpec.golden(
            x1,
            x2,
            bias=bias,
            x1Scale=x1_scale,
            x2Scale=x2_scale,
            dtype=dtype,
            groupSize=_util.pack_group_sizes(group_sizes),
            permX1=perm_x1,
            permX2=perm_x2,
            permY=perm_y,
            batchSplitFactor=batch_split_factor,
            **kwargs,
        )


__spec__ = {
    "cann_ops_nn.transpose_quant_batch_mat_mul": "CannOpsNnTransposeQuantBatchMatMulTestSpec",
    "torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul": "CannOpsNnTransposeQuantBatchMatMulTestSpec",
}
