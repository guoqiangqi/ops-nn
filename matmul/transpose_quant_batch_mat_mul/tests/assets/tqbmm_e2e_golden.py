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

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

import tqbmm_aclnn_golden as _aclnn
import matmul_golden_util as _util


_ACL_OUTPUT_DTYPES = {1: "float16", 27: "bfloat16", 34: "hifloat8"}
_ACL_CARRIER_DTYPES = {
    290: _util.np_hif8,
    291: _util.np_fp8_e5m2,
    292: _util.np_fp8_e4m3,
}


def _normalize_override(code):
    if code is None:
        return None
    return code + 256 if code < 256 else code


def _view_acl_carrier(tensor, code, arg_name):
    if tensor is None or code is None:
        return tensor
    np_dtype = _ACL_CARRIER_DTYPES.get(_normalize_override(code))
    if np_dtype is None:
        raise NotImplementedError(f"Unsupported {arg_name} ACL dtype override: {code}")
    carrier = tensor if isinstance(tensor, np.ndarray) else _util.torch_to_numpy(tensor)
    if carrier.dtype != np.uint8:
        raise ValueError(f"{arg_name} requires a uint8 carrier, got {carrier.dtype}")
    return np.ascontiguousarray(carrier).view(np_dtype)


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
        x1 = _view_acl_carrier(x1, x1_dtype, "x1_dtype")
        x2 = _view_acl_carrier(x2, x2_dtype, "x2_dtype")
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
}
