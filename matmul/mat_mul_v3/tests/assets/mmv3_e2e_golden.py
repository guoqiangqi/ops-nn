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
"""E2E golden specs: torch API tests delegate to the aclnn golden implementations."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)

import matmul_golden_util as _util
import mmv3_aclnn_golden as _aclnn


def _matmul_sigmoid(input, other):
    """Unfused NPU baseline used to compare with FusedMatMul sigmoid."""
    return torch.sigmoid(torch.matmul(input, other))


def _addmm_sigmoid(input, mat1, mat2, *, beta=1.0, alpha=1.0):
    """Bias baseline: Addmm followed by an independent Sigmoid kernel."""
    matmul_out = torch.addmm(input, mat1, mat2, beta=beta, alpha=alpha)
    return torch.sigmoid(matmul_out)


def _addmm_sigmoid_out(input, mat1, mat2, *, beta=1.0, alpha=1.0, out):
    """Out overload writing the final Sigmoid result to the supplied tensor."""
    matmul_out = torch.addmm(input, mat1, mat2, beta=beta, alpha=alpha, out=out)
    return torch.sigmoid(matmul_out, out=out)


# TTK resolves E2E APIs from their torch.ops schemas.  These Composite ops are
# deliberately implemented as two eager operators, so their NPU duration is the
# unfused MatMul/Addmm -> Sigmoid baseline rather than another fused kernel.
_ST_LIBRARY = torch.library.Library("matmul_st", "DEF")
_ST_LIBRARY.define("matmul_sigmoid(Tensor input, Tensor other) -> Tensor")
_ST_LIBRARY.define(
    "addmm_sigmoid(Tensor input, Tensor mat1, Tensor mat2, *, "
    "Scalar beta=1, Scalar alpha=1) -> Tensor"
)
_ST_LIBRARY.define(
    "addmm_sigmoid.out(Tensor input, Tensor mat1, Tensor mat2, *, "
    "Scalar beta=1, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)"
)
_ST_LIBRARY.impl("matmul_sigmoid", _matmul_sigmoid, "CompositeImplicitAutograd")
_ST_LIBRARY.impl("addmm_sigmoid", _addmm_sigmoid, "CompositeImplicitAutograd")
_ST_LIBRARY.impl("addmm_sigmoid.out", _addmm_sigmoid_out, "CompositeImplicitAutograd")


def _sigmoid_golden(value, out=None):
    """Apply standalone-Sigmoid precision to a MatMul/Addmm CPU result."""
    if out is None:
        output_dtype = value.dtype
    elif isinstance(out, np.ndarray):
        output_dtype = out.dtype
    else:
        output_dtype = _util.torch_to_numpy(out).dtype
    value_fp32 = value.astype(np.float32)
    result = np.empty_like(value_fp32)
    positive = value_fp32 >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-value_fp32[positive]))
    exp_value = np.exp(value_fp32[~positive])
    result[~positive] = exp_value / (1.0 + exp_value)
    return result.astype(output_dtype)


class TorchMatmulTestSpec:
    compare = _util.isclose_compare

    @staticmethod
    def golden(input, other, *, out=None, **kwargs):
        return _aclnn.AclnnMatmulTestSpec.golden(input, other, out=out, **kwargs)


class TorchMmTestSpec(TorchMatmulTestSpec):
    """torch.mm delegates to the same aclnn mm golden."""


class TorchAddmmTestSpec:
    compare = _util.isclose_compare

    @staticmethod
    def golden(input, mat1, mat2, *, beta=1.0, alpha=1.0, out=None, **kwargs):
        return _aclnn.AclnnAddmmTestSpec.golden(
            input, mat1, mat2, beta=beta, alpha=alpha, out=out, **kwargs
        )


class TorchMatmulSigmoidTestSpec:
    compare = _util.isclose_compare

    @staticmethod
    def golden(input, other, **kwargs):
        matmul_out = _aclnn.AclnnMatmulTestSpec.golden(input, other, **kwargs)
        return _sigmoid_golden(matmul_out)


class TorchAddmmSigmoidTestSpec:
    compare = _util.isclose_compare

    @staticmethod
    def golden(input, mat1, mat2, *, beta=1.0, alpha=1.0, out=None, **kwargs):
        addmm_out = _aclnn.AclnnAddmmTestSpec.golden(
            input, mat1, mat2, beta=beta, alpha=alpha, out=out, **kwargs
        )
        return _sigmoid_golden(addmm_out, out=out)


__spec__ = {
    "torch.matmul": "TorchMatmulTestSpec",
    "torch.mm": "TorchMmTestSpec",
    "torch.addmm": "TorchAddmmTestSpec",
    "torch.ops.matmul_st.matmul_sigmoid": "TorchMatmulSigmoidTestSpec",
    "torch.ops.matmul_st.addmm_sigmoid": "TorchAddmmSigmoidTestSpec",
}
