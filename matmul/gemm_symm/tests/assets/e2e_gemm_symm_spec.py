# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
GemmSymm golden spec for TTK E2E path (ops-test-kit, torch direct invoke).

api_name: torch.ops.cann_ops_nn.gemm_symm

    - symm_type="full": Y = alpha * (A @ B) + beta * C, caller guarantees A @ B symmetric.
    - symm_type="inplace": C_out = alpha * (A_sym @ B) + beta * C, in-place on c.
      Only the fill_mode triangle of A is read.

TTK e2e calling convention (ParamPlan.build_args):
    - customize_inputs / golden receive (a, b, c) positionally and the rest as kwargs.
    - Tensors arrive as CPU torch.Tensor.
    - customize_inputs modifies tensors in place and returns nothing.
    - golden returns a list of output tensors.
"""

import torch

__spec__ = {"torch.ops.cann_ops_nn.gemm_symm": "E2eGemmSymmTestSpec"}


def _symmetrize(a_t, fill_mode):
    if fill_mode == "low":
        tri = torch.tril(a_t, diagonal=0)
    else:
        tri = torch.triu(a_t, diagonal=0)
    return (
        tri
        + tri.transpose(-1, -2)
        - torch.diag_embed(torch.diagonal(a_t, dim1=-2, dim2=-1))
    )


class E2eGemmSymmTestSpec:
    @staticmethod
    def customize_inputs(a, b, c, **kwargs):
        symm_type = kwargs.get("symm_type", "full")
        fill_mode = kwargs.get("fill_mode", "up")
        if symm_type == "full":
            b.copy_(a.transpose(-1, -2).contiguous())
            return
        n = a.shape[-1]
        if fill_mode == "low":
            rows, cols = torch.triu_indices(n, n, 1)
        else:
            rows, cols = torch.tril_indices(n, n, -1)
        a[..., rows, cols] = 999.0

    @staticmethod
    def golden(
        a,
        b,
        c=None,
        alpha=1.0,
        beta=1.0,
        transpose_a=False,
        transpose_b=False,
        symm_type="full",
        fill_mode="up",
        side="left",
        **kwargs,
    ):
        a_f = a.float()
        b_f = b.float()
        c_f = c.float() if c is not None else None
        a_used = _symmetrize(a_f, fill_mode) if symm_type == "inplace" else a_f
        out = alpha * torch.matmul(a_used, b_f)
        if beta != 0 and c_f is not None:
            out = out + beta * c_f
        return [out.to(a.dtype)]
