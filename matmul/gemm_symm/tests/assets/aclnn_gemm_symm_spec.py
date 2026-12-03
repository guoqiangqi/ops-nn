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
GemmSymm golden spec for TTK aclnn path (ops-test-kit, aclnnGemmSymm C API direct invoke).

aclnnGemmSymmGetWorkspaceSize(a, b, c, y, alphaOptional, betaOptional, transposeA,
                              transposeB, symmType, fillMode, side, cubeMathType, ws, exec):
    - symmType="full": Y = alpha * (A @ B) + beta * C, caller guarantees A @ B symmetric.
    - symmType="inplace": C_out = alpha * (A_sym @ B) + beta * C, only the fillMode
      triangle of A is read. In the CSV the output y (tensor 3) aliases c (tensor 2)
      through output_inplace_indexes=(2,), so the kernel updates c in place.

TTK aclnn calling convention (AclnnParamPlan.build_args):
    - customize_inputs / golden receive parameters POSITIONALLY in C header order:
      (a, b, c, y, alpha, beta, transposeA, transposeB, symmType, fillMode, side, cubeMathType).
    - Tensors arrive as torch.Tensor; non-tensor params come from the CSV attributes.
    - customize_inputs modifies tensors in place and returns nothing.
    - golden returns a list of output tensors.
"""

import torch

__spec__ = {"aclnnGemmSymm": "AclnnGemmSymmTestSpec"}


def _to_torch(x):
    if isinstance(x, torch.Tensor):
        return x
    return torch.from_numpy(x)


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


class AclnnGemmSymmTestSpec:
    @staticmethod
    def customize_inputs(*args, **kwargs):
        # Positional args: (a, b, c, y, alpha, beta, transposeA, transposeB,
        #                   symmType, fillMode, side, cubeMathType).
        a = _to_torch(args[0])
        b = _to_torch(args[1])
        symm_type = (
            args[8]
            if len(args) > 8 and args[8] is not None
            else kwargs.get("symmType", "full")
        )
        fill_mode = (
            args[9]
            if len(args) > 9 and args[9] is not None
            else kwargs.get("fillMode", "up")
        )
        if symm_type == "full":
            # Output-symmetric mode asserts A @ B symmetric: feed b = a^T.
            b.copy_(a.transpose(-1, -2).contiguous())
            return
        # Inplace mode: poison the mirrored triangle; the op must never read it.
        n = a.shape[-1]
        if fill_mode == "low":
            rows, cols = torch.triu_indices(n, n, 1)
        else:
            rows, cols = torch.tril_indices(n, n, -1)
        a[..., rows, cols] = 999.0

    @staticmethod
    def golden(*args, **kwargs):
        a = _to_torch(args[0])
        b = _to_torch(args[1])
        c = _to_torch(args[2])
        alpha = (
            float(args[4])
            if len(args) > 4 and args[4] is not None
            else float(kwargs.get("alpha", 1.0))
        )
        beta = (
            float(args[5])
            if len(args) > 5 and args[5] is not None
            else float(kwargs.get("beta", 1.0))
        )
        symm_type = (
            args[8]
            if len(args) > 8 and args[8] is not None
            else kwargs.get("symmType", "full")
        )
        fill_mode = (
            args[9]
            if len(args) > 9 and args[9] is not None
            else kwargs.get("fillMode", "up")
        )
        a_f = a.float()
        b_f = b.float()
        c_f = c.float()
        a_used = _symmetrize(a_f, fill_mode) if symm_type == "inplace" else a_f
        out = alpha * torch.matmul(a_used, b_f)
        if beta != 0:
            out = out + beta * c_f
        return [out.to(a.dtype)]
