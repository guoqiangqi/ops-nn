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
GemmSymm golden spec for TTK (ops-test-kit, kernel pathway).

Two modes selected by the symm_type attribute:

- symm_type = "inplace" (input symmetric, cublas symm side='L'):
  C_out = alpha * (A_sym @ B) + beta * C
    a: (m, m) or (batch, m, m), symmetric; only the fill_mode triangle
       (incl. the diagonal) carries valid data, the mirror is arbitrary
    b: (m, n) or (batch, m, n), dense
    c: (m, n) or (batch, m, n), beta addend
    y: (m, n) or (batch, m, n), dense output

- symm_type = "full" (output symmetric):
  Y = alpha * (A @ B) + beta * C, the caller guarantees A @ B is symmetric
    a: (..., m, k), b: (..., k, m), c/y: (..., m, m)

The kernel pathway feeds the golden numpy arrays (bfloat16 arrives as
ml_dtypes.bfloat16, which torch.from_numpy cannot ingest — bridge through the
bit-identical uint16 view). The golden computes in float32 (matching the fp32
accumulator of the kernel) and casts back to the input dtype. Attributes
(alpha, beta, side, fill_mode, symm_type) arrive as keyword arguments.
"""

import numpy
import torch
from ml_dtypes import bfloat16 as ml_bfloat16

__spec__ = {"gemm_symm": "GemmSymmTestSpec"}


def _np_to_torch(x):
    x = numpy.ascontiguousarray(x)
    if x.dtype == ml_bfloat16:
        # ml_dtypes.bfloat16 is bit-identical to torch.bfloat16 (2 bytes).
        return torch.from_numpy(x.view(numpy.uint16)).view(torch.bfloat16)
    return torch.from_numpy(x)


def _torch_to_np_like(t, ref):
    ref_np = numpy.asarray(ref)
    if ref_np.dtype == ml_bfloat16:
        return t.contiguous().view(torch.uint16).numpy().view(ml_bfloat16)
    return t.numpy()


def _symmetrize(a_t, fill_mode):
    # Rebuild the full symmetric matrix from the valid triangle (incl. the
    # diagonal); the mirror region is never read by the op.
    if fill_mode == "up":
        tri = torch.triu(a_t, diagonal=0)
        return (
            tri
            + tri.transpose(-1, -2)
            - torch.diag_embed(torch.diagonal(a_t, dim1=-2, dim2=-1))
        )
    tri = torch.tril(a_t, diagonal=0)
    return (
        tri
        + tri.transpose(-1, -2)
        - torch.diag_embed(torch.diagonal(a_t, dim1=-2, dim2=-1))
    )


def gemm_symm_golden(
    a,
    b,
    c,
    alpha=1.0,
    beta=1.0,
    symm_type="full",
    side="left",
    fill_mode="up",
    **kwargs,
):
    dtype = _np_to_torch(a).dtype
    a_t = _np_to_torch(a).float()
    b_t = _np_to_torch(b).float()
    c_t = None if c is None else _np_to_torch(c).float()
    if symm_type == "inplace":
        a_used = _symmetrize(a_t, fill_mode)
    else:
        a_used = a_t
    ab = alpha * torch.matmul(a_used, b_t)
    if beta != 0 and c_t is not None:
        out = ab + beta * c_t
    else:
        # cuBLAS contract: beta == 0 -> C is not read, NaN/Inf in C must not
        # propagate; out = alpha * (A_sym @ B).
        out = ab
    out = out.to(dtype)
    return [_torch_to_np_like(out, a)]


def gemm_symm_customize_inputs(a, b, c, **kwargs):
    if kwargs.get("symm_type", "full") == "full":
        # Output-symmetric mode assumes A @ B is symmetric. Feed b = a^T so
        # the product a @ a^T is symmetric by construction.
        a_np = numpy.asarray(a)
        return (a, numpy.ascontiguousarray(numpy.swapaxes(a_np, -1, -2)), c)
    # Poison the mirror triangle of a (inplace mode): the op promises to never
    # read it, so any accidental read must surface in the comparison.
    a_t = numpy.asarray(a)
    fill_mode = kwargs.get("fill_mode", "up")
    a_dirty = a_t.copy()
    n = a_dirty.shape[-1]
    if fill_mode == "up":
        rows, cols = numpy.tril_indices(n, -1)
    else:
        rows, cols = numpy.triu_indices(n, 1)
    a_dirty[..., rows, cols] = 999.0
    return (numpy.ascontiguousarray(a_dirty), b, c)


class GemmSymmTestSpec:
    golden = gemm_symm_golden
    customize_inputs = gemm_symm_customize_inputs
