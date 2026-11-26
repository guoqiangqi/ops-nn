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
GemmSymmInplaced golden spec for TTK (ops-test-kit, kernel pathway).

GemmSymmInplaced (cublas symm side='L'): C = alpha * (A_sym @ B) + beta * C
  - a: (m, m) or (batch, m, m), symmetric; only the fill_mode triangle
    (incl. the diagonal) carries valid data, the mirror is arbitrary
  - b: (m, n) or (batch, m, n), dense
  - c: (m, n) or (batch, m, n), in-place input/output

The kernel pathway feeds the golden numpy arrays (bfloat16 arrives as
ml_dtypes.bfloat16, which torch.from_numpy cannot ingest — bridge through the
bit-identical uint16 view). The golden computes in float32 (matching the fp32
accumulator of the kernel) and casts back to the input dtype. Attributes
(alpha, beta, side, fill_mode) arrive as keyword arguments.
"""

import numpy
import torch
from ml_dtypes import bfloat16 as ml_bfloat16

__spec__ = {"gemm_symm_inplaced": "GemmSymmInplacedTestSpec"}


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


def gemm_symm_inplaced_golden(
    a, b, c, alpha=1.0, beta=1.0, side="left", fill_mode="up", **kwargs
):
    a_t = _np_to_torch(a).float()
    b_t = _np_to_torch(b).float()
    c_t = _np_to_torch(c).float()
    a_sym = _symmetrize(a_t, fill_mode)
    ab = alpha * torch.matmul(a_sym, b_t)
    if beta != 0:
        out = ab + beta * c_t
    else:
        # cuBLAS contract: beta == 0 -> C is not read, NaN/Inf in C must not
        # propagate; out = alpha * (A_sym @ B).
        out = ab
    out = out.to(_np_to_torch(a).dtype)
    return [_torch_to_np_like(out, a)]


def gemm_symm_inplaced_customize_inputs(a, b, c, **kwargs):
    # Poison the mirror triangle of a with a sentinel: the op promises to
    # never read it, so any accidental read must surface in the comparison.
    a_t = numpy.asarray(a)
    fill_mode = kwargs.get("fill_mode", "up")
    a_dirty = a_t.copy()
    n = a_dirty.shape[-1]
    if fill_mode == "up":
        a_dirty[..., numpy.tril_indices(n, -1)] = 999.0
    else:
        a_dirty[..., numpy.triu_indices(n, 1)] = 999.0
    return (numpy.ascontiguousarray(a_dirty), b, c)


class GemmSymmInplacedTestSpec:
    golden = gemm_symm_inplaced_golden
    customize_inputs = gemm_symm_inplaced_customize_inputs
