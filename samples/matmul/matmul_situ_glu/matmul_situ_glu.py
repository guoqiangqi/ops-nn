# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared-expert FFN: vendor matmul pair + fused SiTU-GLU epilogue.

The route GMM uses the 2N pair kernel (one A load for gate and up).  Profiling
the real shared-expert shape ``m=8192, k=7168, n=33792`` shows that the 2N
pair tile is the wrong choice there: L0B/UB cap ``base_n`` at 128 and the L2
traffic is ~1.56x the vendor 256x256 matmul, so the fused pair is slower.
This operator therefore computes the two projections with the vendor matmul
and fuses only the SiTU-GLU epilogue.  The ``(M,2N)`` cat is kept for now; a
two-input epilogue can remove it as a follow-up.
"""

from __future__ import annotations

import math

import torch
import torch_npu  # noqa: F401
from cannbotdsl.aot import export
from situ_glu import SituGluTiling, _compile_situ_glu, situ_glu_pair


def matmul_situ_glu(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    beta: float = 1.0,
    linear_beta: float = 0.0,
) -> torch.Tensor:
    """Compute ``SiTU-GLU(x @ weight.T)`` for the shared expert.

    ``x`` is ``(M,K)`` BF16, ``weight`` is ``(2,N,K)`` BF16 (gate first, up
    second) and the result is ``(M,N)`` BF16.
    """
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("x and weight must be torch.Tensor objects")
    if x.dim() != 2 or weight.dim() != 3:
        raise ValueError("x must be 2D and weight must be 3D")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("x and weight must be bfloat16")
    if x.device.type != "npu":
        raise ValueError("x must be an NPU tensor")
    if weight.device != x.device:
        raise ValueError("weight must be on the same NPU as x")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("x and weight must be contiguous")
    _m, k = x.shape
    two, _n, wk = weight.shape
    if two != 2:
        raise ValueError("weight must be (2,N,K) for the shared expert")
    if wk != k:
        raise ValueError("weight K must match x K")
    if not math.isfinite(beta) or beta <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not math.isfinite(linear_beta):
        raise ValueError("linear_beta must be finite")
    gate = torch.matmul(x, weight[0].t())
    up = torch.matmul(x, weight[1].t())
    return situ_glu_pair(gate, up, beta=beta, linear_beta=linear_beta)


@export("matmul_situ_glu")
def _export_matmul_situ_glu():
    """Compile the fused SiTU epilogue for the shared-expert shapes."""
    # Build hosts (ARM packaging) have no NPU, so the export path only uses
    # platform info and never enters an npu device context.
    for m, _k, n in ((8192, 7168, 33792), (128, 256, 128)):
        for beta, linear_beta in ((1.0, 0.0), (1.3, 0.7)):
            tiling = SituGluTiling.build(m, n, beta, linear_beta, None)
            _compile_situ_glu(tiling)


_GRAPH_LIBRARY = torch.library.Library("cannbotdsl_matmul_situ_glu", "DEF")
_GRAPH_LIBRARY.define(
    "matmul_situ_glu(Tensor x, Tensor weight, *, float beta=1.0, "
    "float linear_beta=0.0) -> Tensor"
)


@torch.library.impl(_GRAPH_LIBRARY, "matmul_situ_glu", "Meta")
def _matmul_situ_glu_meta(
    x,
    weight,
    *,
    beta=1.0,
    linear_beta=0.0,
):
    del beta, linear_beta
    return torch.empty(
        (x.shape[0], weight.shape[1]), dtype=torch.bfloat16, device="meta"
    )


@torch.library.impl(_GRAPH_LIBRARY, "matmul_situ_glu", "PrivateUse1")
def _matmul_situ_glu_privateuse1(
    x,
    weight,
    *,
    beta=1.0,
    linear_beta=0.0,
):
    return matmul_situ_glu(x, weight, beta=beta, linear_beta=linear_beta)


matmul_situ_glu_op = torch.ops.cannbotdsl_matmul_situ_glu.matmul_situ_glu


@torch._dynamo.substitute_in_graph(matmul_situ_glu, can_constant_fold_through=False)
def _matmul_situ_glu_graph(*args, **kwargs):
    return matmul_situ_glu_op(*args, **kwargs)
