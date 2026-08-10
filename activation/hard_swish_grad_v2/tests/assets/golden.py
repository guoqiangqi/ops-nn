#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""
TTK custom golden for hard_swish_grad_v2 (HardSwish backward).

Inputs (positional, in op-def order):
    grad_output : numpy array  (gradOutput)
    self_x      : numpy array  (self / x), same shape as grad_output
Output:
    out : gradInput, same shape, NON-inplace.

Formula:
    hardswish(x) = x * relu6(x + 3) / 6
    d(x) = d hardswish / dx:
        x <= -3 -> 0
        x >=  3 -> 1
        else    -> x/3 + 0.5   (== (2x+3)/6)
    gradInput = grad_output * d(x)

Kernel parity (op_kernel/hard_swish_grad_v2_100.h):
    The kernel does NOT use the naive piecewise where(); it computes a value
    val = x * oneThird + oneHalf, then applies TWO Selects driven by STRICT
    Compares:
        maskGreater = (x  > -3)   (CMPMODE::GT)
        maskLessThan = (x <  3)   (CMPMODE::LT)
        val = Select(maskGreater, val, 0.0)   # not (x>-3)  -> 0
        val = Select(maskLessThan, val, 1.0)  # not (x< 3)  -> 1
        out = grad * val
    Reproducing this exact ordering is what makes nan/inf self propagate the
    same way as the NPU:
        x == nan  : both masks False -> val=0 then val=1 -> out = grad * 1 = grad
        x == +inf : >  -3 True (keep), < 3 False -> val=1 -> out = grad
        x == -inf : >  -3 False     -> val=0      -> out = 0
    Boundaries (matches GE/LE result semantics):
        x == -3 : maskGreater False -> 0 ; maskLessThan True keeps 0 -> 0
        x ==  3 : maskGreater True keeps 1.5 ; maskLessThan False -> 1 -> grad*1
    grad nan/inf propagation: out = grad * val carries it (inf*0 -> nan, etc).
"""

import numpy as np
import torch

_ONE_THIRD = torch.tensor(0.33333334, dtype=torch.float32)
_ONE_HALF = torch.tensor(0.5, dtype=torch.float32)


def _numpy_to_torch_tensor(array):
    if "bfloat16" in array.dtype.name:
        return torch.from_numpy(array.view(dtype=np.int16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _torch_to_numpy_tensor(tensor):
    if tensor.dtype == torch.bfloat16:
        from ml_dtypes import bfloat16

        return tensor.view(torch.int16).numpy().view(dtype=bfloat16)
    return tensor.numpy()


def __golden_hard_swish_grad_v2(grad_output, self_x, **kwargs):
    output_dtypes = kwargs.get("output_dtypes")
    if output_dtypes is not None and len(output_dtypes) > 0:
        target = str(output_dtypes[0])
    else:
        target = str(np.asarray(grad_output).dtype)

    # Use PyTorch tensor operations as the third-party reference, while keeping
    # the same strict compare ordering required by the operator contract.
    g = _numpy_to_torch_tensor(np.asarray(grad_output)).to(torch.float32)
    x = _numpy_to_torch_tensor(np.asarray(self_x)).to(torch.float32)

    val = x * _ONE_THIRD + _ONE_HALF

    # Strict compares, mirroring the kernel's two ordered Selects.
    mask_greater = x > torch.tensor(-3.0, dtype=torch.float32)
    mask_less = x < torch.tensor(3.0, dtype=torch.float32)
    val = torch.where(mask_greater, val, torch.tensor(0.0, dtype=torch.float32))
    val = torch.where(mask_less, val, torch.tensor(1.0, dtype=torch.float32))

    out = g * val
    if target == "bfloat16":
        out = out.to(torch.bfloat16)
    else:
        out = out.to(_numpy_to_torch_tensor(np.asarray(grad_output)).dtype)
    return [_torch_to_numpy_tensor(out)]


__golden__ = {"kernel": {"hard_swish_grad_v2": "__golden_hard_swish_grad_v2"}}
