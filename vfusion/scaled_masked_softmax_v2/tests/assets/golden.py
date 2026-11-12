#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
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
ScaledMaskedSoftmaxV2 golden spec for TTK.

y = softmax(masked(x * scale), dim=-1); masked positions are filled with the
compute-dtype minimum (not -inf):
  - float16 x: scale/fill in float16 (-65504), softmax accumulated in float32;
  - float32 / bfloat16 x: scale/fill in float32, softmax in float32;
  - the result is cast back to the input dtype; mask=None -> plain softmax.

kernel pathway (`scaled_masked_softmax_v2`): inputs are numpy arrays. bfloat16
arrives as ml_dtypes.bfloat16, which torch.from_numpy cannot ingest — bridge it
through the bit-identical uint16 view. golden returns a list of numpy arrays.

aclnn pathway (`aclnnScaledMaskedSoftmax`): parameters follow the C API
aclnnScaledMaskedSoftmaxGetWorkspaceSize(x, mask, scale, fixedTriuMask, y, ...)
order without workspaceSize/executor; tensors arrive as torch.Tensor and the
golden returns a list of torch.Tensor. Attributes may also arrive camelCase from
the CSV, so a couple of kwargs fallbacks are kept. fixed_triu_mask is ignored.
"""

import numpy
import torch
from ml_dtypes import bfloat16 as ml_bfloat16

__spec__ = {
    "scaled_masked_softmax_v2": "ScaledMaskedSoftmaxV2TestSpec",
    "aclnnScaledMaskedSoftmax": "AclnnScaledMaskedSoftmaxTestSpec",
}


def _np_to_torch(np_array):
    np_array = numpy.ascontiguousarray(np_array)
    if np_array.dtype == ml_bfloat16:
        # ml_dtypes.bfloat16 is bit-identical to torch.bfloat16 (2 bytes).
        return torch.from_numpy(np_array.view(numpy.uint16)).view(torch.bfloat16)
    return torch.from_numpy(np_array)


def _torch_to_np_like(t, ref):
    ref_np = numpy.asarray(ref)
    if ref_np.dtype == ml_bfloat16:
        return t.contiguous().view(torch.uint16).numpy().view(ml_bfloat16)
    return t.numpy()


def _softmax_masked(x_t, mask_t, scale):
    scale = 1.0 if scale is None else float(scale)
    mask_t = None if mask_t is None else mask_t.to(torch.bool)
    x_dtype = x_t.dtype
    if x_dtype == torch.float16:
        scaled_x = x_t * scale
        fill = torch.finfo(torch.float16).min
    else:
        scaled_x = x_t.to(torch.float32) * scale
        fill = torch.finfo(torch.float32).min

    if mask_t is not None:
        scaled_x = scaled_x.masked_fill(mask_t, fill)

    y = torch.softmax(scaled_x.to(torch.float32), dim=-1)
    return y.to(x_dtype)


def scaled_masked_softmax_v2_golden(
    x, mask=None, scale=1.0, fixed_triu_mask=False, **kwargs
):
    x_t = _np_to_torch(x)
    mask_t = None if mask is None else _np_to_torch(mask)
    y = _softmax_masked(x_t, mask_t, scale)
    return [_torch_to_np_like(y, x)]


class ScaledMaskedSoftmaxV2TestSpec:
    golden = staticmethod(scaled_masked_softmax_v2_golden)


class AclnnScaledMaskedSoftmaxTestSpec:
    @staticmethod
    def golden(x, mask=None, scale=1.0, fixed_triu_mask=False, **kwargs):
        scale = kwargs.get("scale", scale)
        y = _softmax_masked(x, mask, scale)
        return [y]
