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
    "aclnnScaledMaskedSoftmax": "AclnnScaledMaskedSoftmaxTestSpec",
}

class AclnnScaledMaskedSoftmaxTestSpec:
    def golden(x, mask, scale=None, fixedTriuMask=False, y=None, **kwargs):
        if bool(fixedTriuMask):
            raise ValueError(
                "aclnnScaledMaskedSoftmax only supports fixedTriuMask=False "
                "(op rejects true with ACLNN_ERR_PARAM_INVALID); no golden reference exists"
            )
        scale = 1.0 if scale is None else float(scale)
        if x.dtype == torch.float16:
            scaled = x * scale
            fill = torch.finfo(torch.float16).min
        else:
            scaled = x.to(torch.float32) * scale
            fill = torch.finfo(torch.float32).min
        masked = scaled.masked_fill(mask, fill)
        out = torch.softmax(masked.to(torch.float32), dim=-1)
        if out.dtype != x.dtype:
            out = out.to(x.dtype)
        return [out]
