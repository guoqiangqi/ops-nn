#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch


__spec__ = {"aclnnAddRmsNormQuant": "AclnnAddRmsNormQuantTestSpec"}


class AclnnAddRmsNormQuantTestSpec:
    """Execution-level golden for the Ascend 950 zeroPoints2-only path."""

    def golden(
        x1,
        x2,
        gamma,
        scales1,
        scales2Optional=None,
        zeroPoints1Optional=None,
        zeroPoints2Optional=None,
        axis=-1,
        epsilon=1e-6,
        divMode=True,
        y1Out=None,
        y2Out=None,
        xOut=None,
        **kwargs,
    ):
        del y1Out, y2Out, xOut, kwargs
        if axis != -1:
            raise ValueError("aclnnAddRmsNormQuant currently supports axis=-1 only")

        add_out = x1.float() + x2.float()
        rstd = torch.rsqrt(torch.mean(add_out * add_out, dim=-1, keepdim=True) + epsilon)
        rms_norm_out = add_out * rstd * gamma.float()

        def quantize(value, scales, zero_points):
            if scales is not None:
                value = value / scales.float() if divMode else value * scales.float()
            if zero_points is not None:
                value = value + zero_points.float()
            return torch.clamp(torch.round(value), -128, 127).to(torch.int8)

        y1_golden = quantize(rms_norm_out, scales1, zeroPoints1Optional)
        # On Ascend 950, scales2Optional=None means scale=1 when zeroPoints2Optional exists.
        y2_golden = quantize(rms_norm_out, scales2Optional, zeroPoints2Optional)
        return [y1_golden, y2_golden, add_out.to(x1.dtype)]

    tolerance = {
        "int8": {"standard": "binary_equal"},
        "float16": {"standard": "mix_tolerance"},
    }
