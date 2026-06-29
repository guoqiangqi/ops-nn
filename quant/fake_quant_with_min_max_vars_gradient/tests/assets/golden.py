#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# A copy of the License is located at:
# http://www.hiascend.com/en/dist/modelitems/models/b250425b55fe01c39b3502b55/modelitems/b250425b55fe01c39b3502b55/en/legal/CANN+Open+Software+License+Agreement+Version+2.0.html
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np


def fake_quant_with_min_max_vars_gradient(
    gradients, x, min_val, max_val, num_bits=8, narrow_range=False, **kwargs,
):
    """
    FakeQuantWithMinMaxVarsGradient golden implementation (pure numpy).

    Computation formula (matches TF):
        quantMin  = 1 if narrow_range else 0
        quantMax  = (1 << num_bits) - 1
        scale     = (max - min) / (quantMax - quantMin)
        zpf       = quantMin - min / scale
        nzp       = clamp(round(zpf), quantMin, quantMax)
        nudged_min = (quantMin - nzp) * scale
        nudged_max = (quantMax - nzp) * scale

        For degenerate case (max <= min):
            nudged_min = -inf, nudged_max = +inf  (gradient passes through)

        backprops_x    = gradients * (x >= nudged_min && x <= nudged_max)
        backprops_min  = sum(gradients * (x < nudged_min))
        backprops_max  = sum(gradients * (x > nudged_max))

    Inputs:
        gradients: fp32, any shape
        x:         fp32, same shape as gradients
        min:       fp32, scalar shape [1]
        max:       fp32, scalar shape [1]
        num_bits:  int, default 8, range [2, 16]
        narrow_range: bool, default False

    Outputs:
        backprops_input: fp32, same shape as gradients
        backprops_min:   fp32, shape [1]
        backprops_max:   fp32, shape [1]
    """
    x_np = np.asarray(x, dtype=np.float32)
    g_np = np.asarray(gradients, dtype=np.float32)
    min_f = np.float32(np.asarray(min_val, dtype=np.float32).reshape(()))
    max_f = np.float32(np.asarray(max_val, dtype=np.float32).reshape(()))

    quant_min = 1 if narrow_range else 0
    quant_max = (1 << int(num_bits)) - 1
    q_range = np.float32(quant_max - quant_min)

    if max_f <= min_f:
        nudged_min = np.float32(-np.inf)
        nudged_max = np.float32(np.inf)
    else:
        scale_div = np.float32((max_f - min_f) / q_range)
        zpf = np.float32(quant_min) - min_f / scale_div
        nzp = np.sign(zpf) * np.floor(np.abs(zpf) + np.float32(0.5))
        nzp = np.clip(nzp, quant_min, quant_max)
        nudged_min = np.float32(np.float32(quant_min) - nzp) * scale_div
        nudged_max = np.float32(np.float32(quant_max) - nzp) * scale_div

    in_range = (x_np >= nudged_min) & (x_np <= nudged_max)
    below = x_np < nudged_min
    above = x_np > nudged_max

    bpx = g_np * in_range.astype(np.float32)
    bp_min = np.float32(np.sum(g_np * below.astype(np.float32)))
    bp_max = np.float32(np.sum(g_np * above.astype(np.float32)))

    return bpx, np.array([bp_min], dtype=np.float32), np.array([bp_max], dtype=np.float32)


__golden__ = {
    "kernel": {
        "fake_quant_with_min_max_vars_gradient": "fake_quant_with_min_max_vars_gradient",
    },
}
