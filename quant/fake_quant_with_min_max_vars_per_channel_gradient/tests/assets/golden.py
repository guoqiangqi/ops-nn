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


def fake_quant_with_min_max_vars_per_channel_gradient(
    gradients, x, min_val, max_val, num_bits=8, narrow_range=False, **kwargs,
):
    """
    FakeQuantWithMinMaxVarsPerChannelGradient golden implementation (pure numpy).

    Computation formula (matches TF and kernel):
        quantMin  = 1 if narrow_range else 0
        quantMax  = (1 << num_bits) - 1
        scale     = (max - min) / (quantMax - quantMin)
        zpf       = quantMin - min / scale
        nzp       = clamp(round(zpf), quantMin, quantMax)
        nudged_min = (quantMin - nzp) * scale
        nudged_max = (quantMax - nzp) * scale

        For degenerate channels (max <= min):
            nudged_min = -inf, nudged_max = +inf  (gradient passes through)

        bpx    = gradients * (x >= nudged_min && x <= nudged_max)
        bp_min = sum_over_rows(where(x < nudged_min, gradients, 0))
        bp_max = sum_over_rows(where(x > nudged_max, gradients, 0))

    Inputs:
        gradients: fp32, shape [totalRows, channelNum]  (or any shape with last dim = channelNum)
        x:         fp32, shape [totalRows, channelNum]
        min:       fp32, shape [channelNum]
        max:       fp32, shape [channelNum]
        num_bits:  int, default 8
        narrow_range: bool, default false
    """
    orig_shape = gradients.shape
    channel_num = orig_shape[-1]
    total_rows = gradients.size // channel_num

    gradients_flat = gradients.reshape(total_rows, channel_num).astype(np.float32)
    x_flat = x.reshape(total_rows, channel_num).astype(np.float32)
    min_f = min_val.astype(np.float32).flatten()
    max_f = max_val.astype(np.float32).flatten()

    quant_min = 1 if narrow_range else 0
    quant_max = (1 << int(num_bits)) - 1
    q_range = float(quant_max - quant_min)

    scale = (max_f - min_f) / q_range if q_range != 0 else np.zeros_like(min_f)

    with np.errstate(divide="ignore", invalid="ignore"):
        zpf = np.where(scale != 0, quant_min - min_f / scale, np.zeros_like(min_f))

    nzp_round = np.round(zpf)
    nzp = np.clip(nzp_round, quant_min, quant_max)

    nudged_min = (quant_min - nzp) * scale
    nudged_max = (quant_max - nzp) * scale

    degenerate = (max_f <= min_f)
    nudged_min = np.where(degenerate, -np.inf, nudged_min)
    nudged_max = np.where(degenerate, np.inf, nudged_max)

    nm = nudged_min[np.newaxis, :]
    nx = nudged_max[np.newaxis, :]

    in_range = (x_flat >= nm) & (x_flat <= nx)
    below = x_flat < nm
    above = x_flat > nx

    bpx = gradients_flat * in_range.astype(np.float32)
    bp_min = np.sum(gradients_flat * below.astype(np.float32), axis=0)
    bp_max = np.sum(gradients_flat * above.astype(np.float32), axis=0)

    bpx_out = bpx.reshape(orig_shape)

    return bpx_out, bp_min, bp_max


__golden__ = {
    "kernel": {
        "fake_quant_with_min_max_vars_per_channel_gradient": "fake_quant_with_min_max_vars_per_channel_gradient",
    },
}
