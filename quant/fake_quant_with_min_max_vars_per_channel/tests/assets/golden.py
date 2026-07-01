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


def fake_quant_with_min_max_vars_per_channel(
    x, min_val, max_val, num_bits=8, narrow_range=False, **kwargs,
):
    """
    Per-channel fake quantization using min/max bounds (pure numpy).

    Golden implementation following the spec formula, equivalent to
    tf.quantization.fake_quant_with_min_max_vars_per_channel.

    Inputs:
        x: float32 tensor, shape [..., C]
        min_val: float32 tensor, shape [C]
        max_val: float32 tensor, shape [C]
        num_bits: int, default 8, range [2, 16]
        narrow_range: bool, default False

    Output:
        y: float32 tensor, same shape as x
    """
    x_np = np.asarray(x, dtype=np.float32)
    out_dtype = x.dtype

    if x_np.size == 0:
        return x_np.copy()

    channel = x_np.shape[-1]
    min_arr = np.asarray(min_val, dtype=np.float32).reshape(-1)
    max_arr = np.asarray(max_val, dtype=np.float32).reshape(-1)

    if min_arr.shape != (channel,) or max_arr.shape != (channel,):
        raise ValueError(
            "min/max must be 1-D with length == x.shape[-1], "
            f"got min={min_arr.shape}, max={max_arr.shape}, channel={channel}"
        )

    quant_min = 1 if narrow_range else 0
    quant_max = (1 << int(num_bits)) - 1
    q_range = np.float32(quant_max - quant_min)

    result = np.zeros_like(x_np)
    for c in range(channel):
        mn = min_arr[c]
        mx = max_arr[c]
        if mn == mx:
            result[..., c] = 0.0
            continue

        scale_div = np.float32((mx - mn) / q_range)
        inv_scale = np.float32(q_range / (mx - mn))

        zp = np.float32(quant_min) - mn / scale_div
        nzp = np.sign(zp) * np.floor(np.abs(zp) + np.float32(0.5))
        nzp = np.clip(nzp, quant_min, quant_max)

        nmin = np.float32(np.float32(quant_min) - nzp) * scale_div
        nmax = np.float32(np.float32(quant_max) - nzp) * scale_div

        xc = x_np[..., c]
        clamped = np.clip(xc, nmin, nmax)
        result[..., c] = np.floor(clamped * inv_scale + np.float32(0.5)) * scale_div

    return result.astype(out_dtype, copy=False)


__golden__ = {
    "kernel": {
        "fake_quant_with_min_max_vars_per_channel": "fake_quant_with_min_max_vars_per_channel",
    },
}
