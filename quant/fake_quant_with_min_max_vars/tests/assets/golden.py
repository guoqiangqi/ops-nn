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

try:
    import ml_dtypes
    BF16_NP = ml_dtypes.bfloat16
except ImportError:
    BF16_NP = None


def _is_bf16(arr):
    if BF16_NP is None or not isinstance(arr, np.ndarray):
        return False
    return arr.dtype == BF16_NP


def fake_quant_with_min_max_vars(x, min, max, num_bits=8, narrow_range=False, **kwargs):
    """
    Per-tensor fake quantization using min/max bounds.
    Golden implementation following the spec formula, equivalent to
    tf.fake_quant_with_min_max_vars.

    Inputs:
        x: float32 tensor, any shape
        min: float32 scalar tensor, shape=[1]
        max: float32 scalar tensor, shape=[1]
        num_bits: int, default 8, range [2, 16]
        narrow_range: bool, default False

    Output:
        y: float32 tensor, same shape as x
    """
    x_np = np.asarray(x, dtype=np.float32)
    min_np = np.asarray(min, dtype=np.float32).reshape(())
    max_np = np.asarray(max, dtype=np.float32).reshape(())

    quant_max_val = 2 ** int(num_bits) - 1
    quant_min_val = 1 if narrow_range else 0

    if min_np == max_np:
        return np.zeros_like(x_np)

    scale_div = np.float32((max_np - min_np) / np.float32(quant_max_val - quant_min_val))
    inv_scale = np.float32(np.float32(quant_max_val - quant_min_val) / (max_np - min_np))

    zp = np.float32(quant_min_val) - min_np / scale_div
    nzp = np.sign(zp) * np.floor(np.abs(zp) + np.float32(0.5))
    nzp = np.clip(nzp, quant_min_val, quant_max_val)

    nmin = np.float32(np.float32(quant_min_val) - nzp) * scale_div
    nmax = np.float32(np.float32(quant_max_val) - nzp) * scale_div

    c = np.clip(x_np, nmin, nmax)
    result = np.floor(c * inv_scale + np.float32(0.5)) * scale_div

    return result


__golden__ = {
    "kernel": {
        "fake_quant_with_min_max_vars": "fake_quant_with_min_max_vars",
    },
}
