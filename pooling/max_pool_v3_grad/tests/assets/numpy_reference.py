#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""NumPy pooling-gradient reference vectorized over output columns/channels.

This is equivalent to golden.py's window scan, including first finite maximum
and last NaN. Only rows/kernel positions use Python loops, allowing large ST
inputs to be checked without millions of tiny Python/NumPy calls.
"""

import numpy as np


def vectorized_reference(orig_input, orig_output, grad, **params):
    layout = params.get("data_format", "NCHW")
    x, g = np.asarray(orig_input), np.asarray(grad)
    if layout == "NCHW":
        x, g = x.transpose(0, 2, 3, 1), g.transpose(0, 2, 3, 1)
    n, h, w, c = x.shape
    oh, ow = g.shape[1:3]
    floating = x.dtype.kind == "f" or str(x.dtype) == "bfloat16"
    result = np.zeros(x.shape, dtype=np.float64 if floating else np.int64)
    if x.size and g.size:
        axes = (2, 3) if layout == "NCHW" else (1, 2)
        kh, kw = [int(params["ksize"][i]) for i in axes]
        sh, sw = [int(params["strides"][i]) for i in axes]
        if params.get("global_pooling", False):
            kh, kw, sh, sw, top, left = h, w, 1, 1, 0, 0
        elif params.get("padding_mode", "CALCULATED") == "SAME":
            top = max((oh - 1) * sh + kh - h, 0) // 2
            left = max((ow - 1) * sw + kw - w, 0) // 2
        elif params.get("padding_mode", "CALCULATED") == "VALID":
            top = left = 0
        else:
            pads = params.get("pads", [0, 0, 0, 0])
            top, left = int(pads[0]), int(pads[2])
        w_origins = np.arange(ow) * sw - left
        for ho in range(oh):
            origin_h = ho * sh - top
            best = np.zeros((n, ow, c), dtype=np.float32 if floating else x.dtype)
            selected_h = np.full((n, ow, c), -1, dtype=np.int64)
            selected_w = np.zeros((n, ow, c), dtype=np.int64)
            for ih in range(max(origin_h, 0), min(origin_h + kh, h)):
                for kw_offset in range(kw):
                    candidates = w_origins + kw_offset
                    positions = np.flatnonzero((candidates >= 0) & (candidates < w))
                    if not positions.size:
                        continue
                    values = x[:, ih, candidates[positions], :]
                    if floating:
                        values = values.astype(np.float32)
                    current = best[:, positions, :]
                    update = (selected_h[:, positions, :] < 0) | (values > current)
                    if floating:
                        update |= np.isnan(values)
                    best[:, positions, :] = np.where(update, values, current)
                    selected_h[:, positions, :] = np.where(
                        update, ih, selected_h[:, positions, :]
                    )
                    selected_w[:, positions, :] = np.where(
                        update,
                        candidates[positions][None, :, None],
                        selected_w[:, positions, :],
                    )
            valid = selected_h >= 0
            source = np.asarray(g[:, ho, :, :], dtype=result.dtype)
            bi, _, ci = np.nonzero(valid)
            np.add.at(
                result, (bi, selected_h[valid], selected_w[valid], ci), source[valid]
            )
    if layout == "NCHW":
        result = result.transpose(0, 3, 1, 2)
    return result
