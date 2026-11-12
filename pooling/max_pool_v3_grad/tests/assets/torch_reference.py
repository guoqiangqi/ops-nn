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

"""Independent CPU reference using native PyTorch max_pool2d indices.

No argmax or pooling-parameter helpers are imported from golden.py. Pooling is
performed in NCHW after explicit padding, including ceil-mode trailing padding.
Padding indices selected by an all-negative-infinity window are replaced by
the first valid input index. Native PyTorch selects the last NaN, like SIMT.
"""

import ast

import numpy as np
import torch
import torch.nn.functional as F


def _attributes(params):
    result = {}
    for key in (
        "other_runtime_params",
        "other_compilation_params",
        "attrs",
        "attributes",
    ):
        value = params.get(key, {})
        if isinstance(value, str):
            value = ast.literal_eval(value)
        if isinstance(value, dict):
            result.update(value)
    result.update(params)
    return result


def _pair(values, layout):
    if isinstance(values, str):
        values = ast.literal_eval(values)
    if len(values) == 1:
        return int(values[0]), int(values[0])
    if len(values) == 2:
        return tuple(map(int, values))
    return tuple(int(values[i]) for i in ((2, 3) if layout == "NCHW" else (1, 2)))


def _tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if str(value.dtype) == "bfloat16":
        return torch.from_numpy(value.astype(np.float32))
    return torch.from_numpy(np.asarray(value))


def native_reference(orig_input, orig_output, grad, *, return_bounds=False, **kwargs):
    """Return a float64 gradient (int64 for integer inputs) and optional bounds.

    The bounds are the sum of absolute contributions and number of additions
    at each input, independently scattered with the native pooling indices.
    """
    params = _attributes(kwargs)
    layout = params.get("data_format", "NCHW")
    x, g = _tensor(orig_input), _tensor(grad)
    if layout == "NHWC":
        x, g = x.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
    n, c, h, w = x.shape
    oh, ow = g.shape[-2:]
    floating = x.is_floating_point()
    accum_dtype = torch.float64 if floating else torch.int64
    if x.numel() == 0 or g.numel() == 0:
        result = torch.zeros(x.shape, dtype=accum_dtype)
        absolute, counts = result.clone(), result.clone()
    else:
        kh, kw = _pair(params["ksize"], layout)
        sh, sw = _pair(params["strides"], layout)
        mode = params.get("padding_mode", "CALCULATED").upper()
        global_pooling = params.get("global_pooling", False)
        if isinstance(global_pooling, str):
            global_pooling = global_pooling.lower() == "true"
        if global_pooling:
            kh, kw, sh, sw, top, left = h, w, 1, 1, 0, 0
        elif mode == "SAME":
            top = max((oh - 1) * sh + kh - h, 0) // 2
            left = max((ow - 1) * sw + kw - w, 0) // 2
        elif mode == "VALID":
            top = left = 0
        else:
            pads = params.get("pads", [0, 0, 0, 0])
            if isinstance(pads, str):
                pads = ast.literal_eval(pads)
            if len(pads) == 1:
                top = left = int(pads[0])
            elif len(pads) == 2:
                top, left = map(int, pads)
            else:
                top, left = int(pads[0]), int(pads[2])
        bottom = max((oh - 1) * sh + kh - h - top, 0)
        right = max((ow - 1) * sw + kw - w - left, 0)
        ph, pw = h + top + bottom, w + left + right
        pad = (left, right, top, bottom)
        if floating:
            padded = F.pad(x.to(torch.float64), pad, value=-float("inf"))
            _, indices = F.max_pool2d(padded, (kh, kw), (sh, sw), return_indices=True)
            indices = indices[..., :oh, :ow]
            # Explicit padding is storage, not a candidate input. Correct only
            # windows whose native first -inf index points at that storage.
            ih, iw = indices // pw - top, indices % pw - left
            invalid = (ih < 0) | (ih >= h) | (iw < 0) | (iw >= w)
            if invalid.any():
                mask = F.pad(torch.ones((1, 1, h, w), dtype=torch.float64), pad)
                _, first_valid = F.max_pool2d(
                    mask, (kh, kw), (sh, sw), return_indices=True
                )
                indices = torch.where(invalid, first_valid[..., :oh, :ow], indices)
        else:
            # Avoid float64 losing int64 ordering above 2**53. Tensor.unfold
            # and native integer max preserve the complete integer domain.
            padded = F.pad(x.to(torch.int64), pad, value=torch.iinfo(torch.int64).min)
            windows = padded.unfold(2, kh, sh).unfold(3, kw, sw)[..., :oh, :ow, :, :]
            windows = windows.reshape(n, c, oh, ow, kh * kw)
            _, local = windows.max(dim=-1)
            starts_h = torch.arange(oh).reshape(1, 1, oh, 1) * sh
            starts_w = torch.arange(ow).reshape(1, 1, 1, ow) * sw
            indices = (starts_h + local // kw) * pw + starts_w + local % kw
            valid = F.pad(torch.ones((1, 1, h, w), dtype=torch.float64), pad)
            _, first_valid = F.max_pool2d(
                valid, (kh, kw), (sh, sw), return_indices=True
            )
            ih, iw = indices // pw - top, indices % pw - left
            invalid = (ih < 0) | (ih >= h) | (iw < 0) | (iw >= w)
            indices = torch.where(invalid, first_valid[..., :oh, :ow], indices)
        index = indices.reshape(n, c, -1)
        source = g.to(accum_dtype).reshape(n, c, -1)

        def scatter(values):
            dest = torch.zeros((n, c, ph * pw), dtype=values.dtype)
            dest.scatter_add_(2, index, values)
            return dest.reshape(n, c, ph, pw)[..., top : top + h, left : left + w]

        result = scatter(source)
        absolute = scatter(source.abs()) if return_bounds else None
        counts = scatter(torch.ones_like(source)) if return_bounds else None

    def restore(tensor):
        if layout == "NHWC":
            tensor = tensor.permute(0, 2, 3, 1)
        return tensor.numpy()

    if return_bounds:
        return restore(result), restore(absolute), restore(counts)
    return restore(result)
