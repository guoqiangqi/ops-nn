#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should have received a copy of the License.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
Golden function for Conv2DDemo kernel.

Based on conv2d_demo_def.cpp:
- Inputs: x (REQUIRED, NCHW fp16), filter (REQUIRED, NCHW fp16), bias (OPTIONAL, ND fp16)
- Output: y (REQUIRED, NCHW fp16)
- Attrs: strides [1,1,sh,sw], pads [t,b,l,r], dilations [1,1,dh,dw]

The NPU kernel computes with fp16 inputs, fp32 accumulation (Mmad<float>) and an
F322F16 fixpipe on the output, so the golden runs the convolution in fp32 and
casts the result back to fp16.
"""

import numpy as np

__golden__ = {
    "kernel": {"conv2ddemo": "conv2ddemo_golden"}
}


def conv2ddemo_golden(x, filter, bias=None,
                      *,
                      strides: list = None,
                      pads: list = None,
                      dilations: list = None,
                      **kwargs):
    """Golden function for Conv2DDemo, all inputs are numpy.ndarray (NCHW)."""
    import torch

    if strides is None:
        strides = [1, 1, 1, 1]
    if pads is None:
        pads = [0, 0, 0, 0]
    if dilations is None:
        dilations = [1, 1, 1, 1]

    # x: (n, cin, hin, win), filter: (cout, cin, kh, kw), both NCHW fp16
    x_t = torch.from_numpy(np.ascontiguousarray(x)).float()
    w_t = torch.from_numpy(np.ascontiguousarray(filter)).float()

    pad_top, pad_bottom, pad_left, pad_right = [int(p) for p in pads]
    stride_h, stride_w = int(strides[2]), int(strides[3])
    dilation_h, dilation_w = int(dilations[2]), int(dilations[3])

    x_padded = torch.nn.functional.pad(
        x_t, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0
    )
    y_t = torch.nn.functional.conv2d(
        x_padded,
        w_t,
        bias=None if bias is None else torch.from_numpy(np.asarray(bias)).float(),
        stride=(stride_h, stride_w),
        padding=(0, 0),
        dilation=(dilation_h, dilation_w),
    )
    return y_t.numpy().astype(np.float16)
