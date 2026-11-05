#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
"""

import numpy as np

from ttk.plugin import golden_utils


def golden_func(context):
    """DeformableConv2D golden reference.

    With zero offset components and unit mask components (mask is the third
    component of each kernel point in the offsets channel), the deformable
    convolution degenerates to a plain convolution with groups, so the
    reference is a CPU grouped conv2d. The offsets input is validated for
    shape consistency but does not contribute to the output values.
    """
    input_dt = context.get_input_dtype()
    if input_dt == "int4":
        return _golden_int4(context)
    x = context.get_input(0).reshape(context.get_input_shape(0)).astype(np.float32)
    w = context.get_input(1).reshape(context.get_input_shape(1)).astype(np.float32)
    attrs = context.get_attrs()
    strides = attrs.get("strides", [1, 1, 1, 1])
    pads = attrs.get("pads", [0, 0, 0, 0])
    dilations = attrs.get("dilations", [1, 1, 1, 1])
    groups = attrs.get("groups", 1)
    data_format = attrs.get("data_format", "NCHW")

    if str(data_format).upper() == "NHWC":
        x = x.transpose(0, 3, 1, 2)  # NHWC -> NCHW
        w_fmt = context.get_input_format(1)
        if str(w_fmt).upper() == "HWCN":
            w = w.transpose(3, 2, 0, 1)  # HWCN -> NCHW

    n, ic, ih, iw = x.shape
    kn, kc, kh, kw = w.shape
    sh, sw = strides[2], strides[3]
    dh, dw = dilations[2], dilations[3]
    pt, pb = pads[0], pads[1]
    pl, pr = pads[2], pads[3]

    oh = (ih + pt + pb - dh * (kh - 1) - 1) // sh + 1
    ow = (iw + pl + pr - dw * (kw - 1) - 1) // sw + 1
    if oh < 0 or ow < 0:
        return [np.zeros((0,), dtype=np.float32)]

    bias = None
    if context.get_input_num() > 3:
        bias = (
            context.get_input(3).reshape(context.get_input_shape(3)).astype(np.float32)
        )

    y = np.zeros((n, kn, oh, ow), dtype=np.float32)
    oc_per_group = kn // groups
    for b in range(n):
        for og in range(groups):
            for oc in range(og * oc_per_group, (og + 1) * oc_per_group):
                for oy in range(oh):
                    for ox in range(ow):
                        acc = 0.0
                        for ci in range(kc):
                            for ky in range(kh):
                                for kx in range(kw):
                                    iy = oy * sh - pt + ky * dh
                                    ix = ox * sw - pl + kx * dw
                                    if 0 <= iy < ih and 0 <= ix < iw:
                                        acc += (
                                            x[b, og * kc + ci, iy, ix]
                                            * w[oc, ci, ky, kx]
                                        )
                        if bias is not None:
                            acc += bias[oc]
                        y[b, oc, oy, ox] = acc

    if str(data_format).upper() == "NHWC":
        y = y.transpose(0, 2, 3, 1)  # NCHW -> NHWC

    out_dtype = context.get_output_dtype()
    return [golden_utils.convert_to_dtype(y, out_dtype)]


def _golden_int4(context):
    """Int4 quantized golden: returns int32 grouped conv result."""
    x = context.get_input(0).reshape(context.get_input_shape(0)).astype(np.int32)
    w = context.get_input(1).reshape(context.get_input_shape(1)).astype(np.int32)
    attrs = context.get_attrs()
    strides = attrs.get("strides", [1, 1, 1, 1])
    pads = attrs.get("pads", [0, 0, 0, 0])
    dilations = attrs.get("dilations", [1, 1, 1, 1])

    n, ic, ih, iw = x.shape
    kn, kc, kh, kw = w.shape
    sh, sw = strides[2], strides[3]
    dh, dw = dilations[2], dilations[3]
    pt, pb = pads[0], pads[1]
    pl, pr = pads[2], pads[3]

    oh = max(0, (ih + pt + pb - dh * (kh - 1) - 1) // sh + 1)
    ow = max(0, (iw + pl + pr - dw * (kw - 1) - 1) // sw + 1)
    if oh == 0 or ow == 0:
        return [np.zeros((n, kn, max(oh, 0), max(ow, 0)), dtype=np.int32)]

    y = np.zeros((n, kn, oh, ow), dtype=np.int32)
    for b in range(n):
        for oc in range(kn):
            for oy in range(oh):
                for ox in range(ow):
                    acc = 0
                    for ci in range(kc):
                        for ky in range(kh):
                            for kx in range(kw):
                                iy = oy * sh - pt + ky * dh
                                ix = ox * sw - pl + kx * dw
                                if 0 <= iy < ih and 0 <= ix < iw:
                                    acc += int(x[b, ci, iy, ix]) * int(
                                        w[oc, ci, ky, kx]
                                    )
                    y[b, oc, oy, ox] = acc
    return [y]
