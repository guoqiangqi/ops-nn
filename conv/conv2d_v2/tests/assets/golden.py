#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__golden__ = {
    "kernel": {
        "conv2d_v2": "conv2d_v2_golden"
    }
}


def due_fp16_overflow(data):
    """Overflow interception"""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


def simulate_hf32_precision(data):
    """
    Simulate HF32 (Half Float 32) precision.
    HF32 uses float32 format but with reduced mantissa (10 bits like float16).
    This is a rough approximation.
    """
    # Convert to float16 and back to float32 to simulate reduced precision
    if data.dtype == np.float32:
        # Save sign
        sign = np.sign(data)
        abs_data = np.abs(data)

        # HF32 has same exponent range as float32 but reduced mantissa
        # We approximate by quantizing to 10-bit mantissa
        # Scale to 10-bit integer range and back
        max_val = np.max(abs_data)
        if max_val > 0:
            # Find appropriate scaling
            scale = 2**10 / max_val
            quantized = np.round(abs_data * scale) / scale
            result = quantized * sign
            return result.astype(np.float32)

    return data


def convert_output_dtype(out, output_dtype, enable_hf32=False):

    BFLOAT16 = np.dtype("bfloat16")
    HIFLOAT8 = np.dtype("float8_e5m2")
    FLOAT8_E4M3FN = np.dtype("float8_e4m3fn")
    # Handle different output dtypes   
    if output_dtype == "float16":
        out = due_fp16_overflow(out).astype(np.float16)
    elif output_dtype == "float32":
        out = out.astype(np.float32)
        # Apply HF32 precision simulation if enabled
        if enable_hf32:
            out = simulate_hf32_precision(out)
    elif output_dtype == "bfloat16":
        out = due_fp16_overflow(out).astype(BFLOAT16)
    elif output_dtype == "hifloat8":
        out = out.astype(HIFLOAT8)
    elif output_dtype == "float8_e4m3fn":
        out = out.astype(FLOAT8_E4M3FN)
    else:
        raise ValueError(
            f"Unsupported output dtype: {output_dtype}. "
            "Supported dtypes: float16, float32, bfloat16, hifloat8, float8_e4m3fn"
        )

    return out


def conv2d_v2_golden(
    x,
    filter,
    bias=None,
    offset_w=None,  # inputs
    strides=None,
    pads=None,
    dilations=None,
    groups=1,  # attributes
    data_format="NCHW",
    offset_x=0,
    pad_mode="SPECIFIC",  # optional attributes
    enable_hf32=False,
    **kwargs,
):
    """
    Kernel golden for conv2d_v2.
    All parameters follow @conv2d_v2_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    """
    x_dtype = x.dtype

    # Determine calculation dtype for precision
    if x_dtype.name == "float32":
        calc_dtype = np.float64
    else:
        calc_dtype = np.float32

    # Convert to calculation dtype
    x = x.astype(calc_dtype)
    filter = filter.astype(calc_dtype)

    # Parse attributes
    if strides is None:
        strides = [1, 1]
    if dilations is None:
        dilations = [1, 1]
    if pads is None:
        pads = [0, 0, 0, 0]

    # Parse strides and dilations
    if isinstance(strides, (list, tuple)):
        if len(strides) == 4:
            stride_h, stride_w = int(strides[2]), int(strides[3])
        elif len(strides) == 2:
            stride_h, stride_w = int(strides[0]), int(strides[1])
        else:
            stride_h = stride_w = int(strides[0])
    else:
        stride_h = stride_w = int(strides)

    if isinstance(dilations, (list, tuple)):
        if len(dilations) == 4:
            dilation_h, dilation_w = int(dilations[2]), int(dilations[3])
        elif len(dilations) == 2:
            dilation_h, dilation_w = int(dilations[0]), int(dilations[1])
        else:
            dilation_h = dilation_w = int(dilations[0])
    else:
        dilation_h = dilation_w = int(dilations)

    # Handle pad_mode
    if pad_mode == "VALID":
        # VALID mode: no padding
        pad_top = pad_bottom = pad_left = pad_right = 0
    elif pad_mode == "SAME" or pad_mode == "SAME_UPPER" or pad_mode == "SAME_LOWER":
        # SAME mode: calculate padding to maintain input size
        # Get input and kernel dimensions
        if data_format == "NCHW":
            _, _, in_h, in_w = x.shape
            _, _, k_h, k_w = filter.shape
        else:  # NHWC
            _, in_h, in_w, _ = x.shape
            k_h, k_w, _, _ = filter.shape

        # Calculate output dimensions for SAME padding
        out_h = (in_h + stride_h - 1) // stride_h
        out_w = (in_w + stride_w - 1) // stride_w

        # Calculate total padding needed
        pad_h_total = max((out_h - 1) * stride_h + (k_h - 1) * dilation_h + 1 - in_h, 0)
        pad_w_total = max((out_w - 1) * stride_w + (k_w - 1) * dilation_w + 1 - in_w, 0)

        # Distribute padding
        if pad_mode == "SAME_UPPER":
            pad_top = pad_h_total // 2
            pad_bottom = pad_h_total - pad_top
            pad_left = pad_w_total // 2
            pad_right = pad_w_total - pad_left
        elif pad_mode == "SAME_LOWER":
            pad_bottom = pad_h_total // 2
            pad_top = pad_h_total - pad_bottom
            pad_right = pad_w_total // 2
            pad_left = pad_w_total - pad_right
        else:  # SAME (default to SAME_UPPER)
            pad_top = pad_h_total // 2
            pad_bottom = pad_h_total - pad_top
            pad_left = pad_w_total // 2
            pad_right = pad_w_total - pad_left
    else:  # SPECIFIC mode: use provided pads
        # Parse padding
        if isinstance(pads, (list, tuple)):
            if len(pads) == 4:
                pad_top, pad_bottom, pad_left, pad_right = (
                    int(pads[0]),
                    int(pads[1]),
                    int(pads[2]),
                    int(pads[3]),
                )
            elif len(pads) == 2:
                pad_top, pad_bottom, pad_left, pad_right = (
                    int(pads[0]),
                    int(pads[0]),
                    int(pads[1]),
                    int(pads[1]),
                )
            else:
                pad_val = int(pads[0])
                pad_top = pad_bottom = pad_left = pad_right = pad_val
        else:
            pad_val = int(pads)
            pad_top = pad_bottom = pad_left = pad_right = pad_val

    # Get output format and dtype from kwargs
    output_format = kwargs.get("output_formats")[0]
    # Get output dtype from kwargs (handle both singular and plural)
    output_dtype = kwargs.get("output_dtypes")[0]

    import torch
    import torch.nn.functional as F

    # Handle data format
    if data_format == "NCHW":
        # Input is NCHW, filter is NCHW (out_channels, in_channels/groups, kernel_h, kernel_w)
        x_torch = torch.from_numpy(x)
        filter_torch = torch.from_numpy(filter)
    elif data_format == "NHWC":
        # Input is NHWC, need to permute to NCHW
        x_torch = torch.from_numpy(x).permute(0, 3, 1, 2)
        # Filter is HWCN (kernel_h, kernel_w, in_channels/groups, out_channels)
        # Need to permute to (out_channels, in_channels/groups, kernel_h, kernel_w)
        filter_torch = torch.from_numpy(filter).permute(3, 2, 0, 1)
    else:
        raise ValueError("Unsupported data_format: {}".format(data_format))

    # Handle bias
    if bias is not None:
        bias = bias.astype(calc_dtype)
        bias_torch = torch.from_numpy(bias)
    else:
        bias_torch = None

    # Pad input if needed
    torch_pad = (pad_left, pad_right, pad_top, pad_bottom)
    if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
        pad_value = float(offset_x) if offset_x != 0 else 0.0
        x_torch = F.pad(x_torch, torch_pad, "constant", pad_value)

    # Perform 2D convolution using PyTorch
    y_torch = F.conv2d(
        input=x_torch,
        weight=filter_torch,
        bias=bias_torch,
        stride=(stride_h, stride_w),
        padding=0,
        dilation=(dilation_h, dilation_w),
        groups=groups,
    )

    # Convert output to numpy
    y_out = y_torch.numpy()

    # Handle output format conversion
    if output_format == "NHWC" and data_format == "NCHW":
        # Output is NCHW, need to permute to NHWC
        y_out = y_out.transpose(0, 2, 3, 1)
    elif output_format == "NCHW" and data_format == "NHWC":
        # Output is NHWC, need to permute to NCHW
        y_out = y_out.transpose(0, 3, 1, 2)

    # Convert output dtype
    y_out = convert_output_dtype(y_out, output_dtype, enable_hf32)

    return y_out