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


BFLOAT16 = np.dtype('bfloat16')
HIFLOAT8 = np.dtype('float8_e5m2')
FLOAT8_E4M3FN = np.dtype('float8_e4m3fn')


def due_fp16_overflow(data):
    """Overflow interception"""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


def conv2d_v2_golden(x, filter, bias=None, offset_w=None,  # inputs
                     strides=None, pads=None, dilations=None, groups=1,  # attributes
                     data_format="NCHW", offset_x=0,  # optional attributes
                     **kwargs):
    '''
    Kernel golden for conv2d_v2.
    All parameters follow @conv2d_v2_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    '''
    x_dtype = x.dtype
    filter_dtype = filter.dtype
    
    # Determine calculation dtype for precision
    calc_dtype = np.float64 if x_dtype.name == 'float32' else np.float32
    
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
    if len(strides) == 4:
        stride_h, stride_w = strides[2], strides[3]
    elif len(strides) == 2:
        stride_h, stride_w = strides[0], strides[1]
    else:
        stride_h, stride_w = int(strides), int(strides)
    
    if len(dilations) == 4:
        dilation_h, dilation_w = dilations[2], dilations[3]
    elif len(dilations) == 2:
        dilation_h, dilation_w = dilations[0], dilations[1]
    else:
        dilation_h, dilation_w = int(dilations), int(dilations)
    
    # Parse padding
    if len(pads) == 4:
        pad_top, pad_bottom, pad_left, pad_right = int(pads[0]), int(pads[1]), int(pads[2]), int(pads[3])
    elif len(pads) == 2:
        pad_top, pad_bottom, pad_left, pad_right = (int(pads[0]), int(pads[0]), int(pads[1]), int(pads[1]))
    else:
        pad_val = int(pads)
        pad_top = pad_bottom = pad_left = pad_right = pad_val
    
    # Get output format and dtype from kwargs
    output_format = kwargs.get('output_format', data_format)
    output_dtype = kwargs.get('output_dtype', x_dtype)
    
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
        x_torch = F.pad(x_torch, torch_pad, "constant", offset_x)
    
    # Perform 2D convolution using PyTorch
    y_torch = F.conv2d(
        input=x_torch,
        weight=filter_torch,
        bias=bias_torch,
        stride=(stride_h, stride_w),
        padding=0,
        dilation=(dilation_h, dilation_w),
        groups=groups
    )
    
    # Convert output to numpy
    y_out = y_torch.numpy()
    # Convert back to original data format if needed
    if data_format == "NHWC":
        # Output is NCHW, need to permute back to NHWC
        y_out = y_out.transpose(0, 2, 3, 1)

    # Get output format and dtype from kwargs
    output_dtype = kwargs.get('output_dtypes')[0]

    # Handle different output dtypes
    if output_dtype == 'float16':
        y_out = due_fp16_overflow(y_out).astype(np.float16)
    elif output_dtype == 'float32':
        y_out = y_out.astype(np.float32)
    elif output_dtype == 'bfloat16':
        y_out = due_fp16_overflow(y_out).astype(BFLOAT16)
    elif output_dtype == 'hifloat8':
        y_out = y_out.astype(HIFLOAT8)
    elif output_dtype == 'float8_e4m3fn':
        y_out = y_out.astype(FLOAT8_E4M3FN)
    else:
        raise ValueError(
                    f"Unsupported output dtype: {output_dtype}. "
                    "Supported dtypes: float16, float32, bfloat16, hifloat8, float8_e4m3fn"
                    )

    return y_out
