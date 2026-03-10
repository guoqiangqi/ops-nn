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
        "extend_conv2d": "extend_conv2d_golden"
    }
}


def due_fp16_overflow(data):
    """Overflow interception for float16"""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


def numpy_bfloat16():
    """Get numpy bfloat16 dtype"""
    return np.dtype('bfloat16')


def numpy_hifloat8():
    """Get numpy hifloat8 dtype"""
    return np.dtype('float8_e5m2')


def numpy_float8_e4m3fn():
    """Get numpy float8_e4m3fn dtype"""
    return np.dtype('float8_e4m3fn')


def extend_conv2d_golden(x, filter, bias=None, offset_w=None,  # inputs
                        assist_matrix=None, scale0=None, offset_x=None,  # inputs
                        strides=None, pads=None, dilations=None, groups=1,  # attributes
                        data_format="NCHW",  # optional attributes
                        **kwargs):
    '''
    Kernel golden for extend_conv2d.
    All parameters follow @extend_conv2d_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    '''
    import torch
    import torch.nn.functional as F

    x_dtype = x.dtype
    filter_dtype = filter.dtype
    
    # Determine calculation dtype for precision
    calc_dtype = np.float64 if x_dtype.name == 'float32' else np.float32
    calc_dtype_torch = torch.float64 if x_dtype.name == np.float32 else torch.float32

    # Convert to calculation dtype
    x = x.astype(calc_dtype)
    filter = filter.astype(calc_dtype)
    
    # Convert to torch tensors
    x_torch = torch.from_numpy(x)
    filter_torch = torch.from_numpy(filter)
    
    # Handle bias
    if bias is not None:
        bias = bias.astype(calc_dtype)
        bias_torch = torch.from_numpy(bias)
    else:
        bias_torch = None
    
    # Handle scale0
    if scale0 is not None:
        scale0 = scale0.astype(calc_dtype)
        scale0_torch = torch.from_numpy(scale0)
    else:
        scale0_torch = None
    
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
    
    # Handle data format
    if data_format == "NCHW":
        # Input is NCHW, filter is NCHW (out_channels, in_channels/groups, kernel_h, kernel_w)
        # PyTorch expects filter as (out_channels, in_channels/groups, kernel_h, kernel_w)
        # So filter format is already correct for PyTorch
        pass
    elif data_format == "NHWC":
        # Input is NHWC, need to permute to NCHW
        x_torch = x_torch.permute(0, 3, 1, 2)
        # Filter is HWCN (kernel_h, kernel_w, in_channels/groups, out_channels)
        # Need to permute to (out_channels, in_channels/groups, kernel_h, kernel_w)
        filter_torch = filter_torch.permute(3, 2, 0, 1)
    else:
        raise ValueError("Unsupported data_format: {}".format(data_format))
    
    # Pad input if needed
    pad_h = min(pad_top, pad_bottom)
    pad_w = min(pad_left, pad_right)
    
    if pad_h > 0 or pad_w > 0:
        x_torch = F.pad(x_torch, [pad_w, pad_w, pad_h, pad_h])
    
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
    
    # Multiply by scale0 if provided
    if scale0_torch is not None:
        scale0_torch = scale0_torch.view(1, -1, 1, 1)
        y_torch = torch.mul(y_torch, scale0_torch)
    
    # Get output dtype from kwargs
    output_dtype = kwargs.get('output_dtype', x_dtype)
    
    # Convert output to numpy with appropriate dtype
    if output_dtype.name == 'float16':
        y_out = due_fp16_overflow(y_torch.numpy()).astype(np.float16)
    elif output_dtype.name == 'float32':
        y_out = y_torch.numpy().astype(np.float32)
    elif output_dtype.name == 'bfloat16':
        y_out = due_fp16_overflow(y_torch.numpy()).astype(numpy_bfloat16())
    elif output_dtype.name == 'hifloat8':
        y_out = y_torch.numpy().astype(numpy_hifloat8())
    elif output_dtype.name == 'float8_e4m3fn':
        y_out = y_torch.numpy().astype(numpy_float8_e4m3fn())
    else:
        y_out = y_torch.numpy().astype(output_dtype)
    
    return y_out, None
