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
        "quant_conv3d": "quant_conv3d_golden"
    }
}


BFLOAT16 = np.dtype('bfloat16')
HIFLOAT8 = np.dtype('float8_e5m2')
FLOAT8_E4M3FN = np.dtype('float8_e4m3fn')


def due_fp16_overflow(data):
    """Overflow interception for float16"""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


def quant_conv3d_golden(x, filter, scale, bias=None, offset_w=None,  # inputs
                         strides=None, pads=None, dilations=None, groups=1,  # attributes
                         data_format="NDHWC",  # optional attributes
                         **kwargs):
    '''
    Kernel golden for quant_conv3d.
    All parameters follow @quant_conv3d_def.cpp without outputs.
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
    scale = scale.astype(calc_dtype)
    
    # Convert to torch tensors
    x_torch = torch.from_numpy(x)
    filter_torch = torch.from_numpy(filter)
    scale_torch = torch.from_numpy(scale)
    
    # Handle bias
    if bias is not None:
        bias = bias.astype(calc_dtype)
        bias_torch = torch.from_numpy(bias)
    else:
        bias_torch = None
    
    # Parse attributes
    if strides is None:
        strides = [1, 1, 1]
    if dilations is None:
        dilations = [1, 1, 1]
    if pads is None:
        pads = [0, 0, 0, 0, 0, 0]
    
    # Parse strides and dilations
    if isinstance(strides, (list, tuple)):
        if len(strides) == 5:
            stride_d, stride_h, stride_w = strides[2], strides[3], strides[4]
        elif len(strides) == 3:
            stride_d, stride_h, stride_w = strides[0], strides[1], strides[2]
        else:
            stride_d = stride_h = stride_w = strides[0]
    else:
        stride_d = stride_h = stride_w = int(strides)

    if isinstance(dilations, (list, tuple)):
        if len(dilations) == 5:
            dilation_d, dilation_h, dilation_w = dilations[2], dilations[3], dilations[4]
        elif len(dilations) == 3:
            dilation_d, dilation_h, dilation_w = dilations[0], dilations[1], dilations[2]
        else:
            dilation_d = dilation_h = dilation_w = dilations[0]
    else:
        dilation_d = dilation_h = dilation_w = int(dilations)
    
    # Parse padding
    if isinstance(pads, (list, tuple)):
        if len(pads) == 6:
            pad_d_front, pad_d_back = pads[0], pads[1]
            pad_top, pad_bottom = pads[2], pads[3]
            pad_left, pad_right =  pads[4], pads[5]
        elif len(pads) == 3:
            pad_d_front = pad_d_back = pads[0]
            pad_top = pad_bottom = pads[1]
            pad_left = pad_right = pads[2]
        else:
            pad_val = pads[0]
            pad_d_front = pad_d_back = pad_top = pad_bottom = pad_left = pad_right = pad_val
    else:
        pad_val = int(pads)
        pad_d_front = pad_d_back = pad_top = pad_bottom = pad_left = pad_right = pad_val
    
    # Handle data format
    if data_format not in ["NCDHW", "NDHWC"]:
        raise ValueError("Unsupported data_format: {}".format(data_format))

    if data_format == "NDHWC":
        # Input is NDHWC, need to permute to NCDHW
        x_torch = x_torch.permute(0, 4, 1, 2, 3)
        # Filter is DHWCN (kernel_d, kernel_h, kernel_w, in_channels/groups, out_channels)
        # Need to permute to (out_channels, in_channels/groups, kernel_d, kernel_h, kernel_w)
        filter_torch = filter_torch.permute(4, 3, 0, 1, 2)     
    
    # Pad input if needed
    pad_d = min(pad_d_front, pad_d_back)
    pad_h = min(pad_top, pad_bottom)
    pad_w = min(pad_left, pad_right)
    
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        x_torch = F.pad(x_torch, [pad_w, pad_w, pad_h, pad_h, pad_d, pad_d])
    
    # Perform 3D convolution using PyTorch
    y_torch = F.conv3d(
        input=x_torch,
        weight=filter_torch,
        bias=bias_torch,
        stride=[stride_d, stride_h, stride_w],
        padding=0,
        dilation=[dilation_d, dilation_h, dilation_w],
        groups=groups
    )
    
    # Multiply by scale
    scale_torch = scale_torch.view(1, -1, 1, 1, 1)
    y_torch = torch.mul(y_torch, scale_torch)
    
    # Convert back to original data format if needed
    if data_format == "NDHWC":
        # Output is NCDHW, need to permute back to NDHWC
        y_torch = y_torch.permute(0, 2, 3, 4, 1)
    
    # Get output dtype from kwargs
    output_dtype = kwargs.get('output_dtypes')[0]
    
    # Convert output to numpy with appropriate dtype
    if output_dtype.name == 'float16':
        y_out = due_fp16_overflow(y_torch.numpy()).astype(np(np.float16))
    elif output_dtype.name == 'float32':
        y_out = y_torch.numpy().astype(np.float32)
    elif output_dtype.name == 'bfloat16':
        y_out = due_fp16_overflow(y_torch.numpy()).astype(BFLOAT16)
    elif output_dtype.name == 'hifloat8':
        y_out = y_torch.numpy().astype(HIFLOAT8)
    elif output_dtype.name == 'float8_e4m3fn':
        y_out = y_torch.numpy().astype(FLOAT8_E4M3FN)
    else:
        raise ValueError(
                    f"Unsupported output dtype: {output_dtype}. "
                    "Supported dtypes: float16, float32, bfloat16, hifloat8, float8_e4m3fn"
                    )
    
    return y_out
