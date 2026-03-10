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
        "conv3d_transpose_v2": "conv3d_transpose_v2_golden"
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


def conv3d_transpose_v2_golden(input_size_tensor, out_backprop, filter, # inputs
                                  bias=None, offset_w=None,  
                                  input_size=None, strides=None, pads=None, dilations=None, groups=1,  # attributes
                                  data_format="NDHWC", output_padding=None,  # optional attributes
                                  **kwargs):
    '''
    Kernel golden for conv3d_transpose_v2.
    All parameters follow @conv3d_transpose_v2_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    '''
    import torch

    out_backprop_dtype = out_backprop.dtype
    filter_dtype = filter.dtype
    
    # Determine calculation dtype for precision
    calc_dtype = np.float64 if out_backprop_dtype.name == 'float32' else np.float32
    calc_dtype_torch = torch.float64 if out_backprop_dtype.name == np.float32 else torch.float32

    # Convert to calculation dtype
    out_backprop = out_backprop.astype(calc_dtype)
    filter = filter.astype(calc_dtype)
    
    # Parse attributes
    if strides is None:
        strides = [1, 1, 1]
    if dilations is None:
        dilations = [1, 1, 1]
    if pads is None:
        pads = [0, 0, 0, 0, 0, 0]
    if output_padding is None:
        output_padding = [0, 0, 0]
    
    # Parse strides and dilations
    if len(strides) == 5:
        stride_d, stride_h, stride_w = strides[1], strides[2], strides[3]
    elif len(strides) == 3:
        stride_d, stride_h, stride_w = strides[0], strides[1], strides[2]
    else:
        stride_d, stride_h, stride_w = int(strides), int(strides), int(strides)
    
    if len(dilations) == 5:
        dilation_d, dilation_h, dilation_w = dilations[1], dilations[2], dilations[3]
    elif len(dilations) == 3:
        dilation_d, dilation_h, dilation_w = dilations[0], dilations[1], dilations[2]
    else:
        dilation_d, dilation_h, dilation_w = int(dilations), int(dilations), int(dilations)
    
    # Parse padding
    if len(pads) == 6:
        pad_d_front = int(pads[0])
        pad_d_back = int(pads[1])
        pad_top = int(pads[2])
        pad_bottom = int(pads[3])
        pad_left = int(pads[4])
        pad_right = int(pads[5])
    elif len(pads) == 3:
        pad_d_front = int(pads[0])
        pad_d_back = int(pads[0])
        pad_top = int(pads[1])
        pad_bottom = int(pads[1])
        pad_left = int(pads[2])
        pad_right = int(pads[2])
    else:
        pad_val = int(pads)
        pad_d_front = pad_d_back = pad_top = pad_bottom = pad_left = pad_right = pad_val
    
    # Parse output_padding
    if len(output_padding) == 3:
        output_padding_d, output_padding_h, output_padding_w = output_padding[0], output_padding[1], output_padding[2]
    else:
        output_padding_d = output_padding_h = output_padding_w = int(output_padding)
    
    # Get filter shape
    if data_format == "NCDHW":
        filter_n, filter_c, filter_d, filter_h, filter_w = filter.shape
    elif data_format == "NDHWC":
        filter_n, filter_d, filter_h, filter_w, filter_c = filter.shape
    else:
        raise ValueError("Unsupported data_format: {}".format(data_format))
    
    # Infer input_size from out_backprop shape if not provided
    if input_size is None:
        # Infer from output shape
        if data_format == "NCDHW":
            batch_size = out_backprop.shape[0]
            input_d = out_backprop.shape[2] * stride_d + (filter_d - 1) * dilation_d - pad_d_front - pad_d_back + output_padding_d
            input_h = out_backprop.shape[3] * stride_h + (filter_h - 1) * dilation_h - pad_top - pad_bottom + output_padding_h
            input_w = out_backprop.shape[4] * stride_w + (filter_w - 1) * dilation_w - pad_left - pad_right + output_padding_w
            input_c = filter_c * groups
            input_size = [batch_size, input_c, input_d, input_h, input_w]
        else:  # NDHWC
            batch_size = out_backprop.shape[0]
            input_d = out_backprop.shape[1] * stride_d + (filter_d - 1) * dilation_d - pad_d_front - pad_d_back + output_padding_d
            input_h = out_backprop.shape[2] * stride_h + (filter_h - 1) * dilation_h - pad_top - pad_bottom + output_padding_h
            input_w = out_backprop.shape[3] * stride_w + (filter_w - 1) * dilation_w - pad_left - pad_right + output_padding_w
            input_c = filter_c * groups
            input_size = [batch_size, input_d, input_h, input_w, input_c]
    
    # Handle data format
    if data_format == "NCDHW":
        # Filter is NCDHW
        filter_torch = torch.from_numpy(filter)
        out_backprop_torch = torch.from_numpy(out_backprop)
    elif data_format == "NDHWC":
        # Filter is NDHWC, need to permute to NCDHW
        filter_torch = torch.from_numpy(filter).permute(4, 3, 0, 1, 2)
        out_backprop_torch = torch.from_numpy(out_backprop).permute(0, 4, 1, 2, 3)
    else:
        raise ValueError("Unsupported data_format: {}".format(data_format))
    
    # Compute padding for conv_transpose3d
    pad_d = min(pad_d_front, pad_d_back)
    pad_h = min(pad_top, pad_bottom)
    pad_w = min(pad_left, pad_right)
    
    # Perform 3D transpose convolution using PyTorch
    y_torch = torch.nn.functional.conv_transpose3d(
        input=out_backprop_torch,
        weight=filter_torch,
        stride=[stride_d, stride_h, stride_w],
        padding=[pad_d, pad_h, pad_w],
        output_padding=[output_padding_d, output_padding_h, output_padding_w],
        dilation=[dilation_d, dilation_h, dilation_w],
        groups=groups
    )
    
    # Crop to input_size if needed
    if data_format == "NCDHW":
        y_torch = y_torch[:, :, :input_size[2], :input_size[3], :input_size[4]]
    else:  # NDHWC
        y_torch = y_torch[:, :input_size[1], :input_size[2], :input_size[3], :input_size[4]]
    
    # Convert back to original data format if needed
    if data_format == "NDHWC":
        # Output is NCDHW, need to permute back to NDHWC
        y_torch = y_torch.permute(0, 2, 3, 4, 1)
    
    # Handle bias
    if bias is not None:
        bias = bias.astype(calc_dtype)
        bias_torch = torch.from_numpy(bias)
        # Add bias
        if data_format == "NCDHW":
            y_torch = y_torch + bias_torch.view(1, -1, 1, 1, 1)
        else:  # NDHWC
            y_torch = y_torch + bias_torch.view(1, 1, 1, 1, -1)
    
    # Convert output to numpy with appropriate dtype
    output_dtype = out_backprop_dtype if out_backprop_dtype.name in ['float16', 'float32'] else filter_dtype
    
    # Handle different output dtypes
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
    
    return y_out
