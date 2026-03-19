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


def simulate_hf32_precision(data):
    """
    Simulate HF32 (Half Float 32) precision.
    HF32 uses float32 format but with reduced mantissa (10 bits like float16).
    """
    if data.dtype == np.float32:
        sign = np.sign(data)
        abs_data = np.abs(data)
        max_val = np.max(abs_data)
        if max_val > 0:
            scale = 2**10 / max_val
            quantized = np.round(abs_data * scale) / scale
            result = quantized * sign
            return result.astype(np.float32)
    return data


def convert_output_dtype(out, output_dtype, enable_hf32=False):
    # Handle different output dtypes
    if output_dtype == "float16":
        out = due_fp16_overflow(out).astype(np.float16)
    elif output_dtype == "float32":
        out = out.astype(np.float32)
        # Apply HF32 precision simulation if enabled
        if enable_hf32:
            out = simulate_hf32_precision(out)
    elif output_dtype == "bfloat16":
        try:
            from ml_dtypes import bfloat16
        except ModuleNotFoundError:
            raise RuntimeError("ml_dtypes is needed to support bfloat16 dtype! "
                            "Please install with `pip3 install ml-dtypes`")
        out = due_fp16_overflow(out).astype(bfloat16)
    elif output_dtype == "hifloat8":
        try:
            from en_dtypes import hifloat8
        except ModuleNotFoundError:
            raise RuntimeError("en_dtypes is needed to support hifloat8 dtype! "
                            "Please install with `pip3 install en-dtypes`")
        except ImportError:
            raise RuntimeError("Please upgrade en_dtypes to v0.0.3 at least to support hifloat8 dtype! "
                            "Command is `pip3 install --upgrade en-dtypes`")
        out = out.astype(hifloat8)
    elif output_dtype == "float8_e4m3fn":
        try:
            # noinspection PyUnresolvedReferences
            from ml_dtypes import float8_e4m3fn
        except ModuleNotFoundError:
            raise RuntimeError("ml_dtypes is needed to support float8_e4m3fn dtype!!! "
                            "Please install with `pip3 install ml-dtypes`")
        out = out.astype(float8_e4m3fn)
    else:
        out = out.astype(np.float32)
        
    return out


def convert_input_format(data, data_format):
    """Convert input tensor from src_format to target_format"""

    if data_format == "NDHWC":
        # NDHWC --> NCDHW
        data = data.transpose(0, 4, 1, 2, 3)

    if data_format == "DHWCN":
        # DHWCN --> NCDHW
        data = data.transpose(3, 4, 0, 1, 2)
    
    return data


def convert_output_format(data, output_format):
    """Convert output tensor from src_format to target_format"""
    
    if output_format == "NDHWC":
        # NCDHW --> NDHWC
        data = data.transpose(0, 2, 3, 4, 1)
    
    return data


def validate_dtype_groups(dtype, groups):
    """Validate dtype and groups combination"""
    if groups == 1:
        supported_dtypes = ['float16', 'bfloat16', 'float32', 'hifloat8', 'float8_e4m3fn']
    else:
        supported_dtypes = ['float16', 'bfloat16', 'float32']
    
    if dtype not in supported_dtypes:
        raise ValueError(
            f"Unsupported dtype {dtype} for groups={groups}. "
            f"Supported dtypes: {supported_dtypes}"
        )


def conv3d_transpose_v2_golden(input_size_tensor, out_backprop, filter,
                                  bias=None, offset_w=None,
                                  input_size=None, strides=None, pads=None, dilations=None, groups=1,
                                  output_padding=None,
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
    
    input_formats = kwargs.get('input_formats', ['NDHWC'])
    output_dtypes = kwargs.get('output_dtypes', ['float16'])
    
    input_format, filter_format = input_formats[1], input_formats[2]
    
    out_backprop_dtype = out_backprop.dtype
    filter_dtype = filter.dtype
    
    validate_dtype_groups(out_backprop_dtype.name, groups)
    
    calc_dtype = np.float64 if out_backprop_dtype.name == 'float32' else np.float32
    calc_dtype_torch = torch.float64 if out_backprop_dtype.name == np.float32 else torch.float32
    
    out_backprop = out_backprop.astype(calc_dtype)
    filter = filter.astype(calc_dtype)
    
    if strides is None:
        strides = [1, 1, 1]
    if dilations is None:
        dilations = [1, 1, 1]
    if pads is None:
        pads = [0, 0, 0, 0, 0, 0]
    if output_padding is None:
        output_padding = [0, 0, 0]
    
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
    
    if isinstance(output_padding, (list, tuple)):
        if len(output_padding) == 5:
            output_padding_d, output_padding_h, output_padding_w = output_padding[2], output_padding[3], output_padding[4]
        elif len(output_padding) == 3:
            output_padding_d, output_padding_h, output_padding_w = output_padding[0], output_padding[1], output_padding[2]
        else:
            output_padding_d = output_padding_h = output_padding_w = output_padding[0]
    else:
        output_padding_d = output_padding_h = output_padding_w = int(output_padding)
    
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
    
    filter = convert_input_format(filter, input_format)
    filter_torch = torch.from_numpy(filter)
    out_backprop = convert_input_format(out_backprop, filter_format)
    out_backprop_torch = torch.from_numpy(out_backprop)
    
    pad_d = min(pad_d_front, pad_d_back)
    pad_h = min(pad_top, pad_bottom)
    pad_w = min(pad_left, pad_right)
    
    y_torch = torch.nn.functional.conv_transpose3d(
        input=out_backprop_torch,
        weight=filter_torch,
        stride=(stride_d, stride_h, stride_w),
        padding=(pad_d, pad_h, pad_w),
        output_padding=(output_padding_d, output_padding_h, output_padding_w),
        dilation=(dilation_d, dilation_h, dilation_w),
        groups=groups
    )
    
    if bias is not None:
        bias = bias.astype(calc_dtype)
        bias_torch = torch.from_numpy(bias)
        y_torch = y_torch + bias_torch.view(1, -1, 1, 1, 1)
    out = y_torch.numpy()

    output_dtypes = kwargs.get("output_dtypes", ["float32"])
    output_dtype = output_dtypes[0]
    output_formats = kwargs.get("output_formats", ["NCHW"])
    output_format = output_formats[0]

    out = convert_output_dtype(out, output_dtype, enable_hf32=False)

    if output_format != "NCDHW":
        target_shape = kwargs.get('stc_outputs', None)
        out = convert_output_format(out, "NCDHW", output_format, target_shape)

    return out
