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


def convert_output_dtype(out, output_dtype, enable_hf32=False):

    BFLOAT16 = np.dtype('bfloat16')
    HIFLOAT8 = np.dtype('float8_e5m2')
    FLOAT8_E4M3FN = np.dtype('float8_e4m3fn')
    
    if output_dtype == "float16":
        out = due_fp16_overflow(out).astype(np.float16)
    elif output_dtype == "float32":
        out = out.astype(np.float32)
        if enable_hf32:
            out = simulate_hf32_precision(out)
    elif output_dtype == "bfloat16":
        out = due_fp16_overflow(out).astype(BFLOAT16)
    elif output_dtype == "hifloat8":
        out = out.astype(HIFLOAT8)
    else:
        raise ValueError(
            f"Unsupported output dtype: {output_dtype}. "
            "Supported dtypes: float16, float32, bfloat16, hifloat8"
        )

    return out


def is_ascend950():
    """Check if platform is Ascend 950PR/950DT"""
    import os
    soc_version = os.environ.get('SOC_VERSION', '')
    return soc_version in ['Ascend910B', 'Ascend910B2', 'Ascend910B3', 'Ascend910B4']


def is_atlas_a2_a3():
    """Check if platform is Atlas A2/A3"""
    import os
    soc_version = os.environ.get('SOC_VERSION', '')
    return soc_version in ['Ascend310P1', 'Ascend310P2', 'Ascend310P3', 'Ascend310P4']


def due_fp16_overflow(data):
    """Overflow interception for float16"""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


def ceil_div(a, b):
    """Ceiling division"""
    return (a + b - 1) // b


def align(value, c0):
    """Align value to c0"""
    return ((value + c0 - 1) // c0) * c0


def determine_c0(dtype, target_shape=None):
    """Determine C0 based on dtype and target shape"""
    if dtype == "float16":
        return 16
    elif dtype == "float32":
        return 16
    elif dtype == "bfloat16":
        return 16
    elif dtype == "int32":
        return 16
    elif dtype == "int8":
        return 32
    elif dtype == "uint8":
        return 32
    elif target_shape and target_shape[-1] > 0:
        return target_shape[-1]
    else:
        return 16


def to_NDC1HWC0(data, ori_format, target_shape=None):
    """Convert from NDHWC/NCDHW to NDC1HWC0 format"""
    ori_shape = data.shape
    if len(ori_shape) > 5:
        raise RuntimeError(f"to_NDC1HWC0 doesn't support {len(ori_shape)}D shape")
    
    c0 = determine_c0(data.dtype.name, target_shape)
    
    if "D" in ori_format:
        n, d, c, h, w = ori_shape[ori_format.index("N")], ori_shape[ori_format.index("D")], \
                           ori_shape[ori_format.index("C")], ori_shape[ori_format.index("H")], \
                           ori_shape[ori_format.index("W")]
    else:
        raise ValueError(f"Unsupported ori_format: {ori_format}")
    
    c1 = ceil_div(c, c0)
    data = data.transpose((ori_format.index("N"), ori_format.index("C"), 
                             ori_format.index("D"), ori_format.index("H"), ori_format.index("W")))
    
    num_2_padding_in_cin = c1 * c0 - c
    zero_padding_array = np.zeros((n, num_2_padding_in_cin, d, h, w), dtype=data.dtype)
    data = np.concatenate((data, zero_padding_array), axis=1)
    
    data = data.reshape((n, c1, c0, d, h, w)).transpose(0, 3, 1, 4, 5, 2)
    return data


def convert_input_format(data, src_format, target_format):
    """Convert input tensor from src_format to target_format"""
    if src_format == target_format:
        return data
    
    if src_format == "NDHWC" and target_format == "NCDHW":
        return data.transpose(0, 4, 1, 2, 3)
    elif src_format == "NCDHW" and target_format == "NDHWC":
        return data.transpose(0, 2, 3, 4, 1)
    else:
        raise ValueError(f"Unsupported format conversion: {src_format} -> {target_format}")


def convert_output_format(data, src_format, target_format, target_shape=None):
    """Convert output tensor from src_format to target_format"""
    if src_format == target_format:
        return data
    
    if target_format == "NDC1HWC0":
        return to_NDC1HWC0(data, src_format, target_shape)
    elif src_format == "NCDHW" and target_format == "NDHWC":
        return data.transpose(0, 2, 3, 4, 1)
    elif src_format == "NCDHW" and target_format == "DHWCN":
        return data.transpose(2, 3, 4, 1, 0)
    elif src_format == "NDHWC" and target_format == "NCDHW":
        return data.transpose(0, 4, 1, 2, 3)
    elif src_format == "NDHWC" and target_format == "DHWCN":
        return data.transpose(1, 2, 3, 4, 0)
    else:
        raise ValueError(f"Unsupported format conversion: {src_format} -> {target_format}")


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
    output_formats = kwargs.get('output_formats', ['NDHWC'])
    input_dtypes = kwargs.get('input_dtypes', ['float16'])
    output_dtypes = kwargs.get('output_dtypes', ['float16'])
    
    input_format, filter_format = input_formats[0], input_formats[1]
    output_format = output_formats[0]
    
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
    
    if filter_format == "NCDHW":
        filter_n, filter_c, filter_d, filter_h, filter_w = filter.shape
    elif filter_format == "NDHWC":
        filter_n, filter_d, filter_h, filter_w, filter_c = filter.shape
    else:
        raise ValueError("Unsupported filter_format: {}".format(filter_format))
    
    if input_size is None:
        if input_format == "NCDHW":
            batch_size = out_backprop.shape[0]
            input_d = out_backprop.shape[2] * stride_d + (filter_d - 1) * dilation_d - pad_d_front - pad_d_back + output_padding_d
            input_h = out_backprop.shape[3] * stride_h + (filter_h - 1) * dilation_h - - pad_top - pad_bottom + output_padding_h
            input_w = out_backprop.shape[4] * stride_w + (filter_w - 1) * dilation_w - pad_left - pad_right + output_padding_w
            input_c = filter_c * groups
            input_size = [batch_size, input_c, input_d, input_h, input_w]
        else:
            batch_size = out_backprop.shape[0]
            input_d = out_backprop.shape[1] * stride_d + (filter_d - 1) * dilation_d - pad_d_front - pad_d_back + output_padding_d
            input_h = out_backprop.shape[2] * stride_h + (filter_h - 1) * dilation_h - pad_top - pad_bottom + output_padding_h
            input_w = out_backprop.shape[3] * stride_w + (filter_w - 1) * dilation_w - pad_left - pad_right + output_padding_w
            input_c = filter_c * groups
            input_size = [batch_size, input_d, input_h, input_w, input_c]
    
    filter_torch = torch.from_numpy(filter)
    out_backprop_torch = torch.from_numpy(out_backprop)
    
    if filter_format == "NDHWC":
        filter_torch = filter_torch.permute(4, 3, 0, 1, 2)
        out_backprop_torch = out_backprop_torch.permute(0, 4, 1, 2, 3)
    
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
