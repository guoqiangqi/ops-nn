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
        "conv3d_backprop_input_v2": "conv3d_backprop_input_v2_golden"
    }
}


def due_fp16_overflow(data):
    """Overflow interception for float16"""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


def numpy_bfloat16():
    try:
        # noinspection PyUnresolvedReferences
        from ml_dtypes import bfloat16
    except ModuleNotFoundError:
        try:
            # noinspection PyUnresolvedReferences
            import tensorflow
            bfloat16 = tensorflow.bfloat16.as_numpy_dtype
        except ModuleNotFoundError:
            raise RuntimeError("ml-dtypes or tensorflow is needed to support bfloat16 dtype!!! "
                               "Please install with `pip3 install ml-dtypes` "
                               "or `pip3 install tensorflow`")
    # some older TF version (v1.15.0) bfp16 needs to convert to fp32 to calculate in numpy
    global BFP16_NEEDS_FP32_FOR_NPY
    if BFP16_NEEDS_FP32_FOR_NPY is None:
        test_array = numpy.array([1, 2, 3], dtype=bfloat16)
        try:
            numpy.max(test_array)
        except TypeError:
            # TypeError: No loop matching the specified signature
            # and casting was found for ufunc maximum
            BFP16_NEEDS_FP32_FOR_NPY = True
        else:
            BFP16_NEEDS_FP32_FOR_NPY = False
    return bfloat16


def numpy_hifloat8():
    try:
        # noinspection PyUnresolvedReferences
        from en_dtypes import hifloat8
        return hifloat8
    except ModuleNotFoundError:
        raise RuntimeError("en_dtypes is needed to support hifloat8 dtype!!! "
                           "Please install with `pip3 install en-dtypes`")
    except ImportError:
        raise RuntimeError("Please upgrade en_dtypes to v0.0.3 at least to support hifloat8 dtype!!! "
                           "Command is `pip3 install --upgrade en-dtypes`")


def numpy_float8_e4m3fn():
    try:
        # noinspection PyUnresolvedReferences
        from ml_dtypes import float8_e4m3fn
        return float8_e4m3fn
    except ModuleNotFoundError:
        raise RuntimeError("ml_dtypes is needed to support float8_e4m3fn dtype!!! "
                           "Please install with `pip3 install ml-dtypes`")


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
    
    # Get NDCHW dimensions
    if "D" in ori_format:
        n, d, c, h, w = ori_shape[ori_format.index("N")], ori_shape[ori_format.index("D")], \
                           ori_shape[ori_format.index("C")], ori_shape[ori_format.index("H")], \
                           ori_shape[ori_format.index("W")]
    else:
        raise ValueError(f"Unsupported ori_format: {ori_format}")
    
    c1 = ceil_div(c, c0)
    data = data.transpose((ori_format.index("N"), ori_format.index("C"), 
                             ori_format.index("D"), ori_format.index("H"), ori_format.index("W")))
    
    # Pad C dimension to C1*C0
    num_2_padding_in_cin = c1 * c0 - c
    zero_padding_array = np.zeros((n, num_2_padding_in_cin, d, h, w), dtype=data.dtype)
    data = np.concatenate((data, zero_padding_array), axis=1)
    
    # Reshape and transpose to NDC1HWC0
    data = data.reshape((n, c1, c0, d, h, w)).transpose(0, 3, 1, 4, 5, 2)
    return data


def conv3d_backprop_input_v2_golden(input_size_tensor, filter, out_backprop,  # inputs
                                       input_size=None, strides=None, pads=None, dilations=None, groups=1,  # attributes
                                       data_format="NDHWC", output_padding=None,  # optional attributes
                                       **kwargs):
    '''
    Kernel golden for conv3d_backprop_input_v2.
    All parameters follow @conv3d_backprop_input_v2_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    '''
    import torch

    filter_dtype = filter.dtype
    out_backprop_dtype = out_backprop.dtype
    
    # Determine calculation dtype for precision
    calc_dtype = np.float64 if filter_dtype.name == 'float32' else np.float32
    calc_dtype_torch = torch.float64 if filter_dtype.name == np.float32 else torch.float32

    # Convert to calculation dtype
    filter = filter.astype(calc_dtype)
    out_backprop = out_backprop.astype(calc_dtype)
    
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
    
    # Parse output_padding
    if isinstance(output_padding, (list, tuple)):
        if len(output_padding) == 5:
            output_padding_d, output_padding_h, output_padding_w = output_padding[2], output_padding[3], output_padding[4]
        elif len(output_padding) == 3:
            output_padding_d, output_padding_h, output_padding_w = output_padding[0], output_padding[1], output_padding[2]
        else:
            output_padding_d = output_padding_h = output_padding_w = output_padding[0]
    else:
        output_padding_d = output_padding_h = output_padding_w = int(output_padding)
    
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
        stride=(stride_d, stride_h, stride_w),
        padding=(pad_d, pad_h, pad_w),
        output_padding=(output_padding_d, output_padding_h, output_padding_w),
        dilation=(dilation_d, dilation_h, dilation_w),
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
    
    # Handle different output dtypes
    output_dtype = kwargs.get('output_dtypes')[0]

    if output_dtype == 'float16':
        y_out = due_fp16_overflow(y_torch.numpy()).astype(np.float16)
    elif output_dtype == 'float32':
        y_out = y_torch.numpy().astype(np.float32)
    elif output_dtype == 'bfloat16':
        y_out = due_fp16_overflow(y_torch.numpy()).astype(numpy_bfloat16())
    elif output_dtype == 'hifloat8':
        y_out = y_torch.numpy().astype(numpy_hifloat8())
    elif output_dtype == 'float8_e4m3fn':
        y_out = y_torch.numpy().astype(numpy_float8_e4m3fn())
    else:
        y_out = y_torch.numpy().astype(output_dtype)
    
    # Handle output format conversion
    output_format = kwargs.get('output_format', data_format)
    if output_format == "NDC1HWC0":
        # Convert to NDC1HWC0 format
        target_shape = kwargs.get('stc_outputs', None)
        y_out = to_NDC1HWC0(y_out, data_format, target_shape)
    elif output_format == "NCDHW":
        # Convert to NCDHW format
        if data_format == "NDHWC":
            y_out = y_out.transpose(0, 4, 1, 2, 3)
    
    return y_out
