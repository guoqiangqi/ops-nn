#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to License for details. You may not use this file except in compliance with License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in免 root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__golden__ = {
    "kernel": {
        "quant_conv3d": "quant_conv3d_golden"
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


def is_ascend950(short_soc_version):
    """Check if the target is Ascend 950PR/950DT"""
    return (short_soc_version == "Ascend950")


def process_formats(x, filter, input_formats):
    """
    处理Ascend 950PR/950DT的格式转换
    约束：
    - x支持: NCDHW, NDHWC
    - filter支持: NCDHW, DHWCN
    - 当x为NCDHW时，filter为NCDHW
    - 当x为NDHWC时，filter为DHWCN
    """
    x_np = x.copy()
    filter_np = filter.copy()
    
    input_data_format, input_filter_format = input_formats[0], input_formats[1]
    
    if input_data_format == "NDHWC":
        x_np = x_np.transpose(0, 4, 1, 2, 3)
    
    if input_filter_format == "DHWCN":
        filter_np = filter_np.transpose(4, 3, 0, 1, 2)
    
    return x_np, filter_np


def process_output_format(out, output_format, input_format):
    """
    处理Ascend 950PR/950DT的输出格式转换
    约束：
    - y支持: NCDHW, NDHWC
    - 当x为NCDHW时，y为NCDHW
    - 当x为NDHWC时，y为NDHWC
    """
    if output_format == "NDHWC" and input_format == "NCDHW":
        out = out.transpose((0, 2, 3, 4, 1))
    elif output_format == "NCDHW" and input_format == "NDHWC":
        out = out.transpose((0, 4, 1, 2, 3))
    
    return out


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


def quant_conv3d_golden(x, filter, scale, bias=None, offset_w=None,
                        strides=None, pads=None, dilations=None, groups=1,
                        pad_mode="SPECIFIC", offset_x=0, round_mode="rint",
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
    
    short_soc_version = kwargs.get("short_soc_version", "")
    
    input_formats = kwargs.get("input_formats", ["NCDHW", "NCDHW"])
    input_format = input_formats[0]
    
    input_dtypes = kwargs.get("input_dtypes", ["float32", "float32"])
    x_dtype_str = input_dtypes[0]
    filter_dtype_str = input_dtypes[1]
    
    x_np, filter_np = process_formats(x, filter, input_formats)
    
    calc_dtype = np.float64 if x_dtype_str == 'float32' else np.float32
    x_np = x_np.astype(calc_dtype)
    filter_np = filter_np.astype(calc_dtype)
    
    if bias is not None:
        bias_np = bias.astype(calc_dtype)
    else:
        bias_np = None
    
    if scale is not None:
        scale_np = scale.astype(np.float64)
    else:
        scale_np = None
    
    if strides is None:
        strides = [1, 1, 1]
    if dilations is None:
        dilations = [1, 1, 1]
    if pads is None:
        pads = [0, 0, 0, 0, 0, 0]
    
    if isinstance(strides, (list, tuple)):
        if len(strides) == 5:
            if input_format == "NCDHW":
                stride_d, stride_h, stride_w = strides[2], strides[3], strides[4]
            else:
                stride_d, stride_h, stride_w = strides[1], strides[2], strides[3]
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
    
    if isinstance(pads, (list, tuple)):
        if len(pads) == 6:
            pad_d_front, pad_d_back = pads[0], pads[1]
            pad_top, pad_bottom = pads[2], pads[3]
            pad_left, pad_right = pads[4], pads[5]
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
    
    if pad_mode.upper() == "VALID":
        pad_d_front = pad_d_back = pad_top = pad_bottom = pad_left = pad_right = 0
    elif pad_mode.upper() == "SAME":
        if pads is None or all(p == 0 for p in pads):
            pad_d_front = pad_d_back = (dilation_d * (filter_np.shape[2] - 1)) // 2
            pad_top = pad_bottom = (dilation_h * (filter_np.shape[3] - 1)) // 2
            pad_left = pad_right = (dilation_w * (filter_np.shape[4] - 1)) // 2
    elif pad_mode.upper() == "SAME_UPPER":
        if pads is None or all(p == 0 for p in pads):
            pad_d_front = (dilation_d * (filter_np.shape[2] - 1) + 1) // 2
            pad_d_back = (dilation_d * (filter_np.shape[2] - 1)) // 2
            pad_top = (dilation_h * (filter_np.shape[3] - 1) + 1) // 2
            pad_bottom = (dilation_h * (filter_np.shape[3] - 1)) // 2
            pad_left = (dilation_w * (filter_np.shape[4] - 1) + 1) // 2
            pad_right = (dilation_w * (filter_np.shape[4] - 1)) // 2
    elif pad_mode.upper() == "SAME_LOWER":
        if pads is None or all(p == 0 for p in pads):
            pad_d_front = (dilation_d * (filter_np.shape[2] - 1)) // 2
            pad_d_back = (dilation_d * (filter_np.shape[2] - 1) + 1) // 2
            pad_top = (dilation_h * (filter_np.shape[3] - 1)) // 2
            pad_bottom = (dilation_h * (filter_np.shape[3] - 1) + 1) // 2
            pad_left = (dilation_w * (filter_np.shape[4] - 1)) // 2
            pad_right = (dilation_w * (filter_np.shape[4] - 1) + 1) // 2
    
    pads = [pad_d_front, pad_d_back, pad_top, pad_bottom, pad_left, pad_right]
    
    output_dtypes = kwargs.get("output_dtypes", ["float32"])
    output_dtype = output_dtypes[0]
    output_formats = kwargs.get("output_formats", ["NCDHW"])
    output_format = output_formats[0]
    
    sym_pad_d = min(pad_d_front, pad_d_back)
    sym_pad_h = min(pad_top, pad_bottom)
    sym_pad_w = min(pad_left, pad_right)
    
    extra_pad_d_front = max(0, pad_d_front - pad_d_back)
    extra_pad_d_back = max(0, pad_d_back - pad_d_front)
    extra_pad_top = max(0, pad_top - pad_bottom)
    extra_pad_bottom = max(0, pad_bottom - pad_top)
    extra_pad_left = max(0, pad_left - pad_right)
    extra_pad_right = max(0, pad_right - pad_left)
    
    input_pad = np.pad(
        x_np,
        (
            (0, 0),
            (0, 0),
            (extra_pad_d_front, extra_pad_d_back),
            (extra_pad_top, extra_pad_bottom),
            (extra_pad_left, extra_pad_right),
        ),
        "constant",
        constant_values=(offset_x, offset_x),
    )
    
    input_torch = torch.from_numpy(input_pad)
    weight_torch = torch.from_numpy(filter_np)
    bias_torch = torch.from_numpy(bias_np) if bias_np is not None else None
    
    stridedhw = [stride_d, stride_h, stride_w]
    dilationdhw = [dilation_d, dilation_h, dilation_w]
    pad_torch = [sym_pad_d, sym_pad_h, sym_pad_w]
    
    out = torch.nn.functional.conv3d(input_torch, 
                                    weight_torch, 
                                    bias_torch, 
                                    stride=stridedhw, 
                                    padding=pad_torch,
                                    dilation=dilationdhw, 
                                    groups=groups)
                                    
    scale_tensor = torch.from_numpy(scale.astype(np.uint32).view(np.float32).reshape(1, scale.shape[0], 1, 1, 1))
    out = out * scale_tensor
    out = out.numpy()
    
    out = convert_output_dtype(out, output_dtype)
    
    out = process_output_format(out, output_format, input_format)
    
    return out
