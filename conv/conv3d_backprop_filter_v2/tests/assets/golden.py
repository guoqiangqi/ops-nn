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
"""
Golden function for conv3d_backprop_filter_v2 operator.
All the parameters (names and order) follow @conv3d_backprop_filter_v2_def.cpp without outputs.
All the input Tensors are numpy.ndarray.

Args:
    x: Input feature map tensor
    filter_size: Filter size tensor (1D array with shape [5] containing N, C, D, H, W)
    out_backprop: Output gradient tensor
    strides: Strides for D, H, W dimensions (list of 5 integers)
    pads: Padding values (list of 6 integers: [d_front, d_back, h_top, h_bottom, w_left, w_right])
    dilations: Dilations for D, H, W dimensions (list of 5 integers, default [1,1,1,1,1])
    groups: Number of groups (int, default 1)
    data_format: Data format string (default "NDHWC"), must be "NDHWC" or "NCDHW"
    enable_hf32: Enable HF32 precision simulation (bool, default False)
    **kwargs: Extended context including:
        - input_dtypes: List[dtype] - input data types
        - input_ori_shapes: List[tuple] - original input shapes
        - input_formats: List[str] - input formats (e.g., ['NCDHW', 'ND', 'NCDHW'])
        - input_ori_formats: List[str] - original input formats
        - output_dtypes: List[dtype] - output data types
        - output_ori_shapes: List[tuple] - original output shapes
        - output_formats: List[str] - output formats (e.g., ['NCDHW', 'NDHWC', 'DHWCN'])
        - output_ori_formats: List[str] - original output formats
        - full_soc_version: Full SoC version (e.g., 'Ascend910B2')
        - short_soc_version: Short SoC version (e.g., 'Ascend910B')
        - testcase_name: Name of the test case

Returns:
    output: Output tensor (filter gradient) in the specified output format

Supported dtypes (from _def.cpp and README.md):
    - x: FLOAT16, BFLOAT16, FLOAT32
    - out_backprop: FLOAT16, BFLOAT16, FLOAT32
    - y: FLOAT32 (only)

Supported formats (from _def.cpp and README.md):
    - x: NCDHW, NDHWC
    - out_backprop: NCDHW, NDHWC
    - y: NCDHW, NDHWC, DHWCN
"""

import numpy as np

__golden__ = {
    "kernel": {
        "conv3d_backprop_filter_v2": "conv3d_backprop_filter_v2_golden"
    }
}

FP32_STR = "float32"
NDHWC_FORMAT = "NDHWC"
NCDHW_FORMAT = "NCDHW"


def due_fp16_overflow(data):
    """Overflow interception for float16
    Clips values to the finite range of float16: [-65504, 65504]
    """
    FP16_MAX_FINITE = 65504
    FP16_MIN_FINITE = -65504
    data = np.maximum(data, FP16_MIN_FINITE)
    data = np.minimum(data, FP16_MAX_FINITE)
    return data


def simulate_hf32_precision(data):
    """
    Simulate HF32 (Half Float 32) precision.
    HF32 truncates lower 12 bits of float32 mantissa (keeping 11 bits with rounding).
    """
    if data.dtype == np.float32:
        input_hf32 = data.view(np.int32)
        input_hf32 = np.right_shift(np.right_shift(input_hf32, 11) + 1, 1)
        input_hf32 = np.left_shift(input_hf32, 12)
        return input_hf32.view(np.float32)
    return data


def convert_output_dtype(out, output_dtype, enable_hf32=False):
    dtype_map = {
        "float16": (np.float16, True),
        "float32": (np.float32, False),
        "bfloat16": ("ml_dtypes.bfloat16", True),
        "hifloat8": ("en_dtypes.hifloat8", False),
        "float8_e4m3fn": ("ml_dtypes.float8_e4m3fn", False),
    }

    dtype_info = dtype_map.get(output_dtype)
    if dtype_info is None:
        return out.astype(np.float32)

    dtype_ref, need_overflow = dtype_info
    if need_overflow:
        out = due_fp16_overflow(out)

    if isinstance(dtype_ref, str):
        module_name, dtype_name = dtype_ref.split(".")
        try:
            dtype_cls = getattr(__import__(module_name, fromlist=[dtype_name]), dtype_name)
        except (ImportError, AttributeError):
            raise RuntimeError(f"{module_name} is required for {output_dtype}. "
                               f"Install: pip install {module_name}")
        out = out.astype(dtype_cls)
    else:
        out = out.astype(dtype_ref)

    if output_dtype == FP32_STR and enable_hf32:
        out = simulate_hf32_precision(out)

    return out


def process_input_formats(x, out_backprop, input_formats):
    """
    Process format conversion for inputs.
    Constraints (from README.md):
    - x supports: NCDHW, NDHWC
    - out_backprop supports: NCDHW, NDHWC
    
    All inputs are converted to NCDHW format for PyTorch computation.
    """
    x_format = input_formats[0]
    out_backprop_format = input_formats[1]

    if x_format == NDHWC_FORMAT:
        x = x.transpose(0, 4, 1, 2, 3)

    if out_backprop_format == NDHWC_FORMAT:
        out_backprop = out_backprop.transpose(0, 4, 1, 2, 3)

    return x, out_backprop


def process_output_format(out, output_format):
    """
    Process output format conversion.
    Constraints (from README.md):
    - y supports: NCDHW, NDHWC, DHWCN
    
    Output from PyTorch autograd is NCDHW, convert to target format.
    """
    if output_format == NDHWC_FORMAT:
        out = out.transpose(0, 2, 3, 4, 1)
    elif output_format == "DHWCN":
        out = out.transpose(2, 3, 4, 1, 0)

    return out


def conv3d_backprop_filter_v2_golden(x, filter_size, out_backprop,
                                      *,
                                      strides,
                                      pads,
                                      dilations=(1, 1, 1, 1, 1),
                                      groups=1,
                                      data_format=NDHWC_FORMAT,
                                      enable_hf32=False,
                                      **kwargs,
                                  ):
    """
    Kernel golden for conv3d_backprop_filter_v2.
    All parameters follow @conv3d_backprop_filter_v2_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    """
    import torch

    input_formats = kwargs.get("input_formats", [NCDHW_FORMAT, NCDHW_FORMAT])
    output_dtypes = kwargs.get("output_dtypes", [FP32_STR])
    output_formats = kwargs.get("output_formats", [NCDHW_FORMAT])

    x_dtype_str = x.dtype.name

    x_np, out_backprop_np = process_input_formats(x, out_backprop, input_formats)

    if enable_hf32 and x_dtype_str == FP32_STR:
        calc_dtype = np.float32
        x_np = simulate_hf32_precision(x_np.astype(np.float32))
        out_backprop_np = simulate_hf32_precision(out_backprop_np.astype(np.float32))
    else:
        calc_dtype = np.float64 if x_dtype_str == FP32_STR else np.float32
        x_np = x_np.astype(calc_dtype)
        out_backprop_np = out_backprop_np.astype(calc_dtype)

    n_index = data_format.index("N")
    d_index = data_format.index("D")
    h_index = data_format.index("H")
    w_index = data_format.index("W")

    if isinstance(strides, (list, tuple)):
        if len(strides) == 5:
            stride_d, stride_h, stride_w = strides[d_index], strides[h_index], strides[w_index]
        elif len(strides) == 3:
            stride_d, stride_h, stride_w = strides[0], strides[1], strides[2]
        else:
            stride_d = stride_h = stride_w = strides[0]
    else:
        stride_d = stride_h = stride_w = int(strides)

    if isinstance(dilations, (list, tuple)):
        if len(dilations) == 5:
            dilation_d, dilation_h, dilation_w = dilations[d_index], dilations[h_index], dilations[w_index]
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

    pad_d = min(pad_d_front, pad_d_back)
    pad_h = min(pad_top, pad_bottom)
    pad_w = min(pad_left, pad_right)

    filter_size_list = list(filter_size)
    filter_format = kwargs.get("output_ori_formats", [NCDHW_FORMAT])[0]
    if filter_format == NCDHW_FORMAT:
        filter_n, filter_c, filter_d, filter_h, filter_w = filter_size_list
    else:
        filter_n, filter_d, filter_h, filter_w, filter_c = filter_size_list

    weight_data = np.random.uniform(-1, 1, (filter_n, filter_c, filter_d, filter_h, filter_w)).astype(np.float32)

    input_torch = torch.from_numpy(x_np.astype(np.float32))
    weight = torch.from_numpy(weight_data.astype(np.float32), requires_grad=True)
    out_backprop_torch = torch.from_numpy(out_backprop_np.astype(np.float32))

    out = torch.nn.functional.conv3d(
        input=input_torch,
        weight=weight,
        stride=(stride_d, stride_h, stride_w),
        padding=(pad_d, pad_h, pad_w),
        dilation=(dilation_d, dilation_h, dilation_w),
        groups=groups,
    )

    out.backward(out_backprop_torch, retain_graph=True)

    conv_result = weight.grad.detach().numpy()

    output_dtype = output_dtypes[0]
    output_format = output_formats[0]

    conv_result = convert_output_dtype(conv_result, output_dtype, enable_hf32)

    conv_result = process_output_format(conv_result, output_format)

    return conv_result
