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
Golden function for conv3d_transpose_v2 operator.
All the parameters (names and order) follow @conv3d_transpose_v2_def.cpp without outputs.
All the input Tensors are numpy.ndarray.

Args:
    input_size: Input size tensor (1D array with shape [5] containing N, D, H, W, C)
    x: Input tensor (out_backprop)
    filter: Filter tensor (conv_filter)
    bias: Bias tensor (optional, may be None)
    offset_w: Offset weight tensor (optional, may be None)
    strides: Strides for D, H, W dimensions (list of 5 integers)
    pads: Padding values (list of 6 integers: [d_front, d_back, h_top, h_bottom, w_left, w_right])
    dilations: Dilations for D, H, W dimensions (list of 5 integers, default [1,1,1,1,1])
    groups: Number of groups (int, default 1)
    data_format: Data format string (default "NDHWC"), must be "NDHWC" or "NCDHW"
    output_padding: Output padding (list of 5 integers, default [0,0,0,0,0])
    offset_x: Reserved field (int, default 0)
    enable_hf32: Enable HF32 precision simulation (bool, default False)
    **kwargs: Extended context including:
        - input_dtypes: List[dtype] - input data types
        - input_ori_shapes: List[tuple] - original input shapes
        - input_formats: List[str] - input formats (e.g., ['ND', 'NCDHW', 'NCDHW', 'ND', 'ND'])
        - input_ori_formats: List[str] - original input formats
        - output_dtypes: List[dtype] - output data types
        - output_ori_shapes: List[tuple] - original output shapes
        - output_formats: List[str] - output formats (e.g., ['NCDHW', 'NDHWC'])
        - output_ori_formats: List[str] - original output formats
        - full_soc_version: Full SoC version (e.g., 'Ascend910B2')
        - short_soc_version: Short SoC version (e.g., 'Ascend910B')
        - testcase_name: Name of the test case

Returns:
    output: Output tensor in the specified output format

Supported dtypes (from _def.cpp and README.md):
    - x: FLOAT16, BFLOAT16, FLOAT32, HIFLOAT8, FLOAT8_E4M3FN
    - filter: FLOAT16, BFLOAT16, FLOAT32, HIFLOAT8, FLOAT8_E4M3FN
    - bias: FLOAT16, FLOAT32
    - y: FLOAT16, BFLOAT16, FLOAT32, HIFLOAT8, FLOAT8_E4M3FN

Supported formats (from _def.cpp and README.md):
    - x: NCDHW, NDHWC
    - filter: NCDHW, NDHWC, DHWCN
    - y: NCDHW, NDHWC
"""

import numpy as np

__golden__ = {
    "kernel": {
        "conv3d_transpose_v2": "conv3d_transpose_v2_golden"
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


def process_input_formats(x, filter, input_formats):
    """
    Process format conversion for inputs.
    Constraints (from README.md):
    - x supports: NCDHW, NDHWC
    - filter supports: NCDHW, NDHWC, DHWCN
    
    All inputs are converted to NCDHW format for PyTorch computation.
    """
    input_data_format = input_formats[0]
    input_filter_format = input_formats[1]

    if input_data_format == NDHWC_FORMAT:
        x = x.transpose(0, 4, 1, 2, 3)

    if input_filter_format == NDHWC_FORMAT:
        filter = filter.transpose(0, 4, 1, 2, 3)
    elif input_filter_format == "DHWCN":
        filter = filter.transpose(3, 4, 0, 1, 2)

    return x, filter


def process_output_format(out, output_format):
    """
    Process output format conversion.
    Constraints (from README.md):
    - y supports: NCDHW, NDHWC (same format as x)
    
    Output from PyTorch is NCDHW, convert to target format.
    """
    if output_format == NDHWC_FORMAT:
        out = out.transpose(0, 2, 3, 4, 1)

    return out


def conv3d_transpose_v2_golden(input_size, x, filter, bias=None, offset_w=None,
                                *,
                                strides,
                                pads,
                                dilations=(1, 1, 1, 1, 1),
                                groups=1,
                                data_format=NDHWC_FORMAT,
                                output_padding=(0, 0, 0, 0, 0),
                                offset_x: int = 0,
                                enable_hf32: bool = False,
                                **kwargs,
                            ):
    """
    Kernel golden for conv3d_transpose_v2.
    All parameters follow @conv3d_transpose_v2_def.cpp without outputs.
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

    x_np, filter_np = process_input_formats(x, filter, input_formats)

    if enable_hf32 and x_dtype_str == FP32_STR:
        calc_dtype = np.float32
        x_np = simulate_hf32_precision(x_np.astype(np.float32))
        filter_np = simulate_hf32_precision(filter_np.astype(np.float32))
    else:
        calc_dtype = np.float64 if x_dtype_str == FP32_STR else np.float32
        x_np = x_np.astype(calc_dtype)
        filter_np = filter_np.astype(calc_dtype)

    if bias is not None:
        bias_np = bias.astype(calc_dtype)
    else:
        bias_np = None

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

    if isinstance(output_padding, (list, tuple)):
        if len(output_padding) == 5:
            opad_d, opad_h, opad_w = output_padding[d_index], output_padding[h_index], output_padding[w_index]
        elif len(output_padding) == 3:
            opad_d, opad_h, opad_w = output_padding[0], output_padding[1], output_padding[2]
        else:
            opad_d = opad_h = opad_w = output_padding[0]
    else:
        opad_d = opad_h = opad_w = int(output_padding)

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

    input_torch = torch.from_numpy(x_np)
    weight_torch = torch.from_numpy(filter_np)
    bias_torch = torch.from_numpy(bias_np) if bias_np is not None else None

    y_torch = torch.nn.functional.conv_transpose3d(
        input=input_torch,
        weight=weight_torch,
        bias=bias_torch,
        stride=(stride_d, stride_h, stride_w),
        padding=(pad_d, pad_h, pad_w),
        output_padding=(opad_d, opad_h, opad_w),
        dilation=(dilation_d, dilation_h, dilation_w),
        groups=groups,
    )

    out = y_torch.numpy()

    output_dtype = output_dtypes[0]
    output_format = output_formats[0]

    out = convert_output_dtype(out, output_dtype, enable_hf32)

    out = process_output_format(out, output_format)

    return out
