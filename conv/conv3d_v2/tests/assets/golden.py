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

# Control whether to use TensorFlow golden (default: False)
# Set to True to use TensorFlow implementation (same as opstest)
# Set to False to use PyTorch implementation

__golden__ = {
    "kernel": {
        "conv3dv2": "conv3d_v2_golden",
        "conv3d_v2": "conv3d_v2_golden"
    }
}


def due_fp16_overflow(data):
    """Overflow interception"""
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


def convert_output_dtype(out, output_dtype, enable_hf32=False):

    BFLOAT16 = np.dtype("bfloat16")
    # Handle different output dtypes
    if output_dtype == "float16":
        out = due_fp16_overflow(out).astype(np.float16)
    elif output_dtype == "float32":
        out = out.astype(np.float32)
        # Apply HF32 precision simulation if enabled
        if enable_hf32:
            out = simulate_hf32_precision(out)
    elif output_dtype == "bfloat16":
        out = due_fp16_overflow(out).astype(BFLOAT16)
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
        raise ValueError(
            f"Unsupported output dtype: {output_dtype}. "
            "Supported dtypes: float16, float32, bfloat16, hifloat8, float8_e4m3fn"
        )

    return out


def ceil_div(a, b):
    return (a + b - 1) // b


def align(a, b):
    return ceil_div(a, b) * b


def determine_c0(dtype, target_shape):
    if dtype in ["float16", "bfloat16"]:
        return 16
    elif dtype in [
        "float8_e4m3fn",
        "float8_e5m2",
        "float4_e2m1",
        "float4_e1m2",
        "hifloat8",
    ]:
        return 32
    else:
        return 16


def to_NDC1HWC0(data, ori_format, target_shape):
    ori_shape = data.shape
    if len(ori_shape) != 5:
        raise RuntimeError("to_NDC1HWC0: ori_format must be 5D format")

    n_index, d_index, h_index, w_index, c_index = (
        ori_format.index("N"),
        ori_format.index("D"),
        ori_format.index("H"),
        ori_format.index("W"),
        ori_format.index("C"),
    )
    n, d, h, w, c = (
        ori_shape[n_index],
        ori_shape[d_index],
        ori_shape[h_index],
        ori_shape[w_index],
        ori_shape[c_index],
    )

    c0 = determine_c0(data.dtype.name, target_shape)
    c1 = ceil_div(c, c0)

    data = data.reshape((n, d, h, w, c1, c0))
    data = data.transpose(n_index, d_index, h_index, w_index, c1, c0)

    if c1 * c0 > c:
        num_2_padding_in_c = c1 * c0 - c
        zero_padding_array = np.zeros(
            (n, d, h, w, num_2_padding_in_c), dtype=data.dtype
        )
        data = np.concatenate((data, zero_padding_array), axis=1)

    return data


def is_ascend950(short_soc_version):
    """Check if the target is Ascend 950PR/950DT"""
    return (short_soc_version == "Ascend950")


def is_atlas_a2_a3(short_soc_version):
    """Check if the target is Atlas A2/A3 series"""
    return (short_soc_version == "Ascend910B")


def process_formats_a2_a3(x, filter, input_formats, input_ori_shapes, groups):
    """
    处理A2/A3系列的格式转换
    约束：
    - x支持: NCDHW, NDC1HWC0
    - filter支持: NCDHW, FRACTAL_Z_3D
    - 不支持DHWCN格式
    """
    x_np = x.copy()
    filter_np = filter.copy()
    
    input_data_format, input_filter_format = input_formats[0], input_formats[1]
    
    if input_data_format == "NDC1HWC0":
        if input_ori_shapes is not None:
            x_np = to_NCDHW_from_NDC1HWC0(x_np, input_ori_shapes[0])
    
    if input_filter_format == "FRACTAL_Z_3D":
        if input_ori_shapes is not None:
            filter_np = to_NCDHW_from_FRACTAL_Z_3D(filter_np, input_ori_shapes[1], groups)
    
    return x_np, filter_np


def process_formats_a5(x, filter, input_formats):
    """
    处理Ascend 950PR/950DT (A5)的格式转换
    约束：
    - x支持: NCDHW, NDHWC
    - filter支持: NCDHW, DHWCN
    """
    x_np = x.copy()
    filter_np = filter.copy()
    
    input_data_format, input_filter_format = input_formats[0], input_formats[1]
    
    if input_data_format == "NDHWC":
        x_np = x_np.transpose(0, 4, 1, 2, 3)
    
    if input_filter_format == "DHWCN":
        filter_np = filter_np.transpose(4, 3, 0, 1, 2)
    
    return x_np, filter_np


def process_output_format_a2_a3(out, output_format, input_format, output_ori_shapes):
    """
    处理A2/A3系列的输出格式转换
    约束：
    - y支持: NCDHW, NDC1HWC0
    """
    if output_format == "NDC1HWC0":
        if output_ori_shapes is not None:
            target_shape = output_ori_shapes[0]
            out = to_NDC1HWC0_from_NCDHW(out, target_shape)
    elif output_format == "NCDHW" and input_format == "NDHWC":
        out = out.transpose((0, 4, 1, 2, 3))
    
    return out


def process_output_format_a5(out, output_format, input_format):
    """
    处理Ascend 950PR/950DT (A5)的输出格式转换
    约束：
    - y支持: NCDHW, NDHWC, DHWCN
    """
    if output_format == "NDHWC" and input_format == "NCDHW":
        out = out.transpose((0, 2, 3, 4, 1))
    elif output_format == "NCDHW" and input_format == "NDHWC":
        out = out.transpose((0, 4, 1, 2, 3))
    
    return out


def to_NCDHW_from_NDC1HWC0(data, ori_shape):
    """Convert from NDC1HWC0 to NCDHW format"""
    n, d, h, w, c = ori_shape
    c0 = determine_c0(data.dtype.name, None)
    c1 = (c + c0 - 1) // c0
    
    data = data.reshape((n, d, h, w, c1, c0))
    data = data.transpose(0, 4, 1, 2, 3)
    data = data.reshape((n, c, d, h, w))
    
    return data


def to_NCDHW_from_FRACTAL_Z_3D(data, ori_shape, groups=1):
    """Convert from FRACTAL_Z_3D to NCDHW format"""
    n, c_in, d, h, w = ori_shape
    c0 = 16
    c1 = (c_in + c0 - 1) // c0
    
    cube_k = 16
    cube_n1 = 16
    cube_n0 = 16
    
    data = data.reshape((n, c1, d, h, w, cube_n1, cube_n0))
    data = data.transpose(0, 1, 2, 3, 4, 5, 6)
    data = data.reshape((n, c_in, d, h, w))
    
    return data


def to_NDC1HWC0_from_NCDHW(data, ori_shape):
    """Convert from NCDHW to NDC1HWC0 format"""
    n, c, d, h, w = ori_shape
    c0 = determine_c0(data.dtype.name, None)
    c1 = (c + c0 - 1) // c0
    
    data = data.reshape((n, c, d, h, w))
    data = data.transpose(0, 2, 3, 4, 1)
    data = data.reshape((n, d, h, w, c1, c0))
    
    return data


def to_FRACTAL_Z_3D_from_NCDHW(data, ori_shape, groups=1):
    """Convert from NCDHW to FRACTAL_Z_3D format"""
    n, c_out, d, h, w = ori_shape
    c0 = 16
    c1 = (c_out + c0 - 1) // c0
    
    cube_k = 16
    cube_n1 = 16
    cube_n0 = 16
    
    data = data.reshape((n, c_out, d, h, w))
    data = data.transpose(0, 1, 2, 3, 4)
    data = data.reshape((n, c1, d, h, w, cube_n1, cube_n0))
    
    return data


def conv3d_v2_golden(
    x,
    filter,
    bias=None,
    scale=None,
    offset=None,
    offset_w=None,
    strides=None,
    pads=None,
    dilations=None,
    groups=1,
    pad_mode="SPECIFIC",
    enable_hf32=False,
    **kwargs,
):
    """
    Kernel golden for conv3d_v2.
    All parameters follow @conv3d_v2_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    """
    import torch
    import torch.nn.functional as F

    x_dtype = x.dtype
    filter_dtype = filter.dtype
    
    short_soc_version = kwargs.get("short_soc_version", "")
    is_950 = is_ascend950(short_soc_version)
    is_a2_a3 = is_atlas_a2_a3(short_soc_version)
    
    input_formats = kwargs.get("input_formats", ["NCDHW", "NCDHW"])
    input_dtypes = kwargs.get("input_dtypes", ["float32", "float32"])
    x_dtype_str = input_dtypes[0]
    filter_dtype_str = input_dtypes[1]
    
    input_ori_shapes = kwargs.get("input_ori_shapes", None)
    
    if is_a2_a3:
        x_np, filter_np = process_formats_a2_a3(x, filter, input_formats, input_ori_shapes, groups)
    else:
        x_np, filter_np = process_formats_a5(x, filter, input_formats)
    
    if enable_hf32 and x_dtype_str == "float32":
        calc_dtype = np.float32
        x_np = simulate_hf32_precision(x_np.astype(np.float32))
        filter_np = simulate_hf32_precision(filter_np.astype(np.float32))
    else:
        calc_dtype = np.float64 if x_dtype_str == "float32" else np.float32
        x_np = x_np.astype(calc_dtype)
        filter_np = filter_np.astype(calc_dtype)
    
    if bias is not None:
        bias_np = bias.astype(calc_dtype)
    else:
        bias_np = None
    
    if scale is not None:
        scale_np = scale.astype(np.float32)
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
    
    if is_a2_a3:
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
    else:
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
    input_format = input_formats[0]
    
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
        constant_values=(0, 0),
    )
    
    input_torch = torch.from_numpy(input_pad)
    weight_torch = torch.from_numpy(filter_np)
    bias_torch = torch.from_numpy(bias_np) if bias_np is not None else None
    
    stridedhw = [stride_d, stride_h, stride_w]
    dilationdhw = [dilation_d, dilation_h, dilation_w]
    pad_torch = [sym_pad_d, sym_pad_h, sym_pad_w]
    
    out = torch.nn.functional.conv3d(
        input_torch,
        weight_torch,
        bias_torch,
        stride=stridedhw,
        padding=pad_torch,
        dilation=dilationdhw,
        groups=groups,
    ).numpy()
    
    if scale_np is not None:
        out = out * scale_np
    
    out = convert_output_dtype(out, output_dtype, enable_hf32)
    
    output_ori_shapes = kwargs.get("output_ori_shapes", None)
    
    if is_a2_a3:
        out = process_output_format_a2_a3(out, output_format, input_format, output_ori_shapes)
    else:
        out = process_output_format_a5(out, output_format, input_format)
    
    return out
