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
import torch

__golden__ = {
    "kernel": {
        "conv2dv2": "conv2d_v2_golden",
        "conv2d_v2": "conv2d_v2_golden"
    },
    "aclnn": {
        "aclnnConvolution": "aclnn_convolution_golden"
    }
}

FP32_STR = "float32"
NCHW_FORMAT = "NCHW"


def get_conv_dim(x_shape, filter_shape):
    """
    Determine convolution dimension from input and filter shapes.
    Returns: 1, 2, or 3
    """
    x_spatial_dims = len(x_shape) - 2
    filter_spatial_dims = len(filter_shape) - 2
    return max(x_spatial_dims, filter_spatial_dims)


def tensor_to_numpy(t):
    """Convert torch tensor or numpy array to numpy array, handling special dtypes."""
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        dtype_str = str(t.dtype)
        if any(s in dtype_str for s in ['hifloat8', 'float8', 'float4', 'int4', 'bfloat16']):
            return t.float().numpy()
        try:
            return t.numpy()
        except RuntimeError:
            return t.float().numpy()
    return np.asarray(t)


def to_float32(t):
    """Convert torch tensor or numpy array to float32."""
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        dtype_str = str(t.dtype)
        if any(s in dtype_str for s in ['hifloat8', 'float8', 'float4', 'int4', 'bfloat16']):
            return t.float()
        return t.to(torch.float32)
    return t.astype(np.float32)


def due_fp16_overflow(data):
    """Overflow interception for float16
    Clips values to the finite range of float16: [-65504, 65504]
    """
    # Maximum finite value for float16 (FP16)
    FP16_MAX_FINITE = 65504
    # Minimum finite value for float16 (FP16)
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
        # HF32 format details:
        # - Sign bit: 1 bit
        # - Exponent: 5 bits  
        # - Mantissa: 11 bits (stored) + 1 implicit bit = 12 bits precision
        # - Total: 1 + 5 + 12 = 18 bits used (but stored in 16 bits)
        # When converting from FP32 to HF32:
        # 1. Right shift by 11 to remove lower 11 bits of mantissa (keep sign + exp + upper mantissa)
        # 2. Add 1 for rounding (to nearest even)
        # 3. Right shift by 1 to complete the rounding operation
        # 4. Left shift by 12 to restore the original bit alignment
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
        "int8": (np.int8, False),
        "int32": (np.int32, False),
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


def process_formats_a5(x, filter, input_formats, conv_dim):
    """
    Process format conversion for Ascend 950PR/950DT (A5).
    Supports 1D, 2D, 3D convolutions.
    """
    input_data_format, input_filter_format = input_formats[0], input_formats[1]
    
    if conv_dim == 2:
        if input_data_format == "NHWC":
            x = x.transpose(0, 3, 1, 2)
        if input_filter_format == "HWCN":
            filter = filter.transpose(3, 2, 0, 1)
    elif conv_dim == 3:
        if input_data_format == "NDHWC":
            x = x.transpose(0, 4, 1, 2, 3)
        if input_filter_format == "DHWNC":
            filter = filter.transpose(4, 3, 0, 1, 2)
    
    return x, filter


def process_output_format_a5(out, output_format, conv_dim):
    """
    Process output format conversion for Ascend 950PR/950DT (A5).
    Supports 1D, 2D, 3D convolutions.
    """
    if conv_dim == 2 and output_format == "NHWC":
        out = out.transpose((0, 2, 3, 1))
    elif conv_dim == 3 and output_format == "NDHWC":
        out = out.transpose((0, 2, 3, 4, 1))
    
    return out


def get_ori_pad_from_pad_mode(x_np, filter_np, pads, pad_mode, strides, dilations, conv_dim):
    """
    Calculate original padding values based on pad_mode.
    Supports 1D, 2D, 3D convolutions.
    
    Args:
        x_np: Input feature map numpy array
        filter_np: Weight filter numpy array
        pads: Padding value, can be None, scalar, list
        pad_mode: Padding mode, supports "SPECIFIC", "VALID", "SAME", "SAME_UPPER", "SAME_LOWER"
        strides: Stride values for each spatial dimension
        dilations: Dilation values for each spatial dimension
        conv_dim: Convolution dimension (1, 2, or 3)
    
    Returns:
        List of padding pairs for each dimension (e.g., [(pad_top, pad_bottom), (pad_left, pad_right)])
    """
    def conv_ceil_div(a, b):
        return (a + b - 1) // b if b != 0 else 0

    in_spatial = x_np.shape[2:]
    k_spatial = filter_np.shape[2:]
    
    num_dims = conv_dim
    pad_pairs = []
    
    pad_mode_upper = pad_mode.upper()
    
    for i in range(num_dims):
        in_size = in_spatial[i] if i < len(in_spatial) else 1
        k_size = k_spatial[i] if i < len(k_spatial) else 1
        stride = strides[i] if i < len(strides) else 1
        dilation = dilations[i] if i < len(dilations) else 1
        
        if pad_mode_upper == "SPECIFIC":
            if isinstance(pads, (list, tuple)):
                if len(pads) >= 2 * num_dims:
                    pad_start = int(pads[2 * i])
                    pad_end = int(pads[2 * i + 1])
                elif len(pads) >= num_dims:
                    pad_start = pad_end = int(pads[i])
                else:
                    pad_val = int(pads[0])
                    pad_start = pad_end = pad_val
            else:
                pad_val = int(pads)
                pad_start = pad_end = pad_val
        elif pad_mode_upper == "VALID":
            pad_start = pad_end = 0
        else:
            pad_total = (conv_ceil_div(in_size, stride) - 1) * stride + dilation * (k_size - 1) - in_size + 1
            if pad_mode_upper == "SAME" or pad_mode_upper == "SAME_UPPER":
                if pad_mode_upper == "SAME":
                    pad_total = max(0, pad_total)
                pad_end = conv_ceil_div(pad_total, 2)
                pad_start = pad_total - pad_end
            else:
                pad_start = conv_ceil_div(pad_total, 2)
                pad_end = pad_total - pad_start
        
        pad_pairs.append((pad_start, pad_end))
    
    return pad_pairs


def conv2d_v2_golden(x, filter, bias=None, offset_w=None,
                    *,
                    strides: list,
                    pads: list = [0, 0, 0, 0],
                    dilations: list = [1, 1, 1, 1],
                    groups: int = 1,
                    data_format: str = NCHW_FORMAT,
                    offset_x: int = 0,
                    pad_mode: str = "SPECIFIC",
                    enable_hf32: bool = False,
                    **kwargs,
                ):
    """
    Kernel golden for conv2d_v2.
    Supports 1D, 2D, 3D convolutions based on input tensor dimensions.
    All parameters follow @conv2d_v2_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    """
    import torch
    import torch.nn.functional as F
    
    input_formats = kwargs.get("input_formats", [NCHW_FORMAT, NCHW_FORMAT])
    input_format = input_formats[0]

    x_dtype_str = x.dtype.name 
    filter_dtype_str = filter.dtype.name
    
    conv_dim = get_conv_dim(x.shape, filter.shape)
    
    x_np, filter_np = process_formats_a5(x, filter, input_formats, conv_dim)
    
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
    
    def parse_param_list(param, num_dims):
        if isinstance(param, (list, tuple)):
            if len(param) == 2 * num_dims + 2:
                return [int(param[2 + i]) for i in range(num_dims)]
            elif len(param) == num_dims:
                return [int(p) for p in param]
            elif len(param) == 2:
                return [int(param[0]), int(param[1])] if num_dims == 2 else [int(param[0])] * num_dims
            else:
                return [int(param[0])] * num_dims
        else:
            return [int(param)] * num_dims
    
    stride_list = parse_param_list(strides, conv_dim)
    dilation_list = parse_param_list(dilations, conv_dim)
    
    pad_pairs = get_ori_pad_from_pad_mode(x_np, filter_np, pads, pad_mode, stride_list, dilation_list, conv_dim)
    
    input_torch = torch.from_numpy(x_np)
    weight_torch = torch.from_numpy(filter_np)
    bias_torch = torch.from_numpy(bias_np) if bias_np is not None else None
    
    torch_pad = []
    for pad_start, pad_end in pad_pairs:
        torch_pad.extend([pad_start, pad_end])
    
    if any(p > 0 for p in torch_pad):
        pad_value = float(offset_x) if offset_x != 0 else 0.0
        torch_pad_reversed = torch_pad[::-1]
        input_torch = F.pad(input_torch, torch_pad_reversed, "constant", pad_value)
    
    if conv_dim == 1:
        out = torch.nn.functional.conv1d(
            input_torch,
            weight_torch,
            bias=bias_torch,
            stride=stride_list[0],
            padding=0,
            dilation=dilation_list[0],
            groups=groups,
        ).numpy()
    elif conv_dim == 2:
        out = torch.nn.functional.conv2d(
            input_torch,
            weight_torch,
            bias=bias_torch,
            stride=stride_list,
            padding=0,
            dilation=dilation_list,
            groups=groups,
        ).numpy()
    elif conv_dim == 3:
        out = torch.nn.functional.conv3d(
            input_torch,
            weight_torch,
            bias=bias_torch,
            stride=stride_list,
            padding=0,
            dilation=dilation_list,
            groups=groups,
        ).numpy()

    output_dtypes = kwargs.get("output_dtypes", [FP32_STR])
    output_dtype = output_dtypes[0]
    output_formats = kwargs.get("output_formats", [NCHW_FORMAT])
    output_format = output_formats[0]

    out = convert_output_dtype(out, output_dtype, enable_hf32)
    
    out = process_output_format_a5(out, output_format, conv_dim)
    
    return out


def aclnn_convolution_golden(
    input_tensor,
    weight_tensor,
    bias_tensor=None,
    stride: list = [1, 1],
    padding: list = [0, 0],
    dilation: list = [1, 1],
    transposed: bool = False,
    output_padding: list = [0, 0],
    groups: int = 1,
    output_tensor=None,
    cube_math_type: int = 0,
    enable_hf32: bool = False,
    **kwargs
):
    """
    ACLNN API golden for aclnnConvolution.
    Supports 1D, 2D, 3D convolutions based on input tensor dimensions.
    All parameters follow aclnnConvolutionGetWorkspaceSize C header signature order.
    All input Tensors can be torch.Tensor or numpy.ndarray.
    kwargs may contain: tensor_dtypes, tensor_formats, short_soc_version, testcase_name.
    
    Args:
        input_tensor: Input feature map (N, C, ...) - spatial dims determine conv dimension
        weight_tensor: Weight tensor (OutC, InC/groups, ...)
        bias_tensor: Bias tensor (OutC) or None
        stride: Convolution stride list
        padding: Padding list
        dilation: Dilation list
        transposed: Whether this is transposed convolution
        output_padding: Output padding for transposed conv
        groups: Number of groups for grouped convolution
        output_tensor: Pre-allocated output tensor (not used in golden generation)
        cube_math_type: Cube computation type (0=default)
        enable_hf32: Enable HF32 precision simulation for float32 inputs/outputs
    
    Note: Parameters are passed by position order from TTK, matching C header signature.
          Default values are for documentation purpose only.
    """
    import torch.nn.functional as F
    
    input_shape = input_tensor.shape if isinstance(input_tensor, torch.Tensor) else input_tensor.shape
    weight_shape = weight_tensor.shape if isinstance(weight_tensor, torch.Tensor) else weight_tensor.shape
    conv_dim = get_conv_dim(input_shape, weight_shape)
    
    input_dtype_str = str(input_tensor.dtype) if isinstance(input_tensor, torch.Tensor) else input_tensor.dtype.name
    weight_dtype_str = str(weight_tensor.dtype) if isinstance(weight_tensor, torch.Tensor) else weight_tensor.dtype.name
    
    need_upcast = False
    if 'hifloat8' in input_dtype_str or 'hifloat8' in weight_dtype_str:
        need_upcast = True
    elif 'bfloat16' in input_dtype_str:
        need_upcast = True
    
    if need_upcast:
        input_tensor = to_float32(input_tensor)
        weight_tensor = to_float32(weight_tensor)
        if bias_tensor is not None:
            bias_tensor = to_float32(bias_tensor)
    
    if isinstance(input_tensor, np.ndarray):
        input_tensor = torch.from_numpy(input_tensor)
    if isinstance(weight_tensor, np.ndarray):
        weight_tensor = torch.from_numpy(weight_tensor)
    if bias_tensor is not None and isinstance(bias_tensor, np.ndarray):
        bias_tensor = torch.from_numpy(bias_tensor)
    
    if enable_hf32 and input_dtype_str == 'torch.float32':
        input_np = input_tensor.numpy()
        weight_np = weight_tensor.numpy()
        input_np = simulate_hf32_precision(input_np.astype(np.float32))
        weight_np = simulate_hf32_precision(weight_np.astype(np.float32))
        input_tensor = torch.from_numpy(input_np)
        weight_tensor = torch.from_numpy(weight_np)
    
    def ensure_list(param, num_dims):
        if isinstance(param, (list, tuple)):
            if len(param) == num_dims:
                return list(param)
            elif len(param) == 1:
                return [int(param[0])] * num_dims
            return list(param)
        return [int(param)] * num_dims
    
    stride = ensure_list(stride, conv_dim)
    padding = ensure_list(padding, conv_dim)
    dilation = ensure_list(dilation, conv_dim)
    output_padding = ensure_list(output_padding, conv_dim)
    
    conv_funcs = {
        1: (F.conv1d, F.conv_transpose1d),
        2: (F.conv2d, F.conv_transpose2d),
        3: (F.conv3d, F.conv_transpose3d),
    }
    
    conv_fn, conv_transpose_fn = conv_funcs[conv_dim]
    
    if transposed:
        out = conv_transpose_fn(
            input_tensor,
            weight_tensor,
            bias=bias_tensor,
            stride=stride,
            padding=padding,
            dilation=dilation,
            output_padding=output_padding,
            groups=groups,
        )
    else:
        out = conv_fn(
            input_tensor,
            weight_tensor,
            bias=bias_tensor,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
    
    output_dtype = kwargs.get('tensor_dtypes', ['float32'])[-1]
    
    if output_dtype == 'hifloat8':
        from ttk.utilities import numpy_hifloat8
        out = out.numpy().astype(numpy_hifloat8(), copy=False)
    elif output_dtype == 'float32' and enable_hf32:
        out_np = out.numpy()
        out_np = simulate_hf32_precision(out_np.astype(np.float32))
        out = torch.from_numpy(out_np).to(torch.float32)
    else:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        target_dtype = dtype_map.get(output_dtype, torch.bfloat16)
        out = out.to(target_dtype)
    
    return out
