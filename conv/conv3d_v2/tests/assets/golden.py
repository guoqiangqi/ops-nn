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
    HIFLOAT8 = np.dtype("float8_e5m2")
    FLOAT8_E4M3FN = np.dtype("float8_e4m3fn")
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
        out = out.astype(HIFLOAT8)
    elif output_dtype == "float8_e4m3fn":
        out = out.astype(FLOAT8_E4M3FN)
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
    groups=1,  # attributes
    data_format="NDHWC",
    pad_mode="SPECIFIC",
    enable_hf32=False,  # optional attributes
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

    # Get input format for reference
    input_formats = kwargs.get("input_formats", ["NCDHW", "NCDHW"])
    input_data_format, input_filter_format = (
        input_formats[0],
        input_formats[1],
    )
    if input_data_format == "NDHWC":
        # Convert to NCDHW for calculation
        x = x.transpose(0, 4, 1, 2, 3)
    if input_filter_format == "DHWCN":
        # Convert to NCDHW for calculation
        filter = filter.transpose(4, 3, 0, 1, 2)

    # Determine calculation dtype for precision
    # Handle HF32 mode: when enable_hf32=True and input is float32, use reduced precision
    if enable_hf32 and x_dtype.name == "float32":
        # HF32 mode: use float32 but with reduced mantissa precision
        calc_dtype = np.float32
        # Apply HF32 precision simulation to inputs
        x = simulate_hf32_precision(x.astype(np.float32))
        filter = simulate_hf32_precision(filter.astype(np.float32))
    else:
        calc_dtype = np.float64 if x_dtype.name == "float32" else np.float32
        # Convert to calculation dtype
        x = x.astype(calc_dtype)
        filter = filter.astype(calc_dtype)

    # Convert to torch tensors
    x_torch = torch.from_numpy(x)
    filter_torch = torch.from_numpy(filter)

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
            dilation_d, dilation_h, dilation_w = (
                dilations[2],
                dilations[3],
                dilations[4],
            )
        elif len(dilations) == 3:
            dilation_d, dilation_h, dilation_w = (
                dilations[0],
                dilations[1],
                dilations[2],
            )
        else:
            dilation_d = dilation_h = dilation_w = dilations[0]
    else:
        dilation_d = dilation_h = dilation_w = int(dilations)

    # Parse padding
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
            pad_d_front = pad_d_back = pad_top = pad_bottom = pad_left = pad_right = (
                pad_val
            )
    else:
        pad_val = int(pads)
        pad_d_front = pad_d_back = pad_top = pad_bottom = pad_left = pad_right = pad_val

    # Handle pad_mode for different padding modes
    if pad_mode.upper() == "VALID":
        # VALID mode: no padding
        pad_d_front = pad_d_back = pad_top = pad_bottom = pad_left = pad_right = 0
    elif pad_mode.upper() == "SAME":
        # SAME mode: calculate padding to keep output size same as input
        # For 3D convolution, we need to calculate padding for each dimension
        # This is a simplified implementation - actual SAME padding depends on input size
        # For now, we'll use the provided pads if available, otherwise calculate
        if pads is None or all(p == 0 for p in pads):
            # Calculate SAME padding
            # Note: This is a simplified calculation
            # In practice, SAME padding should be calculated based on input size, kernel size, stride, dilation
            pad_d_front = pad_d_back = (dilation_d * (filter.shape[2] - 1)) // 2
            pad_top = pad_bottom = (dilation_h * (filter.shape[3] - 1)) // 2
            pad_left = pad_right = (dilation_w * (filter.shape[4] - 1)) // 2
    elif pad_mode.upper() == "SAME_UPPER":
        # SAME_UPPER: prefer more padding at the beginning
        if pads is None or all(p == 0 for p in pads):
            pad_d_front = (dilation_d * (filter.shape[2] - 1) + 1) // 2
            pad_d_back = (dilation_d * (filter.shape[2] - 1)) // 2
            pad_top = (dilation_h * (filter.shape[3] - 1) + 1) // 2
            pad_bottom = (dilation_h * (filter.shape[3] - 1)) // 2
            pad_left = (dilation_w * (filter.shape[4] - 1) + 1) // 2
            pad_right = (dilation_w * (filter.shape[4] - 1)) // 2
    elif pad_mode.upper() == "SAME_LOWER":
        # SAME_LOWER: prefer more padding at the end
        if pads is None or all(p == 0 for p in pads):
            pad_d_front = (dilation_d * (filter.shape[2] - 1)) // 2
            pad_d_back = (dilation_d * (filter.shape[2] - 1) + 1) // 2
            pad_top = (dilation_h * (filter.shape[3] - 1)) // 2
            pad_bottom = (dilation_h * (filter.shape[3] - 1) + 1) // 2
            pad_left = (dilation_w * (filter.shape[4] - 1)) // 2
            pad_right = (dilation_w * (filter.shape[4] - 1) + 1) // 2
    # SPECIFIC mode: use the provided pads (already parsed above)

    # Update pads list with calculated values for consistency
    pads = [pad_d_front, pad_d_back, pad_top, pad_bottom, pad_left, pad_right]

    # Get output format and dtype from kwargs
    output_dtypes = kwargs.get("output_dtypes", ["float32"])
    output_dtype = output_dtypes[0]
    output_formats = kwargs.get("output_formats", ["NCDHW"])
    output_format = output_formats[0]
    short_soc_version = kwargs.get("short_soc_version", "")

    # Handle data format
    if data_format not in ["NCDHW", "NDHWC"]:
        raise ValueError("Unsupported data_format: {}".format(data_format))
    
    if data_format == "NDHWC":
        x_torch = x_torch.permute(0, 4, 1, 2, 3)
        filter_torch = filter_torch.permute(4, 3, 0, 1, 2)

    # Check if we should use TensorFlow or PyTorch
    is_v121_conv3d = (short_soc_version in ["Ascend910_96", "Ascend950"])
    is_tf_golden = (groups == 1 and dilation_d == 1 and not is_v121_conv3d)

    if is_tf_golden:
        # Use TensorFlow implementation (same as opstest)
        import tensorflow as tf

        tf.compat.v1.disable_eager_execution()

        if input_data_format == "NCDHW" and data_format == "NDHWC":
            x = x.transpose((0, 2, 3, 4, 1))
        filter = filter.transpose((2, 3, 4, 1, 0))

        if list(pads) == [0, 0, 0, 0, 0, 0]:
            padding = "VALID"
        else:
            padding = "SAME"

        tensor_x = tf.compat.v1.placeholder(x.dtype, shape=dedx_np.shape)
        tensor_filter = tf.compat.v1.placeholder(filter.dtype, shape=filter.shape)
        tf_conv3d_result = tf.compat.v1.nn.conv3d(
            tensor_x,
            tensor_filter,
            strides=[1, stride_d, stride_h, stride_w, 1],
            padding=padding,
            data_format=data_format,
            dilations=[1, dilation_d, dilation_h, dilation_w, 1],
        )
        feed_dict = {tensor_x: x, tensor_filter: filter}
        init_op = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init_op)
            out = sess.run(tf_conv3d_result, feed_dict=feed_dict)

        # Add bias if needed
        if bias is not None and not is_v121_conv3d:
            bias = bias.astype(np.float32)
            tensor_bias = tf.compat.v1.placeholder(bias.dtype, shape=bias.shape)
            tf_conv3d_result = tf.compat.v1.nn.bias_add(out, tensor_bias)
            feed_dict[tensor_bias] = bias
            init_op = tf.compat.v1.global_variables_initializer()
            with tf.compat.v1.Session() as sess:
                sess.run(init_op)
                out = sess.run(tf_conv3d_result, feed_dict=feed_dict)
                sess.close()
        if data_format == "NDHWC":
            out = out.transpose((0, 2, 3, 4, 1))  # NCDHW

    else:
        # Use PyTorch implementation
        # dedx > NCDHW
        # filter to NCDHW
        dedx_np = x_torch.numpy().astype(np.float32)
        # filter to NCDHW
        filter_np = filter_torch.numpy().astype(np.float32)

        # For PyTorch implementation, we need to handle padding properly
        # PyTorch conv3d expects symmetric padding, so we:
        # 1. Use min(pad_front, pad_back) for PyTorch's padding parameter
        # 2. Manually pad the extra amount on the appropriate side

        # Calculate symmetric padding for PyTorch
        sym_pad_d = min(pad_d_front, pad_d_back)
        sym_pad_h = min(pad_top, pad_bottom)
        sym_pad_w = min(pad_left, pad_right)

        # Calculate extra padding needed on each side
        extra_pad_d_front = max(0, pad_d_front - pad_d_back)
        extra_pad_d_back = max(0, pad_d_back - pad_d_front)
        extra_pad_top = max(0, pad_top - pad_bottom)
        extra_pad_bottom = max(0, pad_bottom - pad_top)
        extra_pad_left = max(0, pad_left - pad_right)
        extra_pad_right = max(0, pad_right - pad_left)

        # Apply manual padding for asymmetric part
        input_pad = np.pad(
            dedx_np,
            (
                (0, 0),  # batch dimension
                (0, 0),  # channel dimension
                (extra_pad_d_front, extra_pad_d_back),  # depth dimension
                (extra_pad_top, extra_pad_bottom),  # height dimension
                (extra_pad_left, extra_pad_right),  # width dimension
            ),
            "constant",
            constant_values=(0, 0),
        )
        input_torch = torch.from_numpy(input_pad)
        weight_torch = torch.from_numpy(filter_np)
        bias_torch = None
        if bias is not None and is_v121_conv3d:
            bias_torch = torch.from_numpy(bias.astype(np.float32))

        stridedhw = [stride_d, stride_h, stride_w]
        dilationdhw = [dilation_d, dilation_h, dilation_w]
        # Use symmetric padding for PyTorch conv3d
        pad_torch = [sym_pad_d, sym_pad_h, sym_pad_w]

        # out Shape in Torch is NCDHW
        out = torch.nn.functional.conv3d(
            input_torch,
            weight_torch,
            bias_torch,
            stride=stridedhw,
            padding=pad_torch,
            dilation=dilationdhw,
            groups=groups,
        ).numpy()

    # Convert output to numpy
    out = convert_output_dtype(out, output_dtype, enable_hf32)

    # Handle output format conversion if needed
    if output_format == "NDC1HWC0":
        # Convert to NDC1HWC0 format
        target_shape = kwargs.get("stc_outputs", None)
        out = to_NDC1HWC0(out, data_format, target_shape)
    elif output_format == "NDHWC" and data_format == "NCDHW":
        # Convert from NCDHW to NDHWC
        out = out.transpose((0, 2, 3, 4, 1))
    elif output_format == "NCDHW" and data_format == "NDHWC":
        # Convert from NDHWC to NCDHW
        out = out.transpose((0, 4, 1, 2, 3))
    elif output_format == "DHWCN":
        # Convert to DHWCN format
        out = out.transpose((2, 3, 4, 1, 0))

    return out
