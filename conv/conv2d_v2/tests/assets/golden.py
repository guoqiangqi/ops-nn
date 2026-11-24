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
Golden function for conv2d_v2 kernel.

Based on conv2d_v2_def.cpp:
- Inputs: x (REQUIRED), filter (REQUIRED), bias (OPTIONAL), offset_w (OPTIONAL)
- Output: y (REQUIRED)

Format and DataType support (DAV_3510 only):
- x: Format=NCHW/NHWC, DataType=BF16/FLOAT16/FLOAT/HIFLOAT8
- filter: Format=NCHW/HWCN, DataType=BF16/FLOAT16/FLOAT/HIFLOAT8
- bias: Format=ND, DataType=BF16/FLOAT16/FLOAT
- offset_w: Format=ND, DataType=INT8
- y(output): Format=NCHW/NHWC, DataType=BF16/FLOAT16/FLOAT/HIFLOAT8

Supported dtypes: float16, float32, bfloat16, hifloat8, float8_e4m3fn, int8, int32

GEIR (GE graph mode), based on conv/conv2d/op_graph/conv2d_proto.h (REG_OP(Conv2D)):
- Inputs: x (REQUIRED), filter (REQUIRED), bias (OPTIONAL), offset_w (OPTIONAL)
- Output: y (REQUIRED)
- Attributes: strides (REQUIRED), pads (REQUIRED), dilations {1, 1, 1, 1}, groups 1,
  data_format "NHWC", offset_x 0. No pad_mode/enable_hf32 attribute, offset_x is int8
  padding's fill value.

Format and DataType support:
- x: Format=NCHW/NHWC, DataType=FLOAT16/FLOAT/INT8/BF16/HIFLOAT8
- filter: Format=NCHW/HWCN, DataType=FLOAT16/FLOAT/INT8/BF16/HIFLOAT8
- bias: Format=ND, DataType=FLOAT16/FLOAT/INT32/BF16
- offset_w: Format=ND, DataType=INT8
- y(output): Format=NCHW/NHWC, DataType=FLOAT16/FLOAT/INT32/BF16/HIFLOAT8
  (INT32 for int8 x int8, accumulated exactly in float64)

Conv2D (GE graph mode) and Conv2DV2 (kernel mode) are two distinct operators that share
this single golden implementation - they differ only in attribute defaults.
"""

import numpy as np

__golden__ = {
    "kernel": {
        # Conv2D (GE graph mode) and Conv2DV2 (kernel mode) are two distinct operators
        # that share one golden implementation: both names point at the same function
        # object (see the GEIR section at the end of this file).
        "conv2dv2": "conv2d_v2_golden",
        "conv2d_v2": "conv2d_v2_golden",
        "conv2d": "conv2d_v2_golden",
        "Conv2D": "conv2d_v2_golden",
    },
}

# GEIR pathway spec registration (op_name = GE graph mode operator name Conv2D / conv2d):
# the golden is the same function object, the class only adds the GEIR tolerance.
__spec__ = {"conv2d": "Conv2DGeirSpec", "Conv2D": "Conv2DGeirSpec"}

FP32_STR = "float32"
NCHW_FORMAT = "NCHW"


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
    """Simulate HF32: round fp32 mantissa to 10 bits (19 bits total), RNE (round-to-nearest-even)."""
    bits = np.ascontiguousarray(data, dtype=np.float32).view(np.uint32)
    shift = 13
    mask = np.uint32((1 << shift) - 1)
    half = np.uint32(1 << (shift - 1))
    low = bits & mask
    base = bits & np.uint32(~mask & 0xFFFFFFFF)
    lsb = (bits >> np.uint32(shift)) & np.uint32(1)
    round_up = (low > half) | ((low == half) & (lsb == np.uint32(1)))
    rounded = base + round_up.astype(np.uint32) * np.uint32(1 << shift)
    return rounded.view(np.float32)
    return data


def _dtype_name_of(dtype_like):
    """Normalize the output_dtypes value received by the golden into a dtype name string.

    TTK may pass either the CSV string ("float16") or a numpy/ml_dtypes dtype object
    (e.g. float8_e4m3fn resolved to a dtype), or even a torch.dtype / torch_npu int
    code. The original implementation only looked up strings and silently fell back
    to float32, leaving the output unrounded for the target dtype (1 ulp on fp8).
    """
    if isinstance(dtype_like, str):
        return dtype_like
    name = getattr(dtype_like, "name", None)
    if isinstance(name, str) and name:
        return name
    if isinstance(dtype_like, int):
        return {
            256: "float32",
            257: "float16",
            258: "int8",
            283: "bfloat16",
            290: "hifloat8",
            292: "float8_e4m3fn",
        }.get(dtype_like, "float32")
    return str(dtype_like).split(".")[-1]


def convert_output_dtype(out, output_dtype, enable_hf32=False):
    output_dtype = _dtype_name_of(output_dtype)
    dtype_map = {
        "float16": (np.float16, True),
        "float32": (np.float32, False),
        # bfloat16 has the same exponent range as float32, so it must NOT be
        # clipped to the float16 finite range
        "bfloat16": ("ml_dtypes.bfloat16", False),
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
            dtype_cls = getattr(
                __import__(module_name, fromlist=[dtype_name]), dtype_name
            )
        except (ImportError, AttributeError):
            raise RuntimeError(
                f"{module_name} is required for {output_dtype}. "
                f"Install: pip install {module_name}"
            )
        out = out.astype(dtype_cls)
    else:
        out = out.astype(dtype_ref)

    return out


def process_formats_a5(x, filter, input_formats):
    """
    Process format conversion for DAV_3510.
    Constraints:
    - x supports: NCHW, NHWC
    - filter supports: NCHW, HWCN, NHWC
    """
    input_data_format, input_filter_format = input_formats[0], input_formats[1]

    if input_data_format == "NHWC":
        x = x.transpose(0, 3, 1, 2)

    if input_filter_format == "HWCN":
        filter = filter.transpose(3, 2, 0, 1)
    elif input_filter_format == "NHWC":
        filter = filter.transpose(0, 3, 1, 2)

    return x, filter


def process_output_format_a5(out, output_format):
    """
    Process output format conversion for DAV_3510.
    Constraints:
    - y supports: NCHW (when x is NCHW) or NHWC (when x is NHWC)
    """
    if output_format == "NHWC":
        out = out.transpose((0, 2, 3, 1))

    return out


def get_ori_pad_from_pad_mode(
    x_np, filter_np, pads, pad_mode, stride_h, stride_w, dilation_h, dilation_w
):
    """
    Calculate original padding values based on pad_mode, corresponding to C++ GetOriPadFromPadMode.

    Args:
        x_np: Input feature map numpy array
        filter_np: Weight filter numpy array
        pads: Padding value, can be None, scalar, list of 2 [V, V] or list of 4 [top, bottom, left, right]
        pad_mode: Padding mode, supports "SPECIFIC", "VALID", "SAME", "SAME_UPPER", "SAME_LOWER"
        stride_h: Stride in H dimension
        stride_w: Stride in W dimension
        dilation_h: Dilation in H dimension
        dilation_w: Dilation in W dimension

    Returns:
        Tuple (pad_top, pad_bottom, pad_left, pad_right)
    """
    _, _, in_h, in_w = x_np.shape
    _, _, k_h, k_w = filter_np.shape

    def conv_ceil_div(a, b):
        """Ceiling division: (a + b - 1) // b"""
        return (a + b - 1) // b if b != 0 else 0

    pad_mode_upper = pad_mode.upper()
    if pad_mode_upper == "SPECIFIC":
        if isinstance(pads, (list, tuple)):
            if len(pads) == 4:
                pad_top, pad_bottom, pad_left, pad_right = (
                    int(pads[0]),
                    int(pads[1]),
                    int(pads[2]),
                    int(pads[3]),
                )
            elif len(pads) == 2:
                pad_top, pad_bottom, pad_left, pad_right = (
                    int(pads[0]),
                    int(pads[0]),
                    int(pads[1]),
                    int(pads[1]),
                )
            else:
                pad_val = int(pads[0])
                pad_top = pad_bottom = pad_left = pad_right = pad_val
        else:
            pad_val = int(pads)
            pad_top = pad_bottom = pad_left = pad_right = pad_val
    elif pad_mode_upper == "VALID":
        pad_top = pad_bottom = pad_left = pad_right = 0
    else:
        pad_h = (
            (conv_ceil_div(in_h, stride_h) - 1) * stride_h
            + dilation_h * (k_h - 1)
            - in_h
            + 1
        )
        pad_w = (
            (conv_ceil_div(in_w, stride_w) - 1) * stride_w
            + dilation_w * (k_w - 1)
            - in_w
            + 1
        )
        if pad_mode_upper == "SAME" or pad_mode_upper == "SAME_UPPER":
            if pad_mode_upper == "SAME":
                pad_h = max(0, pad_h)
                pad_w = max(0, pad_w)
            pad_bottom = conv_ceil_div(pad_h, 2)
            pad_top = pad_h - pad_bottom
            pad_right = conv_ceil_div(pad_w, 2)
            pad_left = pad_w - pad_right
        else:
            # SAME_LOWER
            pad_top = conv_ceil_div(pad_h, 2)
            pad_bottom = pad_h - pad_top
            pad_left = conv_ceil_div(pad_w, 2)
            pad_right = pad_w - pad_left

    return pad_top, pad_bottom, pad_left, pad_right


def conv2d_v2_golden(
    x,
    filter,
    bias=None,
    offset_w=None,
    *,
    strides: list,
    pads: list = [0, 0, 0, 0],
    dilations: list = [1, 1, 1, 1],
    groups: int = 1,
    data_format: str = NCHW_FORMAT,
    offset_x: int = 0,
    pad_mode: str = "SPECIFIC",
    enable_hf32: bool = False,
    calc_dtype=None,
    **kwargs,
):
    """
    Kernel golden for conv2d_v2.
    All parameters follow @conv2d_v2_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.

    calc_dtype optionally overrides the accumulation dtype. When it is None the core picks
    it from the data contract alone - float64 for int8 x int8 with an INT32 output (the GE
    IR contract, bit-exact only with exact accumulation), float32 otherwise - so the kernel
    and GEIR pathways run one single convolution pipeline.
    """
    import torch
    import torch.nn.functional as F

    input_formats = kwargs.get("input_formats", [NCHW_FORMAT, NCHW_FORMAT])
    input_format = input_formats[0]

    x_dtype_str = x.dtype.name
    x_np, filter_np = process_formats_a5(x, filter, input_formats)
    output_dtypes = kwargs.get("output_dtypes") or [FP32_STR]

    if enable_hf32 and x_dtype_str == FP32_STR:
        calc_dtype = np.float32
        x_np = simulate_hf32_precision(x_np.astype(np.float32))
        filter_np = simulate_hf32_precision(filter_np.astype(np.float32))
    else:
        if calc_dtype is None:
            # An INT32 result is bit-exact only with exact accumulation: int8 x int8 with
            # many taps exceeds float32's 2**24 integer range (the GE IR defines y=INT32 for
            # that input pair, see conv2d_graph_infer.cpp), so it is computed in float64.
            # Every other dtype keeps the float32 reference the kernel pathway uses.
            is_int8 = x_dtype_str == "int8" or filter.dtype.name == "int8"
            calc_dtype = (
                np.float64
                if is_int8 and _dtype_name_of(output_dtypes[0]) == "int32"
                else np.float32
            )
        x_np = x_np.astype(calc_dtype)
        filter_np = filter_np.astype(calc_dtype)

    if bias is not None:
        bias_np = bias.astype(calc_dtype)
    else:
        bias_np = None

    if isinstance(strides, (list, tuple)):
        if len(strides) == 4:
            if input_format == "NHWC":
                stride_h, stride_w = int(strides[1]), int(strides[2])
            else:
                stride_h, stride_w = int(strides[2]), int(strides[3])
        elif len(strides) == 2:
            stride_h, stride_w = int(strides[0]), int(strides[1])
        else:
            stride_h = stride_w = int(strides[0])
    else:
        stride_h = stride_w = int(strides)

    if isinstance(dilations, (list, tuple)):
        if len(dilations) == 4:
            if input_format == "NHWC":
                dilation_h, dilation_w = int(dilations[1]), int(dilations[2])
            else:
                dilation_h, dilation_w = int(dilations[2]), int(dilations[3])
        elif len(dilations) == 2:
            dilation_h, dilation_w = int(dilations[0]), int(dilations[1])
        else:
            dilation_h = dilation_w = int(dilations[0])
    else:
        dilation_h = dilation_w = int(dilations)

    pad_top, pad_bottom, pad_left, pad_right = get_ori_pad_from_pad_mode(
        x_np, filter_np, pads, pad_mode, stride_h, stride_w, dilation_h, dilation_w
    )
    input_torch = torch.from_numpy(x_np)
    weight_torch = torch.from_numpy(filter_np)
    bias_torch = torch.from_numpy(bias_np) if bias_np is not None else None

    torch_pad = (pad_left, pad_right, pad_top, pad_bottom)
    if any(pad > 0 for pad in (pad_top, pad_bottom, pad_left, pad_right)):
        pad_value = float(offset_x) if offset_x != 0 else 0.0
        input_torch = F.pad(input_torch, torch_pad, "constant", pad_value)

    out = torch.nn.functional.conv2d(
        input_torch,
        weight_torch,
        bias=bias_torch,
        stride=(stride_h, stride_w),
        padding=0,
        dilation=(dilation_h, dilation_w),
        groups=groups,
    ).numpy()

    output_dtype = output_dtypes[0]
    output_formats = kwargs.get("output_formats", [NCHW_FORMAT])
    output_format = output_formats[0]

    out = convert_output_dtype(out, output_dtype, enable_hf32)

    out = process_output_format_a5(out, output_format)

    return out


# ---------------------------------------------------------------------------
# GEIR pathway (GE graph mode): same operator, one golden
# ---------------------------------------------------------------------------
# The GE IR is Conv2D (../../conv2d/op_graph/conv2d_proto.h), the previous generation IR of
# the same operator as the kernel-path Conv2DV2, with the same numeric contract
# (y = conv(x, filter) + bias). Its attribute surface differs only in defaults:
#
#   Conv2D   : x/filter/bias/offset_w; strides(REQUIRED) pads(REQUIRED) dilations
#              groups data_format("NHWC") offset_x; y also allows INT32
#   Conv2DV2 : same inputs; pads has a default; plus pad_mode("SPECIFIC") enable_hf32(false)
#
# Those defaults need no adapter: conv2d_v2_golden derives the memory layout from the CSV
# input_formats/output_formats (the data_format attribute is not read by the core), takes
# pad_mode/enable_hf32 from the CSV when present and otherwise uses SPECIFIC/false - the GE
# semantics - and applies exact INT32 accumulation for int8 x int8 by itself. The GE
# operator name is therefore registered on the same function object, so both pathways run
# one single golden implementation.
#
# Note on the registration: TTK resolves the GEIR golden through the kernel chain
# (geir/worker.py -> kernel.golden.gen_output), so the "__golden__['geir']" block above is a
# pathway declaration and the live resolution goes through __spec__ (which also carries the
# GEIR tolerance). Both point at the same function object.
#
# Consequence for GEIR CSVs: input_formats/output_formats must declare the real layouts
# (NCHW/NHWC and NCHW/NHWC/HWCN). The kernel-path default NCHW is used when the layout
# columns are empty or ND, which is not the GE IR default NHWC.


class Conv2DGeirSpec:
    """Conv2D GEIR (GE graph mode) pathway spec.

    The golden is the kernel function object itself (no adapter, no second implementation):
    the GE IR attribute surface differs from conv2d_v2_def.cpp only in defaults, and the
    core derives the layout from the CSV input_formats/output_formats, takes
    pad_mode/enable_hf32 from the CSV when present and defaults them to the GE semantics
    (SPECIFIC/false) otherwise. This class therefore only carries the GEIR tolerance.

    Registered names: CSV op_name is conv2d / Conv2D (the GE graph mode operator name),
    see __spec__ / __golden__.
    """

    golden = staticmethod(conv2d_v2_golden)

    # GEIR case tolerance: on Ascend950 an fp32 convolution runs on the cube at fp16
    # precision (measured: the device output is bit-identical to multiplying inputs
    # rounded to fp16, max abs error ~3e-4), so float32 uses isclose(rtol=atol=1e-3),
    # matching the precision_tolerances declared by the operator repository ST cases;
    # lower precision dtypes are left to the framework default.
    tolerance = {"float32": {"standard": "isclose", "rtol": 0.001, "atol": 0.001}}
