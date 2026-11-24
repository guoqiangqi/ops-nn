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
"""

import numpy as np

__golden__ = {
    "kernel": {"conv2dv2": "conv2d_v2_golden", "conv2d_v2": "conv2d_v2_golden"},
    # GEIR (GE graph mode) pathway: the operator IR is Conv2D, compute core conv2d_geir_golden
    "geir": {"conv2d": "conv2d_geir_golden", "Conv2D": "conv2d_geir_golden"},
}

# GEIR pathway spec registration (op_name = GE graph mode operator name Conv2D / conv2d)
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
    **kwargs,
):
    """
    Kernel golden for conv2d_v2.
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
    x_np, filter_np = process_formats_a5(x, filter, input_formats)

    if enable_hf32 and x_dtype_str == FP32_STR:
        calc_dtype = np.float32
        x_np = simulate_hf32_precision(x_np.astype(np.float32))
        filter_np = simulate_hf32_precision(filter_np.astype(np.float32))
    else:
        calc_dtype = np.float32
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

    output_dtypes = kwargs.get("output_dtypes", [FP32_STR])
    output_dtype = output_dtypes[0]
    output_formats = kwargs.get("output_formats", [NCHW_FORMAT])
    output_format = output_formats[0]

    out = convert_output_dtype(out, output_dtype, enable_hf32)

    out = process_output_format_a5(out, output_format)

    return out


# ---------------------------------------------------------------------------
# GEIR pathway golden (GE graph mode)
# ---------------------------------------------------------------------------
# The GE IR is Conv2D (../../conv2d/op_graph/conv2d_proto.h); it is the previous
# generation IR of the same operator as the kernel-path Conv2DV2, with the same
# numeric contract (y = conv(x, filter) + bias); only attributes and defaults differ:
#
#   Conv2D   : x/filter/bias/offset_w; strides(REQUIRED) pads(REQUIRED) dilations
#              groups data_format("NHWC") offset_x; y also allows INT32
#   Conv2DV2 : same inputs; pads has a default; plus pad_mode("SPECIFIC") enable_hf32(false)
#
# The GEIR golden therefore uses conv2d_v2_golden as its only compute core and only
# maps the GE attribute surface onto that core (fills in pad_mode/enable_hf32, resolves
# layouts with GE semantics) instead of re-implementing the convolution.
# int8/fp x int8 is the only path the kernel core cannot cover: the GE IR defines
# y=INT32 (conv2d_graph_infer.cpp) while the kernel core accumulates in float32, which
# loses low bits for large tap counts, so that branch accumulates exactly in float64
# here and casts the result back to INT32.

GEIR_CONV2D_DEFAULT_DATA_FORMAT = "NHWC"
_GEIR_2D_LAYOUTS = ("NCHW", "NHWC")
_GEIR_2D_FILTER_LAYOUTS = ("NCHW", "NHWC", "HWCN")


def _geir_fmt_at(formats, index):
    """Return the layout name at index; "" when absent/empty."""
    if isinstance(formats, (list, tuple)) and len(formats) > index:
        layout = formats[index]
        if layout:
            return str(layout).upper()
    return ""


def _geir_conv2d_formats(kwargs, data_format):
    """Normalize GEIR format metadata into what the kernel core expects,
    (input_formats, output_formats).

    The memory layout of GEIR tensors is declared by the CSV input_formats/output_formats.
    When the declared value is not a layout (ND/absent) it is taken from the operator
    data_format attribute and finally falls back to the GE IR default NHWC. In Conv2D the
    filter has no separate format attribute, so it is derived from data_format
    (channels-last -> HWCN).
    """
    input_formats = kwargs.get("input_formats") or ()
    output_formats = kwargs.get("output_formats") or ()

    data_fmt = _geir_fmt_at((data_format,), 0)
    if data_fmt not in _GEIR_2D_LAYOUTS:
        data_fmt = GEIR_CONV2D_DEFAULT_DATA_FORMAT

    declared_fmt = _geir_fmt_at(input_formats, 0)
    if declared_fmt not in _GEIR_2D_LAYOUTS:
        declared_fmt = data_fmt

    filter_fmt = _geir_fmt_at(input_formats, 1)
    if filter_fmt not in _GEIR_2D_FILTER_LAYOUTS:
        filter_fmt = "HWCN" if data_fmt == "NHWC" else "NCHW"

    out_fmt = _geir_fmt_at(output_formats, 0)
    if out_fmt not in _GEIR_2D_LAYOUTS:
        out_fmt = data_fmt

    return (declared_fmt, filter_fmt), (out_fmt,)


def _geir_hw(values, layout):
    """Map a 1/2/4-element stride/dilation list to (h, w); indexing follows the kernel core."""
    if isinstance(values, (list, tuple)):
        if len(values) == 4:
            if layout == "NHWC":
                return int(values[1]), int(values[2])
            return int(values[2]), int(values[3])
        if len(values) == 2:
            return int(values[0]), int(values[1])
        return int(values[0]), int(values[0])
    return int(values), int(values)


def _geir_conv2d_int_golden(
    x,
    filter,
    bias,
    strides,
    pads,
    dilations,
    groups,
    input_formats,
    output_formats,
    output_dtype,
    offset_x,
):
    """Exact accumulation branch for int8/fp x int8 (GE IR: y=INT32, see conv2d_graph_infer.cpp).

    The Conv2DV2 kernel does not accept int8: an int8 Conv2D on the GE side is currently
    rewritten by the Conv2dToConv2dV2 fusion pass and then rejected at compile time. This
    branch still produces the INT32 ground truth required by the GE IR contract, keeping
    the golden complete for the IR and avoiding the bit loss of float32 accumulation in
    the bit-exact int32 comparison.
    """
    layout, filter_layout = input_formats
    if layout == "NHWC":
        x = x.transpose(0, 3, 1, 2)
    if filter_layout == "HWCN":
        filter = filter.transpose(3, 2, 0, 1)
    elif filter_layout == "NHWC":
        filter = filter.transpose(0, 3, 1, 2)

    stride_h, stride_w = _geir_hw(strides, layout)
    dilation_h, dilation_w = _geir_hw(dilations, layout)
    pad_top, pad_bottom, pad_left, pad_right = get_ori_pad_from_pad_mode(
        x, filter, pads, "SPECIFIC", stride_h, stride_w, dilation_h, dilation_w
    )

    import torch
    import torch.nn.functional as F

    input_torch = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
    weight_torch = torch.from_numpy(np.ascontiguousarray(filter, dtype=np.float64))
    bias_torch = (
        torch.from_numpy(np.ascontiguousarray(bias, dtype=np.float64))
        if bias is not None
        else None
    )

    if any(pad > 0 for pad in (pad_top, pad_bottom, pad_left, pad_right)):
        pad_value = float(offset_x) if offset_x != 0 else 0.0
        input_torch = F.pad(
            input_torch,
            (pad_left, pad_right, pad_top, pad_bottom),
            "constant",
            pad_value,
        )

    out = F.conv2d(
        input_torch,
        weight_torch,
        bias_torch,
        stride=(stride_h, stride_w),
        padding=0,
        dilation=(dilation_h, dilation_w),
        groups=int(groups),
    ).numpy()

    out = convert_output_dtype(out, output_dtype, False)

    return process_output_format_a5(out, output_formats[0])


def conv2d_geir_golden(
    x,
    filter,
    bias=None,
    offset_w=None,
    *,
    strides,
    pads=None,
    dilations=None,
    groups: int = 1,
    data_format=None,
    offset_x: int = 0,
    **kwargs,
):
    """
    GEIR golden for Conv2D (GE graph mode).
    Parameters follow @conv2d_proto.h (REG_OP(Conv2D)) without outputs:
    strides/pads are REQUIRED there, dilations/groups/data_format/offset_x have the
    GE defaults filled below. All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    """
    input_formats, output_formats = _geir_conv2d_formats(kwargs, data_format)
    output_dtypes = kwargs.get("output_dtypes") or [FP32_STR]
    pads = [0, 0, 0, 0] if pads is None else pads
    dilations = [1, 1, 1, 1] if dilations is None else dilations

    if x.dtype.name == "int8" or filter.dtype.name == "int8":
        return _geir_conv2d_int_golden(
            x,
            filter,
            bias,
            strides,
            pads,
            dilations,
            groups,
            input_formats,
            output_formats,
            output_dtypes[0],
            offset_x,
        )

    forwarded = dict(kwargs)
    forwarded["input_formats"] = input_formats
    forwarded["output_formats"] = output_formats
    # The GE IR Conv2D has no pad_mode/enable_hf32 attributes: if the CSV keeps the
    # Conv2DV2-style keys they are popped before the GE IR computation (the graph-side
    # Conv2D also runs with SPECIFIC/false).
    # Values declared in the CSV are honoured below; when absent the GE IR semantics
    # (SPECIFIC / false) are used.
    pad_mode = kwargs.get("pad_mode") or "SPECIFIC"
    enable_hf32 = bool(kwargs.get("enable_hf32", False))
    forwarded.pop("pad_mode", None)
    forwarded.pop("enable_hf32", None)

    return conv2d_v2_golden(
        x,
        filter,
        bias,
        offset_w,
        strides=strides,
        pads=pads,
        dilations=dilations,
        groups=groups,
        data_format=input_formats[0],
        offset_x=offset_x,
        pad_mode=pad_mode,
        enable_hf32=enable_hf32,
        **forwarded,
    )


class Conv2DGeirSpec:
    """Conv2D GEIR (GE graph mode) pathway spec: the compute core and the format/precision
    handling are shared with the kernel pathway.

    Registered names: CSV op_name is conv2d / Conv2D (the GE graph mode operator name),
    see __spec__ / __golden__.
    """

    golden = staticmethod(conv2d_geir_golden)

    # GEIR case tolerance: on Ascend950 an fp32 convolution runs on the cube at fp16
    # precision (measured: the device output is bit-identical to multiplying inputs
    # rounded to fp16, max abs error ~3e-4), so float32 uses isclose(rtol=atol=1e-3),
    # matching the precision_tolerances declared by the operator repository ST cases;
    # lower precision dtypes are left to the framework default.
    tolerance = {"float32": {"standard": "isclose", "rtol": 0.001, "atol": 0.001}}
