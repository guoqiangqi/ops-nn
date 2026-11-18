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
Golden function for extend_conv2d kernel.

Based on extend_conv2d_def.cpp:
- Inputs: x (REQUIRED), filter (REQUIRED), bias (OPTIONAL), offset_w (OPTIONAL),
          scale0 (OPTIONAL), scale1 (OPTIONAL), relu_weight0 (OPTIONAL), relu_weight1 (OPTIONAL)
- Outputs: y0 (REQUIRED), y1 (OPTIONAL)

Format and DataType support (Ascend950 only):
- x: Format=NCHW/NHWC, DataType=BF16/FLOAT16/FLOAT/HIFLOAT8
- filter: Format=NCHW/HWCN, DataType=BF16/FLOAT16/FLOAT/HIFLOAT8
- bias: Format=ND, DataType=BF16/FLOAT16/FLOAT
- y(output): Format=NCHW/NHWC, DataType=BF16/FLOAT16/FLOAT/HIFLOAT8

Supported dtypes: float16, float32, bfloat16, hifloat8, float8_e4m3fn, int8, int32
"""

import numpy as np
import torch

__golden__ = {
    "kernel": {"extend_conv2d": "extend_conv2d_golden"},
    # GEIR（GE 图模式）通路：GE IR ExtendConv2D 与 kernel 模式属性面完全一致
    # （含 pads/round_mode/pad_mode/enable_hf32/enable_relu0/1/dual_output/dtype0/1
    # 及其默认值），数值合同一致，GEIR 直接复用同一 kernel golden 实现。
    "geir": {"extend_conv2d": "extend_conv2d_golden", "ExtendConv2D": "extend_conv2d_golden"},
}

FP32_STR = "float32"
NCHW_FORMAT = "NCHW"
NHWC_FORMAT = "NHWC"


def due_fp16_overflow(data):
    """Clip values to float16 finite range [-65504, 65504]."""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


def simulate_hf32_precision(data, short_soc_version=None):
    """
    Simulate HF32 (Half Float 32) precision.
    Ascend910B: truncates lower 12 bits of float32 mantissa, keeping 20 bits with rounding.
    Default: truncates lower 13 bits of float32 mantissa, keeping 19 bits with rounding.
    """
    if data.dtype == np.float32:
        input_hf32 = data.view(np.int32)
        if short_soc_version in ("Ascend910B",):
            input_hf32 = np.right_shift(np.right_shift(input_hf32, 11) + 1, 1)
            input_hf32 = np.left_shift(input_hf32, 12)
        else:
            input_hf32 = np.right_shift(np.right_shift(input_hf32, 12) + 1, 1)
            input_hf32 = np.left_shift(input_hf32, 13)
        return input_hf32.view(np.float32)
    return data


def convert_output_dtype(out, output_dtype, enable_hf32=False, short_soc_version=None):
    """
    Convert output array to target dtype with overflow handling.

    Args:
        out: Output numpy array
        output_dtype: Target dtype - can be str, torch.dtype, int (torch_npu dtype code)
        enable_hf32: Apply HF32 precision simulation for float32
        short_soc_version: SOC version for HF32 precision

    Returns:
        numpy array with target dtype
    """
    dtype_map = {
        "float16": (np.float16, True, False),
        "float32": (np.float32, False, False),
        "bfloat16": ("ml_dtypes.bfloat16", True, False),
        "hifloat8": ("en_dtypes.hifloat8", False, True),
        "float8_e4m3fn": ("ml_dtypes.float8_e4m3fn", False, True),
        "int8": (np.int8, False, False),
        "int32": (np.int32, False, False),
    }
    dtype_torch_npu_map = {
        256: "float32",
        257: "float16",
        258: "int8",
        283: "bfloat16",
        290: "hifloat8",
        292: "float8_e4m3fn",
    }

    if isinstance(output_dtype, int):
        dtype_name = dtype_torch_npu_map.get(output_dtype, "float32")
    elif isinstance(output_dtype, torch.dtype):
        dtype_name = str(output_dtype).split(".")[-1]
    else:
        dtype_name = output_dtype

    dtype_info = dtype_map.get(dtype_name)
    if dtype_info is None:
        return out.astype(np.float32)

    dtype_ref, need_overflow, is_npu_dtype = dtype_info
    if need_overflow:
        out = due_fp16_overflow(out)

    if dtype_name == "int8":
        # 硬件按 CAST_RINT（就近取偶）舍入后饱和，astype 的向零截断与之一致性错误
        out = np.clip(np.rint(out), -128, 127)

    if isinstance(dtype_ref, str):
        module_name, dtype_cls_name = dtype_ref.split(".")
        try:
            dtype_cls = getattr(
                __import__(module_name, fromlist=[dtype_cls_name]), dtype_cls_name
            )
        except (ImportError, AttributeError):
            raise RuntimeError(
                f"{module_name} is required for {output_dtype}. "
                f"Install: pip install {module_name}"
            )
        out = out.astype(dtype_cls)
    else:
        out = out.astype(dtype_ref)

    if dtype_name == FP32_STR and enable_hf32:
        out = simulate_hf32_precision(out, short_soc_version)

    return out


def is_ascend950_or_960(short_soc_version):
    """Check if target SoC is Ascend 950PR/950DT or 960PR/960DT."""
    return short_soc_version in (
        "Ascend950",
        "Ascend350",
    ) or short_soc_version.startswith("Ascend960")


def process_input_format(x, filter, input_formats):
    """
    Convert input tensors to NCHW format for computation.

    Args:
        x: Input tensor (N, C, H, W) or (N, H, W, C)
        filter: Weight tensor (OutC, InC, kH, kW), (kH, kW, InC, OutC) or (OutC, kH, kW, InC)
        input_formats: [data_format, filter_format] e.g. ["NCHW", "NCHW"] or ["NHWC", "HWCN"]

    Returns:
        (x_nchw, filter_nchw) tuple
    """
    input_data_format, input_filter_format = input_formats[0], input_formats[1]

    if input_data_format == NHWC_FORMAT:
        x = x.transpose(0, 3, 1, 2)

    if input_filter_format == "HWCN":
        filter = filter.transpose(3, 2, 0, 1)
    elif input_filter_format == NHWC_FORMAT:
        filter = filter.transpose(0, 3, 1, 2)

    return x, filter


def process_output_format(out, output_format, input_format):
    """
    Convert output tensor to target format.

    Args:
        out: Output tensor in computation format (NCHW)
        output_format: Target output format ("NCHW" or "NHWC")
        input_format: Original input format for reference

    Returns:
        Output tensor in target format
    """
    if output_format == NHWC_FORMAT and input_format == NCHW_FORMAT:
        out = out.transpose((0, 2, 3, 1))
    elif output_format == NCHW_FORMAT and input_format == NHWC_FORMAT:
        out = out.transpose((0, 3, 1, 2))

    return out


def get_ori_pad_from_pad_mode(
    x_np, filter_np, pads, pad_mode, stride_h, stride_w, dilation_h, dilation_w
):
    """
    Calculate padding values based on pad_mode.

    Args:
        x_np: Input feature map (N, C, H, W)
        filter_np: Weight tensor (OutC, InC, kH, kW)
        pads: Padding value (scalar, list of 2, or list of 4)
        pad_mode: "SPECIFIC", "VALID", "SAME", "SAME_UPPER", "SAME_LOWER"
        stride_h, stride_w: Stride values
        dilation_h, dilation_w: Dilation values

    Returns:
        (pad_top, pad_bottom, pad_left, pad_right)
    """
    _, _, in_h, in_w = x_np.shape
    _, _, k_h, k_w = filter_np.shape

    def conv_ceil_div(a, b):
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
            pad_top = conv_ceil_div(pad_h, 2)
            pad_bottom = pad_h - pad_top
            pad_left = conv_ceil_div(pad_w, 2)
            pad_right = pad_w - pad_left

    return pad_top, pad_bottom, pad_left, pad_right


def extend_conv2d_golden(
    x,
    filter,
    bias=None,
    offset_w=None,
    scale0=None,
    relu_weight0=None,
    clip_value0=None,
    scale1=None,
    relu_weight1=None,
    clip_value1=None,
    *,
    strides,
    pads: list = [0, 0, 0, 0],
    dilations: list = [1, 1, 1, 1],
    groups: int = 1,
    data_format: str = "NCHW",
    offset_x: int = 0,
    round_mode: str = "rint",
    pad_mode: str = "SPECIFIC",
    enable_hf32: bool = False,
    enable_relu0: bool = False,
    enable_relu1: bool = False,
    dual_output: bool = False,
    dtype0: int = -1,
    dtype1: int = -1,
    **kwargs,
):
    """
    Kernel golden for extend_conv2d.

    Supports dual output mode with optional scale, relu, and clip operations.

    Args:
        x: Input tensor (N, C, H, W)
        filter: Weight tensor (OutC, InC/groups, kH, kW)
        bias: Bias tensor (OutC) or None
        offset_w: Offset weight (unused)
        scale0, scale1: Scale tensors for output scaling
        relu_weight0, relu_weight1: ReLU weights (unused)
        clip_value0, clip_value1: Clip values (unused)
        strides: Stride list [strideH, strideW] or [1, 1, strideH, strideW]
        pads: Padding list
        dilations: Dilation list
        groups: Number of groups
        data_format: Data format string
        offset_x: Padding offset value
        round_mode: Rounding mode
        pad_mode: Padding mode
        enable_hf32: Enable HF32 precision
        enable_relu0, enable_relu1: Enable ReLU on outputs
        dual_output: Return two outputs
        dtype0, dtype1: Output dtype codes
        **kwargs: Contains short_soc_version, input_formats, output_formats, etc.

    Returns:
        (out0, out1) if dual_output=True, else (out, None)
    """
    import torch.nn.functional as F

    short_soc_version = kwargs.get("short_soc_version", "")
    if not is_ascend950_or_960(short_soc_version):
        raise ValueError(
            "extend_conv2d only supports Ascend 950PR/950DT and 960PR/960DT"
        )

    input_formats = kwargs.get("input_formats", [NCHW_FORMAT, NCHW_FORMAT])
    x_dtype_str = x.dtype.name

    x_np, filter_np = process_input_format(x, filter, input_formats)

    # int8 走整数累加，float32 只能精确表示 2^24 内整数，大 tap 数/bias 会丢低位
    if x_dtype_str in ("float32", "int8", "uint8", "int16"):
        calc_dtype = np.float64
    else:
        calc_dtype = np.float32
    x_np = x_np.astype(calc_dtype)
    filter_np = filter_np.astype(calc_dtype)

    bias_np = bias.astype(calc_dtype) if bias is not None else None

    scale0_np = None
    if scale0 is not None:
        scale0_arr = scale0 if isinstance(scale0, np.ndarray) else np.array(scale0)
        scale0_np = scale0_arr.astype(np.uint32).view(np.float32)

    scale1_np = None
    if scale1 is not None:
        scale1_arr = scale1 if isinstance(scale1, np.ndarray) else np.array(scale1)
        scale1_np = scale1_arr.astype(np.uint32).view(np.float32)

    if isinstance(strides, (list, tuple)):
        if len(strides) == 4:
            stride_h, stride_w = strides[2], strides[3]
        elif len(strides) == 2:
            stride_h, stride_w = strides[0], strides[1]
        else:
            stride_h = stride_w = strides[0]
    else:
        stride_h = stride_w = int(strides)

    if isinstance(dilations, (list, tuple)):
        if len(dilations) == 4:
            dilation_h, dilation_w = dilations[2], dilations[3]
        elif len(dilations) == 2:
            dilation_h, dilation_w = dilations[0], dilations[1]
        else:
            dilation_h = dilation_w = dilations[0]
    else:
        dilation_h = dilation_w = int(dilations)

    pad_top, pad_bottom, pad_left, pad_right = get_ori_pad_from_pad_mode(
        x_np, filter_np, pads, pad_mode, stride_h, stride_w, dilation_h, dilation_w
    )

    input_torch = torch.from_numpy(x_np)
    weight_torch = torch.from_numpy(filter_np)
    bias_torch = torch.from_numpy(bias_np) if bias_np is not None else None

    if any(pad > 0 for pad in (pad_top, pad_bottom, pad_left, pad_right)):
        pad_value = float(offset_x) if offset_x != 0 else 0.0
        input_torch = F.pad(
            input_torch,
            (pad_left, pad_right, pad_top, pad_bottom),
            "constant",
            pad_value,
        )

    out = torch.nn.functional.conv2d(
        input_torch,
        weight_torch,
        bias_torch,
        stride=(stride_h, stride_w),
        padding=0,
        dilation=(dilation_h, dilation_w),
        groups=groups,
    )

    if dual_output:
        out0 = out.clone()
        out1 = out.clone()

        if scale0_np is not None:
            scale0_tensor = torch.from_numpy(
                scale0_np.reshape(1, scale0_np.shape[0], 1, 1)
            )
            out0 = torch.multiply(out, scale0_tensor).numpy()
        else:
            out0 = out0.numpy()

        if scale1_np is not None:
            scale1_tensor = torch.from_numpy(
                scale1_np.reshape(1, scale1_np.shape[0], 1, 1)
            )
            out1 = torch.multiply(out, scale1_tensor).numpy()
        else:
            out1 = out1.numpy()

        if enable_relu0:
            out0 = np.maximum(out0, 0)

        if enable_relu1:
            out1 = np.maximum(out1, 0)

        output_dtypes = kwargs.get("output_dtypes", [FP32_STR, FP32_STR])
        output_formats = kwargs.get("output_formats", [NCHW_FORMAT, NCHW_FORMAT])
        input_format = input_formats[0]

        out0 = convert_output_dtype(
            out0, output_dtypes[0], short_soc_version=short_soc_version
        )
        out1 = convert_output_dtype(
            out1, output_dtypes[1], short_soc_version=short_soc_version
        )

        out0 = process_output_format(out0, output_formats[0], input_format)
        out1 = process_output_format(out1, output_formats[1], input_format)

        return out0, out1
    else:
        if scale0_np is not None:
            scale0_tensor = torch.from_numpy(
                scale0_np.reshape(1, scale0_np.shape[0], 1, 1)
            )
            out = torch.multiply(out, scale0_tensor).numpy()
        else:
            out = out.numpy()

        if enable_relu0:
            out = np.maximum(out, 0)

        output_dtypes = kwargs.get("output_dtypes", [FP32_STR])
        output_formats = kwargs.get("output_formats", [NCHW_FORMAT])
        input_format = input_formats[0]

        out = convert_output_dtype(
            out, output_dtypes[0], short_soc_version=short_soc_version
        )
        out = process_output_format(out, output_formats[0], input_format)

        return out, None


_FP8_COMPARE_DTYPES = ("float8_e5m2", "float8_e4m3fn", "float8_e8m0", "hifloat8")


def _upcast_fp8_for_compare(arr):
    dtype = getattr(arr, "dtype", None)
    if dtype is None:
        return arr
    dtype_name = getattr(dtype, "name", None)
    if dtype_name is not None:
        if dtype_name in _FP8_COMPARE_DTYPES:
            return arr.astype("float32")
        return arr
    dtype_str = str(dtype)
    if any(t in dtype_str for t in _FP8_COMPARE_DTYPES):
        return arr.float()
    return arr



def _scale_bits_like(arr, low=0.5, high=1.5, seed=0):
    """把「以整数位型承载的 float32 scale」重写成合法浮点位型。

    这两个算子的 scale/scale0/scale1 在 IR 里是 INT64/UINT64 张量，低 32 bit 才是
    float32 的位型；测试框架按整数随机生成数据时，位型会落到 0/1/NaN 这类非法值
    上（extend_conv2d int8 通路实测 golden 与 device 都退化到 0/NaN）。这里在
    customize_inputs 阶段把它们改写为 [low, high) 内均匀分布 float32 的位型，
    golden 与 device 读同一份数据，比较才有意义。非整数 dtype / None 原样返回。
    """
    if arr is None or getattr(getattr(arr, "dtype", None), "kind", "") not in ("i", "u"):
        return arr
    import numpy as _np

    rng = _np.random.default_rng(seed)
    values = rng.uniform(low, high, size=arr.shape).astype(_np.float32)
    return values.view(_np.uint32).astype(arr.dtype)

class ExtendConv2DSpec:
    """ExtendConv2D 测试规范（kernel / GEIR 两条通路共用同一计算核）。

    GE IR ExtendConv2D 的输入/属性面与 kernel 模式逐项一致（见 _def.cpp 与本文件
    的 extend_conv2d_golden 签名），因此 golden 直接指向上库的 kernel golden 函数
    本体（同一函数对象，非复制实现）；本类此前只承载 pre_compare，GEIR 通路补齐
    golden 属性后，kernel/GEIR 均由本 spec 解析到同一实现。

    pre_compare hook: upcast fp8/hifloat8 arrays to float32 (lossless).

    numpy raises DTypePromotionError inside np.isclose on fp8 arrays
    (fp8 has no common dtype with float16), which crashes the stock
    TTK close-compare on fp8 outputs. Upcast output and golden sides
    before the standard compare; other dtypes pass through unchanged.
    """

    golden = staticmethod(extend_conv2d_golden)

    @staticmethod
    def customize_inputs(
        x,
        filter,
        bias,
        offset_w,
        scale0,
        relu_weight0,
        clip_value0,
        scale1,
        relu_weight1,
        clip_value1,
        **kwargs,
    ):
        """scale0/scale1 是 float32 位型的 INT64 量，按合法浮点位型重生成。"""
        return (
            x,
            filter,
            bias,
            offset_w,
            _scale_bits_like(scale0),
            relu_weight0,
            clip_value0,
            _scale_bits_like(scale1),
            relu_weight1,
            clip_value1,
        )

    @staticmethod
    def pre_compare(*arrays, **kwargs):
        return [_upcast_fp8_for_compare(arr) for arr in arrays]


__spec__ = {"extend_conv2d": "ExtendConv2DSpec", "ExtendConv2D": "ExtendConv2DSpec"}
