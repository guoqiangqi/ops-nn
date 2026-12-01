#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""TTK golden plugin for DepthwiseConv2D (kernel / geir flow).

depthwise conv = groups=C_in 的分组卷积：数值计算与输出 dtype 收口复用
../conv2d_v2/tests/assets/golden.py 的 conv2d_v2_golden，本文件只做 filter 重排、
padding->pad_mode 映射和 Promote(float64) 归一。
"""

import importlib.util
import pathlib

import numpy as np

__golden__ = {
    "kernel": {
        "DepthwiseConv2D": "depthwise_conv2d_golden",
        "depthwise_conv2d": "depthwise_conv2d_golden",
    },
}

NCHW_FORMAT = "NCHW"
DEFAULT_DATA_FORMAT = "NHWC"  # GE IR / def.cpp 的 data_format 默认值

_CONV2DV2_MODULE = None


def _conv2dv2_module():
    """按文件路径加载 conv2d_v2 的 golden 模块（TTK 插件按 path 加载，无法用包 import）。"""
    global _CONV2DV2_MODULE
    if _CONV2DV2_MODULE is None:
        path = (
            pathlib.Path(__file__).resolve().parents[3]
            / "conv2d_v2"
            / "tests"
            / "assets"
            / "golden.py"
        )
        spec = importlib.util.spec_from_file_location(
            "ttk_conv2d_v2_golden_core", str(path)
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CONV2DV2_MODULE = module
    return _CONV2DV2_MODULE


def _depthwise_weight(x, weight, data_format):
    """按 depthwise 语义重排 filter，返回 (conv2d 权重, groups)。"""
    if data_format == NCHW_FORMAT:
        # filter NCHW [C*M, 1, kh, kw] 可直接作为分组卷积权重
        return weight, int(x.shape[1])
    channels = int(x.shape[3])
    kh, kw, _, multiplier = weight.shape
    return weight.transpose(2, 3, 0, 1).reshape(
        channels * multiplier, 1, kh, kw
    ), channels


def depthwise_conv2d_golden(
    x,
    filter,
    bias=None,
    offset_w=None,
    *,
    strides,
    pads=(0, 0, 0, 0),
    dilations=(1, 1, 1, 1),
    data_format=None,
    offset_x=0,
    pad_mode=None,
    **kwargs,
):
    """DepthwiseConv2D golden（kernel / GEIR 共用），数值与 dtype 收口复用 conv2d_v2。"""
    # 空/退化输入：返回 0 元素数组，避免 torch 侧报错
    if (
        x is None
        or filter is None
        or getattr(x, "size", 0) == 0
        or getattr(filter, "size", 0) == 0
    ):
        out_dtypes = kwargs.get("output_dtypes") or []
        out_dtype = (
            out_dtypes[0] if out_dtypes and out_dtypes[0] is not None else np.float32
        )
        return np.zeros(
            (0,), dtype=np.dtype(out_dtype) if isinstance(out_dtype, str) else out_dtype
        )

    formats = list(kwargs.get("input_formats") or [DEFAULT_DATA_FORMAT])
    data_format = str(data_format or formats[0] or DEFAULT_DATA_FORMAT).upper()
    weight, derived_groups = _depthwise_weight(x, filter, data_format)

    # x 按解析出的 data_format，filter 已换成 NCHW 布局，避免二次转置
    kwargs["input_formats"] = [data_format, NCHW_FORMAT]
    kwargs.setdefault("output_formats", [data_format])

    # depthwise 老参数 padding（SAME/VALID）映射到 pad_mode；未声明时按 SPECIFIC（用 pads）
    mode = str(pad_mode or kwargs.pop("padding", "") or "SPECIFIC").upper()

    # TTK Promote 会把 fp32 输入抬成 float64；conv2d_v2 的 HF32 分支只认 float32，
    # 不降回就会漏掉 HF32 截断（设备上 fp32 depthwise 走 Conv2DV2 的 HF32 通路）。
    if x.dtype == np.float64:
        x = x.astype(np.float32)
        weight = weight.astype(np.float32)
        if bias is not None and getattr(bias, "dtype", None) == np.float64:
            bias = bias.astype(np.float32)

    quantized = x.dtype in (np.int8, np.int16)
    if quantized:
        # 量化输入：按 float32 计算后回 int32，与改动前的 depthwise golden 行为一致
        kwargs["output_dtypes"] = [np.dtype("float32")]
    if kwargs.get("enable_hf32") is None:
        # 设备上 fp32 depthwise 走 Conv2DV2 的 HF32 通路；fp16/bf16 已在 HF32 网格上
        kwargs["enable_hf32"] = x.dtype == np.float32

    call_kwargs = dict(kwargs)
    call_kwargs.update(
        strides=strides,
        pads=pads,
        dilations=dilations,
        groups=derived_groups,
        data_format=data_format,
        offset_x=offset_x,
        pad_mode=mode,
    )
    out = _conv2dv2_module().conv2d_v2_golden(x, weight, bias, offset_w, **call_kwargs)
    return out.astype(np.int32) if quantized else out
