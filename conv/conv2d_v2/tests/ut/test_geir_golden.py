#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""CPU-only regression tests for the Conv2D GEIR-pathway golden (no device access).

覆盖：
1. GEIR 注册面（__spec__ / __golden__["geir"]）解析到同一个计算核；
2. GEIR golden 与 kernel 通路 golden（Conv2DV2）在 NCHW 下逐值一致——GEIR 复用
   同一计算核，只做属性面适配；
3. GE IR 的 data_format 默认值 NHWC：ND 布局输入按 data_format 解释；
4. int8 → int32（conv2d_graph_infer.cpp 的 InferDataType）为精确整数累加。
"""

import importlib.util
from pathlib import Path

import numpy as np

_PATH = Path(__file__).parents[1] / "assets" / "golden.py"
_MODULE_SPEC = importlib.util.spec_from_file_location(
    "geir_golden_" + _PATH.parents[2].name, _PATH
)
_G = importlib.util.module_from_spec(_MODULE_SPEC)
_MODULE_SPEC.loader.exec_module(_G)

_STRIDES = [1, 1, 1, 1]
_PADS = [1, 1, 1, 1]
_DILATIONS = [1, 1, 1, 1]
_GROUPS = 2
_ND_FORMATS = ("ND", "ND", "ND", "ND")


def _case(seed=0, x_shape=(2, 4, 8, 8), w_shape=(6, 2, 3, 3), dtype=np.float32):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(x_shape).astype(dtype)
    w = rng.standard_normal(w_shape).astype(dtype)
    b = rng.standard_normal((w_shape[0],)).astype(dtype)
    return x, w, b


def _geir_kwargs(data_format="NCHW", **extra):
    kwargs = dict(
        strides=_STRIDES,
        pads=_PADS,
        dilations=_DILATIONS,
        groups=_GROUPS,
        data_format=data_format,
        offset_x=0,
        input_formats=("NCHW", "NCHW", "ND", "ND"),
        output_formats=("NCHW",),
        output_dtypes=("float32",),
    )
    kwargs.update(extra)
    return kwargs


def test_geir_registration_resolves_to_one_kernel():
    assert "geir" in _G.__golden__
    assert _G.__golden__["geir"] == {
        "conv2d": "conv2d_geir_golden",
        "Conv2D": "conv2d_geir_golden",
    }
    # kernel 通路注册保持原样（本次改动只新增 GEIR 段）
    assert _G.__golden__["kernel"] == {
        "conv2dv2": "conv2d_v2_golden",
        "conv2d_v2": "conv2d_v2_golden",
    }
    assert _G.__spec__ == {"conv2d": "Conv2DGeirSpec", "Conv2D": "Conv2DGeirSpec"}
    assert _G.Conv2DGeirSpec.golden is _G.conv2d_geir_golden


def test_geir_matches_kernel_golden_on_nchw():
    x, w, b = _case()
    kwargs = _geir_kwargs()
    expected = _G.conv2d_v2_golden(x, w, b, None, **kwargs)
    actual = _G.conv2d_geir_golden(x, w, b, None, **kwargs)
    np.testing.assert_array_equal(actual, expected)


def test_ge_default_data_format_is_nhwc():
    """CSV 未声明 data_format 且 formats 为 ND 时，按 GE 默认 NHWC 解释内存布局。"""
    x, w, b = _case()
    reference = _G.conv2d_geir_golden(
        x, w, b, None, **dict(_geir_kwargs(data_format="NCHW"))
    )

    x_nhwc = np.ascontiguousarray(x.transpose(0, 2, 3, 1))
    w_hwcn = np.ascontiguousarray(w.transpose(2, 3, 1, 0))
    kwargs = _geir_kwargs(data_format=None)
    kwargs["input_formats"] = _ND_FORMATS
    kwargs["output_formats"] = ("ND",)
    actual = _G.conv2d_geir_golden(x_nhwc, w_hwcn, b, None, **kwargs)

    assert actual.shape == (2, 8, 8, 6)
    np.testing.assert_allclose(
        actual, reference.transpose(0, 2, 3, 1), rtol=1e-5, atol=1e-5
    )


def test_int8_outputs_exact_int32():
    """int8→INT32 分支：8192 tap、同号大值（求和 ~1e8 > 2^24）按 float64 精确累加。

    float32 只能精确表示 2^24 以内的整数，该规模下 kernel 计算核的 float32 通路
    会丢位；GE IR 的 int8 输出是 INT32（conv2d_graph_infer.cpp），故 GEIR 分支按
    float64 累加，逐值等于 int64 参考。
    """
    rng = np.random.default_rng(7)
    channels = 8192
    x = rng.choice(
        np.array([100, 127], dtype=np.int8), size=(1, channels, 4, 4)
    )
    w = rng.choice(
        np.array([100, 127], dtype=np.int8), size=(3, channels, 1, 1)
    )
    b = rng.integers(-1000, 1000, size=(3,)).astype(np.int32)

    actual = _G.conv2d_geir_golden(
        x,
        w,
        b,
        None,
        strides=[1, 1, 1, 1],
        pads=[0, 0, 0, 0],
        dilations=[1, 1, 1, 1],
        groups=1,
        data_format="NCHW",
        offset_x=0,
        input_formats=("NCHW", "NCHW", "ND", "ND"),
        output_formats=("NCHW",),
        output_dtypes=("int32",),
    )

    expected = np.einsum(
        "chw,oc->ohw",
        x[0].astype(np.int64),
        w[:, :, 0, 0].astype(np.int64),
    ) + b.astype(np.int64)[:, None, None]
    assert np.abs(expected).max() > 2**24
    assert actual.dtype == np.int32
    assert actual.shape == (1, 3, 4, 4)
    np.testing.assert_array_equal(actual[0].astype(np.int64), expected)


def test_fp16_path_keeps_kernel_golden_semantics():
    x, w, b = _case(dtype=np.float16)
    kwargs = _geir_kwargs()
    kwargs["output_dtypes"] = ("float16",)
    expected = _G.conv2d_v2_golden(x, w, b, None, **kwargs)
    actual = _G.conv2d_geir_golden(x, w, b, None, **kwargs)
    assert actual.dtype == np.float16
    np.testing.assert_array_equal(actual, expected)

def test_pad_mode_and_hf32_follow_csv_attrs():
    """GEIR CSV 若沿用 Conv2DV2 写法声明 pad_mode/enable_hf32，则按声明值计算。"""
    x, w, b = _case()
    for extra in ({"pad_mode": "SAME"}, {"pad_mode": "VALID"}, {"enable_hf32": True}):
        with_attr = dict(_geir_kwargs(), **extra)
        expected = _G.conv2d_v2_golden(x, w, b, **with_attr)
        actual = _G.conv2d_geir_golden(x, w, b, **with_attr)
        np.testing.assert_array_equal(actual, expected)


def test_float32_tolerance_matches_device_precision():
    """Ascend950 fp32 卷积为 fp16 精度，float32 容差按 isclose(1e-3) 声明。"""
    tol = _G.Conv2DGeirSpec.tolerance
    assert tol["float32"]["standard"] == "isclose"
    assert tol["float32"]["rtol"] == 0.001
    assert tol["float32"]["atol"] == 0.001
