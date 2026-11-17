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
"""CPU-only regression tests for the Conv3D GEIR-pathway golden (no device access).

覆盖：
1. GEIR 注册面（__spec__ / __golden__["geir"]）解析到同一个计算核；
2. GEIR golden 与 kernel 通路 golden（Conv3DV2）在 NCDHW 下逐值一致——GEIR 复用
   同一计算核，只做属性面适配（GE Conv3D 无 scale/offset 输入）；
3. GE IR 的 data_format 默认值 NDHWC：ND 布局输入按 data_format 解释；
4. int8 → int32（conv3d_graph_infer.cpp 的 InferDataType）为精确整数累加。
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

_STRIDES = [1, 1, 1, 1, 1]
_PADS = [1, 1, 1, 1, 1, 1]
_DILATIONS = [1, 1, 1, 1, 1]
_GROUPS = 2
_ND_FORMATS = ("ND", "ND", "ND", "ND", "ND", "ND")


def _case(seed=1, x_shape=(1, 4, 3, 6, 6), w_shape=(6, 2, 3, 2, 2), dtype=np.float32):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(x_shape).astype(dtype)
    w = rng.standard_normal(w_shape).astype(dtype)
    b = rng.standard_normal((w_shape[0],)).astype(dtype)
    return x, w, b


def _geir_kwargs(data_format="NCDHW", **extra):
    kwargs = dict(
        strides=_STRIDES,
        pads=_PADS,
        dilations=_DILATIONS,
        groups=_GROUPS,
        data_format=data_format,
        offset_x=0,
        input_formats=("NCDHW", "NCDHW", "ND", "ND", "ND", "ND"),
        output_formats=("NCDHW",),
        output_dtypes=("float32",),
        short_soc_version="Ascend950",
    )
    kwargs.update(extra)
    return kwargs


def test_geir_registration_resolves_to_one_kernel():
    assert "geir" in _G.__golden__
    assert _G.__golden__["geir"] == {
        "conv3d": "conv3d_geir_golden",
        "Conv3D": "conv3d_geir_golden",
    }
    # kernel/e2e 通路注册保持原样（本次改动只新增 GEIR 段）
    assert _G.__golden__["kernel"] == {
        "conv3dv2": "conv3d_v2_golden",
        "conv3d_v2": "conv3d_v2_golden",
    }
    assert _G.__golden__["e2e"] == {"aclnnConvolution": "aclnn_convolution_golden"}
    assert _G.__spec__ == {"conv3d": "Conv3DGeirSpec", "Conv3D": "Conv3DGeirSpec"}
    assert _G.Conv3DGeirSpec.golden is _G.conv3d_geir_golden


def test_geir_matches_kernel_golden_on_ncdhw():
    x, w, b = _case()
    kwargs = _geir_kwargs()
    expected = _G.conv3d_v2_golden(x, w, b, None, None, None, **kwargs)
    actual = _G.conv3d_geir_golden(x, w, b, None, **kwargs)
    np.testing.assert_array_equal(actual, expected)


def test_ge_default_data_format_is_ndhwc():
    """CSV 未声明 data_format 且 formats 为 ND 时，按 GE 默认 NDHWC 解释内存布局。"""
    x, w, b = _case()
    reference = _G.conv3d_geir_golden(
        x, w, b, None, **dict(_geir_kwargs(data_format="NCDHW"))
    )

    x_ndhwc = np.ascontiguousarray(x.transpose(0, 2, 3, 4, 1))
    w_dhwcn = np.ascontiguousarray(w.transpose(2, 3, 4, 1, 0))
    kwargs = _geir_kwargs(data_format=None)
    kwargs["input_formats"] = _ND_FORMATS
    kwargs["output_formats"] = ("ND",)
    actual = _G.conv3d_geir_golden(x_ndhwc, w_dhwcn, b, None, **kwargs)

    assert actual.shape == (1, 3, 7, 7, 6)
    np.testing.assert_allclose(
        actual, reference.transpose(0, 2, 3, 4, 1), rtol=1e-5, atol=1e-5
    )


def test_int8_outputs_exact_int32():
    """int8→INT32 分支：8192 tap、同号大值（求和 ~1e8 > 2^24）按 float64 精确累加。

    float32 只能精确表示 2^24 以内的整数，该规模下会丢位；GE IR 的 int8 输出是
    INT32（conv3d_graph_infer.cpp），故 GEIR 分支按 float64 累加，逐值等于 int64
    参考。
    """
    rng = np.random.default_rng(7)
    channels = 8192
    x = rng.choice(
        np.array([100, 127], dtype=np.int8), size=(1, channels, 1, 2, 2)
    )
    w = rng.choice(
        np.array([100, 127], dtype=np.int8), size=(3, channels, 1, 1, 1)
    )
    b = rng.integers(-1000, 1000, size=(3,)).astype(np.int32)

    actual = _G.conv3d_geir_golden(
        x,
        w,
        b,
        None,
        strides=_STRIDES,
        pads=[0, 0, 0, 0, 0, 0],
        dilations=_DILATIONS,
        groups=1,
        data_format="NCDHW",
        offset_x=0,
        input_formats=("NCDHW", "NCDHW", "ND", "ND", "ND", "ND"),
        output_formats=("NCDHW",),
        output_dtypes=("int32",),
        short_soc_version="Ascend950",
    )

    expected = np.einsum(
        "cdhw,oc->odhw",
        x[0].astype(np.int64),
        w[:, :, 0, 0, 0].astype(np.int64),
    ) + b.astype(np.int64)[:, None, None, None]
    assert np.abs(expected).max() > 2**24
    assert actual.dtype == np.int32
    assert actual.shape == (1, 3, 1, 2, 2)
    np.testing.assert_array_equal(actual[0].astype(np.int64), expected)


def test_fp16_path_keeps_kernel_golden_semantics():
    x, w, b = _case(dtype=np.float16)
    kwargs = _geir_kwargs()
    kwargs["output_dtypes"] = ("float16",)
    expected = _G.conv3d_v2_golden(x, w, b, None, None, None, **kwargs)
    actual = _G.conv3d_geir_golden(x, w, b, None, **kwargs)
    assert actual.dtype == np.float16
    np.testing.assert_array_equal(actual, expected)
