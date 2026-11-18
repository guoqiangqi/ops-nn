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
"""CPU-only regression tests for the ExtendConv2D GEIR golden (no device).

覆盖：
1. GEIR 注册面（__golden__["geir"]）与 TestSpec.golden 都指向 kernel 模式的同一
   计算核（同一函数对象，非复制实现）——GE IR ExtendConv2D 的属性面与 kernel
   模式逐项一致，因此不需要第二份数值实现；
2. pre_compare（fp8/hifloat8 升 fp32）随 spec 保留；
3. 单输出 / 双输出（scale + relu）路径与 torch 参考一致。
"""

import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_PATH = Path(__file__).parents[1] / "assets" / "golden.py"
_MODULE_SPEC = importlib.util.spec_from_file_location(
    "geir_golden_" + _PATH.parents[2].name, _PATH
)
_G = importlib.util.module_from_spec(_MODULE_SPEC)
_MODULE_SPEC.loader.exec_module(_G)


def _case(seed=0, x_shape=(1, 4, 6, 6), w_shape=(4, 4, 3, 3)):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(x_shape).astype(np.float32)
    w = rng.standard_normal(w_shape).astype(np.float32)
    b = rng.standard_normal((w_shape[0],)).astype(np.float32)
    return x, w, b


def _f32_bits(value):
    return np.float32(value).view(np.uint32)


def _base_kwargs(**extra):
    kwargs = dict(
        strides=[1, 1, 1, 1],
        pads=[1, 1, 1, 1],
        dilations=[1, 1, 1, 1],
        groups=1,
        data_format="NCHW",
        offset_x=0,
        round_mode="rint",
        pad_mode="SPECIFIC",
        enable_hf32=False,
        short_soc_version="Ascend950",
        input_formats=("NCHW", "NCHW", "ND"),
        output_formats=("NCHW",),
        output_dtypes=("float32",),
    )
    kwargs.update(extra)
    return kwargs


def test_geir_registration_reuses_kernel_golden():
    assert "geir" in _G.__golden__
    assert _G.__golden__["geir"] == {
        "extend_conv2d": "extend_conv2d_golden",
        "ExtendConv2D": "extend_conv2d_golden",
    }
    # kernel 通路注册保持原样
    assert _G.__golden__["kernel"] == {"extend_conv2d": "extend_conv2d_golden"}
    # GEIR 与 kernel 由同一 spec 解析到同一实现（同一函数对象）
    assert _G.ExtendConv2DSpec.golden is _G.extend_conv2d_golden
    assert getattr(_G, _G.__golden__["geir"]["extend_conv2d"]) is (
        _G.extend_conv2d_golden
    )


def test_pre_compare_hook_kept():
    assert callable(_G.ExtendConv2DSpec.pre_compare)


def test_single_output_matches_torch_reference():
    x, w, b = _case()
    out0, out1 = _G.ExtendConv2DSpec.golden(x, w, b, **_base_kwargs())

    expected = F.conv2d(
        torch.from_numpy(x),
        torch.from_numpy(w),
        torch.from_numpy(b),
        stride=1,
        padding=1,
    ).numpy()
    assert out1 is None
    assert out0.shape == expected.shape
    np.testing.assert_allclose(out0, expected, rtol=1e-6, atol=1e-6)


def test_dual_output_scale_and_relu_match_reference():
    x, w, b = _case(seed=1)
    scale0 = np.full((w.shape[0],), _f32_bits(0.5), dtype=np.uint32)
    scale1 = np.full((w.shape[0],), _f32_bits(2.0), dtype=np.uint32)

    out0, out1 = _G.ExtendConv2DSpec.golden(
        x,
        w,
        b,
        scale0=scale0,
        scale1=scale1,
        **_base_kwargs(
            dual_output=True,
            enable_relu0=True,
            enable_relu1=False,
            output_dtypes=("float32", "float32"),
            output_formats=("NCHW", "NCHW"),
        ),
    )

    conv = F.conv2d(
        torch.from_numpy(x),
        torch.from_numpy(w),
        torch.from_numpy(b),
        stride=1,
        padding=1,
    ).numpy()
    np.testing.assert_allclose(out0, np.maximum(conv * 0.5, 0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out1, conv * 2.0, rtol=1e-6, atol=1e-6)


def test_customize_inputs_sanitizes_bit_carried_scale():
    """scale0/scale1 是「float32 位型的 INT64」：钩子需重写成合法浮点位型。"""
    x, w, b = _case()
    garbage = np.array([1, 1, -1, 1], dtype=np.int64)  # 直接按整数随机会得到 0/NaN 位型
    returned = _G.ExtendConv2DSpec.customize_inputs(
        x, w, b, None, garbage, None, None, garbage, None, None
    )
    assert len(returned) == 10
    np.testing.assert_array_equal(returned[0], x)  # 其他输入原样透传
    for idx in (4, 7):
        fixed = returned[idx]
        assert fixed.dtype == np.int64 and fixed.shape == garbage.shape
        values = fixed.astype(np.uint32).view(np.float32)
        assert np.all(np.isfinite(values))
        assert np.all((values >= 0.5) & (values <= 1.5))


def test_pre_compare_keeps_supported_dtypes_untouched():
    """pre_compare 只对 fp8/hifloat8 升 fp32，其余 dtype 原样透传。"""
    arrays = tuple(
        np.arange(8, dtype=dtype).reshape(2, 4)
        for dtype in (np.float32, np.float16)
    )
    returned = _G.ExtendConv2DSpec.pre_compare(*arrays)
    assert len(returned) == len(arrays)
    for actual, expected in zip(returned, arrays):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)


def test_int8_output_uses_rint_and_saturates():
    """int8 输出按硬件 CAST_RINT（就近取偶）舍入后饱和，不能是 astype 的向零截断。"""
    got = _G.convert_output_dtype(np.array([1.5, 2.5, -1.5, -2.5, 0.4]), "int8", False)
    assert got.dtype == np.int8
    np.testing.assert_array_equal(got, np.array([2, 2, -2, -2, 0], dtype=np.int8))

    saturated = _G.convert_output_dtype(
        np.array([127.6, -128.4, 300.0, -300.0]), "int8", False
    )
    np.testing.assert_array_equal(
        saturated, np.array([127, -128, 127, -128], dtype=np.int8)
    )
