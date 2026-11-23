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
"""CPU-only regression tests for the DepthwiseConv2D GEIR golden (no device).

覆盖：
1. GEIR 注册面（__golden__["geir"]）解析到 GEIR 入口，且入口与 TestSpec 计算核
   同源（kernel/geir 共用一份数值实现）；
2. NCHW 下与 torch 深度卷积参考一致；
3. GE IR 的 data_format 默认值 NHWC：未声明 data_format 时按 NHWC 解释内存布局。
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


def _nchw_case(seed=0, channels=4):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((2, channels, 8, 8)).astype(np.float32)
    w = rng.standard_normal((channels, 1, 3, 3)).astype(np.float32)
    b = rng.standard_normal((channels,)).astype(np.float32)
    return x, w, b


def test_geir_registration_resolves_to_shared_kernel():
    assert "geir" in _G.__golden__
    assert _G.__golden__["geir"] == {
        "depthwise_conv2d": "depthwise_conv2d_geir_golden",
        "DepthwiseConv2D": "depthwise_conv2d_geir_golden",
    }
    assert _G.__golden__["geir"]["depthwise_conv2d"] == (
        "depthwise_conv2d_geir_golden"
    )
    # spec 注册保持原样（GEIR 复用 kernel spec，见 ops-test-kit docs）
    assert _G.__spec__ == {
        "depthwise_conv2d": "DepthwiseConv2DTestSpec",
        "DepthwiseConv2D": "DepthwiseConv2DTestSpec",
    }
    # GEIR 入口委托同一计算核（不是第二份实现）
    assert callable(_G.depthwise_conv2d_geir_golden)


def test_nchw_matches_torch_depthwise_reference():
    """用 fp16 输入（尾数 10 bit，HF32 截断是 no-op）验证 NCHW 计算核与 torch 等价。"""
    x, w, b = _nchw_case(seed=2)
    x16 = x.astype(np.float16)
    w16 = w.astype(np.float16)
    b16 = b.astype(np.float16)
    actual = _G.depthwise_conv2d_geir_golden(
        x16,
        w16,
        b16,
        strides=[1, 1, 1, 1],
        pads=[1, 1, 1, 1],
        dilations=[1, 1, 1, 1],
        data_format="NCHW",
        offset_x=0,
    )[0]

    expected = F.conv2d(
        torch.from_numpy(x16.astype(np.float32)),
        torch.from_numpy(w16.astype(np.float32)),
        torch.from_numpy(b16.astype(np.float32)),
        stride=1,
        padding=1,
        groups=x16.shape[1],
    ).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_ge_default_data_format_is_nhwc():
    """未声明 data_format 时按 GE 默认 NHWC 解释 x，filter 为 HWCN。"""
    x, w, b = _nchw_case(seed=1)
    reference = _G.depthwise_conv2d_geir_golden(
        x,
        w,
        b,
        strides=[1, 1, 1, 1],
        pads=[1, 1, 1, 1],
        dilations=[1, 1, 1, 1],
        data_format="NCHW",
        offset_x=0,
    )[0]

    x_nhwc = np.ascontiguousarray(x.transpose(0, 2, 3, 1))
    # 深度卷积权重 (C,1,H,W) -> HWCN=[kh,kw,C,M]，与 spec 的 permute(2,3,0,1) 互逆
    w_hwcn = np.ascontiguousarray(w.transpose(2, 3, 0, 1))
    actual = _G.depthwise_conv2d_geir_golden(
        x_nhwc,
        w_hwcn,
        b,
        strides=[1, 1, 1, 1],
        pads=[1, 1, 1, 1],
        dilations=[1, 1, 1, 1],
        offset_x=0,
    )[0]

    assert actual.shape == (2, 8, 8, 4)
    np.testing.assert_allclose(
        actual, reference.transpose(0, 2, 3, 1), rtol=1e-6, atol=1e-6
    )


def test_geir_entry_matches_spec_kernel_with_explicit_format():
    x, w, b = _nchw_case(seed=2)
    kwargs = dict(
        strides=[1, 1, 2, 2],
        pads=[1, 1, 1, 1],
        dilations=[1, 1, 1, 1],
        data_format="NCHW",
        offset_x=0,
    )
    expected = _G.DepthwiseConv2DTestSpec.golden(x, w, b, **kwargs)[0]
    actual = _G.depthwise_conv2d_geir_golden(x, w, b, **kwargs)[0]
    np.testing.assert_array_equal(actual, expected)


def test_hwcn_layout_with_multiplier():
    """multiplier>1 时 HWCN=[kh,kw,C,M] 与 NCHW=[C*M,1,kh,kw] 必须互逆。

    M=1 时 (H,W,1,C) 与 (H,W,C,1) 内存同构，两种轴序都能"通过"；M>1 才真正区分。
    """
    rng = np.random.default_rng(5)
    channels, multiplier, kh, kw = 3, 2, 3, 3
    x = rng.standard_normal((1, channels, 5, 5)).astype(np.float32)
    w = rng.standard_normal((channels, multiplier, kh, kw)).astype(np.float32)
    b = rng.standard_normal((channels * multiplier,)).astype(np.float32)
    kwargs = dict(
        strides=[1, 1, 1, 1],
        pads=[0, 0, 0, 0],
        dilations=[1, 1, 1, 1],
        data_format="NCHW",
        offset_x=0,
    )

    w_nchw = np.ascontiguousarray(w.reshape(channels * multiplier, 1, kh, kw))
    expected = _G.depthwise_conv2d_geir_golden(x, w_nchw, b, **kwargs)[0]

    x_nhwc = np.ascontiguousarray(x.transpose(0, 2, 3, 1))
    w_hwcn = np.ascontiguousarray(w.transpose(2, 3, 0, 1))   # (kh,kw,C,M)
    kwargs_nhwc = dict(kwargs, data_format="NHWC")
    actual = _G.depthwise_conv2d_geir_golden(x_nhwc, w_hwcn, b, **kwargs_nhwc)[0]

    # 5x5 输入、3x3 核、pads=0 -> 3x3 输出
    assert actual.shape == (1, 3, 3, channels * multiplier)
    np.testing.assert_allclose(
        actual, expected.transpose(0, 2, 3, 1), rtol=1e-6, atol=1e-6
    )


def test_hf32_simulation_is_10bit_mantissa_rne():
    """HF32 = fp32 尾数 RNE 到 10 bit（低 13 bit 舍入），且幂等。"""
    import numpy as np

    values = np.array(
        [1.0 + 2**-10, 1.0 + 2**-11, 1.0 + 3 * 2**-11, -1.0 - 2**-11],
        dtype=np.float32,
    )
    rounded = _G.simulate_hf32_precision(values)
    # 尾数低 13 bit 必须为 0
    assert np.all((rounded.view(np.uint32) & np.uint32(0x1FFF)) == 0)
    # 幂等
    np.testing.assert_array_equal(_G.simulate_hf32_precision(rounded), rounded)
    # RNE：1+2^-10 保持；1+2^-11 落到 1.0；1+3*2^-11 是 1+2^-10 与 1+2*2^-10 的正中，
    # 按「取偶」进位到 1+2*2^-10
    np.testing.assert_array_equal(
        rounded[:3],
        np.array([1.0 + 2**-10, 1.0, 1.0 + 2 * 2**-10], np.float32),
    )


def test_default_path_applies_hf32():
    """默认（未声明 enable_hf32）走 HF32：与「输入先 HF32 舍入」的参考逐值一致。"""
    x, w, b = _nchw_case(seed=3)
    kwargs = dict(
        strides=[1, 1, 1, 1], pads=[1, 1, 1, 1], dilations=[1, 1, 1, 1],
        data_format="NCHW", offset_x=0,
    )
    actual = _G.depthwise_conv2d_geir_golden(x, w, b, **kwargs)[0]

    # _nchw_case 的 w 已是 depthwise 的 [C, 1, kh, kw]；bias 不做 HF32 截断
    expected = F.conv2d(
        torch.from_numpy(_G.simulate_hf32_precision(x)),
        torch.from_numpy(_G.simulate_hf32_precision(w)),
        torch.from_numpy(b),
        stride=1, padding=1, groups=x.shape[1],
    ).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
