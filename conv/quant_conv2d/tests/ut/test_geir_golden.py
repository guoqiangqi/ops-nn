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
"""CPU-only regression tests for the QuantConv2D GEIR golden (no device access).

覆盖：
1. GEIR 注册面：QuantConv2D / quant_conv2d 都解析到同一个计算核；
2. 量化向量解码：int32 L0C → fp16 通路（VDEQF16）的 scale 只保留 19 bit
   （sign:1 + exp:8 + mant:10，低 13 位截断），与 CANN CPU 仿真
   pto/cpu/common.hpp::extract_m1_from_quant<true>() 一致；
3. int8 golden 端到端使用解码后的 scale（与手写参考逐值一致）。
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


def test_geir_registration_resolves_to_kernel_golden():
    assert _G.__spec__ == {
        "quant_conv2d": "QuantConv2DSpec",
        "QuantConv2D": "QuantConv2DSpec",
    }
    assert _G.QuantConv2DSpec.golden is _G.quant_conv2d_golden
    assert _G.__golden__["geir"] == {
        "quant_conv2d": "quant_conv2d_golden",
        "QuantConv2D": "quant_conv2d_golden",
    }
    assert _G.__golden__["kernel"] == {"quant_conv2d": "quant_conv2d_golden"}


def test_scale_decode_is_19bit_truncation():
    """VDEQF16 的量化向量 = fp32 的高 19 位（低 13 位截断）。"""
    bits = np.array([0x3F9162C9, 0x3F4512AE, 0x3F0A7B61, 0xBF000000], dtype=np.uint32)
    decoded = _G._decode_int32_quant_scale(bits.astype(np.uint64))
    expected = (bits & np.uint32(0xFFFFE000)).view(np.float32)
    assert decoded.dtype == np.float32
    np.testing.assert_array_equal(decoded, expected)


def test_scale_decode_relative_error_within_half_ulp10():
    rng = np.random.default_rng(0)
    scale = rng.uniform(0.5, 1.5, size=64).astype(np.float32)
    decoded = _G._decode_int32_quant_scale(scale.view(np.uint32).astype(np.uint64))
    rel = np.abs(decoded.astype(np.float64) - scale) / np.abs(scale)
    assert rel.max() <= 2.0 ** -10


def test_int8_golden_uses_decoded_scale():
    """int8 → fp16 通路：golden 必须先按 19bit 解码 scale 再乘。"""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(1)
    x = rng.integers(-5, 6, size=(1, 4, 6, 6)).astype(np.int8)
    w = rng.integers(-5, 6, size=(6, 4, 3, 3)).astype(np.int8)
    scale = rng.uniform(0.5, 1.5, size=6).astype(np.float32)
    scale_bits = scale.view(np.uint32).astype(np.uint64)

    out = _G.quant_conv2d_golden(
        x,
        w,
        scale_bits,
        None,
        None,
        dtype=1,
        strides=[1, 1, 1, 1],
        pads=[0, 0, 0, 0],
        dilations=[1, 1, 1, 1],
        groups=1,
        data_format="NCHW",
        offset_x=0,
        round_mode="rint",
        input_formats=("NCHW", "NCHW", "ND", "ND", "ND"),
        output_formats=("NCHW",),
        output_dtypes=("float16",),
    )

    decoded = _G._decode_int32_quant_scale(scale_bits)
    conv = F.conv2d(
        torch.from_numpy(x.astype(np.float32)),
        torch.from_numpy(w.astype(np.float32)),
        None,
        stride=1,
        padding=0,
    )
    expected = (conv * torch.from_numpy(decoded).reshape(1, -1, 1, 1)).numpy().astype(
        np.float16
    )
    assert out.dtype == np.float16
    assert out.shape == (1, 6, 4, 4)
    np.testing.assert_array_equal(out, expected)
