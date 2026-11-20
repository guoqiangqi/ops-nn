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
"""CPU-only regression tests for the QuantConv2D GEIR golden + input hook (no device).

覆盖：
1. GEIR 注册面：QuantConv2D / quant_conv2d 解析到同一计算核（__spec__ / __golden__）；
2. input hook：__input__ 注册 PascalCase，并把整数承载的 scale 重新生成成
   VDEQF16 量化向量位宽（fp32 高 19 bit，低 13 bit 清零）的合法值；
3. int8 → fp16 端到端：input hook 对齐后的 scale 由 golden 按裸 float32 解读，
   与手写参考逐值一致。
"""

import importlib.util
from pathlib import Path

import numpy as np

_DIR = Path(__file__).parents[1] / "assets"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"geir_{name}", _DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_G = _load("golden")
_I = _load("input")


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


def test_input_hook_registers_pascal_case():
    assert _I.__input__["kernel"] == {
        "quant_conv2d": "quant_conv2d_input",
        "QuantConv2D": "quant_conv2d_input",
    }


def test_input_hook_regenerates_19bit_aligned_scale():
    """input.py 需重生成合法 scale，并对齐 VDEQF16 的 19bit 量化向量位宽。"""
    garbage = np.array([1, 1, -1, 0, 3], dtype=np.int64)
    x = np.zeros((1, 4, 4, 4), dtype=np.int8)
    w = np.zeros((4, 4, 1, 1), dtype=np.int8)
    returned = _I.quant_conv2d_input(
        x, w, garbage, None, None, dtype=1, strides=[1, 1, 1, 1]
    )
    scale = returned[2]
    assert scale.dtype == np.int64 and scale.shape == garbage.shape
    bits = scale.astype(np.uint32)
    assert np.all((bits & np.uint32(0x1FFF)) == 0)  # 低 13 bit 已清零
    values = bits.view(np.float32)
    assert np.all(np.isfinite(values))
    assert np.all((values >= 0.01) & (values <= 1.0))


def test_int8_golden_treats_aligned_scale_as_float32():
    """input.py 已对齐 scale，golden 按裸 float32 解读，端到端与手写参考一致。"""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(1)
    x = rng.integers(-5, 6, size=(1, 4, 6, 6)).astype(np.int8)
    w = rng.integers(-5, 6, size=(6, 4, 3, 3)).astype(np.int8)
    scale = rng.uniform(0.01, 1.0, size=6).astype(np.float32)
    scale = np.bitwise_and(scale.view(np.uint32), np.uint32(0xFFFFE000)).view(np.float32)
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

    conv = F.conv2d(
        torch.from_numpy(x.astype(np.float32)),
        torch.from_numpy(w.astype(np.float32)),
        None,
        stride=1,
        padding=0,
    )
    expected = (conv * torch.from_numpy(scale).reshape(1, -1, 1, 1)).numpy().astype(
        np.float16
    )
    assert out.dtype == np.float16
    assert out.shape == (1, 6, 4, 4)
    np.testing.assert_array_equal(out, expected)

def test_pre_compare_aligns_golden_to_fp8_output():
    """Promote 下 golden 是精确值、NPU 输出已量化到 fp8：钩子需先把 golden 对齐到输出网格。"""
    try:
        import ml_dtypes
    except ImportError:  # fp8 是可选依赖：无 ml_dtypes 的环境跳过该用例
        return

    f8 = ml_dtypes.float8_e4m3fn
    # 取 fp8 e4m3 上可表示的点：1.0 / 1.5 / 104.0（100 落在 96 与 104 之间不可表示）
    out = np.array([[1.0, 1.5, 104.0]], dtype=np.float32).astype(f8)
    golden = np.array([[1.001, 1.499, 100.4]], dtype=np.float32)
    returned = _G.QuantConv2DSpec.pre_compare(out, golden)
    assert returned[0].dtype == np.float32 and returned[1].dtype == np.float32
    np.testing.assert_array_equal(returned[1], returned[0])
