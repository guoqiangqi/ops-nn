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
"""CPU-only regression tests for the QuantConv3D GEIR-pathway golden (no device access).

覆盖：
1. GEIR 注册面（__golden__["geir"]）与 TestSpec.golden 都指向 kernel 模式的同一
   计算核（同一函数对象）——GE IR QuantConv3D 的输入/属性面（含 scale 的
   UINT64/INT64 位承载、dtype/rond_mode/pad_mode）与 kernel 模式逐项一致；
2. pre_compare（fp8/hifloat8 升 fp32）随 spec 保留；
3. 反量化（conv × 逐通道 scale）与 torch 参考一致。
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


def _f32_bits(value):
    return np.float32(value).view(np.uint32)


def _case(seed=0, channels=16, out_channels=8, scale=0.125):
    rng = np.random.default_rng(seed)
    x = rng.integers(-128, 128, size=(1, channels, 2, 4, 4), dtype=np.int8)
    w = rng.integers(-128, 128, size=(out_channels, channels, 1, 1, 1), dtype=np.int8)
    scale_bits = np.full((out_channels,), _f32_bits(scale), dtype=np.uint32)
    return x, w, scale_bits


def _kwargs(**extra):
    kwargs = dict(
        dtype=0,
        strides=[1, 1, 1, 1, 1],
        pads=[0, 0, 0, 0, 0, 0],
        dilations=[1, 1, 1, 1, 1],
        groups=1,
        data_format="NCDHW",
        offset_x=0,
        round_mode="rint",
        pad_mode="SPECIFIC",
        input_formats=("NCDHW", "NCDHW", "ND", "ND", "ND"),
        output_formats=("NCDHW",),
        output_dtypes=("float32",),
        short_soc_version="Ascend950",
    )
    kwargs.update(extra)
    return kwargs


def test_geir_registration_reuses_kernel_golden():
    assert "geir" in _G.__golden__
    assert _G.__golden__["geir"] == {
        "quant_conv3d": "quant_conv3d_golden",
        "QuantConv3D": "quant_conv3d_golden",
    }
    # kernel 通路注册保持原样
    assert _G.__golden__["kernel"] == {"quant_conv3d": "quant_conv3d_golden"}
    # GEIR 与 kernel 由同一 spec 解析到同一实现（同一函数对象）
    assert _G.QuantConv3DSpec.golden is _G.quant_conv3d_golden
    assert getattr(_G, _G.__golden__["geir"]["quant_conv3d"]) is (
        _G.quant_conv3d_golden
    )


def test_pre_compare_hook_kept():
    assert callable(_G.QuantConv3DSpec.pre_compare)
    arrays = (np.arange(8, dtype=np.float32).reshape(2, 4),)
    returned = _G.QuantConv3DSpec.pre_compare(*arrays)
    np.testing.assert_array_equal(returned[0], arrays[0])
    assert returned[0].dtype == np.float32


def test_dequant_scale_matches_torch_reference():
    x, w, scale_bits = _case()
    kwargs = _kwargs()
    actual = _G.QuantConv3DSpec.golden(x, w, scale_bits, None, None, **kwargs)

    conv = F.conv3d(
        torch.from_numpy(x.astype(np.float32)),
        torch.from_numpy(w.astype(np.float32)),
        stride=1,
        padding=0,
        groups=1,
    ).numpy()
    expected = conv * np.float32(0.125)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_fp16_output_dtype_is_applied():
    x, w, scale_bits = _case(seed=1)
    kwargs = _kwargs(output_dtypes=("float16",))
    actual = _G.QuantConv3DSpec.golden(x, w, scale_bits, None, None, **kwargs)
    assert actual.dtype == np.float16
    assert actual.shape == (1, 8, 2, 4, 4)


def test_output_format_only_depends_on_target():
    """输出布局只由 output_format 决定：NDHWC 必转置，NCDHW 必不转（与输入布局无关）。"""
    base = np.arange(1 * 2 * 3 * 2 * 2, dtype=np.float32).reshape(1, 2, 3, 2, 2)

    for input_fmt in ("NCDHW", "NDHWC"):
        out = _G.process_output_format(base.copy(), "NDHWC", input_fmt)
        assert out.shape == (1, 3, 2, 2, 2)
        np.testing.assert_array_equal(out, base.transpose(0, 2, 3, 4, 1))

    for input_fmt in ("NCDHW", "NDHWC"):
        out = _G.process_output_format(base.copy(), "NCDHW", input_fmt)
        assert out.shape == (1, 2, 3, 2, 2)
        np.testing.assert_array_equal(out, base)
