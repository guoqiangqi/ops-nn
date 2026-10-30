# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""CPU tests for the independent NVFP4 reference and TTK dtype bridge."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from ml_dtypes import bfloat16, finfo


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = load_module("nvfp4_test_reference", "nvfp4_golden.py")
plugin = load_module("nvfp4_test_plugin", "golden.py")


def assert_outputs_equal(actual, expected):
    assert len(actual) == len(expected)
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("dtype", [np.float16, bfloat16])
@pytest.mark.parametrize("mode", ["rint", "round", "floor"])
def test_promoted_source_keeps_original_rounding(dtype, mode):
    # 1.2509765625 is above the E2M1 midpoint in FP16, but BF16 rounds it to 1.25.
    x = np.array([6, 1.2509765625] * 8, dtype=dtype).reshape(1, 16)
    expected = reference.nvfp4_reference(x, round_mode=mode)
    actual = plugin.dynamic_mx_quant_golden(
        x.astype(np.float32), input_dtypes=(np.dtype(dtype).name,),
        scale_alg=3, blocksize=16, round_mode=mode, raw_output=True)
    assert_outputs_equal(actual, expected)
    promoted = plugin.dynamic_mx_quant_golden(
        x.astype(np.float32), golden_mode="Promote", scale_alg=3,
        blocksize=16, round_mode=mode, raw_output=True)
    assert_outputs_equal(promoted, expected)


def test_fp16_midpoint_regression():
    x = np.array([6, 1.2509765625] * 8, np.float16)
    correct = plugin.dynamic_mx_quant_golden(
        x.astype(np.float32), input_dtypes=("float16",),
        scale_alg=3, blocksize=16, raw_output=True)
    wrong_source = reference.nvfp4_reference(x.astype(bfloat16))
    assert correct[0].tolist() == [0x37] * 8
    assert wrong_source[0].tolist() == [0x27] * 8


@pytest.mark.parametrize("metadata", [None, (), ("float32",), ("int16",)])
def test_ambiguous_fp32_input_is_rejected(metadata):
    with pytest.raises(ValueError, match="FP16/BF16 source metadata"):
        plugin.dynamic_mx_quant_golden(
            np.ones(16, np.float32), input_dtypes=metadata,
            scale_alg=3, blocksize=16, raw_output=True)
    with pytest.raises(ValueError, match="FP16 or BF16"):
        reference.nvfp4_reference(np.ones(16, np.float32))


@pytest.mark.parametrize("mode, expected", [
    ("rint", [0, 2, 8, 10]),
    ("round", [1, 2, 9, 10]),
    ("floor", [0, 1, 9, 10]),
])
def test_e2m1_ties_and_signed_rounding(mode, expected):
    actual = reference.encode_nearest(
        np.array([0.25, 0.75, -0.25, -0.75], np.float32), reference.FP4, mode)
    assert actual.tolist() == expected


@pytest.mark.parametrize("dtype", [np.float16, bfloat16])
def test_special_blocks_and_padding(dtype):
    x = np.array([
        [0.0, -0.0] * 8,
        [np.nan] * 16,
        [np.inf, -np.inf] + [0.0] * 14,
        [6, -6, np.nan] + [0.0] * 13,
    ], dtype=dtype)
    y, scale, _ = reference.nvfp4_reference(x)
    y = y.reshape(4, 8)
    assert y[0].tolist() == [0x80] * 8
    assert y[1].tolist() == [0x77] * 8
    assert y[2, 0] == 0xF7
    assert y[3, 0] == 0xF7 and y[3, 1] & 15 == 7
    assert scale.reshape(4, 2).tolist() == [[0, 0], [127, 0], [126, 0], [56, 0]]
    tail = np.array([6] * 32 + [np.nan, np.nan], dtype=dtype).reshape(1, 34)
    tail_y, tail_scale, _ = reference.nvfp4_reference(tail)
    assert tail_scale.tolist() == [56, 56, 127, 0]
    assert tail_y[-1] == 0x77


@pytest.mark.parametrize("dtype", [np.float16, bfloat16])
def test_extremes_and_scale_underflow(dtype):
    info = np.finfo(np.float16) if dtype is np.float16 else finfo(dtype)
    x = np.array([info.max, -info.max] * 8, dtype=dtype).reshape(1, 16)
    y, scale, _ = reference.nvfp4_reference(x)
    assert y.tolist() == [0xF7] * 8 and scale.tolist() == [126, 0]
    zeros = np.array([0.0, -0.0] * 8, dtype=dtype).reshape(1, 16)
    y, scale, _ = reference.nvfp4_reference(zeros, max_low_bound=6)
    assert y.tolist() == [0x80] * 8 and scale.tolist() == [0, 0]
    tiny = zeros.copy()
    tiny.view(np.uint16)[0, 0] = 1
    y, scale, _ = reference.nvfp4_reference(tiny)
    assert y.tolist() == [0x77] * 8 and scale.tolist() == [0, 0]


@pytest.mark.parametrize("low", [-1, np.nan, np.inf, -np.inf, 1e100])
def test_invalid_low_bound(low):
    with pytest.raises(ValueError, match="maxLowBound"):
        reference.nvfp4_reference(np.ones(16, np.float16), max_low_bound=low)


@pytest.mark.parametrize("params", [{"axis": 0}, {"blocksize": 32}, {"round_mode": "ceil"}])
def test_invalid_quantization_parameters(params):
    with pytest.raises(ValueError):
        reference.nvfp4_reference(np.ones((2, 16), np.float16), **params)


def test_legacy_max_low_bound_is_forwarded():
    _, scale = plugin.dynamic_mx_quant_golden(
        np.ones((1, 32), np.float16), scale_alg=1, dst_type=35,
        blocksize=32, max_low_bound=16.0,
        output_dtypes=("float8_e5m2", "float8_e8m0"))
    assert scale.view(np.uint8).ravel().tolist() == [116, 0]


def test_legacy_dst_type_max_is_forwarded():
    _, scale = plugin.dynamic_mx_quant_golden(
        np.array([6, -6] * 16, np.float16).reshape(1, 32),
        scale_alg=2, dst_type=40, blocksize=32, dst_type_max=12.0,
        output_dtypes=("float4_e2m1", "float8_e8m0"))
    assert scale.view(np.uint8).ravel().tolist() == [126, 0]
