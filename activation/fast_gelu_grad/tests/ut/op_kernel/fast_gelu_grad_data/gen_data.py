#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import sys
import importlib.util
import unittest
from pathlib import Path

import numpy as np


def gen_golden_data_simple(shape_str, dtype):
    dtype_dict = {
        "float32": np.float32,
        "float16": np.float16,
    }
    np_dtype = dtype_dict[dtype]

    shape_list = [int(x) for x in shape_str.strip("(").strip(")").split(",")]
    shape = tuple(shape_list)

    data_dy = np.random.uniform(-2, 2, shape).astype(np_dtype)
    data_x = np.random.uniform(-2, 2, shape).astype(np_dtype)

    limit = np.finfo(np_dtype).max
    boundary_x = np.asarray(
        [limit, -limit, limit / 2, -limit / 2, 100, -100, 1, -1, 0], dtype=np_dtype
    )
    boundary_dy = np.asarray([1, 1, -2, -2, 0, 0.5, 1, -2, 0.5], dtype=np_dtype)
    count = min(data_x.size, boundary_x.size)
    data_x.flat[:count] = boundary_x[:count]
    data_dy.flat[:count] = boundary_dy[:count]

    x_dtype = data_x.dtype
    if x_dtype.name in ["bfloat16", "float16"]:
        data_x = data_x.astype(np.float32)
        data_dy = data_dy.astype(np.float32)

    value1MulsX = np.multiply(-1.702, data_x)
    temp1Reg = np.exp(value1MulsX)
    temp1Reg = np.add(temp1Reg, 1.0)
    div_down_rec = np.reciprocal(temp1Reg)
    temp2Reg = np.add(div_down_rec, -1.0)
    temp2Reg = np.multiply(temp2Reg, div_down_rec)
    temp2Reg = np.multiply(temp2Reg, data_x)
    temp2Reg = np.multiply(temp2Reg, -1.702)
    div_down_rec = np.add(div_down_rec, temp2Reg)
    golden = np.multiply(div_down_rec, data_dy)

    if x_dtype.name in ["bfloat16", "float16"]:
        golden = golden.astype(x_dtype, copy=False)

    data_dy.astype(x_dtype, copy=False).tofile("./input_dy.bin")
    data_x.astype(x_dtype, copy=False).tofile("./input_x.bin")
    golden.tofile("./golden.bin")


class TestFiniteFastGeluGrad(unittest.TestCase):
    """Exercise the complete golden with stored finite inputs and an independent FP64 oracle."""

    @staticmethod
    def _dtypes():
        import ml_dtypes

        return (np.float16, np.float32, ml_dtypes.bfloat16)

    @staticmethod
    def _golden():
        path = Path(__file__).resolve().parents[3] / "assets" / "golden.py"
        spec = importlib.util.spec_from_file_location(
            "fast_gelu_grad_full_golden", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.fast_gelu_grad_golden

    def _check(self, dy, x):
        before = (
            dy.shape,
            dy.dtype,
            dy.strides,
            dy.tobytes(),
            x.shape,
            x.dtype,
            x.strides,
            x.tobytes(),
        )
        x64, dy64 = x.astype(np.float64), dy.astype(np.float64)
        scaled = 1.702 * x64
        small_exp = np.exp(-np.abs(scaled))
        sigmoid = np.where(
            x64 >= 0, 1.0 / (1.0 + small_exp), small_exp / (1.0 + small_exp)
        )
        expected = (dy64 * sigmoid * (1.0 + scaled * (1.0 - sigmoid))).astype(x.dtype)
        actual = self._golden()(dy, x)
        self.assertEqual(actual.shape, x.shape)
        self.assertEqual(actual.dtype, x.dtype)
        self.assertTrue(np.isfinite(actual.astype(np.float32)).all())
        rtol = {"float32": 1e-5, "float16": 2e-3, "bfloat16": 2e-2}[x.dtype.name]
        np.testing.assert_allclose(
            actual.astype(np.float64), expected.astype(np.float64), rtol=rtol, atol=1e-6
        )
        large = np.abs(x64) > 1e20
        np.testing.assert_array_equal(actual[large & (x64 > 0)], dy[large & (x64 > 0)])
        np.testing.assert_array_equal(
            actual[large & (x64 < 0)], np.zeros_like(actual[large & (x64 < 0)])
        )
        self.assertEqual(
            before,
            (
                dy.shape,
                dy.dtype,
                dy.strides,
                dy.tobytes(),
                x.shape,
                x.dtype,
                x.strides,
                x.tobytes(),
            ),
        )

    def test_finite_extreme_inputs(self):
        import ml_dtypes

        for dtype in self._dtypes():
            limit = float(
                ml_dtypes.finfo(dtype).max
                if dtype is ml_dtypes.bfloat16
                else np.finfo(dtype).max
            )
            values = [limit, -limit, limit / 2, -limit / 2, 100, -100, 1, -1, 0]
            for shape in ((1,), (9,), (64,), (65,), (257,), "strided"):
                for grad in (0, 1, -2, 0.5):
                    with self.subTest(
                        dtype=np.dtype(dtype).name, shape=shape, grad=grad
                    ):
                        if shape == "strided":
                            x = np.resize(np.asarray(values, dtype=dtype), 24).reshape(
                                4, 6
                            )[:, ::2]
                        else:
                            x = np.resize(
                                np.asarray(values, dtype=dtype), int(np.prod(shape))
                            ).reshape(shape)
                        dy = np.full(x.shape, grad, dtype=dtype)
                        self._check(dy, x)

    def test_empty_inputs(self):
        for dtype in self._dtypes():
            for shape in ((0,), (2, 0)):
                with self.subTest(dtype=np.dtype(dtype).name, shape=shape):
                    self._check(
                        np.empty(shape, dtype=dtype), np.empty(shape, dtype=dtype)
                    )

    def test_regular_inputs(self):
        for dtype in self._dtypes():
            for seed in (17, 91):
                for shape in ((1,), (65,), "strided"):
                    with self.subTest(
                        dtype=np.dtype(dtype).name, seed=seed, shape=shape
                    ):
                        rng = np.random.default_rng(seed)
                        if shape == "strided":
                            x = rng.uniform(-3, 3, (4, 6)).astype(dtype)[:, ::2]
                        else:
                            x = rng.uniform(-3, 3, shape).astype(dtype)
                        dy = rng.uniform(-2, 2, x.shape).astype(dtype)
                        self._check(dy, x)


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
    if len(sys.argv) != 3:
        print("Usage: python gen_data.py <shape> <dtype>")
        print("Example: python gen_data.py '(128, 64)' float32")
        exit(1)
    gen_golden_data_simple(sys.argv[1], sys.argv[2])
