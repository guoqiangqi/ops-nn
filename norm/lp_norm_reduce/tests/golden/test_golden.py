# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU-only oracle checks; put the current ops-test-kit on PYTHONPATH."""

import importlib.util
from pathlib import Path
import unittest

import ml_dtypes
import numpy as np
import torch
from ttk.core_modules.comparison.resolve import needs_promote_golden, resolve_tolerance
from ttk.core_modules.npu.op import output_generation
from ttk.core_modules.testcase_manager.testcase_op import TestcaseOp
from ttk.test_spec.loader import SpecLoader
from ttk.test_spec.validator import validate
from ttk.utilities.dtypes import DTYPE_PROMOTE_MAP

GOLDEN_FILE = Path(__file__).resolve().parents[1] / "assets" / "golden.py"
MODULE_SPEC = importlib.util.spec_from_file_location(
    "lp_norm_reduce_golden", GOLDEN_FILE
)
GOLDEN = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(GOLDEN)
SPEC = GOLDEN.LpNormReduceTestSpec


class TestLpNormReduceGolden(unittest.TestCase):
    def test_ttk_discovery(self):
        loader = SpecLoader([str(GOLDEN_FILE.parent)])
        for key in ("lp_norm_reduce", "LpNormReduce"):
            cls = loader.load(key)
            self.assertIsNotNone(cls)
            validate(cls)
        self.assertIsNone(loader.load("aclnnLpNormReduce"))

    def test_ttk_tolerance_and_promote(self):
        for dtype in ("float16", "bfloat16", "float32"):
            standards = resolve_tolerance(SPEC.tolerance, None, None, [dtype], None)
            self.assertEqual(standards[0].token, "mix_tolerance")
            self.assertTrue(needs_promote_golden(standards))
            promoted = DTYPE_PROMOTE_MAP[dtype]
            x = np.array([1, 2, 3], dtype=promoted)
            y = SPEC.golden(x, p=2, output_dtypes=(dtype,))[0]
            self.assertEqual(y.dtype, np.dtype(promoted))
            self.assertEqual(y.item(), 14)

    def test_ttk_promote_context(self):
        for dtype in ("float16", "bfloat16", "float32"):
            case = TestcaseOp()
            case.input_shapes = ((3,),)
            case.output_shapes = ((),)
            case.input_dtypes = (dtype,)
            case.output_dtypes = (dtype,)
            np_dtype = ml_dtypes.bfloat16 if dtype == "bfloat16" else dtype
            case.input_arrays = (np.array([1, 2, 3], dtype=np_dtype),)
            case.original_input_arrays = None
            with getattr(output_generation, "__golden_mode")("Promote", case):
                y = SPEC.golden(case.input_arrays[0], output_dtypes=case.output_dtypes)[
                    0
                ]
                self.assertEqual(str(y.dtype), DTYPE_PROMOTE_MAP[dtype])
                self.assertEqual(y.item(), 14)
            self.assertEqual(case.input_dtypes, (dtype,))
            self.assertEqual(case.output_dtypes, (dtype,))

    def test_branches(self):
        x = np.array([[0, -2, 3], [-1, 0, -4]], dtype=np.float32)
        expected = {
            0: [2, 2],
            1: [5, 5],
            2: [13, 17],
            3: [35, 65],
            GOLDEN.P_INF: [3, 4],
            GOLDEN.P_NEG_INF: [0, 0],
        }
        for p, values in expected.items():
            with self.subTest(p=p):
                np.testing.assert_array_equal(SPEC.golden(x, p=p, axes=[1])[0], values)
                np.testing.assert_array_equal(
                    GOLDEN.TorchLpNormReduce(p=p, axes=[1])(torch.from_numpy(x))[0],
                    values,
                )

    def test_duplicate_and_negative_axes(self):
        x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        axes = [2, -1, 0, -3, 2]
        expected = np.sum(x.astype(np.float64) ** 2, axis=(0, 2), keepdims=True)
        np.testing.assert_array_equal(
            SPEC.golden(x, axes=axes, keepdim=True)[0], expected
        )
        np.testing.assert_array_equal(
            GOLDEN.TorchLpNormReduce(axes=axes, keepdim=True)(torch.from_numpy(x))[0],
            expected,
        )

    def test_empty(self):
        for p in (0, 1, 2, 3):
            x = np.empty((2, 0, 3), dtype=np.float32)
            y = SPEC.golden(x, p=p, axes=[1])[0]
            np.testing.assert_array_equal(y, np.zeros((2, 3)))
            np.testing.assert_array_equal(
                GOLDEN.TorchLpNormReduce(p=p, axes=[1])(torch.from_numpy(x))[0], y
            )
        for p in (GOLDEN.P_INF, GOLDEN.P_NEG_INF):
            x = np.empty((0, 3), dtype=np.float32)
            self.assertEqual(SPEC.golden(x, p=p, axes=[1])[0].shape, (0,))
            self.assertEqual(
                tuple(
                    GOLDEN.TorchLpNormReduce(p=p, axes=[1])(torch.from_numpy(x))[
                        0
                    ].shape
                ),
                (0,),
            )
            with self.assertRaises(ValueError):
                SPEC.golden(x, p=p, axes=[0])
            with self.assertRaises(ValueError):
                GOLDEN.TorchLpNormReduce(p=p, axes=[0])(torch.from_numpy(x))

    def test_scalar_and_full_reduce(self):
        for keepdim in (False, True):
            for p, expected in (
                (0, 1),
                (2, 9),
                (GOLDEN.P_INF, 3),
                (GOLDEN.P_NEG_INF, 3),
            ):
                x = np.array(-3, dtype=np.float32)
                y = SPEC.golden(x, p=p, keepdim=keepdim)[0]
                self.assertEqual(y.shape, ())
                self.assertEqual(y.item(), expected)
                t = GOLDEN.TorchLpNormReduce(p=p, keepdim=keepdim)(torch.from_numpy(x))[
                    0
                ]
                self.assertEqual(tuple(t.shape), ())
                self.assertEqual(t.item(), expected)
        x = np.ones((2, 3), dtype=np.float32)
        self.assertEqual(SPEC.golden(x)[0].shape, ())
        self.assertEqual(SPEC.golden(x, keepdim=True)[0].shape, (1, 1))

    def test_invalid_attributes(self):
        x = np.ones((2, 2), dtype=np.float32)
        for attrs in (
            {"p": -1},
            {"p": 1 << 63},
            {"p": 1.5},
            {"axes": [-3]},
            {"axes": [2]},
            {"axes": [0.5]},
            {"axes": 1},
        ):
            with self.subTest(attrs=attrs):
                with self.assertRaises((TypeError, ValueError)):
                    SPEC.golden(x, **attrs)
                with self.assertRaises((TypeError, ValueError)):
                    GOLDEN.TorchLpNormReduce(**attrs)(torch.from_numpy(x))
        with self.assertRaises(ValueError):
            SPEC.golden(np.array(1.0), axes=[0])
        with self.assertRaises(ValueError):
            SPEC.golden(np.ones((1,) * 9))

    def test_special_values(self):
        x = np.array([0.0, -0.0, np.nan, np.inf, -np.inf, 2.0], dtype=np.float64)
        self.assertEqual(SPEC.golden(x, p=0)[0].item(), 4)
        self.assertEqual(
            GOLDEN.TorchLpNormReduce(p=0)(torch.from_numpy(x))[0].item(), 4
        )
        for p in (1, 2, GOLDEN.P_INF, GOLDEN.P_NEG_INF):
            self.assertTrue(np.isnan(SPEC.golden(x, p=p)[0]))
        self.assertTrue(np.isinf(SPEC.golden(np.array([1e300]), p=2)[0]))

    def test_low_precision_intermediates(self):
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.full((4,), 0.1, dtype=dtype)
            y = GOLDEN.TorchLpNormReduce(p=8)(x)[0]
            expected = SPEC.golden(x.float().numpy().astype(np.float64), p=8)[0]
            expected = torch.tensor(expected.item(), dtype=dtype)
            self.assertEqual(y.dtype, dtype)
            self.assertEqual(y.item(), expected.item())
            self.assertGreater(y.item(), 0)
        x = np.array([1, -2, 3], dtype=ml_dtypes.bfloat16)
        y = SPEC.golden(x)[0]
        self.assertEqual(y.dtype, x.dtype)
        self.assertEqual(float(y), 14)

    def test_high_precision_sum(self):
        x = np.ones(10001, dtype=np.float64)
        x[0] = 1e8
        self.assertEqual(SPEC.golden(x, p=1)[0].item(), 100010000)

    def test_large_p(self):
        x = np.array([0, 1, -1], dtype=np.float64)
        for p in (2147483648, (1 << 53) + 1, GOLDEN.INT64_MAX):
            self.assertEqual(SPEC.golden(x, p=p)[0].item(), 2)
            self.assertEqual(
                GOLDEN.TorchLpNormReduce(p=p)(torch.from_numpy(x))[0].item(), 2
            )

    def test_noncontiguous_and_epsilon(self):
        x = np.arange(24, dtype=np.float64).reshape(4, 6).T[:, ::2]
        before = x.copy()
        expected = np.sum(x**2, axis=1)
        for eps in (0, 1e-12, 1e6):
            np.testing.assert_array_equal(
                SPEC.golden(x, axes=[1], epsilon=eps)[0], expected
            )
        np.testing.assert_array_equal(x, before)

    def test_customize_inputs_zeros(self):
        name = "zeros_tpl1_p1_f32_0011"
        x = np.arange(1, 301, dtype=np.float32).reshape(10, 30)
        before = x.copy()
        out = SPEC.customize_inputs(x, testcase_name=name)[0]
        self.assertEqual(out.shape, x.shape)
        np.testing.assert_array_equal(x, before)
        zeros = int(np.count_nonzero(out == 0))
        self.assertEqual(zeros, 100)
        neg_zeros = int(np.count_nonzero(np.signbit(out) & (out == 0)))
        self.assertEqual(neg_zeros, 10)
        nonzero = 300 - zeros
        self.assertEqual(
            SPEC.golden(out, p=0, axes=[0, 1], testcase_name=name)[0].item(), nonzero
        )

    def test_customize_inputs_deterministic_and_passthrough(self):
        name = "zeros_tpl5_pinf_bf16_0600"
        x = np.linspace(-5, 5, 64).astype(ml_dtypes.bfloat16)
        out1 = SPEC.customize_inputs(x, testcase_name=name)[0]
        out2 = SPEC.customize_inputs(x.copy(), testcase_name=name)[0]
        self.assertEqual(out1.dtype, x.dtype)
        np.testing.assert_array_equal(out1.view(np.uint16), out2.view(np.uint16))
        sys_name = "sys_tpl2_p2_f32_0230"
        y = np.arange(8, dtype=np.float32)
        out3 = SPEC.customize_inputs(y, testcase_name=sys_name)[0]
        self.assertIs(out3, y)
        out4 = SPEC.customize_inputs(
            np.empty((2, 0), dtype=np.float16), testcase_name=name
        )[0]
        self.assertEqual(out4.shape, (2, 0))

    def test_customize_inputs_infnan(self):
        name = "infnan_tpl1_p1_f32_0001"
        x = np.arange(1, 81, dtype=np.float32).reshape(4, 20)
        before = x.copy()
        out = SPEC.customize_inputs(x, testcase_name=name)[0]
        np.testing.assert_array_equal(x, before)
        specials = {np.inf, -np.inf, np.nan, 0.0, -0.0}
        changed = out != before
        self.assertGreaterEqual(int(np.count_nonzero(changed | np.isnan(out))), 5)
        for value in out[changed | np.isnan(out)]:
            self.assertIn(value, specials)
        out2 = SPEC.customize_inputs(x, testcase_name=name)[0]
        np.testing.assert_array_equal(out2.view(np.uint32), out.view(np.uint32))

    def test_customize_inputs_scalar_shape(self):
        for dtype in (np.float16, np.float32, ml_dtypes.bfloat16):
            for name in ("zeros_scalar", "infnan_scalar"):
                x = np.array(2, dtype=dtype)
                (y,) = SPEC.customize_inputs(x, testcase_name=name)
                self.assertEqual(y.shape, ())
                self.assertEqual(y.dtype, x.dtype)
                self.assertEqual(x.item(), 2)
                self.assertTrue(y.flags.c_contiguous)
                self.assertEqual(SPEC.golden(y, p=0, keepdim=True)[0].shape, ())


if __name__ == "__main__":
    unittest.main()
