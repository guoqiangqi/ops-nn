#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for the registered one-dimensional NLLLoss golden."""

import itertools
from pathlib import Path
import runpy
import unittest

import ml_dtypes
import numpy as np


DTYPES = (np.float16, ml_dtypes.bfloat16, np.float32)
TARGET_DTYPES = (np.int32, np.int64, np.uint8)
REDUCTIONS = ("none", "sum", "mean")


class NllLossOneDimensionalGoldenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        asset = runpy.run_path(str(Path(__file__).with_name("golden.py")))
        cls.golden = staticmethod(asset[asset["__golden__"]["kernel"]["nll_loss"]])

    def check_one_dimensional(self, dtype, target_dtype, case, options):
        reduction, scalar = options
        x = np.array([-1, -2, -3], dtype=dtype)
        weight = np.array([0, 0.5, 2], dtype=dtype)
        ignore_index = 255 if target_dtype == np.uint8 else -100
        index = (0, 1, 2, ignore_index)[case]
        target = np.array(index if scalar else [index], dtype=target_dtype)
        snapshots = [value.copy() for value in (x, target, weight)]
        expected_weight = (0, 0.5, 2, 0)[case]
        expected_loss = (
            (np.nan, 2, 3, 0)[case] if reduction == "mean" else (0, 1, 6, 0)[case]
        )
        result = self.golden(
            x, target, weight, ignore_index=ignore_index, reduction=reduction
        )
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        for actual, expected in zip(result, (expected_loss, expected_weight)):
            self.assertIsInstance(actual, np.ndarray)
            self.assertEqual(actual.shape, ())
            self.assertEqual(actual.dtype, np.dtype(dtype))
            if np.isnan(expected):
                self.assertTrue(np.isnan(actual.astype(np.float64)).item())
            else:
                np.testing.assert_equal(actual, np.array(expected, dtype=dtype))
        for actual, original in zip((x, target, weight), snapshots):
            np.testing.assert_equal(actual, original)

    def test_scalar_target_all_registered_dtype_and_reduction_combinations(self):
        for dtype, target_dtype, reduction, case in itertools.product(
            DTYPES, TARGET_DTYPES, REDUCTIONS, range(4)
        ):
            with self.subTest(
                dtype=dtype, target_dtype=target_dtype, reduction=reduction, case=case
            ):
                self.check_one_dimensional(dtype, target_dtype, case, (reduction, True))

    def test_legacy_single_element_target_keeps_the_same_contract(self):
        for dtype, reduction, case in itertools.product(DTYPES, REDUCTIONS, range(4)):
            with self.subTest(dtype=dtype, reduction=reduction, case=case):
                self.check_one_dimensional(dtype, np.int64, case, (reduction, False))

    def test_two_dimensional_results_remain_unchanged(self):
        for dtype, target_dtype, reduction in itertools.product(
            DTYPES, TARGET_DTYPES, REDUCTIONS
        ):
            with self.subTest(
                dtype=dtype, target_dtype=target_dtype, reduction=reduction
            ):
                x = np.array([[-1, -2, -3], [-4, -5, -6]], dtype=dtype)
                target = np.array([1, 2], dtype=target_dtype)
                weight = np.array([0, 0.5, 2], dtype=dtype)
                result = self.golden(x, target, weight, reduction=reduction)
                expected_loss = (
                    [1, 12]
                    if reduction == "none"
                    else 13
                    if reduction == "sum"
                    else 5.2
                )
                outputs = [result] if reduction == "none" else result
                expected = (
                    [expected_loss] if reduction == "none" else [expected_loss, 2.5]
                )
                self.assertEqual(len(outputs), len(expected))
                for actual, reference in zip(outputs, expected):
                    self.assertEqual(actual.dtype, np.dtype(dtype))
                    np.testing.assert_equal(actual, np.array(reference, dtype=dtype))


if __name__ == "__main__":
    unittest.main()
