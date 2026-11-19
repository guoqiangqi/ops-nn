#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import unittest
from pathlib import Path

import numpy as np


spec = importlib.util.spec_from_file_location(
    "linear_index_v2_golden", Path(__file__).parents[1] / "assets" / "golden.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestLinearIndexV2Golden(unittest.TestCase):
    def test_distinct_sizes_and_strides(self):
        indices = [
            np.array([-1, 1, 3], dtype=np.int32),
            np.array([4, -1, 3], dtype=np.int32),
        ]
        actual = module.linear_index_v2_golden(
            indices, np.array([10, 1]), np.array([5, 3])
        )
        np.testing.assert_array_equal(actual, np.array([41, 12, 30], dtype=np.int32))

    def test_exact_integer_remainder_above_float32_boundary(self):
        indices = [np.array([16777217, -16777217], dtype=np.int32)]
        actual = module.linear_index_v2_golden(
            indices, np.array([1]), np.array([16777218])
        )
        np.testing.assert_array_equal(actual, np.array([16777217, 1], dtype=np.int32))

    def test_int64_result_does_not_truncate_to_int32(self):
        indices = [np.array([2147483649], dtype=np.int64)]
        actual = module.linear_index_v2_golden(
            indices, np.array([1]), np.array([2147483650])
        )
        np.testing.assert_array_equal(actual, np.array([2147483649], dtype=np.int64))
        self.assertEqual(actual.dtype, np.int64)

    def test_zero_size_keeps_original_indices(self):
        indices = [np.array([-41, -1, 0, 1, 41], dtype=np.int32)]
        actual = module.linear_index_v2_golden(indices, np.array([3]), np.array([0]))
        np.testing.assert_array_equal(
            actual, np.array([-123, -3, 0, 3, 123], dtype=np.int32)
        )

    def test_negative_indices_wrap_for_positive_size(self):
        indices = [np.array([-82, -42, -41, -40, -1, 0, 1, 40, 41, 42], dtype=np.int64)]
        actual = module.linear_index_v2_golden(indices, np.array([3]), np.array([41]))
        np.testing.assert_array_equal(
            actual, np.array([0, 120, 0, 3, 120, 0, 3, 120, 0, 3], dtype=np.int64)
        )


if __name__ == "__main__":
    unittest.main()
