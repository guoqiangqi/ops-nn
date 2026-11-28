#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import compare_data
from gen_data import calculate_golden_data


class CeluGoldenDataTests(unittest.TestCase):
    def test_near_zero_float32_uses_stable_expm1(self):
        np.random.seed(4475)
        data_x = np.random.uniform(-2, 2, (10,)).astype(np.float32)
        self.assertEqual(data_x[6], np.float32(-5.8495694e-05))

        actual = calculate_golden_data(data_x, 1.0, 1.0, 1.0)
        data_x_float64 = data_x.astype(np.float64)
        expected = np.where(
            data_x_float64 >= 0, data_x_float64, np.expm1(data_x_float64)
        ).astype(np.float32)
        unstable = np.exp(data_x[6]) - np.float32(1.0)

        np.testing.assert_array_equal(actual, expected)
        self.assertFalse(np.isclose(unstable, actual[6], rtol=1e-4, atol=0))


class CeluCompareDataTests(unittest.TestCase):
    def _compare(self, input_data, golden_data, output_data):
        with tempfile.TemporaryDirectory() as directory:
            input_path = os.path.join(directory, "input_x.bin")
            golden_path = os.path.join(directory, "golden.bin")
            output_path = os.path.join(directory, "output.bin")
            input_data.tofile(input_path)
            golden_data.tofile(golden_path)
            output_data.tofile(output_path)

            with patch.object(compare_data, "curr_dir", directory):
                return compare_data.compare_data(
                    [golden_path], [output_path], "float32"
                )

    def test_accepts_complete_matching_data(self):
        data = np.arange(10, dtype=np.float32)
        self.assertTrue(self._compare(data, data, data))

    def test_near_zero_reference_passes_and_exp_subtraction_fails(self):
        np.random.seed(4475)
        input_data = np.random.uniform(-2, 2, (10,)).astype(np.float32)
        golden = calculate_golden_data(input_data, 1.0, 1.0, 1.0)
        unstable = golden.copy()
        unstable[6] = np.exp(input_data[6]) - np.float32(1.0)

        self.assertTrue(self._compare(input_data, golden, golden))
        self.assertFalse(self._compare(input_data, golden, unstable))

    def test_rejects_empty_output_and_golden(self):
        input_data = np.arange(10, dtype=np.float32)
        empty = np.array([], dtype=np.float32)
        self.assertFalse(self._compare(input_data, empty, empty))

    def test_rejects_equal_length_truncated_output_and_golden(self):
        input_data = np.arange(10, dtype=np.float32)
        truncated = input_data[:2]
        self.assertFalse(self._compare(input_data, truncated, truncated))


if __name__ == "__main__":
    unittest.main()
