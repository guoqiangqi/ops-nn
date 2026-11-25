#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU checks for the cann_ops_nn TQBMM dtype and carrier contract."""

import runpy
import unittest
from pathlib import Path

import numpy as np


PLUGIN = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "assets" / "tqbmm_e2e_golden.py")
)
golden = PLUGIN["CannOpsNnTransposeQuantBatchMatMulTestSpec"].golden
util = PLUGIN["_util"]


class TestCannOpsNnTqbmmGolden(unittest.TestCase):
    def test_acl_output_dtype_and_per_axis_scaling(self):
        x1 = np.ones((1, 1, 512), dtype=util.np_fp8_e4m3)
        x2 = np.ones((1, 512, 128), dtype=util.np_fp8_e4m3)
        for code, dtype in ((1, np.float16), (27, util.np_bfloat16)):
            with self.subTest(dtype=code):
                y = golden(
                    x1, x2, code, x1_scale=np.array([0.5], np.float32),
                    x2_scale=np.full((128,), 0.25, np.float32), group_sizes=[0, 0, 0],
                )[0]
                self.assertEqual(y.dtype, np.dtype(dtype))
                np.testing.assert_array_equal(y.astype(np.float32), np.full((1, 1, 128), 64.0))

    def test_mx_group_accumulation(self):
        x1 = np.ones((1, 1, 64), dtype=util.np_fp8_e4m3)
        x2 = np.ones((1, 64, 1), dtype=util.np_fp8_e4m3)
        scale = np.ones((1, 1, 1, 2), dtype=util.np_fp8_e8m0)
        y = golden(x1, x2, 1, x1_scale=scale, x2_scale=scale, group_sizes=[1, 1, 32])[0]
        np.testing.assert_array_equal(y.astype(np.float32), [[[64.0]]])

    def test_hifp8_raw_and_offset_acl_overrides(self):
        x1 = np.ones((1, 1, 128), dtype=util.np_hif8).view(np.uint8)
        x2 = np.ones((1, 128, 1), dtype=util.np_hif8).view(np.uint8)
        scale = np.array([0.5], np.float32).view(np.uint32).astype(np.uint64)
        for code in (34, 290):
            with self.subTest(override=code):
                y = golden(
                    x1, x2, 1, x2_scale=scale, group_sizes=[0, 0, 0],
                    x1_dtype=code, x2_dtype=code,
                )[0]
                np.testing.assert_array_equal(y.astype(np.float32), [[[64.0]]])

    def test_fp8_carriers_use_acl_dtype_codes(self):
        x1 = np.ones((1, 1, 512), dtype=util.np_fp8_e4m3).view(np.uint8)
        x2 = np.ones((1, 512, 128), dtype=util.np_fp8_e5m2).view(np.uint8)
        for a_code, b_code in ((36, 35), (292, 291)):
            with self.subTest(overrides=(a_code, b_code)):
                y = golden(
                    x1, x2, 1, x1_scale=np.array([0.5], np.float32),
                    x2_scale=np.full((128,), 0.25, np.float32), group_sizes=[0, 0, 0],
                    x1_dtype=a_code, x2_dtype=b_code,
                )[0]
                np.testing.assert_array_equal(y.astype(np.float32), np.full((1, 1, 128), 64.0))

    def test_torch_enum_is_not_an_acl_output_dtype(self):
        for code in (5, 15):
            with self.subTest(dtype=code), self.assertRaises(NotImplementedError):
                golden(None, None, code)


if __name__ == "__main__":
    unittest.main()
