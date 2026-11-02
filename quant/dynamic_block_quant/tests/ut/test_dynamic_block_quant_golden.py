#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import unittest
from pathlib import Path

import numpy as np

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
sys.path.insert(0, str(ASSETS_DIR))
from golden import _get_target_max_value, dynamic_block_quant_golden  # noqa: E402


class DynamicBlockQuantGoldenTest(unittest.TestCase):
    def test_target_max_values_match_output_dtypes(self):
        self.assertEqual(_get_target_max_value(2, 0.0), 127.0)
        self.assertEqual(_get_target_max_value(34, 0.0), 32768.0)
        self.assertEqual(_get_target_max_value(34, 1024.0), 1024.0)
        self.assertEqual(_get_target_max_value(35, 0.0), 57344.0)
        self.assertEqual(_get_target_max_value(36, 0.0), 448.0)

    def test_zero_min_scale_has_no_upper_bound(self):
        _, scale = dynamic_block_quant_golden(
            np.array([[254.0]], dtype=np.float32),
            min_scale=0.0,
            dst_type=2,
            row_block_size=1,
            col_block_size=1,
        )
        np.testing.assert_allclose(scale, [[2.0]])

    def test_positive_min_scale_caps_scale(self):
        _, scale = dynamic_block_quant_golden(
            np.array([[508.0]], dtype=np.float32),
            min_scale=0.5,
            dst_type=2,
            row_block_size=1,
            col_block_size=1,
        )
        np.testing.assert_allclose(scale, [[2.0]])


if __name__ == "__main__":
    unittest.main()
