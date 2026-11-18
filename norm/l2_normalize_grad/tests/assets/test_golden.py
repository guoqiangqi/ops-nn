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
"""CPU regression tests for the TTK eps scalar boundary contract."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch

_SPEC = importlib.util.spec_from_file_location(
    "l2_normalize_grad_test_golden", Path(__file__).with_name("golden.py")
)
golden = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(golden)


class TestEpsConversion(unittest.TestCase):
    def test_float32_max_decimal_rounds_before_clamp(self):
        eps = 3.4028235e38
        rounded = golden._eps_in_dtype(eps, torch.float32)
        self.assertEqual(rounded, float(np.finfo(np.float32).max))
        self.assertTrue(torch.isfinite(torch.clamp(torch.ones(1, dtype=torch.float32), min=rounded)).all())

    def test_dtype_conversion_boundaries(self):
        max32 = float(np.finfo(np.float32).max)
        values = [0.0, -0.0, 0.1, -0.1, 1e-4,
                  float(np.finfo(np.float32).tiny), float(np.nextafter(np.float32(0), np.float32(1))),
                  max32, np.nextafter(max32, np.inf), 3.4028235e38,
                  2.0 * max32, -2.0 * max32, np.inf, -np.inf, np.nan]
        for dtype in (torch.float32, torch.float64):
            for eps in values:
                with self.subTest(dtype=dtype, eps=eps):
                    # Reference: the previous explicit Torch dtype conversion.
                    expected = float(torch.tensor(eps, dtype=dtype))
                    actual = golden._eps_in_dtype(eps, dtype)
                    if np.isnan(expected):
                        self.assertTrue(np.isnan(actual))
                    else:
                        self.assertEqual(actual, expected)
                        self.assertEqual(np.signbit(actual), np.signbit(expected))

    def test_promote_keeps_float64_scalar(self):
        eps = 1.0 + 2.0 ** -30
        self.assertEqual(golden._eps_in_dtype(eps, torch.float64), eps)
        self.assertNotEqual(golden._eps_in_dtype(eps, torch.float32), eps)

    def test_compute_and_third_party_accept_max_boundary(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                x = torch.tensor([[1.0, 2.0]], dtype=dtype)
                y, dy = torch.full_like(x, 0.5), torch.ones_like(x)
                out = golden._compute(x, y, dy, dim=[1], eps=3.4028235e38)[0]
                third = golden._L2NormalizeGradCompose(dim=[1], eps=3.4028235e38)(x, y, dy)[0]
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(torch.isfinite(third).all())
                torch.testing.assert_close(third, out.to(dtype), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
