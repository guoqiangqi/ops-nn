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
"""Run with python3 -m unittest discover -s matmul/confidence_head_fused/tests/ut -p '*reference.py'."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
from confidence_head_fused_kernel_golden import (
    _confidence_head_compute as confidence_head_compute,
)


class ConfidenceHeadFusedReferenceTest(unittest.TestCase):
    def test_optional_input_combinations(self):
        hidden = np.array([[1.0], [2.0]], dtype=np.float16)
        for markov in (None, np.array([[3.0], [4.0]], dtype=np.float16)):
            for temperature in (None, np.array([2.0], dtype=np.float32)):
                for bias in (None, np.array([-0.5, 0.5], dtype=np.float32)):
                    weight = np.array(
                        [0.5] if markov is None else [0.5, 0.25], dtype=np.float16
                    )
                    actual = confidence_head_compute(
                        hidden, weight, markov, temperature, bias
                    )[0]
                    expected = []
                    for row in range(2):
                        logit = float(hidden[row, 0]) * 0.5
                        if markov is not None:
                            logit += float(markov[row, 0]) * 0.25
                        if bias is not None:
                            logit += float(bias[row])
                        divisor = 1.0 if temperature is None else 2.0
                        expected.append(1.0 / (1.0 + math.exp(-logit / divisor)))
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
                    self.assertEqual(actual.dtype, np.float32)

    def test_zero_k_bias_broadcast(self):
        hidden = np.empty((3, 2, 0), dtype=np.float32)
        bias = np.array([0.0, math.log(3.0)], dtype=np.float32)
        actual = confidence_head_compute(
            hidden, np.empty((0,), dtype=np.float32), bias=bias
        )[0]
        np.testing.assert_allclose(actual, np.tile([0.5, 0.75], (3, 1)), rtol=1e-6)

    def test_markov_only(self):
        hidden = np.empty((2, 0), dtype=np.float32)
        markov = np.array([[2.0], [-2.0]], dtype=np.float32)
        actual = confidence_head_compute(
            hidden, np.array([0.5]), markov, bias=np.array([1.0, -1.0])
        )[0]
        np.testing.assert_allclose(
            actual, [1 / (1 + math.exp(-2)), 1 / (1 + math.exp(2))], rtol=1e-6
        )

    def test_temperature_values_do_not_modify_input(self):
        for value in (0.0, -0.0, -2.0):
            temperature = np.array([value], dtype=np.float32)
            before = temperature.view(np.uint32).copy()
            actual = confidence_head_compute(
                np.array([[2.0]]), np.array([0.5]), temperature=temperature
            )[0]
            divisor = 1.0 if value == 0.0 else value
            np.testing.assert_allclose(
                actual, [1 / (1 + math.exp(-1 / divisor))], rtol=1e-6
            )
            np.testing.assert_array_equal(temperature.view(np.uint32), before)

    def test_clamp_is_applied_to_exponent_input(self):
        hidden = np.array([[-8.0], [8.0]], dtype=np.float32)
        weight = np.array([1.0], dtype=np.float32)
        low = confidence_head_compute(hidden, weight, clamp_low=0.0)[0]
        high = confidence_head_compute(hidden, weight, clamp_high=0.0)[0]
        self.assertAlmostEqual(float(low[1]), 0.5)
        self.assertAlmostEqual(float(high[0]), 0.5)
        reversed_bounds = confidence_head_compute(
            hidden, weight, clamp_low=2.0, clamp_high=-2.0
        )[0]
        np.testing.assert_allclose(
            reversed_bounds, np.full(2, 1 / (1 + math.exp(-2))), rtol=1e-6
        )
        expected = confidence_head_compute(hidden, weight)[0]
        actual = confidence_head_compute(
            hidden, weight, clamp_low=-2147483648.0, clamp_high=2147483648.0
        )[0]
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
