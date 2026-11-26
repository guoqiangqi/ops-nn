#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Bit-level regression cases for the public dual-level quantization outputs."""

import unittest

import numpy as np
import rotate_dual_level_quant_kernel_golden as g


class TestDualLevelPrecision(unittest.TestCase):
    def run_groups(self, a, b, dtype="float4_e2m1", alg=0, divisor=0):
        x = np.repeat(np.array([[a, b]], dtype=g.np_bfloat16), 32, axis=1)
        y, s0, s1 = g.compute_rotate_dual_level_quant(
            x,
            np.eye(32, dtype=g.np_bfloat16),
            mx_ele_dtype=dtype,
            scale_alg=alg,
            dst_type_max=divisor,
        )
        self.assertEqual(s0.shape, (1, 1))
        self.assertEqual(s1.shape, (1, 1, 2))
        return (
            y.view(np.uint8).ravel(),
            s0.view(np.uint32).item(),
            s1.view(np.uint8).ravel().tolist(),
        )

    def test_rotation_bf16_midpoint(self):
        block = np.zeros((1, 32), dtype=np.float16)
        block[0, :6] = [1, 2**-4, 2**-12, 2**-12, 2**-12, 2**-12]
        x = np.tile(block, (1, 2))
        w = np.zeros((32, 32), dtype=np.float16)
        residual_term = 2**-12 * (1 + 3 / 1024)
        w[:6, 0] = [2**-8, 2**-12, residual_term, -(2**-12), residual_term, -(2**-12)]
        w[:4, 1] = w[:4, 0]
        # Two residual pairs round above the BF16 midpoint in FP32. One rounds to the midpoint.
        for rotation, expected in (
            (w, [0x3B81, 0x3B80, 0x3B81, 0x3B80]),
            (np.stack([w, -w]), [0x3B81, 0x3B80, 0xBB81, 0xBB80]),
        ):
            with self.subTest(rotation_shape=rotation.shape):
                rotated = g._rotate(x, rotation, None)
                np.testing.assert_array_equal(
                    rotated.view(np.uint16)[0, [0, 1, 32, 33]], expected
                )

    def test_fp4_valid_zero_code(self):
        y, s0, s1 = self.run_groups(2.0**-125, 6)
        self.assertEqual((s0, s1), (0x3F800000, [0, 127]))
        np.testing.assert_array_equal(y[:32], np.full(32, 6, dtype=np.uint8))
        np.testing.assert_array_equal(y[32:], np.full(32, 7, dtype=np.uint8))

    def test_fp4_ocp_zero_source_exponent(self):
        maxima = np.array(
            [0x0000, 0x0001, 0x007F, 0x0080, 0x0100, 0x0180], dtype=np.uint16
        ).view(g.np_bfloat16)
        code, inv = g._mx_scale_and_reciprocal(maxima, "float4_e2m1", 0, 0)
        np.testing.assert_array_equal(code, [0, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(
            inv, np.array([0, 0, 0, 2.0**127, 2.0**127, 2.0**126], np.float32)
        )

    def test_fp8_midpoint(self):
        for dtype, scale, last in (
            ("float8_e4m3fn", 0x3B5B6DB7, 0x7E),
            ("float8_e5m2", 0x37DB6DB7, 0x7B),
        ):
            for alg in (0, 1):
                with self.subTest(dtype=dtype, alg=alg):
                    y, s0, s1 = self.run_groups(0.85546875, 1.5, dtype, alg)
                    self.assertEqual((s0, s1), (scale, [127, 127]))
                    np.testing.assert_array_equal(
                        y[:32], np.full(32, 0x78, dtype=np.uint8)
                    )
                    np.testing.assert_array_equal(
                        y[32:], np.full(32, last, dtype=np.uint8)
                    )

    def test_fp4_level0_reciprocal(self):
        _, s0, _ = self.run_groups(1, 5)
        self.assertEqual(s0, 0x3F555556)

    def test_fp4_configurable_divisor(self):
        below = np.nextafter(np.float32(6.5), np.float32(6))
        above = np.nextafter(np.float32(6.5), np.float32(7))
        near_seven = np.nextafter(7.0, 6.0)  # double rounds to exactly 7 in FP32
        for d, first_scale, first_value in (
            (below, 127, 5),
            (6.5, 126, 7),
            (above, 126, 7),
            (6, 127, 5),
            (7, 126, 7),
            (near_seven, 126, 7),
        ):
            with self.subTest(d=d):
                y, s0, s1 = self.run_groups(3.25, 6, alg=2, divisor=d)
                self.assertEqual((s0, s1), (0x3F800000, [first_scale, 127]))
                np.testing.assert_array_equal(
                    y[:32], np.full(32, first_value, dtype=np.uint8)
                )

    def test_underflow_and_signed_zero(self):
        x = np.array([[0.0, -0.0, 2.0**-133]], dtype=g.np_bfloat16)
        for dtype in ("float4_e2m1", "float8_e4m3fn", "float8_e5m2"):
            with self.subTest(dtype=dtype):
                temp, s0 = g.level0_quantize(x, dtype)
                self.assertEqual(s0.view(np.uint32).item(), 0)
                np.testing.assert_array_equal(temp.view(np.uint16)[0, :2], [0, 0x8000])


if __name__ == "__main__":
    unittest.main()
