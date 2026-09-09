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
"""Numerical reference regression checks; no device execution is simulated."""

import unittest
import numpy as np
import ml_dtypes
from assets.mix_nd_golden import inputs, reference


class MixReferenceTest(unittest.TestCase):
    def test_integer_bias_precedes_float_cast(self):
        a = np.full((1, 2048), 127, dtype=np.int8)
        b = np.full((2048, 2), 127, dtype=np.int8)
        bias = np.full(2, -2048 * 127 * 127 + 1, dtype=np.int32)
        out = reference(
            a, b, np.ones(2, np.float32), bias, None, False, False, "float32"
        )
        np.testing.assert_array_equal(out, [[1, 1]])
        # The old lossy formulation must be distinguishable from this Golden.
        lossy = np.float32(2048 * 127 * 127) + bias.astype(np.float32)
        self.assertFalse(np.array_equal(lossy, out[0]))

    def test_token_channel_and_flat_batch_bias(self):
        a = np.arange(12, dtype=np.int8).reshape(2, 1, 2, 3)
        b = np.arange(18, dtype=np.int8).reshape(1, 3, 3, 2)
        bias = np.arange(12, dtype=np.int32).reshape(6, 1, 2)
        token = np.array([0.25, 0.5], np.float32)
        scale = np.array([0.5, 0.75], np.float32)
        out = reference(a, b, scale, bias, token, False, False, "float32")
        expected = np.empty((2, 3, 2, 2), np.float32)
        for ba in range(2):
            for bb in range(3):
                for m in range(2):
                    for n in range(2):
                        dot = sum(
                            int(a[ba, 0, m, k]) * int(b[0, bb, k, n]) for k in range(3)
                        )
                        expected[ba, bb, m, n] = (
                            (dot + int(bias[ba * 3 + bb, 0, n])) * scale[n] * token[m]
                        )
        np.testing.assert_array_equal(out, expected)

    def test_fp8_transpose_and_post_scale_bias(self):
        a = np.array(
            [[0.3, 0.7], [-0.2, 1.1], [0.8, -0.9]], dtype=ml_dtypes.float8_e4m3fn
        )
        b = np.array([[0.4, -0.3, 0.9], [0.8, 0.2, 0.6]], dtype=ml_dtypes.float8_e5m2)
        bias = np.array([0.125, -0.25], np.float32)
        out = reference(
            a, b, np.array([0.5, 0.75]), bias, np.array([0.25]), True, True, "float32"
        )
        expected = np.array(
            [
                [
                    sum(float(a[k, m]) * float(b[n, k]) for k in range(3))
                    for n in range(2)
                ]
                for m in range(2)
            ],
            np.float32,
        )
        expected = (
            expected * np.array([0.5, 0.75], np.float32) * np.float32(0.25) + bias
        )
        np.testing.assert_array_equal(out, expected)

    def test_aclnn_torch_input_write_back(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required for the ACLNN input hook check")
        from assets.mix_nd_golden import write_back

        for np_dtype, torch_dtype in (
            (ml_dtypes.bfloat16, torch.bfloat16),
            (ml_dtypes.float8_e4m3fn, torch.float8_e4m3fn),
            (ml_dtypes.float8_e5m2, torch.float8_e5m2),
        ):
            src = np.array([-2, -0.3, 0, 1.75], dtype=np_dtype)
            dst = torch.empty(4, dtype=torch_dtype)
            write_back(dst, src)
            np.testing.assert_array_equal(dst.float().numpy(), src.astype(np.float32))
        src = np.array([33032193, -33032191], dtype=np.int32)
        dst = torch.empty(2, dtype=torch.int32)
        write_back(dst, src)
        np.testing.assert_array_equal(dst.numpy(), src)

        from assets.mix_nd_golden import MixNdAclnnSpec

        golden = MixNdAclnnSpec.golden(
            torch.tensor([[2, -3]], dtype=torch.int8),
            torch.tensor([[4], [5]], dtype=torch.int8),
            torch.tensor([0.5], dtype=torch.float32),
            out=torch.empty((1, 1), dtype=torch.bfloat16),
        )
        self.assertEqual(golden.dtype, torch.bfloat16)
        self.assertTrue(
            torch.equal(golden, torch.tensor([[-3.5]], dtype=torch.bfloat16))
        )

    def test_input_seed_replay_and_cancellation_hook(self):
        args = (
            np.empty((1, 2048), np.int8),
            np.empty((2048, 3), np.int8),
            np.empty(1, np.float32),
            None,
            np.empty(3, np.int32),
            np.empty(1, np.float32),
        )
        x = inputs(*args, "mixnd_S04_0000000000000011_900000")
        y = inputs(*args, "mixnd_S04_0000000000000011_900000")
        for left, right in zip(x, y):
            if left is not None:
                np.testing.assert_array_equal(left, right)
        result = reference(x[0], x[1], x[2], x[4], x[5], False, False, "float16")
        np.testing.assert_array_equal(result, [[1, 1, 1]])


if __name__ == "__main__":
    unittest.main()
