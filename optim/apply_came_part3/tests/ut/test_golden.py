# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "assets"))
from golden import ApplyCamePart3TorchBenchmark, apply_came_part3_golden  # noqa: E402


class ApplyCamePart3GoldenTest(unittest.TestCase):
    def test_updates_moment_and_reduces_both_axes(self):
        u = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        m = np.zeros((2, 2), dtype=np.float16)
        outputs = apply_came_part3_golden(
            u,
            m,
            np.asarray([0.1], dtype=np.float32),
            np.asarray([0.5], dtype=np.float32),
            np.asarray([1.0], dtype=np.float32),
            np.asarray([8.0], dtype=np.float32),
            np.asarray([4, 2], dtype=np.int64),
            use_first_moment=True,
        )
        m_out, row, col, total = outputs
        expected_hat = u / 1.0
        expected_m = expected_hat * 0.5
        expected_stat = np.square(expected_hat - expected_m) + 0.1
        np.testing.assert_allclose(m_out.astype(np.float32), expected_m, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(row, expected_stat.sum(1), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(col, expected_stat.sum(0), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(total, expected_stat.sum().reshape(1), rtol=1e-6, atol=1e-6)

    def test_keeps_original_moment_when_attribute_is_false(self):
        u = np.arange(12, dtype=np.float32).reshape(3, 4)
        m = np.arange(12, dtype=np.float16).reshape(3, 4)
        m_out, row, col, total = apply_came_part3_golden(
            u,
            m,
            np.asarray([1.0e-6], dtype=np.float32),
            np.asarray([0.9], dtype=np.float32),
            np.asarray([0.5], dtype=np.float32),
            np.asarray([100.0], dtype=np.float32),
            use_first_moment=False,
        )
        np.testing.assert_array_equal(m_out, m)
        self.assertEqual(row.shape, (3,))
        self.assertEqual(col.shape, (4,))
        self.assertEqual(total.shape, (1,))

    def test_zero_over_zero_clip_matches_a2_branch(self):
        outputs = apply_came_part3_golden(
            np.asarray([[1.0]], dtype=np.float32),
            np.asarray([[0.5]], dtype=np.float32),
            np.asarray([0.1], dtype=np.float32),
            np.asarray([0.5], dtype=np.float32),
            np.asarray([0.0], dtype=np.float32),
            np.asarray([0.0], dtype=np.float32),
            use_first_moment=True,
        )
        m_out, row, col, total = outputs
        np.testing.assert_allclose(m_out, np.asarray([[0.75]], dtype=np.float32))
        expected = np.asarray([0.1625], dtype=np.float32)
        np.testing.assert_allclose(row, expected)
        np.testing.assert_allclose(col, expected)
        np.testing.assert_allclose(total, expected)

    def test_positive_over_zero_clip_produces_zero_inverse_clip(self):
        outputs = apply_came_part3_golden(
            np.asarray([[1.0]], dtype=np.float32),
            np.asarray([[0.5]], dtype=np.float32),
            np.asarray([0.1], dtype=np.float32),
            np.asarray([0.5], dtype=np.float32),
            np.asarray([0.0], dtype=np.float32),
            np.asarray([1.0], dtype=np.float32),
            use_first_moment=True,
        )
        m_out, row, col, total = outputs
        np.testing.assert_allclose(m_out, np.asarray([[0.25]], dtype=np.float32))
        expected = np.asarray([0.1625], dtype=np.float32)
        np.testing.assert_allclose(row, expected)
        np.testing.assert_allclose(col, expected)
        np.testing.assert_allclose(total, expected)

    def test_preserves_promoted_fp64_reference_precision(self):
        outputs = apply_came_part3_golden(
            np.asarray([[1.0, 1.0 + 2.0**-40]], dtype=np.float64),
            np.asarray([[0.25, 0.25]], dtype=np.float64),
            np.asarray([2.0**-45], dtype=np.float64),
            np.asarray([0.875], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            use_first_moment=True,
        )
        self.assertTrue(all(output.dtype == np.float64 for output in outputs))
        self.assertNotEqual(outputs[0][0, 0], outputs[0][0, 1])

    def test_competitor_uses_reciprocal_then_multiply(self):
        import torch

        # These FP32 values distinguish reciprocal+multiply from direct
        # division by one ULP.  The NPU kernel uses the former sequence.
        u = torch.tensor([[51.23098]], dtype=torch.float32)
        m = torch.zeros_like(u)

        def scalar(value):
            return torch.tensor([value], dtype=torch.float32)

        benchmark = ApplyCamePart3TorchBenchmark(use_first_moment=True, compile_graph=False)
        m_out, _, _, _ = benchmark(
            u,
            m,
            scalar(0.0),
            scalar(0.0),
            scalar(1.0),
            scalar(95.096405),
        )

        scale = np.float32(95.096405)
        expected = np.float32(np.float32(51.23098) * np.float32(np.float32(1.0) / scale))
        direct_division = np.float32(np.float32(51.23098) / scale)
        self.assertNotEqual(expected.view(np.uint32), direct_division.view(np.uint32))
        self.assertEqual(m_out.numpy().view(np.uint32)[0, 0], expected.view(np.uint32))

    def test_rejects_invalid_shape(self):
        with self.assertRaises(ValueError):
            apply_came_part3_golden(
                np.ones((2, 3), dtype=np.float32),
                np.ones((2, 2), dtype=np.float32),
                np.ones(1, dtype=np.float32),
                np.ones(1, dtype=np.float32),
                np.ones(1, dtype=np.float32),
                np.ones(1, dtype=np.float32),
            )


if __name__ == "__main__":
    unittest.main()
