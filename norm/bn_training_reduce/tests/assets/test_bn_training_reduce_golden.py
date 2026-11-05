# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""CPU regressions for the public route bindings and NHWC reference shapes."""

import unittest

import numpy as np
import torch

import bn_training_reduce_golden as golden


class GoldenTest(unittest.TestCase):
    def test_nhwc_metadata_and_values(self):
        x = np.arange(24, dtype=np.float32).reshape(1, 1, 3, 8)
        for key in ("input_formats", "input_ori_formats", "tensor_formats"):
            with self.subTest(metadata=key):
                actual = golden.bn_training_reduce_golden(x, **{key: ("NHWC",)})
                np.testing.assert_array_equal(actual[0], np.arange(8) * 3 + 24)
                np.testing.assert_array_equal(actual[1], (x * x).sum(axis=(0, 1, 2)))

    def test_nhwc_empty_reduce_keeps_channels(self):
        outputs = golden.bn_training_reduce_golden(
            np.empty((0, 0, 0, 64), dtype=np.float32), input_formats=("NHWC",)
        )
        for output in outputs:
            np.testing.assert_array_equal(output, np.zeros(64, dtype=np.float32))

    def test_nhwc_empty_channels(self):
        outputs = golden.bn_training_reduce_golden(
            np.empty((3, 4, 5, 0), dtype=np.float32), input_formats=("NHWC",)
        )
        self.assertEqual([o.shape for o in outputs], [(0,), (0,)])

    def test_other_ge_layouts(self):
        for shape, fmt, count in [
            ((2, 3), "NCHW", 2),
            ((2, 3, 4), "NCHW", 8),
            ((2, 3, 4, 5, 6), "NCDHW", 240),
        ]:
            with self.subTest(shape=shape):
                for output in golden.bn_training_reduce_golden(
                    np.ones(shape, np.float32), format=fmt
                ):
                    np.testing.assert_array_equal(output, np.full(3, count, np.float32))

    def test_square_promotes_before_multiplication(self):
        outputs = golden.aclnn_batch_norm_reduce_golden(
            torch.full((1, 2, 1, 8), 60000, dtype=torch.float16)
        )
        np.testing.assert_array_equal(outputs[0], np.full(2, 480000, np.float32))
        self.assertTrue(np.isfinite(outputs[1]).all())
        # FP32 reduction may round differently from the analytic integer result.
        np.testing.assert_allclose(
            outputs[1], np.full(2, 8 * 60000**2, np.float32), rtol=1e-6, atol=0
        )

    def test_aclnn_rejects_ge_only_layouts(self):
        for shape, fmt in [
            ((2, 3, 4), "NCHW"),
            ((1, 1, 3, 8), "NHWC"),
            ((2, 3, 4, 5, 6), "NCDHW"),
        ]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                golden.aclnn_batch_norm_reduce_golden(
                    np.ones(shape, np.float32), tensor_formats=(fmt,)
                )

    def test_registered_routes_and_eager_eps(self):
        self.assertIn("BNTrainingReduce", golden.__golden__["kernel"])
        x = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
        for name in golden.__golden__["e2e"].values():
            outputs = getattr(golden, name)(input=x, eps=0.5)
            self.assertTrue(all(isinstance(o, torch.Tensor) for o in outputs))
            torch.testing.assert_close(
                outputs[0], torch.tensor([66.0, 210.0]), rtol=0, atol=0
            )
            torch.testing.assert_close(
                outputs[1], (x * x).sum(dim=(0, 2, 3)), rtol=0, atol=0
            )

    def test_noncontiguous_and_special_values(self):
        x = torch.ones((2, 4, 3, 5), dtype=torch.bfloat16)[:, ::2]
        outputs = golden.aclnn_batch_norm_reduce_golden(x)
        for output in outputs:
            np.testing.assert_array_equal(output, np.full(2, 30, np.float32))
        x = np.array([np.nan, np.inf, -np.inf, 1e20], np.float32).reshape(1, 4, 1, 1)
        outputs = golden.aclnn_batch_norm_reduce_golden(x)
        self.assertTrue(np.isnan(outputs[0][0]) and np.isnan(outputs[1][0]))
        np.testing.assert_array_equal(outputs[0][1:3], [np.inf, -np.inf])
        np.testing.assert_array_equal(outputs[1][1:], [np.inf, np.inf, np.inf])


if __name__ == "__main__":
    unittest.main()
