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

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None


spec = importlib.util.spec_from_file_location(
    "mse_loss_reference", Path(__file__).with_name("golden.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class MseLossGoldenShapeTest(unittest.TestCase):
    def setUp(self):
        self.dtypes = [np.float16, np.float32]
        if ml_dtypes is not None:
            self.dtypes.append(ml_dtypes.bfloat16)

    def test_none_preserves_multidimensional_shape(self):
        for dtype in self.dtypes:
            with self.subTest(dtype=dtype):
                predict = (
                    np.arange(6, dtype=np.float32).astype(dtype).reshape(2, 3)[:, ::-1]
                )
                label = np.ones((2, 3), dtype=dtype)
                result = module.mse_loss_golden(predict, label, reduction="none")
                self.assertEqual(result.shape, predict.shape)
                self.assertEqual(result.dtype, predict.dtype)
                expected = (predict.astype(np.float32) - label.astype(np.float32)) ** 2
                np.testing.assert_allclose(
                    result.astype(np.float32), expected, rtol=1e-2, atol=1e-2
                )

    def test_scalar_input_for_all_reductions(self):
        for dtype in self.dtypes:
            for reduction in ("none", "sum", "mean"):
                with self.subTest(dtype=dtype, reduction=reduction):
                    predict = np.array(2, dtype=dtype)
                    label = np.array(1, dtype=dtype)
                    result = module.mse_loss_golden(predict, label, reduction=reduction)
                    self.assertIsInstance(result, np.ndarray)
                    self.assertEqual(result.shape, ())
                    self.assertEqual(result.dtype, predict.dtype)
                    self.assertEqual(float(result), 1.0)

    def test_empty_input_for_all_reductions(self):
        for dtype in self.dtypes:
            predict = np.empty((0, 3), dtype=dtype)
            label = np.empty((0, 3), dtype=dtype)
            for reduction in ("none", "sum", "mean"):
                with self.subTest(dtype=dtype, reduction=reduction):
                    result = module.mse_loss_golden(predict, label, reduction=reduction)
                    self.assertIsInstance(result, np.ndarray)
                    self.assertEqual(result.dtype, predict.dtype)
                    if reduction == "none":
                        self.assertEqual(result.shape, predict.shape)
                        self.assertEqual(result.size, 0)
                    else:
                        self.assertEqual(result.shape, ())
                        if reduction == "sum":
                            self.assertEqual(float(result), 0.0)
                        else:
                            self.assertTrue(np.isnan(result))

    def test_nonempty_reductions_retain_values(self):
        predict = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        label = np.ones_like(predict)
        for reduction, expected in (("sum", 55.0), ("mean", 55 / 6)):
            with self.subTest(reduction=reduction):
                result = module.mse_loss_golden(predict, label, reduction=reduction)
                self.assertEqual(result.shape, ())
                self.assertEqual(result.dtype, predict.dtype)
                self.assertAlmostEqual(float(result), expected, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
