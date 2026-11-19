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
    "sigmoid_grad_reference", Path(__file__).with_name("golden.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SigmoidGradScalarTest(unittest.TestCase):
    def setUp(self):
        self.dtypes = [np.float16, np.float32]
        if ml_dtypes is not None:
            self.dtypes.append(ml_dtypes.bfloat16)

    def test_scalar_reference_is_zero_dimensional_array(self):
        for dtype in self.dtypes:
            with self.subTest(dtype=dtype):
                y = np.array(0.25, dtype=dtype)
                dy = np.array(2, dtype=dtype)
                result = module.sigmoid_grad_golden(y, dy)
                self.assertIsInstance(result, np.ndarray)
                self.assertEqual(result.shape, ())
                self.assertEqual(result.dtype, y.dtype)
                self.assertAlmostEqual(float(result), 0.375, delta=1e-3)

    def test_matrix_and_empty_reference(self):
        for dtype in self.dtypes:
            with self.subTest(dtype=dtype):
                y = np.array([[0, 0.25, 0.5], [0.75, 1, 0.5]], dtype=dtype)[:, ::-1]
                dy = np.full((2, 3), 2, dtype=dtype)
                result = module.sigmoid_grad_golden(y, dy)
                expected = (
                    y.astype(np.float32)
                    * (1 - y.astype(np.float32))
                    * dy.astype(np.float32)
                )
                self.assertEqual(result.shape, y.shape)
                self.assertEqual(result.dtype, y.dtype)
                np.testing.assert_allclose(
                    result.astype(np.float32), expected, rtol=1e-3, atol=1e-3
                )
                empty = np.empty((0, 3), dtype=dtype)
                result = module.sigmoid_grad_golden(empty, empty)
                self.assertEqual(result.shape, empty.shape)
                self.assertEqual(result.dtype, empty.dtype)


if __name__ == "__main__":
    unittest.main()
