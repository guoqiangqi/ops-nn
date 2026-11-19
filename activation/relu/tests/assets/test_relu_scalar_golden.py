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
    "relu_reference", Path(__file__).with_name("golden.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ReluScalarGoldenTest(unittest.TestCase):
    def test_scalar_values_preserve_shape_and_dtype(self):
        dtypes = [np.float16, np.float32, np.int32]
        if ml_dtypes is not None:
            dtypes.append(ml_dtypes.bfloat16)
        for dtype in dtypes:
            for value in (-2, 0, 3):
                with self.subTest(dtype=dtype, value=value):
                    x = np.array(value, dtype=dtype)
                    result = module.relu_golden(x)
                    self.assertIsInstance(result, np.ndarray)
                    self.assertEqual(result.shape, ())
                    self.assertEqual(result.dtype, x.dtype)
                    self.assertEqual(float(result), max(value, 0))

    def test_signed_zero_and_nan(self):
        for value in (-0.0, 0.0, np.nan):
            with self.subTest(value=value):
                result = module.relu_golden(np.array(value, dtype=np.float32))
                self.assertEqual(result.shape, ())
                if np.isnan(value):
                    self.assertTrue(np.isnan(result))
                else:
                    self.assertEqual(float(result), 0.0)
                    self.assertFalse(np.signbit(result))

    def test_noncontiguous_and_empty_tensors(self):
        for x in (
            np.array([[-1, 0, 2], [3, -4, 5]], dtype=np.float32)[:, ::-1],
            np.empty((0, 2), dtype=np.float32),
        ):
            with self.subTest(shape=x.shape):
                original = x.copy()
                result = module.relu_golden(x)
                self.assertEqual(result.shape, x.shape)
                self.assertEqual(result.dtype, x.dtype)
                np.testing.assert_array_equal(result, np.maximum(x, 0))
                np.testing.assert_array_equal(x, original)


if __name__ == "__main__":
    unittest.main()
