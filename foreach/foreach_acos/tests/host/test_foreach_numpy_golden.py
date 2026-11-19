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


ROOT = Path(__file__).resolve().parents[4]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


acos = load("foreach_acos_reference", "foreach/foreach_acos/tests/assets/golden.py")
add = load("foreach_add_reference", "foreach/foreach_add_list/tests/assets/golden.py")
divide = load(
    "foreach_div_reference", "foreach/foreach_div_list/tests/assets/golden.py"
)
minimum = load(
    "foreach_minimum_reference", "foreach/foreach_minimum_scalar/tests/assets/golden.py"
)
zero = load(
    "foreach_zero_reference", "foreach/foreach_zero_inplace/tests/assets/golden.py"
)


class ForeachNumpyGoldenTest(unittest.TestCase):
    def setUp(self):
        self.float_dtypes = [np.float16, np.float32]
        if ml_dtypes is not None:
            self.float_dtypes.append(ml_dtypes.bfloat16)

    def test_acos_scalar_matrix_and_empty(self):
        for dtype in self.float_dtypes:
            with self.subTest(dtype=dtype):
                inputs = [
                    np.array(0.5, dtype=dtype),
                    np.array([[-0.5, 0.0, 0.5], [0.25, 0.5, 0.75]], dtype=dtype)[
                        :, ::-1
                    ],
                    np.empty((0, 2), dtype=dtype),
                ]
                results = acos.ForeachAcosKernelSpec.golden(inputs)
                self.assertEqual(len(results), len(inputs))
                for x, result in zip(inputs, results):
                    self.assertEqual(result.shape, x.shape)
                    self.assertEqual(result.dtype, x.dtype)
                    expected = np.arccos(x.astype(np.float64))
                    np.testing.assert_allclose(
                        result.astype(np.float32), expected, rtol=1e-2, atol=1e-2
                    )

    def test_add_scalar_matrix_and_empty(self):
        for dtype in self.float_dtypes + [np.int32]:
            with self.subTest(dtype=dtype):
                x = [
                    np.array(1, dtype=dtype),
                    np.arange(6, dtype=np.float32).astype(dtype).reshape(2, 3)[:, ::-1],
                    np.empty((0, 2), dtype=dtype),
                ]
                y = [
                    np.array(2, dtype=dtype),
                    np.ones((2, 3), dtype=dtype),
                    np.empty((0, 2), dtype=dtype),
                ]
                results = add.ForeachAddListKernelSpec.golden(x, y, alpha=2)
                self.assertEqual(len(results), len(x))
                for a, b, result in zip(x, y, results):
                    self.assertEqual(result.shape, a.shape)
                    self.assertEqual(result.dtype, a.dtype)
                    expected = a.astype(np.float32) + 2 * b.astype(np.float32)
                    np.testing.assert_allclose(
                        result.astype(np.float32), expected, rtol=1e-2, atol=1e-2
                    )

    def test_divide_scalar_matrix_and_empty(self):
        for dtype in self.float_dtypes:
            with self.subTest(dtype=dtype):
                x = [
                    np.array(4, dtype=dtype),
                    np.arange(6, dtype=np.float32).astype(dtype).reshape(2, 3)[:, ::-1],
                    np.empty((0, 2), dtype=dtype),
                ]
                y = [
                    np.array(2, dtype=dtype),
                    np.full((2, 3), 2, dtype=dtype),
                    np.empty((0, 2), dtype=dtype),
                ]
                results = divide.ForeachDivListKernelSpec.golden(x, y)
                self.assertEqual(len(results), len(x))
                for a, b, result in zip(x, y, results):
                    self.assertEqual(result.shape, a.shape)
                    self.assertEqual(result.dtype, a.dtype)
                    np.testing.assert_allclose(
                        result.astype(np.float32),
                        a.astype(np.float32) / b.astype(np.float32),
                        rtol=1e-2,
                        atol=1e-2,
                    )

    def test_minimum_scalar_matrix_and_empty(self):
        for dtype in self.float_dtypes + [np.int32]:
            with self.subTest(dtype=dtype):
                inputs = [
                    np.array(4, dtype=dtype),
                    np.arange(6, dtype=np.float32).astype(dtype).reshape(2, 3)[:, ::-1],
                    np.empty((0, 2), dtype=dtype),
                ]
                results = minimum.ForeachMinimumScalarKernelSpec.golden(inputs, 2)
                self.assertEqual(len(results), len(inputs))
                for x, result in zip(inputs, results):
                    self.assertEqual(result.shape, x.shape)
                    self.assertEqual(result.dtype, x.dtype)
                    np.testing.assert_array_equal(
                        result.astype(np.float32), np.minimum(x.astype(np.float32), 2)
                    )

    def test_zero_inplace_scalar_matrix_and_empty(self):
        for dtype in self.float_dtypes + [np.int32]:
            with self.subTest(dtype=dtype):
                inputs = [
                    np.array(4, dtype=dtype),
                    np.ones((2, 3), dtype=dtype),
                    np.empty((0, 2), dtype=dtype),
                ]
                originals = [x.copy() for x in inputs]
                results = zero.foreach_zero_inplace_golden(inputs)
                self.assertEqual(len(results), len(inputs))
                for x, result, original in zip(inputs, results, originals):
                    self.assertEqual(result.shape, x.shape)
                    self.assertEqual(result.dtype, x.dtype)
                    np.testing.assert_array_equal(
                        result.astype(np.float32), np.zeros(x.shape)
                    )
                    np.testing.assert_array_equal(
                        x.astype(np.float32), original.astype(np.float32)
                    )


if __name__ == "__main__":
    unittest.main()
