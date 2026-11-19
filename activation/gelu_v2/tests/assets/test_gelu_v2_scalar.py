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
import torch

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None


spec = importlib.util.spec_from_file_location(
    "gelu_v2_reference", Path(__file__).with_name("golden.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GeluV2ScalarTest(unittest.TestCase):
    def setUp(self):
        self.dtypes = [np.float16, np.float32]
        if ml_dtypes is not None:
            self.dtypes.append(ml_dtypes.bfloat16)

    def test_scalar_shape_dtype_and_value(self):
        for dtype in self.dtypes:
            for approximate in ("none", "tanh"):
                for value in (-2, 0, 1):
                    with self.subTest(
                        dtype=dtype, approximate=approximate, value=value
                    ):
                        x = np.array(value, dtype=dtype)
                        result = module.gelu_v2_golden(x, approximate=approximate)
                        expected = torch.nn.functional.gelu(
                            torch.tensor(float(x), dtype=torch.float64),
                            approximate=approximate,
                        ).item()
                        self.assertIsInstance(result, np.ndarray)
                        self.assertEqual(result.shape, ())
                        self.assertEqual(result.dtype, x.dtype)
                        self.assertAlmostEqual(float(result), expected, delta=0.01)

    def test_matrix_and_empty_inputs(self):
        for dtype in self.dtypes:
            for approximate in ("none", "tanh"):
                with self.subTest(dtype=dtype, approximate=approximate):
                    x = np.array([[-2, -1, 0], [1, 2, 3]], dtype=dtype)[:, ::-1]
                    result = module.gelu_v2_golden(x, approximate=approximate)
                    expected = torch.nn.functional.gelu(
                        torch.from_numpy(x.astype(np.float32)), approximate=approximate
                    ).numpy()
                    self.assertEqual(result.shape, x.shape)
                    self.assertEqual(result.dtype, x.dtype)
                    np.testing.assert_allclose(
                        result.astype(np.float32), expected, rtol=1e-2, atol=1e-2
                    )
                    empty = np.empty((0, 2), dtype=dtype)
                    result = module.gelu_v2_golden(empty, approximate=approximate)
                    self.assertEqual(result.shape, empty.shape)
                    self.assertEqual(result.dtype, empty.dtype)


if __name__ == "__main__":
    unittest.main()
