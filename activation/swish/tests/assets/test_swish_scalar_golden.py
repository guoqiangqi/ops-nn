# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None


spec = importlib.util.spec_from_file_location(
    "swish_reference", Path(__file__).with_name("golden.py")
)
module = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"torch": types.ModuleType("torch")}):
    spec.loader.exec_module(module)


def golden(x, scale, soc):
    # The tested non-unit-scale kernel reference uses NumPy, not torch.
    with patch.dict(sys.modules, {"torch": types.ModuleType("torch")}):
        return module.swish_golden(x, scale=scale, short_soc_version=soc)


class SwishGoldenScalarTest(unittest.TestCase):
    def test_scalar_shape_and_value(self):
        dtypes = [np.float16, np.float32]
        if ml_dtypes is not None:
            dtypes.append(ml_dtypes.bfloat16)
        for dtype in dtypes:
            for scale in (0.0, 2.0, -2.0):
                for soc in ("Ascend950", "other"):
                    with self.subTest(dtype=dtype, scale=scale, soc=soc):
                        x = np.array(-1.25, dtype=dtype)
                        result = golden(x, scale, soc)
                        expected = float(x) / (1 + np.exp(-scale * float(x)))
                        self.assertIsInstance(result, np.ndarray)
                        self.assertEqual(result.shape, ())
                        self.assertEqual(result.dtype, x.dtype)
                        self.assertAlmostEqual(float(result), expected, delta=0.01)

    def test_vector_matrix_and_empty_shape(self):
        for shape in ((1,), (2, 3), (0, 2)):
            for scale in (0.0, 2.0, -2.0):
                for soc in ("Ascend950", "other"):
                    with self.subTest(shape=shape, scale=scale, soc=soc):
                        x = np.linspace(
                            -2, 2, np.prod(shape), dtype=np.float32
                        ).reshape(shape)
                        result = golden(x, scale, soc)
                        expected = x.astype(np.float64) / (
                            1 + np.exp(-scale * x.astype(np.float64))
                        )
                        self.assertEqual(result.shape, shape)
                        self.assertEqual(result.dtype, x.dtype)
                        np.testing.assert_allclose(
                            result, expected, rtol=1e-6, atol=1e-7
                        )


if __name__ == "__main__":
    unittest.main()
