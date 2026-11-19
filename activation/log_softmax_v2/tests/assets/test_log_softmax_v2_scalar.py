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
    "reference", Path(__file__).with_name("golden.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
torch.set_num_threads(1)


class LogSoftmaxScalarTest(unittest.TestCase):
    def setUp(self):
        self.dtypes = [np.float16, np.float32]
        if ml_dtypes is not None:
            self.dtypes.append(ml_dtypes.bfloat16)

    def check_scalar(self, dtype, axis, value):
        x = np.array(value, dtype=dtype)
        result = module.LogSoftmaxV2Spec.golden(x, axes=[axis])
        expected = torch.log_softmax(torch.tensor(float(x)), dim=axis).numpy()
        self.check_result(result, expected, (), dtype)

    def check_arrays(self, dtype):
        x = np.array([[-2, -1, 0], [1, 2, 3]], dtype=dtype)[:, ::-1]
        result = module.LogSoftmaxV2Spec.golden(x, axes=[-1])
        expected = torch.log_softmax(
            torch.from_numpy(x.astype(np.float32)), dim=-1
        ).numpy()
        self.check_result(result, expected, x.shape, dtype)
        x = np.empty((0, 2), dtype=dtype)
        result = module.LogSoftmaxV2Spec.golden(x, axes=[-1])
        self.check_result(result, np.empty(x.shape, dtype=np.float32), x.shape, dtype)

    def check_result(self, result, expected, shape, dtype):
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, shape)
        self.assertEqual(result.dtype, np.dtype(dtype))
        np.testing.assert_allclose(
            result.astype(np.float32), expected, rtol=1e-2, atol=1e-2
        )

    def test_scalar_axes_and_dtypes(self):
        for dtype in self.dtypes:
            for axis in (-1, 0):
                for value in (-2.0, 0.0, 1.0):
                    with self.subTest(dtype=dtype, axis=axis, value=value):
                        self.check_scalar(dtype, axis, value)

    def test_noncontiguous_and_empty_inputs(self):
        for dtype in self.dtypes:
            with self.subTest(dtype=dtype):
                self.check_arrays(dtype)


if __name__ == "__main__":
    unittest.main()
