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
    "relu_grad_v2_reference", Path(__file__).with_name("golden.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ReluGradV2GoldenShapeTest(unittest.TestCase):
    def test_packed_mask_preserves_gradient_shape(self):
        dtypes = [np.float16, np.float32, np.int32]
        if ml_dtypes is not None:
            dtypes.append(ml_dtypes.bfloat16)
        for dtype in dtypes:
            for shape in ((16,), (2, 8), (3, 2, 8)):
                with self.subTest(dtype=dtype, shape=shape):
                    gradients = (
                        np.arange(np.prod(shape), dtype=np.float32)
                        .astype(dtype)
                        .reshape(shape)
                    )
                    selected = (np.arange(gradients.size) % 3 == 0).reshape(shape)
                    packed = np.packbits(selected.reshape(-1), bitorder="little")
                    result = module.relu_grad_v2_golden(gradients, packed)
                    expected = np.zeros_like(gradients)
                    expected[selected] = gradients[selected]
                    self.assertEqual(result.shape, gradients.shape)
                    self.assertEqual(result.dtype, gradients.dtype)
                    np.testing.assert_array_equal(
                        result.astype(np.float32), expected.astype(np.float32)
                    )

    def test_all_selected_and_none_selected(self):
        gradients = np.arange(16, dtype=np.float32).reshape(2, 8)
        for byte, expected in ((0, np.zeros_like(gradients)), (255, gradients)):
            with self.subTest(byte=byte):
                result = module.relu_grad_v2_golden(
                    gradients, np.full(2, byte, dtype=np.uint8)
                )
                self.assertEqual(result.shape, gradients.shape)
                np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    unittest.main()
