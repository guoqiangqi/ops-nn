# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU regression checks for resource isolation and nonpositive l1 branching."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "proximal_gradient_descent_golden", Path(__file__).with_name("golden.py")
)
golden = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(golden)


@unittest.skipUnless(
    importlib.util.find_spec("tensorflow"), "TensorFlow dependency unavailable"
)
class ProximalGradientDescentGoldenTest(unittest.TestCase):
    def test_nonpositive_l1_uses_direct_update_and_private_resource(self):
        for dtype, output_dtype in [
            (np.float16, np.float16),
            (np.float32, np.float32),
            (np.float64, np.float64),
        ]:
            for l1 in [0.0, -1.0]:
                with self.subTest(dtype=dtype, l1=l1):
                    inputs = [
                        np.array(value, dtype=dtype)
                        for value in ([2, -2], 0.5, l1, 2, [1, -1])
                    ]
                    before = [value.copy() for value in inputs]
                    first = golden.ApplyProximalGradientDescentTestSpec.golden(*inputs)[
                        0
                    ]
                    second = golden.ApplyProximalGradientDescentTestSpec.golden(
                        *inputs
                    )[0]
                    self.assertEqual(first.dtype, np.dtype(output_dtype))
                    np.testing.assert_array_equal(first, [0.75, -0.75])
                    np.testing.assert_array_equal(first, second)
                    for value, original in zip(inputs, before):
                        np.testing.assert_array_equal(value, original)

    def test_positive_l1_soft_thresholds(self):
        inputs = [
            np.array(value, dtype=np.float32)
            for value in ([2, -2, 0.1], 0.5, 1, 0, [1, -1, 0])
        ]
        result = golden.ApplyProximalGradientDescentTestSpec.golden(*inputs)[0]
        np.testing.assert_array_equal(result, [1, -1, 0])


if __name__ == "__main__":
    unittest.main()
